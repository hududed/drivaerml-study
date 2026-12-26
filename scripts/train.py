#!/usr/bin/env python3
"""Train Transolver or MeshGraphNet on a split's training cars.

One step is one car, sampled at random surface points. One pass (epoch) is one
step per car. Every few passes the pressure error on the validation cars is
logged. The test cars are never read here.

Ctrl-C or SIGTERM saves a checkpoint; the same command carries on from it.
"""

import argparse
import json
import math
import os
import signal
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

import nets
import study


def learning_rate(step, total, peak):
    """Rise over the first 5% of steps, then a cosine fall to 1% of the peak."""
    warmup = max(1, total // 20)
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return peak * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * progress)))


def statistics_of(cars):
    """Mean and spread of positions and fields over the training cars."""
    position = torch.cat([c["position"][::50] for c in cars])
    target = torch.cat([torch.cat([c["pressure"], c["shear"]], dim=1)[::50] for c in cars])
    return {"position_mean": position.mean(0), "position_std": position.std(0),
            "target_mean": target.mean(0), "target_std": target.std(0)}


def validate(model, runs, cars, points, stats, device):
    """Mean relative L2 pressure error on four fixed samples of each car."""
    errors = []
    for n, car in zip(runs, cars):
        generator = torch.Generator().manual_seed(n)
        chosen = torch.randperm(len(car["position"]), generator=generator)[:4 * points]
        pressure, _ = nets.predict(model, car, chosen, points, stats, device)
        errors.append(nets.relative_l2(pressure, car["pressure"][chosen]))
    model.train()
    return 100 * statistics.fmean(errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--model", choices=nets.CONFIGS, required=True)
    parser.add_argument("--split", choices=["full", "geometry"], default="full")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0,
                        help="starting weights, order of the cars and points drawn; 0 is the first run")
    parser.add_argument("--max-hours", type=float, default=36.0,
                        help="give up early if the whole run is projected to take longer")
    parser.add_argument("--smoke-cars", type=int, default=0,
                        help="try the pipeline on this many cars; such a run gets no test score")
    for key in ("layers", "width", "points", "neighbours"):
        parser.add_argument(f"--{key}", type=int, help="change the model's default")
    args = parser.parse_args()

    stop = {"asked": False}
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_: stop.update(asked=True))

    config = dict(nets.CONFIGS[args.model])
    config.update({k: getattr(args, k) for k in config
                   if getattr(args, k, None) is not None})
    identity = {"name": args.model, "split": args.split, "config": config,
                "epochs": args.epochs, "lr": args.lr, "smoke": bool(args.smoke_cars),
                "seed": args.seed}

    torch.manual_seed(args.seed)
    shift = args.seed * 10**9  # keeps every seed's car orders and points apart
    device = torch.device("cuda")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.run_dir / "checkpoint.pt"
    state = None
    if checkpoint_path.exists():
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        changed = [k for k, v in identity.items() if state.get(k, 0) != v]
        if changed:
            raise SystemExit(f"this run folder holds a run with different {', '.join(changed)}")

    train_runs = study.training_runs(args.split, "train")
    val_runs = study.training_runs(args.split, "val")
    if args.smoke_cars:
        train_runs, val_runs = train_runs[:args.smoke_cars], val_runs[:2]
    started = time.perf_counter()
    with ThreadPoolExecutor(4) as pool:
        train_cars = list(pool.map(lambda n: study.load_car(n, with_area=False), train_runs))
        val_cars = list(pool.map(lambda n: study.load_car(n, with_area=False), val_runs))
    print(f"loaded {len(train_cars)} training and {len(val_cars)} validation cars "
          f"in {time.perf_counter() - started:.0f} s", flush=True)

    stats = state["stats"] if state else statistics_of(train_cars)
    model = nets.build(args.model, config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05, fused=True)
    step, history, seconds = 0, [], 0.0
    if state:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step, history, seconds = state["step"], state["history"], state["seconds"]
        print(f"resumed at step {step}", flush=True)
    print(f"{args.model} {config}, "
          f"{sum(p.numel() for p in model.parameters())} parameters", flush=True)

    per_pass = len(train_cars)
    total = args.epochs * per_pass
    session_start = time.perf_counter()

    def save():
        partial = checkpoint_path.with_suffix(".part")
        spent = seconds + time.perf_counter() - session_start
        torch.save({**identity, "epoch": step // per_pass, "step": step, "history": history,
                    "seconds": spent, "stats": stats, "model": model.state_dict(),
                    "optimizer": optimizer.state_dict()}, partial)
        os.replace(partial, checkpoint_path)
        (args.run_dir / "history.json").write_text(json.dumps(
            {**identity, "seconds": round(spent), "history": history}, indent=2) + "\n")

    order, order_epoch = None, -1
    losses, last_saved, last_logged = [], session_start, session_start
    first_step, timing_from = step, None
    model.train()
    while step < total and not stop["asked"]:
        epoch, within = divmod(step, per_pass)
        if epoch != order_epoch:
            generator = torch.Generator().manual_seed(shift + 1000 + epoch)
            order, order_epoch = torch.randperm(per_pass, generator=generator), epoch
        car = train_cars[int(order[within])]
        generator = torch.Generator().manual_seed(shift + 10**7 + step)
        chosen = torch.randint(len(car["position"]), (config["points"],), generator=generator)
        position, normal, metres, wanted = nets.sample(car, chosen, stats, device)

        rate = learning_rate(step, total, args.lr)
        for group in optimizer.param_groups:
            group["lr"] = rate
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = model(position, normal, metres)
            loss = torch.nn.functional.mse_loss(prediction, wanted)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.detach())
        step += 1

        now = time.perf_counter()
        if step - first_step == 20:
            torch.cuda.synchronize()
            timing_from = (time.perf_counter(), step)
        if step - first_step == 70 and timing_from:
            torch.cuda.synchronize()
            each = (time.perf_counter() - timing_from[0]) / (step - timing_from[1])
            hours = each * total / 3600
            print(f"projected: {each:.3f} s per step, {hours:.1f} h for the whole run "
                  "(validation not counted)", flush=True)
            if hours > args.max_hours:
                save()
                raise SystemExit(f"stopped: projected past {args.max_hours} h")
        if now - last_logged >= 60:
            torch.cuda.synchronize()
            each = (time.perf_counter() - session_start) / (step - first_step)
            print(f"pass {step / per_pass:.1f}/{args.epochs} "
                  f"loss {float(torch.stack(losses[-per_pass:]).mean()):.4f} lr {rate:.2e} "
                  f"about {each * (total - step) / 3600:.1f} h left", flush=True)
            last_logged = time.perf_counter()

        if step % per_pass == 0:
            passes = step // per_pass
            mean_loss = float(torch.stack(losses[-per_pass:]).mean())
            if passes % args.val_every == 0 or step == total:
                error = validate(model, val_runs, val_cars, config["points"], stats, device)
                history.append({"pass": passes, "loss": round(mean_loss, 5),
                                "val_pressure_rel_l2_percent": round(error, 3)})
                print(f"pass {passes}: loss {mean_loss:.4f} "
                      f"validation pressure error {error:.2f}%", flush=True)
                save()
                last_saved = time.perf_counter()
            losses = losses[-per_pass:]
        if now - last_saved >= 300:
            save()
            last_saved = time.perf_counter()
    save()
    spent = (seconds + time.perf_counter() - session_start) / 3600
    state_word = "finished" if step == total else "stopped"
    print(f"{state_word} at step {step}/{total} after {spent:.2f} h, peak GPU memory "
          f"{torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)
    if step < total:
        raise SystemExit(3)  # stopped early: a queue must not carry on


if __name__ == "__main__":
    main()
