#!/usr/bin/env python3
"""Short, timed Transolver training on the downloaded cars.

One step is one car, sampled at --points surface points. One pass is one step per
car. The run stops after --minutes (or on Ctrl-C / SIGTERM), writes a checkpoint,
and picks up from it when started again with the same --run-dir.
"""

import argparse
import json
import os
import signal
import statistics
import time
from pathlib import Path

import torch
from physicsnemo.models.transolver import Transolver

PRECISIONS = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}


def load_car(folder):
    def load(name):
        tensor = torch.load(folder / f"{name}.pt", map_location="cpu", weights_only=True)
        return tensor.float().reshape(len(tensor), -1)

    position = load("surface_position_vtp")
    normal = load("surface_normal_vtp")
    target = torch.cat([load("surface_pressure"), load("surface_wallshearstress")], dim=1)
    return position, normal, target


def mean_std(tensors):
    joined = torch.cat([t[::20] for t in tensors])
    return joined.mean(0), joined.std(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(os.environ.get("STUDY_DATA", "data")))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--minutes", type=float, default=5.0)
    parser.add_argument("--points", type=int, default=16384)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--precision", choices=PRECISIONS, default="bf16")
    parser.add_argument("--warmup-steps", type=int, default=5, help="left out of the timing")
    args = parser.parse_args()

    stop = {"asked": False}
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_: stop.update(asked=True))

    torch.manual_seed(0)
    device = torch.device("cuda")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.run_dir / "checkpoint.pt"

    started = time.perf_counter()
    runs = [c["run"] for c in json.loads((args.data / "cars.json").read_text())["cars"]]
    cars = [load_car(args.data / f"run_{n}") for n in runs]
    load_seconds = time.perf_counter() - started
    stats = [mean_std([car[i] for car in cars]) for i in (0, 2)]
    (position_mean, position_std), (target_mean, target_std) = stats

    model = Transolver(functional_dim=3, embedding_dim=3, out_dim=4, n_layers=args.layers,
                       n_hidden=args.width, use_te=False).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, fused=True)
    scaler = torch.amp.GradScaler(device="cuda", enabled=args.precision == "fp16")
    step = 0
    if checkpoint_path.exists():
        state = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        step = state["step"]
        print(f"resumed at step {step}", flush=True)

    def save():
        partial = checkpoint_path.with_suffix(".part")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(), "step": step}, partial)
        os.replace(partial, checkpoint_path)

    dtype = PRECISIONS[args.precision]
    step_seconds, losses = [], []
    first_step = step
    begun = last_saved = last_logged = time.perf_counter()
    while not stop["asked"] and time.perf_counter() - begun < args.minutes * 60:
        tick = time.perf_counter()
        position, normal, target = cars[step % len(cars)]
        chosen = torch.randint(len(position), (args.points,))
        points = ((position[chosen] - position_mean) / position_std).to(device)[None]
        normals = normal[chosen].to(device)[None]
        wanted = ((target[chosen] - target_mean) / target_std).to(device)[None]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
            loss = torch.nn.functional.mse_loss(model(normals, embedding=points), wanted)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        losses.append(loss.item())
        torch.cuda.synchronize()
        now = time.perf_counter()
        step += 1
        if step - first_step > args.warmup_steps:
            step_seconds.append(now - tick)
        if now - last_logged >= 15:
            print(f"step {step} loss {statistics.fmean(losses[-20:]):.4f} "
                  f"last step {now - tick:.3f}s", flush=True)
            last_logged = now
        if now - last_saved >= 60:
            save()
            last_saved = time.perf_counter()
    save()

    if not step_seconds:
        print(f"stopped at step {step}, too few steps to time")
        return
    per_step = statistics.fmean(step_seconds)
    summary = {
        "layers": args.layers, "width": args.width, "points": args.points,
        "precision": args.precision,
        "parameters": sum(p.numel() for p in model.parameters()),
        "cars": runs,
        "load_seconds_per_car": round(load_seconds / len(cars), 2),
        "steps_this_session": step - first_step, "total_steps": step,
        "timed_steps": len(step_seconds),
        "seconds_per_step_mean": round(per_step, 4),
        "seconds_per_step_median": round(statistics.median(step_seconds), 4),
        "seconds_per_pass_5_cars": round(per_step * len(cars), 2),
        "seconds_per_pass_400_cars": round(per_step * 400, 1),
        "hours_for_100_passes_400_cars": round(per_step * 400 * 100 / 3600, 2),
        "loss_first_20": round(statistics.fmean(losses[:20]), 4),
        "loss_last_20": round(statistics.fmean(losses[-20:]), 4),
        "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    }
    (args.run_dir / "timing.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
