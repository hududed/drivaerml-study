#!/usr/bin/env python3
"""Learn a shape fingerprint for each car, without looking at drag or pressure.

Each car's thinned surface is sampled to 2,048 points (position and surface
direction only). Farthest point sampling picks 64 patch seeds; every sampled
point joins its nearest seed. A patch token is its centre, mean surface
direction and spread, so seven numbers per patch.

The encoder is a small graph network over the 64 patch tokens. In training we
hide one quarter of the patches from the encoder and ask a decoder to recover
each hidden patch's mean direction and spread from its location and the
encoder's 48-number fingerprint. Only shapes are read: no pressure, friction or
drag, and only the split's training and validation cars (never the test cars).

The same command resumes from its checkpoint. --max-hours caps a run (default
12); --export-only writes the fingerprints from the saved model.
"""

import argparse
import csv
import json
import math
import os
import signal
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.nn.functional as F

import study

POINTS = 2048
PATCHES = 64
NEIGHBOURS = 8
HIDDEN = PATCHES // 4
WIDTH = 96
FINGERPRINT = 48
POSITION_SCALE = 2.0
RADIUS_SCALE = 0.5


def sample_patch_tokens(run, data):
    """Read one car's shape only and return patch tokens and centres."""
    def read(name):
        tensor = torch.load(data / f"run_{run}" / f"{name}.pt",
                            map_location="cpu", weights_only=True)
        return tensor.float().reshape(len(tensor), -1)

    position = read("surface_position_vtp")
    normal = read("surface_normal_vtp")
    generator = torch.Generator().manual_seed(7000 + run)
    chosen = torch.randperm(len(position), generator=generator)[:POINTS]
    position, normal = position[chosen], normal[chosen]
    position = position - position.mean(0, keepdim=True)
    normal = normal / normal.norm(dim=1, keepdim=True).clamp_min(1e-8)

    # Farthest point sampling, starting from the point farthest from the centre.
    seeds = [int(position.norm(dim=1).argmax())]
    nearest = (position - position[seeds[0]]).norm(dim=1)
    for _ in range(PATCHES - 1):
        nxt = int(nearest.argmax())
        seeds.append(nxt)
        nearest = torch.minimum(nearest, (position - position[nxt]).norm(dim=1))
    seed_positions = position[torch.tensor(seeds)]
    assignment = torch.cdist(position, seed_positions).argmin(dim=1)

    tokens = torch.zeros(PATCHES, 7)
    centres = torch.zeros(PATCHES, 3)
    for p in range(PATCHES):
        members = position[assignment == p]
        directions = normal[assignment == p]
        centre = members.mean(0)
        direction = directions.mean(0)
        direction = direction / direction.norm().clamp_min(1e-8)
        spread = (members - centre).norm(dim=1).pow(2).mean().sqrt()
        centres[p] = centre
        tokens[p, 0:3] = centre
        tokens[p, 3:6] = direction
        tokens[p, 6] = spread

    distance = torch.cdist(centres, centres)
    nearest_patch = distance.topk(NEIGHBOURS + 1, largest=False).indices[:, 1:]
    source = nearest_patch.reshape(-1)
    destination = torch.arange(PATCHES).repeat_interleave(NEIGHBOURS)
    edges = torch.stack([source, destination])
    return tokens, centres, edges


def build_cache(data, runs, path):
    """Read the cars' shapes once and keep the small patch tensors."""
    if path.exists():
        return torch.load(path, map_location="cpu", weights_only=True)
    started = time.perf_counter()
    with ThreadPoolExecutor(8) as pool:
        cars = list(pool.map(lambda n: sample_patch_tokens(n, data), runs))
    tokens = torch.stack([c[0] for c in cars])
    centres = torch.stack([c[1] for c in cars])
    edges = torch.stack([c[2] for c in cars])
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    torch.save({"runs": runs, "tokens": tokens, "centres": centres, "edges": edges}, partial)
    os.replace(partial, path)
    print(f"prepared {len(runs)} car shapes in {time.perf_counter() - started:.1f} s",
          flush=True)
    return torch.load(path, map_location="cpu", weights_only=True)


class GraphLayer(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.linear = torch.nn.Linear(2 * width, width)
        self.norm = torch.nn.LayerNorm(width)

    def forward(self, x, source, destination):
        total = x.shape[0]
        aggregated = torch.zeros_like(x)
        count = torch.zeros(total, device=x.device, dtype=x.dtype)
        aggregated.index_add_(0, destination, x[source])
        count.index_add_(0, destination, torch.ones_like(destination, dtype=x.dtype))
        aggregated = aggregated / count.clamp_min(1.0).unsqueeze(1)
        h = self.linear(torch.cat([x, aggregated], dim=1))
        h = F.gelu(self.norm(h))
        return x + h


class ShapeEncoder(torch.nn.Module):
    """64 patch tokens in, one 48-number fingerprint out."""

    def __init__(self):
        super().__init__()
        self.input = torch.nn.Linear(8, WIDTH)
        self.layers = torch.nn.ModuleList([GraphLayer(WIDTH) for _ in range(3)])
        self.pool = torch.nn.Sequential(
            torch.nn.Linear(2 * WIDTH, WIDTH), torch.nn.GELU(),
            torch.nn.Linear(WIDTH, FINGERPRINT))
        self.decoder = torch.nn.Sequential(
            torch.nn.Linear(FINGERPRINT + 3, WIDTH), torch.nn.GELU(),
            torch.nn.Linear(WIDTH, WIDTH), torch.nn.GELU(),
            torch.nn.Linear(WIDTH, 4))
        self.mask_token = torch.nn.Parameter(torch.zeros(7))

    def encode(self, tokens, centres, edges, hidden_mask=None):
        batch, patches, _ = tokens.shape
        if hidden_mask is not None:
            tokens = torch.where(hidden_mask.unsqueeze(-1), self.mask_token, tokens)
            flag = hidden_mask.float()
        else:
            flag = torch.zeros(batch, patches, device=tokens.device)
        x = self.input(torch.cat([tokens, flag.unsqueeze(-1)], dim=-1)).reshape(
            batch * patches, -1)
        source, destination = edges[0], edges[1]
        for layer in self.layers:
            x = layer(x, source, destination)
        x = x.reshape(batch, patches, -1)
        pooled = torch.cat([x.mean(1), x.max(1).values], dim=1)
        return self.pool(pooled)

    def fill_hidden(self, fingerprint, hidden_centres):
        """Recover hidden patches' direction and spread from their location."""
        batch, hidden, _ = hidden_centres.shape
        latent = fingerprint.unsqueeze(1).expand(batch, hidden, -1)
        query = torch.cat([latent, hidden_centres / POSITION_SCALE], dim=-1)
        return self.decoder(query)


def batch_edges(edges, index, device):
    selected = edges[index].to(device)
    batch = len(index)
    offset = torch.arange(batch, device=device)[:, None, None] * PATCHES
    return (selected + offset).reshape(2, -1)


def make_mask(batch, device, generator=None):
    values = torch.rand(batch, PATCHES, device=device, generator=generator)
    hidden = values.topk(HIDDEN, dim=1).indices
    mask = torch.zeros(batch, PATCHES, dtype=torch.bool, device=device)
    mask.scatter_(1, hidden, True)
    return mask, hidden


def targets_of(tokens, hidden):
    batch = tokens.shape[0]
    chosen = tokens[torch.arange(batch, device=tokens.device)[:, None], hidden]
    direction = chosen[:, :, 3:6]
    radius = chosen[:, :, 6] / RADIUS_SCALE
    return direction, radius


def loss_and_stats(model, tokens, centres, edges, mask, hidden):
    fingerprint = model.encode(tokens, centres, edges, mask)
    hidden_centres = centres[torch.arange(len(centres), device=centres.device)[:, None], hidden]
    predicted = model.fill_hidden(fingerprint, hidden_centres)
    direction, radius = targets_of(tokens, hidden)
    predicted_direction = predicted[:, :, :3]
    predicted_radius = predicted[:, :, 3]
    loss = (F.mse_loss(predicted_direction, direction)
            + F.mse_loss(predicted_radius, radius))
    cosine = F.cosine_similarity(predicted_direction, direction, dim=-1).mean()
    radius_error = ((predicted_radius - radius).abs() * RADIUS_SCALE).mean()
    return loss, cosine, radius_error


def validate(model, tokens, centres, edges, device):
    model.eval()
    generator = torch.Generator(device=device).manual_seed(999)
    losses, cosines, radii = [], [], []
    with torch.no_grad():
        for start in range(0, len(tokens), 8):
            t = tokens[start:start + 8].to(device)
            c = centres[start:start + 8].to(device)
            e = batch_edges(edges, list(range(start, min(start + 8, len(tokens)))), device)
            mask, hidden = make_mask(len(t), device, generator)
            loss, cosine, radius = loss_and_stats(model, t, c, e, mask, hidden)
            losses.append(float(loss))
            cosines.append(float(cosine))
            radii.append(float(radius))
    model.train()
    return (sum(losses) / len(losses), sum(cosines) / len(cosines),
            sum(radii) / len(radii))


@torch.no_grad()
def fingerprints(model, tokens, centres, edges, device):
    model.eval()
    out = []
    for start in range(0, len(tokens), 8):
        t = tokens[start:start + 8].to(device)
        c = centres[start:start + 8].to(device)
        e = batch_edges(edges, list(range(start, min(start + 8, len(tokens)))), device)
        out.append(model.encode(t, c, e).cpu())
    return torch.cat(out).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-hours", type=float, default=12.0)
    parser.add_argument("--smoke-cars", type=int, default=0,
                        help="use this many training and validation cars for a quick check")
    parser.add_argument("--export-only", action="store_true",
                        help="write the fingerprints from the saved checkpoint and exit")
    args = parser.parse_args()

    stop = {"asked": False}
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_: stop.update(asked=True))

    data = study.DATA
    train_runs = study.tuning_runs("full", "train")
    val_runs = study.tuning_runs("full", "val")
    if args.smoke_cars:
        train_runs, val_runs = train_runs[:args.smoke_cars], val_runs[:4]
    tag = f"smoke{args.smoke_cars}" if args.smoke_cars else "full"
    cache = build_cache(data, train_runs + val_runs, data / f"shape_cache_{tag}.pt")
    tokens = cache["tokens"]
    centres = cache["centres"]
    edges = cache["edges"]
    n_train = len(train_runs)

    torch.manual_seed(0)
    device = torch.device("cuda")
    model = ShapeEncoder().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    identity = {"points": POINTS, "patches": PATCHES, "hidden": HIDDEN,
                "width": WIDTH, "fingerprint": FINGERPRINT, "epochs": args.epochs,
                "lr": args.lr, "smoke": bool(args.smoke_cars)}
    args.run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.run_dir / "checkpoint.pt"
    state = None
    if checkpoint_path.exists():
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        changed = [k for k, v in identity.items() if state[k] != v]
        if changed:
            raise SystemExit(f"this run folder holds a run with different {', '.join(changed)}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        epoch, history, seconds = state["epoch"], state["history"], state["seconds"]
        print(f"resumed at epoch {epoch}", flush=True)
    else:
        epoch, history, seconds = 0, [], 0.0
    print(f"encoder {sum(p.numel() for p in model.parameters())} parameters, "
          f"{PATCHES} patches of 7 numbers, fingerprint {FINGERPRINT} numbers", flush=True)

    def save():
        partial = checkpoint_path.with_suffix(".part")
        spent = seconds + time.perf_counter() - session_start
        torch.save({**identity, "epoch": epoch, "history": history, "seconds": spent,
                    "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "train_runs": train_runs, "val_runs": val_runs}, partial)
        os.replace(partial, checkpoint_path)
        (args.run_dir / "history.json").write_text(json.dumps(
            {**identity, "seconds": round(spent), "history": history}, indent=2) + "\n")

    def export():
        if not checkpoint_path.exists():
            raise SystemExit("no checkpoint to export from")
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        model.to(device)
        embedding = fingerprints(model, tokens, centres, edges, device)
        path = args.run_dir / "fingerprints.csv"
        with open(path, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["run"] + [f"f{i}" for i in range(FINGERPRINT)])
            for run, row in zip(cache["runs"], embedding):
                writer.writerow([run] + [f"{v:.6g}" for v in row])
        print(f"wrote {len(cache['runs'])} fingerprints to {path}", flush=True)

    if args.export_only:
        export()
        return

    session_start = time.perf_counter()
    steps_per_epoch = math.ceil(n_train / args.batch)
    total_steps = args.epochs * steps_per_epoch
    peak = args.lr

    def learning_rate(step):
        warmup = max(1, total_steps // 20)
        if step < warmup:
            return peak * (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))

    step = epoch * steps_per_epoch
    while epoch < args.epochs and not stop["asked"]:
        started = time.perf_counter()
        generator = torch.Generator().manual_seed(1000 + epoch)
        order = torch.randperm(n_train, generator=generator).tolist()
        train_losses = []
        model.train()
        for start in range(0, n_train, args.batch):
            index = order[start:start + args.batch]
            t = tokens[index].to(device)
            c = centres[index].to(device)
            e = batch_edges(edges, index, device)
            mask, hidden = make_mask(len(index), device,
                                     torch.Generator(device=device).manual_seed(step))
            rate = learning_rate(step)
            for group in optimizer.param_groups:
                group["lr"] = rate
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, cosine, radius = loss_and_stats(model, t, c, e, mask, hidden)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(float(loss.detach()))
            step += 1
        epoch += 1
        elapsed = time.perf_counter() - started
        spent_total = seconds + time.perf_counter() - session_start
        entry = {"epoch": epoch, "loss": round(sum(train_losses) / len(train_losses), 5),
                 "seconds_per_epoch": round(elapsed, 2)}
        if epoch % 5 == 0 or epoch == args.epochs:
            val_loss, val_cosine, val_radius = validate(model, tokens[n_train:],
                                                        centres[n_train:],
                                                        edges[n_train:], device)
            entry.update({"val_loss": round(val_loss, 5),
                          "val_direction_cosine": round(val_cosine, 4),
                          "val_radius_error_m": round(val_radius, 4)})
            print(f"epoch {epoch}/{args.epochs}: train loss {entry['loss']:.4f}, "
                  f"validation loss {entry['val_loss']:.4f}, direction cosine "
                  f"{entry['val_direction_cosine']:.3f}, spread error "
                  f"{entry['val_radius_error_m']:.3f} m, {elapsed:.1f} s/epoch",
                  flush=True)
        else:
            print(f"epoch {epoch}/{args.epochs}: train loss {entry['loss']:.4f}, "
                  f"{elapsed:.1f} s/epoch", flush=True)
        history.append(entry)
        save()
        if spent_total > args.max_hours * 3600:
            print(f"stopped at the {args.max_hours} h cap", flush=True)
            raise SystemExit(3)

    if epoch >= args.epochs:
        export()
        print(f"finished after {(seconds + time.perf_counter() - session_start) / 3600:.2f} h",
              flush=True)


if __name__ == "__main__":
    main()
