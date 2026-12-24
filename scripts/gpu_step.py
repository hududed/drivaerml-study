#!/usr/bin/env python3
"""Show that the pinned PhysicsNeMo imports and trains on the GPU.

One Transolver step, then a few MeshGraphNet steps at the plan's starting size on
random points, to show the graph model runs here and roughly how fast.
"""

import json
import platform
import time

import physicsnemo
import torch
import torch_geometric
import torch_scatter
import warp
from physicsnemo.models.meshgraphnet import MeshGraphNet
from physicsnemo.models.transolver import Transolver


def meshgraphnet_steps(device, points=8192, neighbours=8, steps=25, warmup=5):
    """Time MeshGraphNet on a nearest-neighbour graph (10 layers, width 128)."""
    position = torch.rand(points, 3, device=device)
    nearest = torch.cdist(position, position).topk(neighbours + 1, largest=False).indices[:, 1:]
    source = nearest.reshape(-1)
    destination = torch.arange(points, device=device).repeat_interleave(neighbours)
    graph = torch_geometric.data.Data(edge_index=torch.stack([source, destination]),
                                      num_nodes=points)
    offset = position[source] - position[destination]
    edges = torch.cat([offset, offset.norm(dim=1, keepdim=True)], dim=1)
    nodes = torch.randn(points, 6, device=device)
    target = torch.randn(points, 4, device=device)
    model = MeshGraphNet(input_dim_nodes=6, input_dim_edges=4, output_dim=4,
                         processor_size=10, hidden_dim_processor=128,
                         hidden_dim_node_encoder=128, hidden_dim_edge_encoder=128,
                         hidden_dim_node_decoder=128).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    torch.cuda.reset_peak_memory_stats()
    for step in range(steps):
        if step == warmup:
            torch.cuda.synchronize()
            started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = torch.nn.functional.mse_loss(model(nodes, edges, graph), target)
        loss.backward()
        optimizer.step()
    torch.cuda.synchronize()
    seconds = (time.perf_counter() - started) / (steps - warmup)
    return {"parameters": sum(p.numel() for p in model.parameters()), "points": points,
            "neighbours": neighbours, "precision": "bf16",
            "seconds_per_step": round(seconds, 4),
            "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}


def main():
    assert torch.cuda.is_available(), "PyTorch does not see the GPU"
    device = torch.device("cuda")
    torch.manual_seed(0)
    model = Transolver(functional_dim=3, embedding_dim=3, out_dim=4, n_layers=8,
                       n_hidden=256, use_te=False).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    points = torch.randn(1, 16384, 3, device=device)
    normals = torch.nn.functional.normalize(torch.randn(1, 16384, 3, device=device), dim=-1)
    target = torch.randn(1, 16384, 4, device=device)
    loss = torch.nn.functional.mse_loss(model(normals, embedding=points), target)
    loss.backward()
    optimizer.step()
    torch.cuda.synchronize()
    report = {
        "python": platform.python_version(),
        "machine": platform.machine(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "physicsnemo": physicsnemo.__version__,
        "warp": warp.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "torch_geometric": torch_geometric.__version__,
        "torch_scatter": torch_scatter.__version__,
        "transolver": {
            "parameters": sum(p.numel() for p in model.parameters()),
            "points": 16384,
            "loss": round(loss.item(), 4),
            "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        },
    }
    report["meshgraphnet"] = meshgraphnet_steps(device)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
