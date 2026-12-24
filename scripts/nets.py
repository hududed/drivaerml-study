"""The two PhysicsNeMo models, fed one random sample of one car at a time."""

import torch
import torch_geometric
from physicsnemo.models.meshgraphnet import MeshGraphNet
from physicsnemo.models.transolver import Transolver

CONFIGS = {
    "transolver": {"layers": 8, "width": 256, "points": 16384},
    "meshgraphnet": {"layers": 10, "width": 128, "points": 8192, "neighbours": 16,
                     "edge_scale_m": 0.1},
}


class TransolverNet(torch.nn.Module):
    """Position and surface direction in; pressure and wall friction out."""

    def __init__(self, config):
        super().__init__()
        self.net = Transolver(functional_dim=3, embedding_dim=3, out_dim=4,
                              n_layers=config["layers"], n_hidden=config["width"],
                              use_te=False)

    def forward(self, position, normal, metres):
        return self.net(normal[None], embedding=position[None])[0]


class GraphNet(torch.nn.Module):
    """MeshGraphNet on links from each point to its nearest neighbours."""

    def __init__(self, config):
        super().__init__()
        self.neighbours = config["neighbours"]
        self.edge_scale = config["edge_scale_m"]
        width = config["width"]
        self.net = MeshGraphNet(input_dim_nodes=6, input_dim_edges=4, output_dim=4,
                                processor_size=config["layers"], hidden_dim_processor=width,
                                hidden_dim_node_encoder=width, hidden_dim_edge_encoder=width,
                                hidden_dim_node_decoder=width)

    def forward(self, position, normal, metres):
        with torch.no_grad():
            distance = torch.cdist(metres, metres)
            nearest = distance.topk(self.neighbours + 1, largest=False).indices[:, 1:]
            source = nearest.reshape(-1)
            destination = torch.arange(len(metres), device=metres.device)
            destination = destination.repeat_interleave(self.neighbours)
            offset = (metres[source] - metres[destination]) / self.edge_scale
            edges = torch.cat([offset, offset.norm(dim=1, keepdim=True)], dim=1)
            graph = torch_geometric.data.Data(
                edge_index=torch.stack([source, destination]), num_nodes=len(metres))
        return self.net(torch.cat([position, normal], dim=1), edges, graph)


def build(name, config):
    return {"transolver": TransolverNet, "meshgraphnet": GraphNet}[name](config)


def sample(car, chosen, stats, device):
    """Model inputs and normalized targets for some points of a car."""
    metres = car["position"][chosen].to(device)
    normal = car["normal"][chosen].to(device)
    target = torch.cat([car["pressure"][chosen], car["shear"][chosen]], dim=1).to(device)
    position = (metres - stats["position_mean"].to(device)) / stats["position_std"].to(device)
    wanted = (target - stats["target_mean"].to(device)) / stats["target_std"].to(device)
    return position, normal, metres, wanted


@torch.no_grad()
def predict(model, car, chosen, points, stats, device):
    """Pressure and wall friction at the chosen points, in physical units.

    Points are predicted in random groups of the size used in training. The last
    group is filled up with points already seen, so every group is full.
    """
    model.eval()
    outputs = []
    for start in range(0, len(chosen), points):
        group = chosen[start:start + points]
        short = min(points, len(car["position"])) - len(group)
        filled = torch.cat([group, chosen[:short]]) if short > 0 else group
        position, normal, metres, _ = sample(car, filled, stats, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(position, normal, metres)
        outputs.append(out[:len(group)].float().cpu())
    out = torch.cat(outputs) * stats["target_std"].cpu() + stats["target_mean"].cpu()
    return out[:, :1], out[:, 1:]


def relative_l2(predicted, true):
    return float((predicted.double() - true.double()).norm() / true.double().norm())
