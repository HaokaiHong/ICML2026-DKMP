import math

import torch

from visnet.models.visnet_block import ViSNetBlock, ViS_MP


def interval_graphs(pos, batch, cutoff, num_layers, max_num_neighbors=0):
    if not math.isfinite(cutoff) or cutoff <= 0 or num_layers < 1:
        raise ValueError("cutoff must be positive and num_layers >= 1")
    if max_num_neighbors < 0:
        raise ValueError("max_num_neighbors must be nonnegative")
    if batch is None:
        batch = torch.zeros(pos.size(0), dtype=torch.long, device=pos.device)
    graphs = [[] for _ in range(num_layers)]
    with torch.no_grad():
        for molecule in batch.unique():
            atoms = (batch == molecule).nonzero(as_tuple=False).flatten()
            coords = pos[atoms]
            distances = torch.linalg.vector_norm(coords[:, None] - coords[None, :], dim=-1)
            distinct = ~torch.eye(len(atoms), dtype=torch.bool, device=pos.device)
            if ((distances == 0) & distinct).any():
                raise ValueError("Coincident atoms have undefined directions")
            for layer in range(num_layers):
                lower = layer * cutoff / num_layers
                upper = (layer + 1) * cutoff / num_layers
                selected = distinct & (distances >= lower) & (distances < upper)
                if max_num_neighbors and (selected.sum(dim=0) > max_num_neighbors).any():
                    raise ValueError("Shell exceeds max_num_neighbors; increase it or use 0 (unlimited)")
                source, target = selected.nonzero(as_tuple=True)
                graphs[layer].append(torch.stack((atoms[source], atoms[target])))
    return [torch.cat(edges, dim=1) if edges else
            torch.empty((2, 0), dtype=torch.long, device=pos.device) for edges in graphs]


class DKMPCBlock(ViSNetBlock):

    def __init__(self, **kwargs):
        if kwargs.get("vertex_type", "None") != "None":
            raise ValueError("DKMPCBlock uses vertex_type='None' (no edge updates)")
        kwargs["vertex_type"] = "None"
        kwargs.setdefault("max_num_neighbors", 0)
        kwargs.setdefault("cutoff", 9.0)
        kwargs.setdefault("num_layers", 9)
        cutoff = kwargs["cutoff"]
        depth = kwargs["num_layers"]
        if not math.isfinite(cutoff) or cutoff <= 0 or depth < 1:
            raise ValueError("cutoff must be positive and num_layers >= 1")
        if kwargs.get("lmax", 2) not in (1, 2):
            raise ValueError("lmax must be 1 or 2")
        # Parent constructs the standard ViSNet input/output normalization.
        super().__init__(**kwargs)
        self.vis_mp_layers = torch.nn.ModuleList([
            ViS_MP(
                num_heads=self.num_heads, hidden_channels=self.hidden_channels,
                activation=self.activation, attn_activation=self.attn_activation,
                cutoff=self.cutoff, vecnorm_type=self.vecnorm_type,
                trainable_vecnorm=self.trainable_vecnorm, last_layer=True,
            ) for _ in range(self.num_layers)
        ])

    def forward(self, data):
        z, pos = data.z, data.pos
        batch = getattr(data, "batch", None)
        graphs = interval_graphs(pos, batch, self.cutoff, self.num_layers, self.max_num_neighbors)
        x = self.embedding(z)
        vec = x.new_zeros((x.size(0), (self.lmax + 1) ** 2 - 1, x.size(1)))
        # The union of the shells is the complete r < C neighborhood. Apply
        # ViSNet's input embedding once, before restricting message passing.
        full_edges = torch.cat(graphs, dim=1)
        full_distance = torch.linalg.vector_norm(pos[full_edges[0]] - pos[full_edges[1]], dim=-1)
        full_radial = self.distance_expansion(full_distance)
        x = self.neighbor_embedding(z, x, full_edges, full_distance, full_radial)
        for layer, edge_index in zip(self.vis_mp_layers, graphs):
            # Same directional convention as upstream ViSNet: source - target.
            edge_vec = pos[edge_index[0]] - pos[edge_index[1]]
            distance = torch.linalg.vector_norm(edge_vec, dim=-1)
            direction = self.sphere(edge_vec / distance.unsqueeze(-1))
            radial = self.distance_expansion(distance)
            edge_attr = self.edge_embedding(edge_index, radial, x)
            dx, dvec, _ = layer(x, vec, edge_index, distance, edge_attr, direction)
            x = x + dx
            vec = vec + dvec
        return self.out_norm(x), self.vec_out_norm(vec)
