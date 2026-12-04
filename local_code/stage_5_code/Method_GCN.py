"""Two-layer graph convolution implemented with PyTorch tensor operations."""

import torch
from torch import nn
from torch.nn import functional as F


def normalize_adjacency(edge_index, num_nodes):
    """Compute D^(-1/2) (A + I) D^(-1/2) for binary graph edges."""
    nodes = torch.arange(num_nodes, device=edge_index.device)
    loops = torch.stack((nodes, nodes))
    indices = torch.cat((edge_index, loops), dim=1)
    shape = (num_nodes, num_nodes)
    unit_weights = torch.ones(indices.shape[1], device=indices.device)
    indices = torch.sparse_coo_tensor(indices, unit_weights, shape).coalesce().indices()
    row, col = indices
    inverse_sqrt_degree = torch.bincount(row, minlength=num_nodes).float().rsqrt()
    weights = inverse_sqrt_degree[row] * inverse_sqrt_degree[col]
    return torch.sparse_coo_tensor(indices, weights, shape, is_coalesced=True)


class GraphPropagation(nn.Module):
    def __init__(self, adjacency, edge_list=False):
        super().__init__()
        self.edge_list = edge_list
        if edge_list:
            self.register_buffer("indices", adjacency.indices(), persistent=False)
            self.register_buffer("weights", adjacency.values(), persistent=False)
        else:
            self.register_buffer("adjacency", adjacency, persistent=False)

    def forward(self, projected):
        if self.edge_list:
            # MPS supports index_add on dense tensors. Each edge sends one weighted row.
            row, col = self.indices
            messages = projected.index_select(0, col) * self.weights[:, None]
            return torch.zeros_like(projected).index_add(0, row, messages)
        return torch.sparse.mm(self.adjacency, projected)


class GCN(nn.Module):
    def __init__(self, in_features, hidden_features, num_classes, dropout, propagate):
        super().__init__()
        self.hidden = nn.Linear(in_features, hidden_features, bias=False)
        self.classifier = nn.Linear(hidden_features, num_classes, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.propagate = propagate
        nn.init.xavier_uniform_(self.hidden.weight)
        nn.init.xavier_uniform_(self.classifier.weight)

    def encode(self, features):
        """Return one hidden representation per node."""
        return F.relu(self.propagate(self.hidden(self.dropout(features))))

    def classify_embeddings(self, embeddings):
        return self.propagate(self.classifier(self.dropout(embeddings)))

    def forward(self, features):
        return self.classify_embeddings(self.encode(features))
