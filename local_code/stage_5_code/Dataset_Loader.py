"""Load the public Planetoid citation graphs in node ID order."""

from dataclasses import dataclass
from pathlib import Path
import pickle
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
import torch

from local_code.base_class.dataset import dataset


DATASETS = ("cora", "citeseer", "pubmed")
FILES = ("x", "y", "tx", "ty", "allx", "ally", "graph", "test.index")
REVISION = "af6abf468a772cc055bec88c52e4d6f51b7c37e3"
SOURCE = f"https://raw.githubusercontent.com/kimiyoung/planetoid/{REVISION}/data"
DATA_ROOT = Path(__file__).resolve().parents[2] / "stage_5_data"


def download_graph(name, data_folder=DATA_ROOT):
    """Download missing files from the pinned upstream revision."""
    folder = Path(data_folder) / name
    folder.mkdir(parents=True, exist_ok=True)
    for suffix in FILES:
        path = folder / f"ind.{name}.{suffix}"
        if path.is_file():
            continue
        with urlopen(f"{SOURCE}/{path.name}", timeout=30) as response:
            contents = response.read()
        with NamedTemporaryFile(dir=folder, delete=False) as temporary:
            temporary.write(contents)
        Path(temporary.name).replace(path)


@dataclass(frozen=True)
class CitationGraph:
    name: str
    features: torch.Tensor
    labels: torch.Tensor
    edge_index: torch.Tensor
    splits: dict[str, torch.Tensor]
    num_classes: int

    def summary(self):
        nodes = self.features.shape[0]
        degrees = torch.bincount(self.edge_index[0], minlength=nodes)
        return {
            "dataset": self.name,
            "nodes": nodes,
            "undirected_edges": self.edge_index.shape[1] // 2,
            "features": self.features.shape[1],
            "classes": self.num_classes,
            "isolated_nodes": int((degrees == 0).sum()),
            "zero_feature_rows": int((self.features.sum(dim=1) == 0).sum()),
            "unlabeled_nodes": int((self.labels == -1).sum()),
            "splits": {
                split: {
                    "size": len(indices),
                    "class_counts": torch.bincount(
                        self.labels[indices], minlength=self.num_classes
                    ).tolist(),
                }
                for split, indices in self.splits.items()
            },
        }


class Dataset_Loader(dataset):
    def __init__(self, name, data_folder=DATA_ROOT):
        name = name.lower()
        if name not in DATASETS:
            raise ValueError(f"Unknown dataset {name!r}. Choose from {DATASETS}.")
        super().__init__(name, "Planetoid citation graph node classification")
        self.folder = Path(data_folder) / name

    def load(self):
        # These legacy pickle files must come from a trusted source.
        name = self.dataset_name
        prefix = self.folder / f"ind.{name}"
        objects = []
        for suffix in FILES[:-1]:
            with open(f"{prefix}.{suffix}", "rb") as stream:
                objects.append(pickle.load(stream, encoding="latin1"))
        x, y, tx, ty, allx, ally, graph = objects
        test = np.loadtxt(f"{prefix}.test.index", dtype=np.int64, ndmin=1)
        if (
            test.ndim != 1 or not test.size or len(test) != len(set(test))
            or len(test) != tx.shape[0] or len(test) != len(ty)
            or test.min() < allx.shape[0]
        ):
            raise ValueError(f"{name}: invalid or overlapping test indices")
        if (
            x.shape[0] != len(y) or allx.shape[0] != len(ally)
            or x.shape[1] != tx.shape[1] or x.shape[1] != allx.shape[1]
            or len(y) + 500 > len(ally) or not np.array_equal(y, ally[:len(y)])
            or (x != allx[:len(y)]).nnz
            or y.shape[1] != ally.shape[1] or y.shape[1] != ty.shape[1]
        ):
            raise ValueError(f"{name}: inconsistent feature or label matrices")

        nodes = int(test.max()) + 1
        features = np.zeros((nodes, x.shape[1]), dtype=np.float32)
        features[:allx.shape[0]] = allx.toarray()
        # The raw tx and ty rows follow test.index order, including CiteSeer.
        features[test] = tx.toarray()
        if not np.isfinite(features).all() or np.any(features < 0):
            raise ValueError(f"{name}: expected finite nonnegative features")
        row_sums = features.sum(axis=1, keepdims=True)
        np.divide(features, row_sums, out=features, where=row_sums > 0)

        labels = np.full(nodes, -1, dtype=np.int64)
        for indices, one_hot in ((slice(len(ally)), ally), (test, ty)):
            counts = one_hot.sum(axis=1)
            if np.any((one_hot != 0) & (one_hot != 1)) or np.any(counts > 1):
                raise ValueError(f"{name}: expected one-hot or missing labels")
            labels[indices] = np.where(counts == 1, one_hot.argmax(axis=1), -1)
        splits = {
            "train": torch.arange(len(y)),
            "validation": torch.arange(len(y), len(y) + 500),
            "test": torch.from_numpy(np.sort(test)),
        }
        if any(np.any(labels[indices.numpy()] < 0) for indices in splits.values()):
            raise ValueError(f"{name}: split contains unlabeled nodes")

        edges = set()
        for source, neighbors in graph.items():
            if not 0 <= source < nodes:
                raise ValueError(f"{name}: graph node {source} is out of range")
            for target in neighbors:
                if not 0 <= target < nodes:
                    raise ValueError(f"{name}: graph node {target} is out of range")
                if source != target:
                    edges.update(((source, target), (target, source)))
        edge_index = torch.tensor(sorted(edges), dtype=torch.long).reshape(-1, 2).T.contiguous()
        return CitationGraph(
            name, torch.from_numpy(features), torch.from_numpy(labels),
            edge_index, splits, y.shape[1],
        )
