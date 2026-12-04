"""Train, select, and evaluate a node classifier on fixed graph splits."""

import copy
from dataclasses import dataclass
import math
import platform
from time import perf_counter

from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
import torch
from torch import nn
from torch.nn import functional as F

from local_code.stage_5_code.Method_GCN import GCN, GraphPropagation, normalize_adjacency


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 200
    hidden_features: int = 16
    dropout: float = 0.5
    learning_rate: float = 0.01
    weight_decay: float = 0.0005
    seed: int = 42


def fit_model(graph, config, device, use_edges=True):
    """Select weights by validation loss under full-graph propagation."""
    torch.manual_seed(config.seed)
    features = graph.features.to(device)
    train = graph.splits["train"].to(device)
    validation = graph.splits["validation"].to(device)
    train_labels = graph.labels[graph.splits["train"]].to(device)
    validation_labels = graph.labels[graph.splits["validation"]].to(device)
    if use_edges:
        adjacency = normalize_adjacency(graph.edge_index, len(features))
        propagate = GraphPropagation(adjacency, edge_list=device.type == "mps")
    else:
        propagate = nn.Identity()
    model = GCN(
        features.shape[1], config.hidden_features, graph.num_classes, config.dropout, propagate
    ).to(device)
    optimizer = torch.optim.Adam(
        [
            {"params": model.hidden.parameters(), "weight_decay": config.weight_decay},
            {"params": model.classifier.parameters()},
        ],
        lr=config.learning_rate,
    )

    history = []
    best_loss = float("inf")
    best_state = None
    if device.type == "mps":
        torch.mps.synchronize()
    started = perf_counter()
    for epoch in range(1, config.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(features)
        loss = F.cross_entropy(logits[train], train_labels)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            logits = model(features)
            train_logits = logits[train]
            val_logits = logits[validation]
            train_loss = F.cross_entropy(train_logits, train_labels).item()
            val_loss = F.cross_entropy(val_logits, validation_labels).item()
            train_accuracy = train_logits.argmax(dim=1).eq(train_labels).float().mean().item()
            val_accuracy = val_logits.argmax(dim=1).eq(validation_labels).float().mean().item()
        if not (math.isfinite(train_loss) and math.isfinite(val_loss)):
            raise RuntimeError(f"Nonfinite loss at epoch {epoch}.")
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": val_loss,
            "train_accuracy": train_accuracy,
            "validation_accuracy": val_accuracy,
        })
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    if device.type == "mps":
        torch.mps.synchronize()
    elapsed = perf_counter() - started
    if best_state is None:
        raise RuntimeError("No checkpoint had a finite validation loss.")
    model.load_state_dict(best_state)
    return model, history, {
        "selected_epoch": best_epoch,
        "validation_loss": best_loss,
        "validation_accuracy": history[best_epoch - 1]["validation_accuracy"],
        "training_seconds": elapsed,
        "device": device.type,
        "torch_version": str(torch.__version__),
        "platform": platform.platform(),
        "cpu_threads": torch.get_num_threads(),
    }


@torch.no_grad()
def evaluate_test(model, graph, device):
    """Score test labels once after checkpoint selection."""
    model.eval()
    features = graph.features.to(device)
    embeddings = model.encode(features)
    logits = model.classify_embeddings(embeddings)
    test = graph.splits["test"]
    predicted = logits[test.to(device)].argmax(dim=1).cpu()
    actual = graph.labels[test]
    classes = list(range(graph.num_classes))
    precision, recall, f1, _ = precision_recall_fscore_support(
        actual, predicted, labels=classes, average="macro", zero_division=0
    )
    scores = {
        "test_nodes": len(test),
        "test_correct": int((predicted == actual).sum()),
        "test_accuracy": accuracy_score(actual, predicted),
        "test_macro_precision": precision,
        "test_macro_recall": recall,
        "test_macro_f1": f1,
        "test_confusion_matrix": confusion_matrix(actual, predicted, labels=classes).tolist(),
    }
    return scores, predicted, embeddings.cpu()
