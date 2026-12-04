"""Run full-batch Stage 5 experiments and save selected checkpoints."""

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch

from local_code.stage_5_code.Dataset_Loader import DATASETS, DATA_ROOT, Dataset_Loader
from local_code.stage_5_code.experiment import TrainingConfig, evaluate_test, fit_model


RESULTS = ROOT / "result/stage_5_result"


def write_run(folder, graph, device, variant, config, save_tensors):
    if folder.exists():
        raise FileExistsError(f"{folder} already contains a run. Choose another --output-dir.")
    model, history, run = fit_model(graph, config, device, use_edges=variant == "gcn")
    scores, predicted, embeddings = evaluate_test(model, graph, device)
    test = graph.splits["test"]
    metrics = {
        "dataset": graph.name, "variant": variant, "config": asdict(config), **run, **scores
    }
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent) as temp_dir:
        staged = Path(temp_dir) / folder.name
        staged.mkdir()
        (staged / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        with (staged / "history.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(history[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(history)
        with (staged / "predictions.csv").open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("node_id", "actual", "predicted"))
            writer.writerows(zip(test.tolist(), graph.labels[test].tolist(), predicted.tolist()))
        if save_tensors:
            state = {key: value.cpu() for key, value in model.state_dict().items()}
            torch.save({"state_dict": state, "config": asdict(config), "variant": variant,
                        "dataset": graph.name}, staged / "best.pt")
            torch.save({"node_embeddings": embeddings, "graph_embedding": embeddings.mean(dim=0)},
                       staged / "embeddings.pt")
        staged.rename(folder)
    print(
        f"{graph.name:8} {variant:13} {device.type} seed={config.seed} "
        f"epoch={run['selected_epoch']:3} accuracy={scores['test_accuracy']:.4f} "
        f"macro_f1={scores['test_macro_f1']:.4f} time={run['training_seconds']:.2f}s",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("all", *DATASETS), default="all")
    parser.add_argument("--data-dir", type=Path, default=DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=RESULTS)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--variant", choices=("gcn", "features_only", "both"), default="gcn")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--save-tensors", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1 or len(args.seeds) != len(set(args.seeds)):
        parser.error("Specify positive epochs and threads and unique seeds.")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable in this PyTorch installation.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch installation.")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    names = DATASETS if args.dataset == "all" else (args.dataset,)
    variants = ("gcn", "features_only") if args.variant == "both" else (args.variant,)
    for name in names:
        graph = Dataset_Loader(name, args.data_dir).load()
        for variant in variants:
            for seed in args.seeds:
                folder = args.output_dir / name / variant / device.type / f"seed-{seed}"
                config = TrainingConfig(epochs=args.epochs, seed=seed)
                write_run(folder, graph, device, variant, config, args.save_tensors)


if __name__ == "__main__":
    main()
