"""Download and inspect the Stage 5 Planetoid data."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch

from local_code.stage_5_code.Dataset_Loader import (
    DATASETS, DATA_ROOT, REVISION, SOURCE, Dataset_Loader, download_graph,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("all", *DATASETS), default="all")
    parser.add_argument("--data-dir", type=Path, default=DATA_ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    names = DATASETS if args.dataset == "all" else (args.dataset,)
    result = {"source": SOURCE, "revision": REVISION, "datasets": {}}
    for name in names:
        if args.download:
            download_graph(name, args.data_dir)
        result["datasets"][name] = Dataset_Loader(name, args.data_dir).load().summary()
    contents = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(contents)
    print(contents, end="")


if __name__ == "__main__":
    main()
