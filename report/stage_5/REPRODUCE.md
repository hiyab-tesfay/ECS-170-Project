# Stage 5 graph convolutional networks

Stage 5 trains a GCN to classify papers by topic on Cora, CiteSeer, and PubMed.
The instructor archives and report template were unavailable. This implementation
uses the public Planetoid release and follows the experiment section structure
in the repository's earlier course reports.

## Installation and dataset inspection

From the repository root with Python 3.11 and an active virtual environment:

```bash
python -m pip install -r requirements-stage5.txt
python script/stage_5_script/inspect_data.py --download --output result/stage_5_result/datasets.json
python -m unittest discover -s tests -p 'test_stage5.py' -v
```

The downloader uses [a pinned revision of Planetoid](https://github.com/kimiyoung/planetoid/tree/af6abf468a772cc055bec88c52e4d6f51b7c37e3/data).
Each graph has the files `ind.<dataset>.{x,y,tx,ty,allx,ally,graph,test.index}`
under `stage_5_data/<dataset>/`. Legacy pickles should come from a trusted
source. The inspection output lists the graph size, feature dimensions, class
counts by split, isolated nodes, and missing feature and label rows.

The reference GCN split uses the labels in `y` for training, the next 500 nodes
for validation, and the 1,000 IDs in `test.index` for testing. Test features
and labels are placed using the IDs in file order before the test IDs are
sorted for metrics. The 15 gaps in CiteSeer's test ID span remain unlabeled
graph nodes. The model uses the full feature matrix and adjacency for
transductive propagation. Test labels are read for scoring after selection.
Each layer computes a linear projection followed by aggregation with
`D^(-1/2)(A + I)D^(-1/2)`. See [Kipf and Welling (2017)](https://arxiv.org/abs/1609.02907).

## Repeat the experiments

To preserve the recorded results, run in a separate output directory:

```bash
out=tmp/stage5-reproduction
python script/stage_5_script/inspect_data.py --output "$out/datasets.json"
python script/stage_5_script/train.py --dataset all --variant both \
  --seeds 42 43 44 --output-dir "$out" --save-tensors
python script/stage_5_script/train.py --dataset all --device mps \
  --output-dir "$out" --save-tensors
python script/stage_5_script/plot_results.py --results-dir "$out"
python script/stage_5_script/build_report.py --results-dir "$out" --output "$out/Stage_5_GCN_Report.pdf"
```

The MPS command is optional. Apple MPS uses indexed edge aggregation because
PyTorch 2.2.2 lacks the required sparse MPS operation. The CPU runs use sparse
matrix multiplication. Use `--dataset cora` for one graph or `--epochs 2` for
a quick execution check. Completed run directories are protected against
overwrite.

Each run records the train and validation curves in `history.csv`, the selected
epoch and test metrics in `metrics.json`, and all test node predictions in
`predictions.csv`. With `--save-tensors`, it also writes portable CPU weights
in `best.pt` and the hidden vectors of the selected model in `embeddings.pt`.
Embedding rows correspond to the original node IDs. The graph embedding is
the mean of those rows. Raw data and tensor files are ignored by Git.

The CPU runs cover three seeds for both the GCN and a features-only comparison.
The latter uses the same model with the identity operator in place of graph
aggregation. The summary gives mean and sample standard deviation by dataset
and variant. The learning curves show the CPU GCN for seed 42. When MPS results
are available, the report compares equal-epoch training and validation times
for a single matched seed on the same machine.

## Recorded deliverables

- [Stage 5 report](Stage_5_GCN_Report.pdf)
- [Dataset inspection](../../result/stage_5_result/datasets.json)
- [Learning curves](../../result/stage_5_result/learning_curves.png)
- [Metrics summary](../../result/stage_5_result/summary.json)
