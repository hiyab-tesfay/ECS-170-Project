"""Build the Stage 5 report from the dataset audit and experiment artifacts."""

import argparse
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Table, TableStyle


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "result/stage_5_result"
OUTPUT = ROOT / "report/stage_5/Stage_5_GCN_Report.pdf"
LABELS = {"cora": "Cora", "citeseer": "CiteSeer", "pubmed": "PubMed"}
# Kipf and Welling (2017), Table 2, GCN (rand. splits), mean and standard error.
PAPER_ACCURACY = {"cora": (80.1, 0.5), "citeseer": (67.9, 0.5), "pubmed": (78.9, 0.7)}
MARGIN = 50
WIDTH = letter[0] - 2 * MARGIN
INK = colors.HexColor("#142D43")
TEXT = colors.HexColor("#24374B")
MUTED = colors.HexColor("#496175")
BORDER = colors.HexColor("#D3DFE8")
BODY = ParagraphStyle("body", fontName="Helvetica", fontSize=10.5, leading=15, textColor=TEXT,
                      spaceAfter=9)
TITLE = ParagraphStyle("title", parent=BODY, fontName="Helvetica-Bold", fontSize=26, leading=30,
                       textColor=INK, spaceAfter=15)
HEADING = ParagraphStyle("heading", parent=BODY, fontName="Helvetica-Bold", fontSize=12,
                         textColor=INK, spaceBefore=9, spaceAfter=5, keepWithNext=True)
NOTE = ParagraphStyle("note", parent=BODY, fontSize=9.5, leading=13, textColor=MUTED, spaceBefore=5)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=9.5, leading=12, spaceAfter=0)
HEADER = ParagraphStyle("header_cell", parent=CELL, textColor=INK, fontName="Helvetica-Bold")


def table(rows, widths):
    data = [[Paragraph(str(value), HEADER if row == 0 else CELL) for value in record]
            for row, record in enumerate(rows)]
    grid = Table(data, colWidths=widths, hAlign="LEFT", repeatRows=1, spaceAfter=7)
    grid.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E7F1F6")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F5F8FA")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LINEBELOW", (0, 0), (-1, 0), 0.7, BORDER),
    ]))
    return grid


def page_frame(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica-Bold", 9)
    canvas.setFillColor(MUTED)
    canvas.drawString(MARGIN, letter[1] - 43, "ECS 170  /  STAGE 5")
    canvas.setStrokeColor(BORDER)
    canvas.line(MARGIN, letter[1] - 52, letter[0] - MARGIN, letter[1] - 52)
    canvas.line(MARGIN, 43, letter[0] - MARGIN, 43)
    canvas.setFont("Helvetica", 9)
    canvas.drawString(MARGIN, 28, "Graph convolutional networks")
    canvas.drawRightString(letter[0] - MARGIN, 28, str(doc.page))
    canvas.restoreState()


def method_page(audit, seeds):
    rows = [("Graph", "Nodes", "Edges", "Features", "Classes", "Train / val / test")]
    for name, label in LABELS.items():
        d = audit[name]
        counts = " / ".join(str(d["splits"][split]["size"]) for split in ("train", "validation", "test"))
        rows.append((label, f'{d["nodes"]:,}', f'{d["undirected_edges"]:,}', f'{d["features"]:,}',
                     d["classes"], counts))
    return [
        Paragraph("Graph convolution for<br/>node classification", TITLE),
        Paragraph("1. Task description", HEADING),
        Paragraph("Predict a paper's topic from its bag-of-words features and citation links. "
                  "We train a separate graph convolutional network (GCN) on each of three "
                  "public Planetoid graphs and evaluate it on that graph's fixed test nodes.", BODY),
        Paragraph("2. Model description", HEADING),
        Paragraph("We treat citations as undirected and remove duplicate edges. With one self-loop "
                  "per node, we symmetrically normalize each edge weight by the inverse square "
                  "root of the two endpoint degrees. Each layer applies a learned linear projection "
                  "and sums these weighted neighbor vectors. The first layer uses ReLU to produce "
                  "a 16-dimensional node embedding. The second layer produces class logits. The "
                  "mean of all node embeddings provides one vector per graph.", BODY),
        Paragraph("3.1 Datasets and splits", HEADING),
        table(rows, [74, 65, 68, 72, 55, WIDTH - 334]),
        Paragraph("Edge counts exclude self-loops. Each training split has 20 nodes per class. "
                  "CiteSeer has 48 isolated nodes and 15 missing feature and label rows in the "
                  "test ID span. We preserved their node IDs and scored all 1,000 labeled test IDs.", NOTE),
        Paragraph("3.2 Training setup", HEADING),
        Paragraph(f"We ran 200 full-graph epochs per CPU seed ({', '.join(map(str, seeds))}) with Adam "
                  "at 0.01, weight decay of 0.0005 on the first layer, and dropout of 0.5 on the "
                  "input and hidden vectors. Nonempty feature rows sum to one. All nodes participate "
                  "in propagation. Training loss uses only training labels, validation loss selects "
                  "the checkpoint, and test labels are reserved for final scoring.", BODY),
    ]


def curves_page(results, seed):
    checkpoints = []
    for name, label in LABELS.items():
        folder = results / name / "gcn" / "cpu" / f"seed-{seed}"
        metrics = json.loads((folder / "metrics.json").read_text())
        checkpoints.append(f'{label} {metrics["selected_epoch"]}')
    figure_width = WIDTH - 12
    chart = Image(str(results / "learning_curves.png"), width=figure_width,
                  height=figure_width * 7.3 / 8.3)
    return [
        Paragraph("Learning curves", TITLE),
        Paragraph("3.3 Metrics and 3.4 source code", HEADING),
        Paragraph("Accuracy is the fraction of correctly labeled nodes. Macro F1 averages each "
                  "class's F1 equally. The loader and model live in <font face='Courier' "
                  "size='9'>local_code/stage_5_code/</font>. The training script and reproduction "
                  "instructions specify the complete procedure.", BODY),
        Paragraph("3.5 Training and validation", HEADING),
        chart,
        Paragraph(f"Figure 1. CPU GCN runs with seed {seed}. The dashed lines mark the selected "
                  f"epochs ({', '.join(checkpoints)}). Curves measure each split with dropout "
                  "disabled after every epoch.", NOTE),
    ]


def metric_text(stat):
    return f'{100 * stat["mean"]:.2f} ± {100 * stat["sample_sd"]:.2f}'


def results_page(summary):
    rows = [("Graph", "GCN accuracy (%)", "Paper accuracy (%)", "GCN macro F1 (%)",
             "Features only acc. (%)", "Gain (pp)")]
    device_rows = [("Graph", "CPU (s)", "MPS (s)", "CPU / MPS", "CPU acc.", "MPS acc.")]
    for name, label in LABELS.items():
        d = summary["datasets"][name]
        gcn = d["gcn"]
        base = d["features_only"]["test_accuracy"]
        gain = 100 * (gcn["test_accuracy"]["mean"] - base["mean"])
        paper_mean, paper_se = PAPER_ACCURACY[name]
        rows.append((label, metric_text(gcn["test_accuracy"]), f"{paper_mean:.1f} ± {paper_se:.1f}",
                     metric_text(gcn["test_macro_f1"]), metric_text(base), f"{gain:+.2f}"))
        if speed := d.get("device_comparison"):
            device_rows.append((label, f'{speed["cpu_seconds"]:.2f}', f'{speed["mps_seconds"]:.2f}',
                                f'{speed["cpu_over_mps"]:.2f}×', f'{speed["cpu_accuracy"]:.1%}',
                                f'{speed["mps_accuracy"]:.1%}'))
    story = [
        Paragraph("Test results", TITLE),
        Paragraph("3.6 Model performance and 3.7 ablation", HEADING),
        table(rows, [59, 94, 94, 90, 107, WIDTH - 444]),
        Paragraph("Our values are means ± sample standard deviations across three CPU seeds on "
                  "fixed Planetoid splits. Paper values are means ± standard errors across 10 "
                  "random splits (Kipf and Welling, Table 2, GCN rand. splits). The scores are "
                  "comparable in magnitude. The split protocols differ. Gains are percentage "
                  "points relative to the features-only model.", NOTE),
        Paragraph("For the features-only ablation, we replaced neighbor aggregation with the "
                  "identity in both layers and kept the remaining settings fixed. The measured "
                  "accuracy gains show how much the citation links helped under this setup. "
                  "Variation over three initializations on fixed splits does not measure "
                  "sensitivity to different train/test splits.", BODY),
    ]
    if len(device_rows) > 1:
        story.extend([
            Paragraph("Optional Apple MPS comparison", HEADING),
            table(device_rows, [78, 84, 84, 85, 83, WIDTH - 414]),
            Paragraph(f"One run per backend at seed {summary['mps_seed']}, using the same "
                      "splits, architecture, and epoch count on an Apple M1. CPU uses sparse "
                      "matrix multiplication and MPS sums weighted edge messages. Timings cover "
                      "training and validation. Different numerical and dropout behavior can "
                      "change checkpoint selection across devices.", NOTE),
        ])
    story.extend([
        Paragraph("References", HEADING),
        Paragraph('Kipf and Welling (2017). <a href="https://arxiv.org/abs/1609.02907">'
                  '<u>Semi-Supervised Classification with Graph Convolutional Networks</u></a>. '
                  'Yang, Cohen, and Salakhutdinov (2016). '
                  '<a href="https://github.com/kimiyoung/planetoid"><u>Planetoid data and code</u></a>.', BODY),
    ])
    return story


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    audit = json.loads((args.results_dir / "datasets.json").read_text())
    summary = json.loads((args.results_dir / "summary.json").read_text())
    story = method_page(audit["datasets"], summary["cpu_seeds"])
    story += [PageBreak(), *curves_page(args.results_dir, summary["mps_seed"])]
    story += [PageBreak(), *results_page(summary)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(str(args.output), pagesize=letter, leftMargin=MARGIN,
                                 rightMargin=MARGIN, topMargin=66, bottomMargin=55,
                                 title="ECS 170 Stage 5 | Node classification with graph convolution")
    document.build(story, onFirstPage=page_frame, onLaterPages=page_frame)
    print(args.output)


if __name__ == "__main__":
    main()
