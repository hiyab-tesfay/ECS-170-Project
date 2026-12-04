"""Check Planetoid row alignment, graph convolution, and separation of test labels."""

from dataclasses import replace
from pathlib import Path
import pickle
import tempfile
import unittest

import numpy as np
from scipy.sparse import csr_matrix
import torch

from local_code.stage_5_code.Dataset_Loader import CitationGraph, Dataset_Loader
from local_code.stage_5_code.Method_GCN import GraphPropagation, normalize_adjacency
from local_code.stage_5_code.experiment import TrainingConfig, evaluate_test, fit_model


class Stage5Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_test_rows_follow_unsorted_ids_and_leave_unlabeled_gap(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "citeseer"
            folder.mkdir()
            allx = csr_matrix(np.tile([1, 1], (501, 1)))
            ally = np.tile([1, 0], (501, 1))
            raw = {
                "x": allx[:1], "y": ally[:1], "allx": allx, "ally": ally,
                "tx": csr_matrix([[0, 3], [7, 0]]), "ty": np.array([[0, 1], [1, 0]]),
                "graph": {0: [503, 503], 503: [0, 503], 502: []},
            }
            for name, contents in raw.items():
                with (folder / f"ind.citeseer.{name}").open("wb") as stream:
                    pickle.dump(contents, stream)
            (folder / "ind.citeseer.test.index").write_text("503\n501\n")
            data = Dataset_Loader("citeseer", directory).load()
        self.assertEqual(data.splits["test"].tolist(), [501, 503])
        self.assertEqual(data.labels[501:].tolist(), [0, -1, 1])
        self.assertEqual(data.edge_index.tolist(), [[0, 503], [503, 0]])
        torch.testing.assert_close(data.features[501:], torch.tensor([[1., 0.], [0., 0.], [0., 1.]]))

    def test_sparse_and_edge_list_compute_the_expected_kernel_and_gradient(self):
        # A three-node path plus an isolated node. Include a duplicate and preexisting loop.
        edges = torch.tensor([[0, 0, 1, 1, 2, 3], [1, 1, 0, 2, 1, 3]])
        raw = torch.tensor([
            [1., 1., 0., 0.], [1., 1., 1., 0.], [0., 1., 1., 0.], [0., 0., 0., 1.],
        ])
        inverse = raw.sum(dim=1).rsqrt()
        expected = inverse[:, None] * raw * inverse[None, :]
        normalized = normalize_adjacency(edges, 4)
        torch.testing.assert_close(normalized.to_dense(), expected)
        upstream = torch.tensor([[1.], [2.], [3.], [4.]])
        for edge_list in (False, True):
            with self.subTest(edge_list=edge_list):
                x = torch.tensor([[2.], [4.], [7.], [9.]], requires_grad=True)
                out = GraphPropagation(normalized, edge_list)(x)
                torch.testing.assert_close(out, expected @ x)
                out.backward(upstream)
                torch.testing.assert_close(x.grad, expected.T @ upstream)

    def test_changing_test_labels_cannot_change_training_or_checkpoint(self):
        graph = CitationGraph(
            "toy", torch.eye(4), torch.tensor([0, 1, 0, 1]),
            torch.tensor([[0, 1, 2, 3], [2, 3, 0, 1]]),
            {"train": torch.tensor([0, 1]), "validation": torch.tensor([2]),
             "test": torch.tensor([3])},
            2,
        )
        changed = replace(graph, labels=torch.tensor([0, 1, 0, 0]))
        config = TrainingConfig(epochs=5, hidden_features=4)
        cpu = torch.device("cpu")
        original_model, original_history, original_summary = fit_model(graph, config, cpu)
        other_model, other_history, other_summary = fit_model(changed, config, cpu)
        self.assertEqual(original_history, other_history)
        self.assertEqual(original_summary["selected_epoch"], other_summary["selected_epoch"])
        torch.testing.assert_close(original_model(graph.features), other_model(graph.features))
        original_scores, _, _ = evaluate_test(original_model, graph, cpu)
        changed_scores, _, _ = evaluate_test(other_model, changed, cpu)
        self.assertNotEqual(original_scores["test_accuracy"], changed_scores["test_accuracy"])


if __name__ == "__main__":
    unittest.main()
