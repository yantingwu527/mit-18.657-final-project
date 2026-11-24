"""Read-only CPU diagnostics for multiplication-model checkpoints."""
import time

import numpy as np
import torch


def scores(logits, labels):
    rows = np.arange(len(labels))
    prediction = logits.argmax(1)
    target = logits[rows, labels]
    rank = 1 + (logits > target[:, None]).sum(1)
    shifted = logits - logits.max(1, keepdims=True)
    loss = np.log(np.exp(shifted).sum(1)) - shifted[rows, labels]
    assert np.isfinite(loss).all()
    return {"correct": int((prediction == labels).sum()), "n": len(labels),
            "accuracy": float((prediction == labels).mean()),
            "cross_entropy": float(loss.mean()), "mean_rank": float(rank.mean())}


class MultiplicationDiagnostics:
    def __init__(self, data, projectors_path):
        self.n = len(data["table"])
        self.pairs = {name: data["pairs"][data[name+"_indices"]]
                      for name in ["train", "validation"]}
        self.labels = {name: data["labels"][data[name+"_indices"]]
                       for name in self.pairs}
        train = self.pairs["train"]
        observed = np.zeros((self.n, self.n), dtype=bool)
        observed[train[:, 0], train[:, 1]] = True
        gram = np.block([[np.diag(observed.sum(1)), observed.astype(float)],
                         [observed.T.astype(float), np.diag(observed.sum(0))]])
        self.design_inverse = np.linalg.pinv(gram, rcond=1e-12)
        saved = np.load(projectors_path)
        self.projectors = saved["projectors"]
        self.dimensions = saved["dimensions"].tolist()
        assert self.dimensions == [18, 36, 49, 64]
        np.testing.assert_allclose(self.projectors.sum(0),
                                   np.eye(self.n)-np.ones((self.n, self.n))/self.n, atol=1e-10)
        left_seen = np.zeros((self.n, self.n), dtype=bool)
        right_seen = np.zeros_like(left_seen)
        left_seen[train[:, 0], self.labels["train"]] = True
        right_seen[train[:, 1], self.labels["train"]] = True
        self.support = {}
        for name, pairs in self.pairs.items():
            self.support[name] = (left_seen[pairs[:, 0]].astype(int)
                                  + right_seen[pairs[:, 1]].astype(int))
        assert (self.support["validation"][np.arange(len(self.labels["validation"])),
                                            self.labels["validation"]] == 0).all()

    @torch.no_grad()
    def evaluate(self, model, step):
        started = time.perf_counter()
        # CPU copies and a deterministic least-squares fit cannot update training state.
        e_left = model.E_left.detach().cpu().double().numpy()
        e_right = model.E_right.detach().cpu().double().numpy()
        w = model.W.detach().cpu().double().numpy()
        output = model.U.detach().cpu().double().numpy()
        left, right = e_left @ w[:model.d], e_right @ w[model.d:]
        hidden = {name: np.maximum(left[pairs[:, 0]]+right[pairs[:, 1]], 0)
                  for name, pairs in self.pairs.items()}
        sums = np.zeros((2*self.n, output.shape[0]))
        train = self.pairs["train"]
        np.add.at(sums, train[:, 0], hidden["train"])
        np.add.at(sums, self.n+train[:, 1], hidden["train"])
        coefficients = self.design_inverse @ sums
        row = {"step": step, "device": "cpu", "dtype": "float64", "test_evaluated": False,
               "coefficient_space_dimensions": self.dimensions, "splits": {},
               "energy_fractions": {}, "centered_feature_squared_norms": {}}
        mean_hidden = hidden["train"].mean(0)
        for name, pairs in self.pairs.items():
            residual = hidden[name]-coefficients[pairs[:, 0]]-coefficients[self.n+pairs[:, 1]]
            original_logits, residual_logits = hidden[name] @ output, residual @ output
            original_pred, residual_pred = original_logits.argmax(1), residual_logits.argmax(1)
            sample_rows = np.arange(len(pairs))
            row["splits"][name] = {
                "original": scores(original_logits, self.labels[name]),
                "residual": scores(residual_logits, self.labels[name]),
                "additive_hidden_variance_explained": float(
                    1-np.sum(residual**2)/np.sum((hidden[name]-mean_hidden)**2)),
                "original_prediction_support_fractions": (
                    np.bincount(self.support[name][sample_rows, original_pred], minlength=3)/len(pairs)).tolist(),
                "residual_prediction_support_fractions": (
                    np.bincount(self.support[name][sample_rows, residual_pred], minlength=3)/len(pairs)).tolist(),
            }
        for name, features in [("left", left), ("right", right), ("output", output.T)]:
            centered = features-features.mean(0)
            gram = centered @ centered.T
            total = float(np.trace(gram))
            fractions = np.einsum("kij,ji->k", self.projectors, gram)/total
            np.testing.assert_allclose(fractions.sum(), 1, atol=1e-10)
            row["energy_fractions"][name] = fractions.tolist()
            row["centered_feature_squared_norms"][name] = total
        row["diagnostic_seconds"] = time.perf_counter()-started
        return row
