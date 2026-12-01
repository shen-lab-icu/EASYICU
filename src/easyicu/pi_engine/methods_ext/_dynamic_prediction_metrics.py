"""Held-out metrics from rounded label counts in ordered calibration bins."""

import numpy as np


def projected_metrics(supports, *, rank_supported):
    metrics = {
        "mean_predicted_probability": None,
        "brier_score": None,
        "auroc": None,
        "auroc_status": "withheld_small_support",
    }
    if not supports:
        return metrics
    totals, positives, scores = np.asarray(supports).T
    negatives = totals - positives
    metrics["mean_predicted_probability"] = float(np.average(scores, weights=totals))
    metrics["brier_score"] = float(
        (positives @ (1 - scores) ** 2 + negatives @ scores**2) / totals.sum()
    )
    if rank_supported:
        # All rows within a score bin are ties in the public rank statistic.
        wins = positives @ (np.cumsum(negatives) - negatives / 2)
        metrics["auroc"] = round(float(wins / (positives.sum() * negatives.sum())), 3)
        metrics["auroc_status"] = "ok"
    return metrics
