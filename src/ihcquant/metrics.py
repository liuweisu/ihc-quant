"""Metrics, ending with the one a pathologist would actually look at.

Three levels, and they disagree more often than people expect:

1. **Pixels** (Dice): how much of the nuclear area was found. Forgiving — a model can
   merge two touching nuclei into one blob and still score well.
2. **Objects** (detection F1 after matching): were the nuclei counted correctly.
3. **The readout** (labelling index): the number that leaves the microscope and enters
   a report. A model can be good at 1 and 2 and still be biased at 3, because the index
   is a ratio and systematic misclassification of one class shifts it.

Agreement on the readout is reported the way a method-comparison study would: mean
error, Lin's concordance correlation coefficient, and Bland-Altman bias with limits of
agreement.
"""

from __future__ import annotations

import numpy as np

from .data.simulate import NEGATIVE, POSITIVE


def dice_per_class(truth: np.ndarray, prediction: np.ndarray, n_classes: int = 3) -> dict:
    """Dice coefficient for each class, NaN where a class is absent from both."""
    out = {}
    for klass in range(n_classes):
        t = truth == klass
        p = prediction == klass
        denominator = t.sum() + p.sum()
        out[klass] = float(2 * (t & p).sum() / denominator) if denominator else float("nan")
    return out


def match_instances(
    truth: np.ndarray, prediction: np.ndarray, iou_threshold: float = 0.5
) -> tuple[list[tuple[int, int]], int, int]:
    """Greedily match predicted nuclei to true nuclei by IoU.

    Returns the matched pairs, the number of unmatched predictions (false positives)
    and the number of unmatched truths (false negatives).
    """
    true_ids = [i for i in np.unique(truth) if i != 0]
    pred_ids = [i for i in np.unique(prediction) if i != 0]
    if not true_ids or not pred_ids:
        return [], len(pred_ids), len(true_ids)

    true_areas = {i: int((truth == i).sum()) for i in true_ids}
    pred_areas = {j: int((prediction == j).sum()) for j in pred_ids}

    pairs: list[tuple[float, int, int]] = []
    for i in true_ids:
        mask = truth == i
        overlapping = np.unique(prediction[mask])
        for j in overlapping:
            if j == 0:
                continue
            intersection = int((mask & (prediction == j)).sum())
            union = true_areas[i] + pred_areas[int(j)] - intersection
            if union:
                pairs.append((intersection / union, int(i), int(j)))

    pairs.sort(reverse=True)
    used_true: set[int] = set()
    used_pred: set[int] = set()
    matches: list[tuple[int, int]] = []
    for iou, i, j in pairs:
        if iou < iou_threshold or i in used_true or j in used_pred:
            continue
        matches.append((i, j))
        used_true.add(i)
        used_pred.add(j)

    return matches, len(pred_ids) - len(used_pred), len(true_ids) - len(used_true)


def detection_scores(truth: np.ndarray, prediction: np.ndarray, iou_threshold: float = 0.5) -> dict:
    """Precision, recall and F1 over nuclei."""
    matches, false_positives, false_negatives = match_instances(truth, prediction, iou_threshold)
    true_positives = len(matches)
    precision = true_positives / max(true_positives + false_positives, 1)
    recall = true_positives / max(true_positives + false_negatives, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return {"precision": precision, "recall": recall, "f1": f1, "matched": true_positives}


def positivity_accuracy(
    truth_instances: np.ndarray,
    truth_labels: np.ndarray,
    pred_instances: np.ndarray,
    pred_labels: np.ndarray,
) -> float:
    """Among correctly detected nuclei, how many were called positive correctly."""
    matches, _, _ = match_instances(truth_instances, pred_instances)
    if not matches:
        return float("nan")

    correct = 0
    for true_id, pred_id in matches:
        true_region = truth_labels[truth_instances == true_id]
        true_class = POSITIVE if true_region.max() == POSITIVE else NEGATIVE
        region = pred_labels[pred_instances == pred_id]
        positive = (region == POSITIVE).sum() > (region == NEGATIVE).sum()
        correct += int(true_class == (POSITIVE if positive else NEGATIVE))
    return correct / len(matches)


def concordance_correlation(truth: np.ndarray, prediction: np.ndarray) -> float:
    """Lin's concordance correlation coefficient.

    Pearson correlation asks whether two measurements move together; this asks whether
    they agree, penalising a constant offset or a difference in scale. For a method
    meant to replace manual counting, agreement is the question.
    """
    truth = np.asarray(truth, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    keep = ~(np.isnan(truth) | np.isnan(prediction))
    truth, prediction = truth[keep], prediction[keep]
    if truth.size < 2:
        return float("nan")

    covariance = float(np.mean((truth - truth.mean()) * (prediction - prediction.mean())))
    denominator = truth.var() + prediction.var() + (truth.mean() - prediction.mean()) ** 2
    return float(2 * covariance / denominator) if denominator else float("nan")


def agreement(truth: np.ndarray, prediction: np.ndarray) -> dict:
    """Bland-Altman style agreement on the labelling index.

    Returns the mean absolute error in percentage points, the bias (prediction minus
    truth) and the 95% limits of agreement, which say how far apart a single pair of
    measurements may plausibly be — the number that decides whether a method is usable.
    """
    truth = np.asarray(truth, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    keep = ~(np.isnan(truth) | np.isnan(prediction))
    truth, prediction = truth[keep], prediction[keep]
    if truth.size == 0:
        return {k: float("nan") for k in ("mae_pp", "bias_pp", "loa_low_pp", "loa_high_pp", "ccc")}

    difference = prediction - truth
    bias = float(difference.mean())
    sd = float(difference.std(ddof=1)) if difference.size > 1 else 0.0
    return {
        "mae_pp": float(np.abs(difference).mean() * 100),
        "bias_pp": bias * 100,
        "loa_low_pp": (bias - 1.96 * sd) * 100,
        "loa_high_pp": (bias + 1.96 * sd) * 100,
        "ccc": concordance_correlation(truth, prediction),
    }


def summarise(values: list[float]) -> dict:
    """Mean and standard deviation across runs, ignoring NaNs."""
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "n": 0}
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "n": int(arr.size),
    }
