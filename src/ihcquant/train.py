"""Training the U-Net, and turning its output into countable nuclei."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
from scipy import ndimage
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

from .baseline import _remove_small_objects
from .data.simulate import NEGATIVE, POSITIVE
from .data.tiles import TileDataset, make_loader
from .metrics import agreement, detection_scores, dice_per_class, positivity_accuracy
from .models.unet import UNet, UNetConfig
from .utils import pick_device, set_seed


@dataclass
class TrainConfig:
    """Optimisation settings.

    Attributes:
        epochs: maximum passes over the training tiles.
        batch_size: tiles per step.
        lr: AdamW learning rate.
        weight_decay: AdamW weight decay.
        patience: stop when validation Dice has not improved for this many epochs.
        seed: seeds initialisation, augmentation order and the split.
        device: auto, cpu, cuda or mps.
        positive_weight: extra weight on the positive-nucleus class. Positive nuclei
            are usually the minority and they carry the readout, so under-weighting
            them biases the labelling index downwards.
    """

    epochs: int = 20
    batch_size: int = 8
    lr: float = 3e-3
    weight_decay: float = 1e-4
    patience: int = 6
    seed: int = 0
    device: str = "auto"
    positive_weight: float = 2.0


def labels_to_instances(
    labels: np.ndarray, min_size: int = 25, min_distance: int = 4
) -> np.ndarray:
    """Split a predicted class map into individual nuclei.

    The network produces semantic classes, not objects, and a labelling index is a
    count — so touching nuclei have to be separated before anything can be counted.
    The same distance-transform watershed is used here as in the classical baseline,
    so that the comparison measures the segmentation and not the post-processing.
    """
    mask = labels > 0
    if not mask.any():
        return np.zeros(labels.shape, dtype=np.int32)

    mask = _remove_small_objects(mask, min_size)
    if not mask.any():
        return np.zeros(labels.shape, dtype=np.int32)

    distance = ndimage.distance_transform_edt(mask)
    peaks = peak_local_max(distance, min_distance=min_distance, labels=mask)
    markers = np.zeros(mask.shape, dtype=np.int32)
    for i, (row, col) in enumerate(peaks, start=1):
        markers[row, col] = i
    if markers.max() == 0:
        markers, _ = ndimage.label(mask)
    return watershed(-distance, markers, mask=mask).astype(np.int32)


def labelling_index(instances: np.ndarray, labels: np.ndarray) -> tuple[float, int, int]:
    """Fraction of nuclei whose majority class is positive."""
    ids = [i for i in np.unique(instances) if i != 0]
    if not ids:
        return float("nan"), 0, 0
    n_positive = 0
    for i in ids:
        region = labels[instances == i]
        n_positive += int((region == POSITIVE).sum() > (region == NEGATIVE).sum())
    return n_positive / len(ids), len(ids), n_positive


@torch.no_grad()
def predict_tiles(model: UNet, dataset: TileDataset, device: torch.device) -> list[dict]:
    """Run the model over a dataset and post-process every tile."""
    model.eval()
    loader = make_loader(dataset, batch_size=8, shuffle=False)
    out: list[dict] = []
    for batch in loader:
        logits = model(batch["image"].to(device))
        predicted = logits.argmax(dim=1).cpu().numpy().astype(np.uint8)
        for row, index in enumerate(batch["index"].tolist()):
            labels = predicted[row]
            instances = labels_to_instances(labels)
            index_value, n_nuclei, n_positive = labelling_index(instances, labels)
            out.append(
                {
                    "index": index,
                    "labels": labels,
                    "instances": instances,
                    "labelling_index": index_value,
                    "n_nuclei": n_nuclei,
                    "n_positive": n_positive,
                }
            )
    return out


def score_predictions(tiles: list[dict], predictions: list[dict]) -> dict:
    """Pixel, object and readout metrics over a set of tiles."""
    dice_neg, dice_pos, f1, accuracy = [], [], [], []
    true_index, predicted_index = [], []

    for prediction in predictions:
        tile = tiles[prediction["index"]]
        dice = dice_per_class(tile["labels"], prediction["labels"])
        dice_neg.append(dice[NEGATIVE])
        dice_pos.append(dice[POSITIVE])
        f1.append(detection_scores(tile["instances"], prediction["instances"])["f1"])
        accuracy.append(
            positivity_accuracy(
                tile["instances"], tile["labels"], prediction["instances"], prediction["labels"]
            )
        )
        true_index.append(tile["labelling_index"])
        predicted_index.append(prediction["labelling_index"])

    def nan_mean(values: list[float]) -> float:
        clean = [v for v in values if not np.isnan(v)]
        return float(np.mean(clean)) if clean else float("nan")

    return {
        "dice_negative": nan_mean(dice_neg),
        "dice_positive": nan_mean(dice_pos),
        "detection_f1": nan_mean(f1),
        "positivity_accuracy": nan_mean(accuracy),
        **agreement(np.array(true_index), np.array(predicted_index)),
        "true_index": true_index,
        "predicted_index": predicted_index,
    }


def train_model(
    train_tiles: list[dict],
    val_tiles: list[dict],
    config: TrainConfig,
    normalise: bool = False,
    verbose: bool = False,
) -> dict:
    """Train a U-Net, keeping the weights that scored best on validation Dice."""
    set_seed(config.seed)
    device = pick_device(config.device)

    train_ds = TileDataset(train_tiles, augment=True, normalise=normalise)
    val_ds = TileDataset(val_tiles, augment=False, normalise=normalise)
    train_loader = make_loader(train_ds, config.batch_size, True, config.seed)

    model = UNet(UNetConfig()).to(device)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=config.epochs)

    # Background is most of every tile, so it is down-weighted; positive nuclei carry
    # the readout, so they are up-weighted.
    weights = torch.tensor([0.2, 1.0, config.positive_weight], device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)

    best = {"dice": -np.inf, "epoch": -1, "state": None}
    history: list[dict] = []
    started = time.time()

    for epoch in range(config.epochs):
        model.train()
        total = 0.0
        for batch in train_loader:
            images = batch["image"].to(device)
            targets = batch["labels"].to(device)
            optimiser.zero_grad(set_to_none=True)
            loss = criterion(model(images), targets)
            loss.backward()
            optimiser.step()
            total += float(loss.item()) * images.shape[0]
        scheduler.step()

        predictions = predict_tiles(model, val_ds, device)
        scores = score_predictions(val_tiles, predictions)
        dice = float(np.nanmean([scores["dice_negative"], scores["dice_positive"]]))
        history.append({"epoch": epoch, "loss": total / len(train_ds), "val_dice": dice})
        if verbose:
            print(f"epoch {epoch:3d}  loss {history[-1]['loss']:.4f}  val Dice {dice:.3f}")

        if dice > best["dice"]:
            best = {
                "dice": dice,
                "epoch": epoch,
                "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            }
        elif epoch - best["epoch"] >= config.patience:
            break

    if best["state"] is not None:
        model.load_state_dict(best["state"])

    return {
        "model": model,
        "device": device,
        "history": history,
        "best_epoch": best["epoch"],
        "val_dice": best["dice"],
        "seconds": time.time() - started,
        "config": asdict(config),
        "normalise": normalise,
    }


def evaluate_model(
    model: UNet, tiles: list[dict], device: torch.device, normalise: bool = False
) -> dict:
    """Score a trained model on a set of tiles."""
    dataset = TileDataset(tiles, augment=False, normalise=normalise)
    return score_predictions(tiles, predict_tiles(model, dataset, device))


def evaluate_classical(tiles: list[dict], threshold: float | None = None) -> dict:
    """Score the classical pipeline on the same tiles, for comparison."""
    from .baseline import classical_pipeline

    predictions = []
    for index, tile in enumerate(tiles):
        result = classical_pipeline(tile["rgb"], threshold)
        result["index"] = index
        predictions.append(result)
    return score_predictions(tiles, predictions)
