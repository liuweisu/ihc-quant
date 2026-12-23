"""Loaders for the public IHC datasets, which are downloaded rather than shipped.

None of these are redistributed here. Each loader reads a local copy and, if it is
absent, says where to get one. They share the tile format the rest of the package uses:
a dict with ``rgb``, ``labels``, ``instances`` and ``slide_id``.

Which dataset for which question:

**BCData** — 1,338 images of Ki-67-stained breast tumour at 640x640, with 181,074
tumour cells marked as Ki-67-positive or negative. The closest public match to the
labelling-index task in this repository. Point annotations, not masks, so nuclei have
to be grown from the points (or the task reformulated as detection). Released for
non-commercial research.

**DeepLIIF** — 4,484 tiles at 224x224 of Ki-67-stained lung and bladder, with full
instance segmentation *and* positive/negative class per nucleus, under CC BY 4.0. The
one that matches this repository's three-class formulation exactly, and the first to
reach for when moving off the simulation.

**LYSTO** — CD3- and CD8-stained colon, breast and prostate, where the task is counting
the T cells in a region. The immunology counterpart: the readout is a count of immune
cells rather than a proportion of tumour nuclei, which is what an Immunoscore or a
TIL assessment rests on.

See CITATIONS.md for the references and the licences.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

_MISSING = """\
{name} was not found under {root}.

It is not redistributed with this repository. {how}

Everything else here runs without it: `ihcquant compare` uses the simulator and needs
no download.
"""

_HOW = {
    "bcdata": (
        "Request it from the authors' release linked in CITATIONS.md, then place the "
        "images under <root>/images and the point annotations under <root>/annotations."
    ),
    "deepliif": (
        "Download the dataset release from the DeepLIIF repository or its Zenodo record "
        "(CC BY 4.0), then place the tiles under <root>/."
    ),
    "lysto": (
        "Register at lysto.grand-challenge.org or take the Zenodo copy, then place "
        "training.h5 and test.h5 under <root>/."
    ),
}


def _require(name: str, root: Path) -> None:
    if not root.exists() or not any(root.iterdir()):
        raise FileNotFoundError(_MISSING.format(name=name, root=root, how=_HOW[name]))


def load_deepliif(root: str | Path = "./data/deepliif", limit: int | None = None) -> list[dict]:
    """Load DeepLIIF tiles with their segmentation and positivity masks.

    The release pairs each IHC tile with inferred modalities and a segmentation mask in
    which positive and negative nuclei are coloured differently. This reads the IHC
    image and that mask, and maps the mask to the three classes used here.

    The exact file layout has changed between releases, so point ``root`` at the
    directory holding the paired images and adjust :data:`DEEPLIIF_SUFFIXES` if your
    copy names them differently.
    """
    root = Path(root)
    _require("deepliif", root)

    from PIL import Image

    tiles: list[dict] = []
    for path in sorted(root.rglob("*.png"))[:limit]:
        if any(key in path.stem for key in DEEPLIIF_SUFFIXES.values()):
            continue
        mask_path = path.with_name(path.stem + DEEPLIIF_SUFFIXES["mask"] + path.suffix)
        if not mask_path.exists():
            continue

        rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
        mask = np.asarray(Image.open(mask_path).convert("RGB"))
        # In the released masks positive nuclei are red and negative nuclei blue.
        positive = (mask[..., 0] > 128) & (mask[..., 2] < 128)
        negative = (mask[..., 2] > 128) & (mask[..., 0] < 128)

        labels = np.zeros(rgb.shape[:2], dtype=np.uint8)
        labels[negative] = 1
        labels[positive] = 2
        tiles.append(
            {
                "rgb": rgb,
                "labels": labels,
                "instances": _instances_from_labels(labels),
                "slide_id": path.parent.name,
                "tile_id": path.stem,
            }
        )
    return tiles


#: Suffixes used by the DeepLIIF release for the non-IHC modalities.
DEEPLIIF_SUFFIXES = {"mask": "_Seg", "hematoxylin": "_Hema", "dapi": "_DAPI", "marker": "_Marker"}


def _instances_from_labels(labels: np.ndarray) -> np.ndarray:
    from scipy import ndimage

    instances, _ = ndimage.label(labels > 0)
    return instances.astype(np.int32)


def load_bcdata(root: str | Path = "./data/bcdata", limit: int | None = None) -> list[dict]:
    """Load BCData images and their positive/negative point annotations.

    BCData marks cell centres, not outlines, so this returns the points in
    ``points_positive`` and ``points_negative`` instead of pixel masks. To train the
    segmentation model here, grow discs of a plausible nuclear radius around the
    points; to stay faithful to the annotation, treat the task as detection and score
    it with the detection metrics in :mod:`ihcquant.metrics`.
    """
    root = Path(root)
    _require("bcdata", root)

    import h5py
    from PIL import Image

    tiles: list[dict] = []
    for path in sorted((root / "images").glob("*.png"))[:limit]:
        points = {}
        for kind in ("positive", "negative"):
            annotation = root / "annotations" / kind / f"{path.stem}.h5"
            if annotation.exists():
                with h5py.File(annotation, "r") as handle:
                    points[kind] = np.array(handle["coordinates"])
        tiles.append(
            {
                "rgb": np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0,
                "points_positive": points.get("positive", np.empty((0, 2))),
                "points_negative": points.get("negative", np.empty((0, 2))),
                "slide_id": path.stem.split("_")[0],
                "tile_id": path.stem,
            }
        )
    return tiles


def load_lysto(
    path: str | Path = "./data/lysto/training.h5", limit: int | None = None
) -> list[dict]:
    """Load LYSTO patches and their lymphocyte counts.

    LYSTO gives one number per patch — how many lymphocytes it contains — so the task
    is counting, not segmentation. Useful here as the immunology case: the same stain
    unmixing applies, and the readout is a density rather than a proportion.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(_MISSING.format(name="lysto", root=path.parent, how=_HOW["lysto"]))

    import h5py

    with h5py.File(path, "r") as handle:
        images = handle["x"][:limit]
        counts = handle["y"][:limit] if "y" in handle else np.full(len(images), -1)
        organs = handle["organ"][:limit] if "organ" in handle else [b""] * len(images)

    return [
        {
            "rgb": np.asarray(image, dtype=np.float32) / 255.0,
            "count": int(count),
            "slide_id": organ.decode() if isinstance(organ, bytes) else str(organ),
            "tile_id": f"lysto{index:06d}",
        }
        for index, (image, count, organ) in enumerate(zip(images, counts, organs, strict=False))
    ]
