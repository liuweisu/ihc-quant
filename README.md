# ihcquant — quantifying immunohistochemistry

An IHC slide asks one question of every cell: did it bind the antibody. The number that
leaves the microscope is a proportion — a Ki-67 **labelling index**, the percentage of
tumour nuclei stained brown — or a density, such as CD3+ T cells per square millimetre.
This repository goes from stained tiles to that number, and measures whether the number
can be trusted: not only pixel overlap, but **agreement with the truth on the readout
itself**, the way a method-comparison study would.

Everything runs on a laptop CPU. One training run takes about two minutes.

```bash
pip install -e .
ihcquant --config configs/default.yaml compare   # classical pipeline vs U-Net
ihcquant --config configs/default.yaml shift     # what a change of laboratory costs
ihcquant --config configs/default.yaml demo      # the figure below
```

![Example tile](docs/figures/example_tile.png)

---

## The principle

**Why optical density, not RGB.** Light through a stained section follows the
Beer-Lambert law: intensity falls exponentially with dye concentration, so OD =
−log₁₀(I / I₀) is the quantity that is linear in how much dye is there. Ruifrok and
Johnston (2001) used this to separate a colour image into one channel per stain, given
each stain's direction in OD space. `stains.py` is that transform, its inverse, and
Macenko's data-driven estimate of the stain directions for normalisation.

**Why this repository counts cells instead of measuring brown.** DAB — the brown
chromogen in almost all routine IHC — **does not obey Beer-Lambert**. Its reaction
product has a broad, featureless absorbance spectrum and scatters as well as absorbs,
so the DAB channel is not proportional to how much antigen is present. It reliably says
*where* the stain is, not *how much*. Reporting mean DAB optical density as if it were a
concentration is the standard way to get a number that cannot be reproduced on another
scanner. So the pipeline here classifies each nucleus positive or negative and reports a
**proportion of cells** — which is also what pathology guidelines ask for.

**Why a U-Net.** Dense per-pixel labelling of small, repetitive objects from a few
hundred annotated tiles is the problem U-Net was designed for. The skip connections earn
their place on a specific sub-problem: deciding whether two touching nuclei are one
object or two needs boundary detail the encoder discards and the skips give back. Three
output classes — background, negative nucleus, positive nucleus — rather than a
segmentation model plus a classifier, because one head keeps the two decisions
consistent and lets the network use the counterstain (a DAB-positive nucleus also takes
*less* haematoxylin, which is visible in the middle panels of the figure above).

**Why the classical pipeline is still here.** Unmix, threshold, watershed, score: no
training data, milliseconds per tile, every step inspectable. A learned model that
cannot beat it is not worth deploying, and it degrades differently when conditions
change — see the second experiment.

## Results

### Classical pipeline against the U-Net

Ten simulated slides, 20 tiles each, split by slide. Three seeds, mean ± SD, on slides
neither method has seen. Both use the same watershed to turn a class map into countable
nuclei, so what is compared is the segmentation and classification.

| | Classical | U-Net |
|---|---|---|
| Dice, negative nuclei | 0.722 ± 0.099 | **0.984 ± 0.012** |
| Dice, positive nuclei | 0.770 ± 0.022 | **0.977 ± 0.010** |
| Detection F1 (nuclei, IoU ≥ 0.5) | 0.694 ± 0.024 | **0.767 ± 0.020** |
| Positivity accuracy (matched nuclei) | 0.927 ± 0.038 | **0.996 ± 0.005** |
| **Labelling-index error (pp)** | 13.6 ± 3.2 | **5.3 ± 0.3** |
| Bias (pp) | +11.1 ± 1.4 | **−0.2 ± 0.7** |
| Agreement, Lin's CCC | 0.438 ± 0.250 | **0.865 ± 0.046** |
| 95% limits of agreement, width (pp) | 58.7 | **28.0** |

![Methods compared](docs/figures/methods.png)

The classical pipeline **over-calls positivity by 11 percentage points**, systematically.
The reason is visible in the example figure: its absolute DAB threshold and its
merge-prone watershed both drop negative nuclei, and the index is a ratio, so losing
negatives inflates it. A bias of this size would move cases across the Ki-67 cut-offs
used to separate tumour grades.

![Agreement](docs/figures/agreement.png)

### The three levels of metric disagree, and that is the point

Notice that the U-Net reaches **Dice 0.98 but detection F1 only 0.77**. Pixel overlap is
nearly perfect while a quarter of nuclei are still not counted correctly, because
touching nuclei get merged into one object. A paper reporting Dice alone would look
finished; the readout says otherwise. This is why `metrics.py` scores pixels, objects
and the index separately, and why the index is reported with Bland-Altman limits of
agreement rather than a single mean error.

### What a change of laboratory costs

The model is trained on one set of slides and tested on three groups: held-out slides
from the same staining distribution, slides from a "different laboratory" (weaker
counterstain, stronger and browner chromogen, more non-specific background, softer
focus), and those same slides after stain normalisation.

| | Labelling-index error (pp) | Detection F1 | CCC |
|---|---|---|---|
| U-Net, same laboratory | **5.4 ± 0.7** | 0.755 | 0.891 |
| U-Net, shifted laboratory | 60.4 ± 2.8 | 0.266 | −0.008 |
| U-Net + stain normalisation | 29.7 ± 6.5 | 0.493 | −0.142 |
| Classical, shifted laboratory | 26.9 ± 2.6 | 0.456 | 0.142 |

![Stain shift](docs/figures/stain_shift.png)

Three findings worth stating plainly, including the one that is unflattering:

1. **The learned model collapses off its own staining distribution** — from 5 to 60
   percentage points, which is worse than guessing a constant. A three-fold win on home
   turf tells you nothing about the next laboratory.
2. **Stain normalisation halves the damage but does not rescue it** (60 → 30 pp). It is
   a necessary step, not a solution; the remaining gap needs training data from more
   than one laboratory, or augmentation that varies the stain during training.
3. **The classical pipeline, which was far worse on home turf, is no worse than the
   normalised model off it.** Its thresholds are recomputed per image, so it degrades
   gracefully where the network fails outright. That is a real argument for keeping a
   classical fallback in a deployed system.

---

## The data

**Simulated slides (default, no download).** Tiles are not painted by hand. Two
concentration maps are drawn — haematoxylin and DAB — and pushed through the same
Beer-Lambert mixing that colour deconvolution inverts, so the classical baseline has a
fair chance of being right and the network is not rewarded for exploiting an artefact.
What varies between slides is what varies in a real lab: counterstain strength,
chromogen hue, non-specific background, focus, nuclear density, and the true positive
fraction. Tiles are grouped by slide and **splits keep a slide whole** — tiles from one
slide share a staining batch, and splitting them at random lets a model memorise a
colour cast and score far better than it will on the next case.

Simulation is the default because the questions this repository asks cannot be answered
on public data: the per-nucleus truth is needed to separate a segmentation error from a
classification error, and a controlled staining shift is needed to measure what a change
of laboratory costs. Nothing here is a claim about any disease.

**Real datasets (`ihcquant.data.real`, downloaded by you, not redistributed).**

| Dataset | What it is | Why it is here |
|---|---|---|
| **DeepLIIF** | 4,484 tiles, 224×224, Ki-67 on lung and bladder, instance segmentation **with** positive/negative class per nucleus, CC BY 4.0 | Matches this three-class formulation exactly — the first step off the simulation |
| **BCData** | 1,338 images, 640×640, Ki-67 breast tumour, 181,074 cells marked positive or negative, non-commercial research | The labelling-index task on real tissue; point annotations, so nuclei must be grown from points or the task scored as detection |
| **LYSTO** | CD3/CD8-stained colon, breast and prostate; lymphocyte count per patch | The immunology case: the readout is a count of immune cells, as an Immunoscore or TIL assessment needs, rather than a proportion of tumour nuclei |

Each loader reads a local copy and, if it is missing, prints where to get one. See
[CITATIONS.md](CITATIONS.md).

## How it fits together

```
rgb tile
   │
   ├── colour deconvolution ──▶ haematoxylin + DAB channels ──▶ classical: threshold,
   │                                                             watershed, mean DAB
   └── U-Net (3 classes) ──▶ class map ──▶ watershed ──▶ nuclei ──▶ labelling index
                                                                        │
                                             Dice · detection F1 · CCC · Bland-Altman
```

```
src/ihcquant/
  stains.py       OD conversion, colour deconvolution, Macenko estimation and normalisation
  baseline.py     the classical pipeline, start to finish
  models/unet.py  ~0.5M-parameter U-Net, three classes
  train.py        training loop, watershed post-processing, labelling index
  metrics.py      Dice, instance matching, detection F1, CCC, Bland-Altman agreement
  data/           simulate.py (the forward model), tiles.py (splits), real.py (public datasets)
  experiments.py, plots.py, cli.py
```

## Reproducing

```bash
git clone https://github.com/liuweisu/ihc-quant.git
cd ihc-quant
pip install -e ".[dev]"

pytest -q                                       # 25 tests, ~4 s
ihcquant --fast --no-figures compare --seeds 1  # smoke run, seconds
ihcquant --config configs/default.yaml compare  # ~6 min on 2 CPU cores
ihcquant --config configs/default.yaml shift    # ~8 min
ihcquant --config configs/default.yaml demo     # the example figures
```

Every run writes its configuration, seed and metrics to `results/*.json`, and every
figure here is drawn from those files by `plots.py`. No number in the tables was typed
by hand. CI runs the tests on Python 3.10 and 3.12 plus an end-to-end smoke run.

## Limitations

- **The headline numbers are simulated.** Real sections bring tissue folds, edge
  artefacts, haemorrhage, pigment that looks exactly like DAB, and pathologist
  disagreement about what counts as positive. None of that is modelled, and all of it
  makes the task harder.
- **Detection F1 of 0.77 is the weak point.** Touching nuclei are merged by the
  distance-transform watershed. The usual fix is to predict nucleus *boundaries* as a
  fourth class, or to switch to instance segmentation (StarDist, HoVer-Net, Cellpose).
- **Counts come from tiles, not regions of interest.** A real Ki-67 index is read from a
  hot spot a pathologist chose; which field is scored can move the number as much as the
  algorithm does.
- Binary positivity only: no intensity grading (0/1+/2+/3+), no H-score, no membranous
  markers such as HER2, where the stain is a ring rather than a filled nucleus.
- No real-data validation, no inter-observer comparison, and nothing here is fit for
  clinical use.

See [MODEL_CARD.md](MODEL_CARD.md) for intended use.

## Licence

MIT — see [LICENSE](LICENSE). Not for clinical use.
