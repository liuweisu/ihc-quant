# Model card — ihcquant U-Net

## What the model does

Takes an RGB tile of DAB/haematoxylin-stained tissue and labels every pixel as
background, negative nucleus or positive nucleus. A distance-transform watershed turns
that map into individual nuclei, and the readout is the labelling index: the fraction
of nuclei whose majority class is positive.

## Intended use

Methodological research and teaching: comparing a learned segmentation against the
classical colour-deconvolution pipeline, and measuring how both behave when staining
changes between laboratories. A demonstration of method and of how to evaluate one.

## Out of scope

Not a diagnostic device. Not validated on clinical material, not validated against
pathologists, and not fit to inform care. The reported numbers come from a simulation
written for this repository.

## Training data

Simulated slides built with the Beer-Lambert forward model: per-slide counterstain
strength, chromogen hue and strength, non-specific background, focus, nuclear density
and true positive fraction. Default run: 10 slides × 20 tiles of 128×128, split by
slide 60/20/20. Loaders for DeepLIIF, BCData and LYSTO are provided for real data; no
results in this repository come from them.

## Evaluation

Held-out slides, read once, with the weights that scored best on validation Dice.
Reported at three levels — Dice per class, detection F1 after matching nuclei at
IoU ≥ 0.5, and agreement on the labelling index (mean absolute error in percentage
points, bias, Lin's concordance correlation coefficient, and 95% Bland-Altman limits of
agreement). Three seeds, mean ± SD.

## Results at a glance

On held-out slides from the same staining distribution: Dice 0.98 (negative) and 0.98
(positive), detection F1 0.77, positivity accuracy 0.996, labelling-index error
5.3 ± 0.3 pp with bias −0.2 pp and CCC 0.87. The classical pipeline on the same slides:
error 13.6 pp with a systematic +11.1 pp bias. On slides stained differently the model's
error rises to 60 pp, and stain normalisation brings it to 30 pp.

## Known limitations and failure modes

- **Distribution shift is the dominant failure.** A change in staining protocol breaks
  the model outright, and it fails silently — the output still looks like a plausible
  segmentation.
- Touching nuclei are merged, which caps detection F1 near 0.77 and biases counts.
- Positivity is binary; no intensity grading, no H-score, no membranous markers.
- The index is computed per tile; in practice the choice of field changes the number.
- Tissue artefacts, pigments that mimic DAB and non-specific staining are not modelled.

## Ethical considerations

No personal data is used or distributed. The public datasets are downloaded by the user
under their own licences, two of which restrict use to non-commercial research. Applied
to clinical slides, the questions that would matter are legal basis for secondary use,
grouping splits by patient rather than by slide or tile, performance across scanners and
laboratories, and the fact that a biased index shifts cases across clinical thresholds.

## Licence and citation

MIT. Methods and data sources in `CITATIONS.md`; colour deconvolution after Ruifrok and
Johnston (2001), architecture after Ronneberger et al. (2015).
