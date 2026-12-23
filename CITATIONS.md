# Sources

## Method

**Colour deconvolution.** Ruifrok A. C., Johnston D. A. *Quantification of histochemical
staining by colour deconvolution.* Analytical and Quantitative Cytology and Histology
23 (2001) 291–299. The Beer-Lambert separation of an RGB image into per-stain channels,
and the source of the default H-DAB stain vectors in `stains.py`.

**DAB is not quantitative.** The DAB reaction product has a broad, featureless
absorbance spectrum and scatters light, so it does not follow the Beer-Lambert law and
its optical density is not proportional to antigen. This is why the pipeline here
classifies nuclei and reports a proportion instead of reporting DAB density. Discussed
in, among others, the colour-deconvolution literature cited above and in Shu J. et al.,
*Statistical colour models: an automated digital image analysis method for
quantification of histological biomarkers*, BioMedical Engineering OnLine 15 (2016) 46.

**Stain normalisation.** Macenko M. et al. *A method for normalizing histology slides
for quantitative analysis.* ISBI 2009. The singular-value approach to estimating stain
vectors from an image, implemented in `stains.estimate_stain_vectors`.

**U-Net.** Ronneberger O., Fischer P., Brox T. *U-Net: Convolutional Networks for
Biomedical Image Segmentation.* MICCAI 2015. [arXiv:1505.04597](https://arxiv.org/abs/1505.04597).

**Watershed splitting of touching nuclei** follows the standard distance-transform
construction, as implemented in scikit-image.

**Agreement.** Lin L. I. *A concordance correlation coefficient to evaluate
reproducibility.* Biometrics 45 (1989) 255–268. Bland J. M., Altman D. G. *Statistical
methods for assessing agreement between two methods of clinical measurement.* The
Lancet 327 (1986) 307–310.

## Data

None of these are redistributed in this repository.

- **DeepLIIF** — Ghahremani P., Li Y., Kaufman A., Vanguri R., Greenwald N., Angelo M.,
  Hollmann T. J., Nadeem S. *Deep Learning-Inferred Multiplex ImmunoFluorescence for
  Immunohistochemical Image Quantification.* Nature Machine Intelligence 4 (2022).
  Ki-67 IHC tiles with instance segmentation and positive/negative classification; the
  dataset release is CC BY 4.0, while the DeepLIIF code is Apache 2.0 with a Commons
  Clause (non-commercial academic use). <https://github.com/nadeemlab/DeepLIIF>
- **BCData** — Huang Z. et al. *BCData: A Large-Scale Dataset and Benchmark for Cell
  Detection and Counting.* MICCAI 2020. 1,338 Ki-67-stained breast images with 181,074
  cells annotated as positive or negative. The authors state it is for non-commercial
  research only.
- **LYSTO** — Jiao Y., van der Laak J., Albarqouni S., … Ciompi F. *LYSTO: The
  Lymphocyte Assessment Hackathon and Benchmark Dataset.* IEEE Journal of Biomedical and
  Health Informatics 28 (2024) 1161–1172. CD3- and CD8-stained colon, breast and
  prostate cancer, with lymphocyte counts. <https://lysto.grand-challenge.org/>

## Software

scikit-image (watershed, Otsu, morphology), SciPy, PyTorch, scikit-learn, Matplotlib.
