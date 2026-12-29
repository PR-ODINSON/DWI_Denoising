# Historical experiments (pre-revision, slice-level)

These results were previously reported in this repository's README. They
use a different, slice-level protocol from the CARES 2027 subject-disjoint
experiment and must not be compared directly with it as evidence of
architectural improvement. Dedicated ablation scripts, checkpoints and
run logs for these numbers are not present in the repository; treat them
as historical reported values with unverified provenance. They are not
part of the 23 December 2026 subject-disjoint run (combined validation
peak 34.059 dB at epoch 42; image-only 34.024 at epoch 44; wavelet-only
33.609 at epoch 43), whose artifacts are documented in the main README.

## Protocol as previously reported

Approximately 22,500 extracted THP slices (OpenNeuro ds000206) with a
70%/10%/20% slice-level partition. Slices from the same subject or volume
may appear in different subsets, limiting generalization claims. Note:
the submitted manuscript describes the previous study as 25,200 samples
with a 70/10/20 split; the discrepancy with ~22,500 is unresolved.

## Combined model, per noise level (historical)

| Rician noise % | PSNR (dB) | SSIM |
|---:|---:|---:|
| 1 | 41.32 | 0.9698 |
| 3 | 35.71 | 0.8976 |
| 5 | 33.35 | 0.8439 |
| 7 | 31.91 | 0.8055 |
| 9 | 30.90 | 0.7763 |
| 11 | 30.09 | 0.7513 |
| 13 | 29.41 | 0.7298 |
| 15 | 28.85 | 0.7161 |
| Mean | 32.69 | 0.8113 |

## Branch ablation (historical)

| Variant | Mean PSNR (dB) | Mean SSIM |
|---|---:|---:|
| Image-domain only | 32.83 | 0.8826 |
| Wavelet-domain only | 32.47 | 0.8548 |
| Combined | 32.69 | 0.8113 |

Under that protocol the combined model did not establish an improvement
over image-only. Repeated-run variability was not assessed.

## Qualitative triplets

`results/clean`, `results/noisy`, `results/denoised` contain three
archived triplets. Their experiment, checkpoint and noise level are not
recorded in filenames or metadata and cannot be verified from the
repository. Illustrative only.

## Literature reference values

Structural MRI T1-weighted means recomputed from Wu et al. (2016) Table 2
(BrainWeb: NLM 28.22/0.8187, G-BM3D 32.22/0.8937) and Gurrola-Ramos et
al. (2024) Table 4 (IXI Hammersmith: MCDnCNN 35.96/0.9085, RED-WGAN
36.53/0.9175, DRCnet-2D 36.85/0.9316, DRCnet 37.43/0.9399) are reference
context only. Different datasets, modalities and protocols; not a ranking.
