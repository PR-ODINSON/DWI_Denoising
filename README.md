# Multi-Representation DWI Denoising Using Image and Wavelet-Domain Features

**Prithviraj Verma · Prasun Chandra Tripathi · Prabhat Dansena · Ashish Kumar Singh**

Research manuscript submitted to CARES 2027 (Paper 299). No acceptance or
publication is claimed here.

## Overview

Does a parallel Haar wavelet branch improve diffusion-weighted MRI (DWI)
denoising when the spatial encoder already receives the noise level? We
compare image-only, wavelet-only and combined networks under synthetic
Rician corruption of single magnitude slices. The Haar transform is
invertible and supplies no independent measurement; it is an alternative
representation of the same noisy input, so any benefit must come from how
the network processes the two representations.

> Research code, not a clinically validated system. Results are
> reconstruction scores against acquired reference images under synthetic
> corruption; preservation of ADC/FA or clinical fidelity is not established.

## Research status

Latest experiment (manuscript-reported): fixed subject-disjoint partition,
three variants, eight noise levels, six metrics, trained and evaluated
23 December 2026. Earlier slice-level experiments are preserved in
[docs/historical_experiments.md](docs/historical_experiments.md) and are
not comparable with the latest protocol. Results below are
manuscript-reported and traceable to author run artifacts (training logs,
per-image metrics, checkpoint hashes); they have not been independently
reproduced from this repository. See the reproducibility checklist.

## Key findings

- Combined: 34.309 dB PSNR, 0.8147 SSIM. Image-only: 34.302 dB, 0.8133.
  Wavelet-only: 33.720 dB, 0.7834 (means over 1-15% Rician noise).
- Combined leads on five of six metrics; image-only has lower MAE.
- Gains are marginal (+0.0071 dB PSNR) for 227,616 extra parameters
  (+35.5%). Differences are descriptive, not significance-tested.
- One training run per variant, one held-out test participant, synthetic
  corruption, known noise level. Sites may occur in multiple splits.

## Architecture

Spatial: 3x3 conv 1->96, noise MLP 1->96->96 (GELU) broadcast-added,
3 Swin-style blocks (8x8 unshifted windows, 6 heads) -> F_s.
Wavelet: single-level Haar DWT (LL, LH, HL, HH), 3x3 conv 4->96,
2 Restormer-style blocks at half resolution, bilinear upsampling -> F_w.
Fusion: F_c = Proj([F_s; F_w]) (1x1, 192->96);
alpha = sigmoid(Conv1x1(GAP(F_c))); F_fused = alpha*F_s + (1-alpha)*F_c.
Decoder: 3 Restormer-style blocks, 3x3 conv predicts residual N_hat,
output X_hat = Y - N_hat.

```mermaid
flowchart LR
  Y[Noisy DWI Y] --> S[Spatial encoder + noise MLP] --> Fs[F_s]
  Y --> W[Haar DWT + wavelet encoder] --> Fw[F_w]
  Fs --> C[Concat + 1x1 proj = F_c]
  Fw --> C
  C --> G[GAP + 1x1 + sigmoid = alpha]
  Fs --> F[alpha*F_s + (1-alpha)*F_c]
  C --> F
  G --> F
  F --> D[Restormer decoder] --> R[Residual] --> O[X_hat = Y - N_hat]
  Y --> O
```

Variants: image-only omits wavelet branch and fusion, keeps noise
embedding; wavelet-only omits spatial encoder, fusion and noise embedding,
keeps bilinear upsampling; both keep decoder and residual reconstruction.
Shared modules start from the same full-model initialization.

## Dataset

Traveling Human Phantom, OpenNeuro ds000206:
https://openneuro.org/datasets/ds000206 — follow OpenNeuro terms and cite
Magnotta et al. (2012). Five participants, eight centers, nominal
b=1000 s/mm2. Of 319 acquisitions, 37 phantom (sub-THPBALL) excluded;
282 human acquisitions processed. One volume per acquisition (b within
50 of 1000, source-path seed), canonical reorientation, axial slices,
nonfinite/constant excluded, per-slice min-max normalization, 8-bit PNG,
bilinear resize 160x160. Reference images may retain acquisition noise.

| Split | Subject | Acquisitions | Slices |
|---|---|---:|---:|
| Train | sub-THP0002 | 49 | 2,910 |
| Train | sub-THP0003 | 50 | 3,020 |
| Train | sub-THP0004 | 76 | 4,680 |
| Validation | sub-THP0005 | 49 | 2,950 |
| Test | sub-THP0001 | 58 | 3,500 |
| Total | 5 subjects | 282 | 17,060 |

Fixed subject-disjoint partition (not leave-one-subject-out). No subject
is shared across splits; imaging sites may occur in multiple splits, so
site-independent generalization is not claimed.

## Experimental protocol

45 epochs; AdamW lr 2e-4, weight decay 1e-4, cosine annealing to zero;
batch 4 (train and evaluation); 96x96 patch per training slice per epoch;
seed 42; float32, TF32 disabled; gradient clipping norm 1.0; A100 80GB
PCIe, PyTorch 2.3.1 (CUDA 12.1), torchvision 0.18.1, PIQ 0.8.0.
Noise curriculum: active levels start {1}% epochs 1-5, expand every five
epochs, full {1,3,5,7,9,11,13,15}% epochs 36-45, drawn uniformly.
Patch locations, noise draws and sample order shared across variants via
deterministic seeds. Validation noise assigned cyclically in sorted
filename order, fixed across epochs; checkpoint selected by highest mean
per-image validation PSNR (combined 34.059 dB at epoch 42; image-only
34.024 at epoch 44; wavelet-only 33.609 at epoch 43, from run
training.csv records). Test corruption seeded stably from experiment
seed, split, epoch identifier, filename and noise level, so variants see
identical noisy inputs. Known sigma supplied where spatial encoder is
present; outputs clipped to [0,1]. Metrics averaged over 3,500 slices per
level, then equally over eight levels.

Loss scalar: Charbonnier + 0.3(1-SSIM) + 0.2 frequency + 0.1 high-frequency.
The Haar terms are computed through detached NumPy/PyWavelets tensors and
contribute no parameter gradients; effective objective is
Charbonnier + 0.3(1-SSIM). The wavelet encoder still receives gradients
through the decoder.

Metrics: PSNR, SSIM, MAE, normalized HFEN (15x15 LoG, sigma 1.5),
GMSD, GMC (Sobel gradient-magnitude Pearson correlation), reflect
padding. Higher PSNR/SSIM/GMC and lower MAE/HFEN/GMSD are preferred.

## Quantitative results (manuscript-reported)

Combined model per noise level (3,500 held-out slices each):

| Noise % | PSNR | SSIM | MAE | HFEN | GMSD | GMC |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 43.585 | 0.9757 | 0.00510 | 0.11214 | 0.00512 | 0.98874 |
| 3 | 37.106 | 0.9013 | 0.01065 | 0.26706 | 0.02651 | 0.95385 |
| 5 | 34.758 | 0.8447 | 0.01377 | 0.36625 | 0.04670 | 0.92574 |
| 7 | 33.446 | 0.8090 | 0.01573 | 0.43856 | 0.06264 | 0.90255 |
| 9 | 32.481 | 0.7815 | 0.01729 | 0.49633 | 0.07503 | 0.88204 |
| 11 | 31.696 | 0.7575 | 0.01860 | 0.54576 | 0.08444 | 0.86289 |
| 13 | 31.008 | 0.7345 | 0.01986 | 0.58870 | 0.09217 | 0.84447 |
| 15 | 30.396 | 0.7134 | 0.02106 | 0.62783 | 0.09880 | 0.82585 |
| Mean | 34.309 | 0.8147 | 0.01526 | 0.43033 | 0.06143 | 0.89827 |

Branch ablation (equal-weight means):

| Variant | PSNR | SSIM | MAE | HFEN | GMSD | GMC | Params |
|---|---:|---:|---:|---:|---:|---:|---:|
| Image-only | 34.302 | 0.8133 | **0.01523** | 0.43167 | 0.06168 | 0.89724 | 641,473 |
| Wavelet-only | 33.720 | 0.7834 | 0.01665 | 0.43551 | 0.06260 | 0.89595 | 495,457 |
| Combined | **34.309** | **0.8147** | 0.01526 | **0.43033** | **0.06143** | **0.89827** | 869,089 |

Combined vs image-only, before rounding: PSNR +0.0071 dB, SSIM +0.00145,
HFEN -0.00134, GMSD -0.00025, GMC +0.00102, MAE worse. Higher PSNR at
7/8 levels, SSIM at 6/8, both at 7-15%; image-only led at 5%.
Published T1-weighted structural MRI results (BrainWeb, IXI) in the
manuscript are reference context only, not a ranking; no external method
was rerun on THP.

## Computational efficiency

Parameter counts above. Analytical cost of combined model at 160x160 is
approximately 19.29 GMACs (convolutional/linear projections and attention
matmuls; excludes Haar, interpolation, normalization, activations,
pooling, biases, element-wise ops). Not measured latency; parameter count
alone does not establish inference speed. No latency/memory benchmark is
reported.

## Installation

```bash
git clone https://github.com/PR-ODINSON/DWI_Denoising.git
cd DWI_Denoising
python -m pip install -r requirements.txt
```

Use a PyTorch build matching your CUDA version. Manuscript environment:
PyTorch 2.3.1, torchvision 0.18.1, PIQ 0.8.0.

## Data preparation

Download ds000206 from OpenNeuro under its terms. The manuscript's NIfTI
preparation (volume selection, reorientation, axial extraction, manifest)
is not yet included in this repository; the prepared split and manifest
are required artifacts (see checklist). Existing script converts supplied
slices and can split by subject directory:

```bash
python prepare_data/prepare_data.py --src_dir raw_subjects --out_dir dataset_subjectwise --by_subject --split 0.7 0.1 0.2 --seed 42
```

Note: proportional subject splitting does not reproduce the fixed
manuscript partition; use the manifest-verified prepared data for that.

## Training and evaluation

Combined model with existing scripts (historical protocol; random noise,
PSNR/SSIM validation):

```bash
python ours/train.py --data_dir dataset --save_dir checkpoints --epochs 45 --batch_size 4 --lr 2e-4 --weight_decay 1e-4 --seed 42
python ours/test.py --data_dir dataset/test --checkpoint checkpoints/best.pth --save_dir test_results --noise_levels 1 3 5 7 9 11 13 15
```

Latest subject-disjoint three-variant protocol is implemented in
`experiments/cares2027_revision.py`, the author-supplied revision script
(SHA-256 matches `experiments/cares2027_results/provenance.json`).
It requires a CUDA GPU and the prepared split with manifest (not included,
see checklist):

```bash
python experiments/cares2027_revision.py --mode smoke --repo . --data dwi_prepared_v1 --out runs
python experiments/cares2027_revision.py --mode train --variant all --repo . --data dwi_prepared_v1 --out runs
python experiments/cares2027_revision.py --mode eval --variant all --repo . --data dwi_prepared_v1 --out runs
```

Aggregate run artifacts are in `experiments/cares2027_results/`
(protocol, provenance, overall/per-noise metrics, valid counts).
The 84,000-row per-image metrics CSV (19 MB) is not committed;
its SHA-256 is
`e6e5eadbd5e580ade004785da8a9d90e567dc507927bc7511c44f51ba5e75b83`
and it remains in the author archive. Checkpoints are likewise not
committed; their hashes are recorded in that per-image file.

## Reproducing the paper

| Component | Availability | Verification status |
|---|---|---|
| Combined model code | ours/model.py | audited; see tests/ |
| Image/wavelet variants | experiments/cares2027_revision.py | author-supplied, hash-verified |
| Dataset preparation from NIfTI | not included | missing |
| Prepared split + manifest | not included (manifest SHA-256 recorded) | missing artifact |
| Subject-disjoint enforcement | revision script manifest check | included; needs manifest |
| Training configuration | manuscript + protocol/provenance records | documented, verified |
| Six evaluation metrics | experiments/cares2027_revision.py | included |
| Trained checkpoints | author archive, best+last per variant | hashes verified, not in repo |
| Training logs | author archive, 45 epochs per variant | peaks verified, not in repo |
| Per-level/overall results | experiments/cares2027_results/ | exact vs manuscript |
| Per-image results | author archive, 84,000 rows, SHA-256 above | exact vs manuscript, not committed (size) |
| Historical results | docs/historical_experiments.md | unverified provenance |

## Repository structure

```text
ours/            combined model, dataset, loss, utils, train, test
baselines/       DnCNN and FFDNet implementations (no reported results)
prepare_data/    slice conversion and splitting
images/          earlier architecture illustration (historical)
results/         historical qualitative triplets (provenance unverified)
docs/            historical experiments
experiments/     CARES 2027 author-supplied revision script + aggregate results
tests/           smoke/static tests
```

## Limitations

Five participants; one test participant; one run per variant; synthetic
Rician corruption with known noise level; acquired references may retain
noise; no parameter-matched control; no repeated-seed uncertainty; sites
overlap splits; marginal differences; detached wavelet loss terms; no
ADC/FA/clinical evaluation; prepared data, manifest and NIfTI preparation
script are not included, so exact reproduction from this repository alone
is not currently possible.

## Future work

Leave-one-subject-out and leave-one-site-out evaluation, joint hold-outs,
multiple seeds, parameter-matched and matched-latency controls,
differentiable wavelet loss, real low-SNR data, downstream diffusion
metric preservation, matched external baselines.

## Historical experiments

See [docs/historical_experiments.md](docs/historical_experiments.md).
Historical slice-level results must not be compared directly with the
subject-disjoint results above.

## Citation

```bibtex
@unpublished{verma2027multirepresentation,
  author = {Verma, Prithviraj and Tripathi, Prasun Chandra
            and Dansena, Prabhat and Singh, Ashish Kumar},
  title  = {Multi-Representation {DWI} Denoising Using
            Image and Wavelet-Domain Features},
  note   = {Research manuscript submitted to CARES 2027, Paper 299},
  year   = {2027}
}
```

Dataset: Magnotta et al. (2012), Multicenter reliability of diffusion
tensor imaging, Brain Connectivity; OpenNeuro ds000206.

## License

No license file is included. Research use only; all rights reserved
pending publication, as stated in the previous README.
