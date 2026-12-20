# Multi-Representation DWI Denoising Using Image and Wavelet-Domain Features

**Prithviraj Verma · Prasun Chandra Tripathi · Prabhat Dansena · Ashish Kumar Singh**

Research manuscript under revision for CARES 2027 (Paper 299).

This repository investigates supervised denoising of diffusion-weighted magnetic resonance images (DWI) under synthetic Rician corruption. The network processes spatial features and Haar wavelet coefficients derived from the same noisy magnitude image, combines the representations using adaptive gated fusion, and reconstructs the output through residual subtraction.

The reported combined model achieves **32.69 dB mean PSNR** and **0.8113 mean SSIM** over eight synthetic Rician noise levels (1%–15%). The branch-level results do not establish a benefit from adding the wavelet branch to the image-only network.

> This repository documents research code, not a clinically validated denoising system. The reported results concern reconstruction relative to reference images under synthetic corruption.

## Contents

- [Architecture](#architecture)
- [Methodology](#methodology)
- [Results](#results)
- [Repository structure](#repository-structure)
- [Installation and data preparation](#installation-and-data-preparation)
- [Training](#training)
- [Evaluation](#evaluation)
- [Baselines](#baselines)
- [Reproducibility and limitations](#reproducibility-and-limitations)
- [Citation and references](#citation-and-references)

## Architecture

Both feature streams operate on the same input image. The wavelet coefficients are a second **representation**, not an independent imaging modality or additional diffusion measurement. The public Python class retains its historical name `HybridMultiModal` for compatibility with the existing implementation.

```mermaid
flowchart TD
    Y["Noisy magnitude DWI (Y)"]
    S["Known noise level (sigma)"]
    E["3 x 3 spatial embedding, 1 to 96"]
    M["Noise embedding MLP, 1 to 96 to 96"]
    A["Broadcast addition"]
    SW["3 Swin-style blocks, 8 x 8 windows, 6 heads"]
    FS["Spatial features Fs"]
    DWT["Single-level Haar DWT: LL, LH, HL, HH"]
    WE["3 x 3 wavelet embedding, 4 to 96"]
    WB["2 Restormer-style blocks at half resolution"]
    UP["Bilinear upsampling"]
    FW["Wavelet features Fw"]
    C["Concatenate Fs and Fw"]
    FC["1 x 1 projection, 192 to 96 (Fc)"]
    G["Global average pooling, 1 x 1 Conv, sigmoid"]
    F["Adaptive fusion: alpha * Fs + (1 - alpha) * Fc"]
    DE["3 Restormer-style decoder blocks"]
    R["3 x 3 convolution: predicted noise residual"]
    SUB["Residual subtraction: Y - predicted noise"]
    OUT["Restored DWI"]

    Y --> E
    S --> M
    E --> A
    M --> A
    A --> SW --> FS
    Y --> DWT --> WE --> WB --> UP --> FW
    FS --> C
    FW --> C
    C --> FC
    FC --> G
    FS --> F
    FC --> F
    G --> F
    F --> DE --> R --> SUB --> OUT
    Y --> SUB

    classDef spatial fill:#e8f1fc,stroke:#5476a5,color:#152943
    classDef wavelet fill:#e9f5ed,stroke:#578666,color:#193b25
    classDef fusion fill:#fff0dc,stroke:#bd8a46,color:#4c321a
    classDef decoder fill:#f0eafa,stroke:#9074b2,color:#342445
    class E,M,A,SW,FS spatial
    class DWT,WE,WB,UP,FW wavelet
    class C,FC,G,F fusion
    class DE,R decoder
```

The diagram reflects the released implementation in [ours/model.py](ours/model.py). The earlier architecture illustration in `images/architecture.jpg` is retained as a historical asset and is not the authoritative diagram.

### Architecture specifications

| Component | Implementation |
|---|---|
| Input | Single-channel magnitude DWI, with known noise standard deviation |
| Spatial embedding | 3 × 3 convolution, 1 → 96 channels |
| Noise conditioning | MLP, 1 → 96 → 96, GELU; broadcast addition |
| Spatial encoder | 3 Swin-style blocks with 6 attention heads and unshifted, non-overlapping 8 × 8 windows |
| Wavelet representation | Single-level 2D Haar DWT; LL, LH, HL, HH sub-bands at half resolution |
| Wavelet embedding | 3 × 3 convolution, 4 → 96 channels |
| Wavelet encoder | 2 Restormer-style blocks, followed by bilinear upsampling |
| Adaptive gated fusion | Concatenation, 192 → 96 projection, global average pooling, 96 → 96 gate convolution, sigmoid |
| Decoder | 3 Restormer-style blocks using MDTA and GDFN |
| Reconstruction head | 3 × 3 convolution, 96 → 1 channel; subtract predicted residual from the input |

The Swin-style blocks model local spatial interactions within attention windows. They do not implement shifted-window attention or global spatial self-attention.

### Model size and computational cost

| Module | Trainable parameters |
|---|---:|
| Spatial embedding | 960 |
| Noise embedding | 9,504 |
| Spatial encoder | 335,520 |
| Wavelet branch | 199,968 |
| Adaptive gated fusion | 27,648 |
| Decoder | 294,624 |
| Reconstruction head | 865 |
| **Total** | **869,089** |

Estimated computational cost: **19.29 GMACs** for one 160 × 160 image and one noise scalar. This is an analytical count of convolutional and linear projections and attention matrix multiplications. It excludes Haar transformation, interpolation, normalization, activation, pooling, biases, and element-wise operations. It is not measured latency or a profiler benchmark.

## Methodology

### Synthetic Rician corruption

Let $X$ denote a reference DWI magnitude image and $Y$ its synthetically corrupted counterpart:

$$Y = \sqrt{(X + n_1)^2 + n_2^2}, \qquad n_1,n_2 \sim \mathcal{N}(0,\sigma^2).$$

The two Gaussian noise draws are independent. The noise standard deviation is expressed relative to the normalized intensity range. The network predicts a noise residual $\hat{N}$ and reconstructs the image:

$$\hat{X}=Y-\hat{N}.$$

The original acquisition is used as the reference target for synthetic corruption; it is not assumed to be intrinsically noise-free. The evaluation supplies the known synthetic noise level to the model and is therefore not blind noise estimation.

### Adaptive gated fusion

With spatial features $F_s$ and upsampled wavelet features $F_w$, the combined representation is

$$F_c = \operatorname{Proj}([F_s;F_w]),$$

where projection is a learned 1 × 1 convolution from 192 to 96 channels. Channel-wise gate weights are obtained as

$$\alpha = \operatorname{sigmoid}(\operatorname{Conv}_{1\times1}(\operatorname{GAP}(F_c))).$$

The fused representation is

$$F_{\mathrm{fused}}=\alpha\odot F_s+(1-\alpha)\odot F_c.$$

The gate weights are broadcast over spatial positions. The gate balances the spatial features against the combined projection, rather than directly mixing the two original branch outputs.

### Training objective and implementation limitation

The released code computes the following composite scalar:

$$\mathcal{L}_{\mathrm{reported}}=\mathcal{L}_{\mathrm{charb}}+0.3\mathcal{L}_{\mathrm{SSIM}}+0.2\mathcal{L}_{\mathrm{freq}}+0.1\mathcal{L}_{\mathrm{hf}}.$$

| Term | Definition | Weight |
|---|---|---:|
| Charbonnier | Mean of $\sqrt{(\hat{X}-X)^2+\epsilon}$, with $\epsilon=10^{-6}$ | 1.0 |
| Structural | $1-\mathrm{SSIM}(\operatorname{clip}(\hat{X},0,1),X)$ | 0.3 |
| Frequency | Mean absolute difference over four Haar sub-bands | 0.2 |
| High-frequency | Mean absolute difference over LH, HL and HH detail sub-bands | 0.1 |

**Implementation note:** [ours/utils.py](ours/utils.py) converts detached tensors to NumPy arrays before applying PyWavelets. Consequently, the frequency and high-frequency terms calculated by [ours/loss.py](ours/loss.py) contribute numerically to the scalar loss but do not backpropagate gradients to the model outputs. Parameter updates in this implementation are driven by the Charbonnier and SSIM terms. The wavelet branch's learnable layers still receive gradients through the reconstruction objective. The results should not be interpreted as demonstrating the benefit of differentiable frequency-domain loss optimization; that requires a separate implementation and retraining experiment.

### Noise-aware curriculum

The active Rician noise levels expand every five epochs. For each training sample, one active noise level is selected uniformly.

| Epochs | Active levels (%) |
|---|---|
| 1–5 | 1 |
| 6–10 | 1, 3 |
| 11–15 | 1, 3, 5 |
| 16–20 | 1, 3, 5, 7 |
| 21–25 | 1, 3, 5, 7, 9 |
| 26–30 | 1, 3, 5, 7, 9, 11 |
| 31–35 | 1, 3, 5, 7, 9, 11, 13 |
| 36–45 | 1, 3, 5, 7, 9, 11, 13, 15 |

## Results

### Quantitative reconstruction results

The reported experiments use approximately 22,500 extracted slices from the Traveling Human Phantom DWI dataset (OpenNeuro ds000206), with a reported 70%/10%/20% slice-level partition. The metrics below are reported results from the historical experiment, not a new evaluation of the released code.

| Rician noise level (%) | PSNR (dB) | SSIM |
|---:|---:|---:|
| 1 | 41.32 | 0.9698 |
| 3 | 35.71 | 0.8976 |
| 5 | 33.35 | 0.8439 |
| 7 | 31.91 | 0.8055 |
| 9 | 30.90 | 0.7763 |
| 11 | 30.09 | 0.7513 |
| 13 | 29.41 | 0.7298 |
| 15 | 28.85 | 0.7161 |
| **Mean across eight noise levels** | **32.69** | **0.8113** |

The arithmetic means are calculated from the reported per-level values. Both metrics decrease progressively with increasing noise severity. They characterize reconstruction relative to the reference targets, not preservation of diffusion-derived parameters.

### Literature-reference results

The following structural MRI literature results are arithmetic means of the eight published per-level metric pairs (1%, 3%, 5%, 7%, 9%, 11%, 13%, 15%). Source locations: Wu et al. (2016), Table 2, T1w BrainWeb; Gurrola-Ramos et al. (2024), Table 4, T1w IXI-Hammersmith.

| Method | Dataset / modality | Mean PSNR (dB) | Mean SSIM |
|---|---|---:|---:|
| NLM ([Wu et al.](https://doi.org/10.1186/s12938-016-0168-z)) | BrainWeb T1w | 28.22 | 0.8187 |
| G-BM3D ([Wu et al.](https://doi.org/10.1186/s12938-016-0168-z)) | BrainWeb T1w | 32.22 | 0.8937 |
| MCDnCNN ([Gurrola-Ramos et al.](https://doi.org/10.1109/ACCESS.2024.3446791)) | IXI-Hammersmith T1w | 35.96 | 0.9085 |
| RED-WGAN ([Gurrola-Ramos et al.](https://doi.org/10.1109/ACCESS.2024.3446791)) | IXI-Hammersmith T1w | 36.53 | 0.9175 |
| DRCnet-2D ([Gurrola-Ramos et al.](https://doi.org/10.1109/ACCESS.2024.3446791)) | IXI-Hammersmith T1w | 36.85 | 0.9316 |
| DRCnet ([Gurrola-Ramos et al.](https://doi.org/10.1109/ACCESS.2024.3446791)) | IXI-Hammersmith T1w | 37.43 | 0.9399 |
| Proposed model | THP DWI | 32.69 | 0.8113 |

These literature means were calculated from rounded published results. The studies differ in datasets, modalities, preprocessing, noise normalization, and evaluation protocols. **This is reference-level context, not a controlled benchmark or a performance ranking.** No external method was independently evaluated on the same DWI test set for these reported results.

### Branch-level ablation

| Variant | Mean PSNR (dB) | Mean SSIM |
|---|---:|---:|
| Image-domain only | **32.83** | **0.8826** |
| Wavelet-domain only | 32.47 | 0.8548 |
| Multi-representation (image + wavelet) | 32.69 | 0.8113 |

The reported combined model is 0.14 dB lower in PSNR and 0.0713 lower in SSIM than the image-only variant. Its PSNR is higher than the wavelet-only variant, but its SSIM is lower. The evaluated fusion configuration therefore does not establish an improvement over the image-only model.

The branch results are preliminary: the dedicated ablation scripts, historical checkpoints, and run logs are not present in this repository, and repeated-run variability has not been assessed. The effects of gated fusion, noise conditioning, curriculum learning, and a differentiable wavelet objective need controlled component-level experiments.

### Qualitative examples

Three archived reference, noisy, and denoised image triplets are included. The manuscript identifies these examples as 13% synthetic Rician corruption; the archived filenames do not independently record the noise level or evaluation configuration. They are illustrative, not a representative quantitative benchmark.

| Reference | Noisy | Denoised |
|:---:|:---:|:---:|
| ![Reference slice 00](results/clean/img_00_clean.png) | ![Noisy slice 00](results/noisy/img_00_noisy.png) | ![Denoised slice 00](results/denoised/img_00_denoised.png) |
| ![Reference slice 03](results/clean/img_03_clean.png) | ![Noisy slice 03](results/noisy/img_03_noisy.png) | ![Denoised slice 03](results/denoised/img_03_denoised.png) |
| ![Reference slice 06](results/clean/img_06_clean.png) | ![Noisy slice 06](results/noisy/img_06_noisy.png) | ![Denoised slice 06](results/denoised/img_06_denoised.png) |

## Repository structure

```text
DWI_Denoising/
├── ours/
│   ├── __init__.py
│   ├── model.py        # HybridMultiModal architecture
│   ├── dataset.py      # DWIDataset with on-the-fly Rician corruption
│   ├── loss.py         # StrongLoss
│   ├── utils.py        # Rician corruption and Haar DWT
│   ├── train.py        # Training, noise curriculum, checkpoint selection
│   └── test.py         # Per-noise metrics and image triplets
├── baselines/          # DnCNN and FFDNet baseline implementations
├── prepare_data/
│   └── prepare_data.py # Slice preparation and partitioning
├── images/
│   └── architecture.jpg # Earlier architecture illustration
├── results/
│   ├── clean/
│   ├── noisy/
│   └── denoised/
├── .gitignore
└── README.md
```

## Installation and data preparation

Install dependencies in a Python environment with a PyTorch distribution appropriate to your CPU or GPU:

```bash
git clone https://github.com/PR-ODINSON/DWI_Denoising.git
cd DWI_Denoising
python -m pip install torch torchvision PyWavelets piq tqdm Pillow numpy
```

Optional DICOM support:

```bash
python -m pip install pydicom
```

The scripts support CPU execution and select CUDA when available. CUDA is recommended for training.

The reported study uses the Traveling Human Phantom dataset at [OpenNeuro ds000206](https://openneuro.org/datasets/ds000206) (reported version 00002). The preparation script accepts PNG, JPG, JPEG, TIFF or DICOM slices; it does not directly extract slices from NIfTI volumes. Supply your extracted source images in a local directory.

### Prepare a slice-level partition

```bash
python prepare_data/prepare_data.py --src_dir raw_slices --out_dir dataset --split 0.7 0.1 0.2 --seed 42
```

This reflects the **reported** slice-level experimental design. Slices from the same subject or volume may appear in different subsets, limiting generalization claims.

### Prepare a subject-level partition for future experiments

When each immediate subdirectory contains all slices for one subject:

```bash
python prepare_data/prepare_data.py --src_dir raw_subjects --out_dir dataset_subjectwise --by_subject --split 0.7 0.1 0.2 --seed 42
```

This alternative keeps a subject's slices in one partition but is not the reported evaluation split. With small numbers of subjects, ensure all intended partitions are nonempty.

The script converts images to grayscale, performs per-image min-max normalization when the intensity range is nonzero, quantizes to 8-bit PNG and resizes using bilinear interpolation to 160 × 160 by default. The loader scales the PNG intensities to [0, 1]. It extracts random 96 × 96 training patches and uses full 160 × 160 images for validation and testing.

## Training

After preparing the dataset, run:

```bash
python ours/train.py --data_dir dataset --save_dir checkpoints --epochs 45 --batch_size 4 --lr 2e-4 --weight_decay 1e-4 --seed 42
```

| Released default or fixed setting | Value |
|---|---|
| Optimizer | AdamW |
| Epochs | 45 |
| Batch size | 4 |
| Initial learning rate | 2 × 10⁻⁴ |
| Weight decay | 1 × 10⁻⁴ |
| LR scheduler | CosineAnnealingLR, T_max = epochs |
| Gradient clipping | Maximum norm 1.0 |
| PyTorch and Python random seed | 42 |
| Train patch size | 96 × 96 |
| Model selection | Highest mean validation PSNR over batches |

Validation samples noise levels from the full eight-level set. The best checkpoint is saved to `checkpoints/best.pth`. These settings describe the public training script; the original historical command-line invocation and checkpoint are not archived in the repository. The manuscript reports training on an NVIDIA GeForce RTX 5050 (8 GB).

## Evaluation

With a locally trained checkpoint and the corresponding held-out test split:

```bash
python ours/test.py --data_dir dataset/test --checkpoint checkpoints/best.pth --save_dir test_results --save_per_noise 25 --noise_levels 1 3 5 7 9 11 13 15
```

The evaluation script:

- Resizes and loads each reference image at 160 × 160.
- Generates synthetic Rician noise and supplies the corresponding noise level to the model.
- Clamps the reconstructed output to [0, 1].
- Computes per-image PSNR and SSIM with PIQ (data range 1.0).
- Averages the metrics over images for each noise level and then over the selected noise levels.
- Prints the metrics to stdout and saves up to the requested number of image triplets under `test_results/noise_<NN>/`.

The released evaluation script does not set a fixed seed for noise draws. Exact historical reproduction requires the original test inventory, weights, software configuration and noise realizations. The repository does not include the original checkpoint.

## Baselines

The `baselines/` directory contains DnCNN and FFDNet implementations intended for future controlled experiments. See the available command-line arguments:

```bash
python baselines/train_baseline.py --help
```

Baseline source code is not evidence that the corresponding experiments were completed. The reference results above are sourced from published experiments, not reproduced baseline runs on the present DWI dataset.

## Reproducibility and limitations

- The public repository contains architecture, training, loss, preparation and evaluation code, plus three qualitative image triplets.
- Original complete data inventory, split manifest, pretrained weights and training/evaluation logs are not publicly archived here.
- The original experiment's exact settings and correspondence between the historical weights and released implementation cannot be independently confirmed from the repository alone.
- Evaluation uses synthetic Rician corruption and a known noise-level scalar, rather than prospectively acquired low-SNR data or blind noise estimation.
- Slice-level partitioning does not establish subject-level or site-level generalization.
- Reconstruction metrics do not demonstrate ADC, FA, anatomical edge or clinical fidelity.
- The reported branch ablation does not establish an advantage for combined spatial-wavelet features. Repeated runs and component-specific ablations remain needed.
- In the released implementation, the wavelet loss terms are non-differentiable with respect to model outputs.
- No controlled external benchmark or clinical validation is claimed.

Future work includes subject- and site-independent evaluation, controlled baseline comparisons, component-level ablations with repeated runs, differentiable wavelet-domain loss evaluation, diffusion-parameter assessment and real low-SNR acquisition experiments.

## Citation and references

The manuscript is under revision; the citation below identifies the manuscript and does not imply conference acceptance or publication.

```bibtex
@unpublished{verma2027multirepresentation,
  author = {Verma, Prithviraj and Tripathi, Prasun Chandra
            and Dansena, Prabhat and Singh, Ashish Kumar},
  title  = {Multi-Representation {DWI} Denoising Using
            Image and Wavelet-Domain Features},
  note   = {Research manuscript under revision},
  year   = {2027}
}
```

Selected literature:

1. Magnotta et al. (2012). *Multicenter reliability of diffusion tensor imaging.* Brain Connectivity.
2. Coupé et al. (2008). *An optimized blockwise nonlocal means denoising filter for 3-D magnetic resonance images.* IEEE Transactions on Medical Imaging.
3. Wiest-Daesslé et al. (2008). *Rician noise removal by non-local means filtering for low signal-to-noise ratio MRI: Applications to DT-MRI.* [MICCAI](https://doi.org/10.1007/978-3-540-85990-1_21).
4. Liang et al. (2021). *SwinIR: Image restoration using Swin Transformer.* ICCV Workshops.
5. Zamir et al. (2022). *Restormer: Efficient Transformer for high-resolution image restoration.* CVPR.
6. Fadnavis et al. (2020). *Patch2Self: Denoising diffusion MRI with self-supervised learning.* [NeurIPS](https://proceedings.neurips.cc/paper/2020/hash/bc047286b224b7bfa73d4cb02de1238d-Abstract.html).
7. Pfaff et al. (2024). *Enhancing diffusion-weighted prostate MRI through self-supervised denoising and evaluation.* [Scientific Reports](https://doi.org/10.1038/s41598-024-75007-x).
8. Wu et al. (2016). *Global denoising for 3D MRI.* [BioMedical Engineering OnLine](https://doi.org/10.1186/s12938-016-0168-z).
9. Gurrola-Ramos et al. (2024). *MRI Rician noise reduction using recurrent convolutional neural networks.* [IEEE Access](https://doi.org/10.1109/ACCESS.2024.3446791).
10. Zhang et al. (2017). *Beyond a Gaussian denoiser: Residual learning of deep CNN for image denoising.* [IEEE Transactions on Image Processing](https://doi.org/10.1109/TIP.2017.2662206).
11. Zhang et al. (2018). *FFDNet: Toward a fast and flexible solution for CNN-based image denoising.* [IEEE Transactions on Image Processing](https://doi.org/10.1109/TIP.2018.2839891).

---

**Contact:** Prithviraj Verma ([Prithviraj.Verma.23co@iitram.ac.in](mailto:Prithviraj.Verma.23co@iitram.ac.in)).

*Research use only. All rights reserved pending publication.*
