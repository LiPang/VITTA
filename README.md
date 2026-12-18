<h1 align="center">
  <img src="assets/vitta.svg" width="224" alt="VITTA">
</h1>

<p align="center">
  <strong>Self-Supervised Variational Diffusion with Temporal Tucker Modeling<br>
  for Hyperspectral Image Restoration</strong>
</p>

<p align="center">
  Li Pang &nbsp;·&nbsp; Suyuan Liu &nbsp;·&nbsp; Deyu Meng &nbsp;·&nbsp; Xiangyong Cao<br>
  <em>Xi'an Jiaotong University</em>
</p>

<p align="center">
  <strong>ICLR 2027</strong> &nbsp; | &nbsp;
  <a href="https://openreview.net/forum?id=EjgiqKhfDt">OpenReview</a> ·
  <a href="https://openreview.net/pdf?id=EjgiqKhfDt">Paper (PDF)</a> ·
  <a href="#citation">BibTeX</a>
</p>

<p align="center">
  <a href="#results">Results</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#data">Data</a> ·
  <a href="#run">Run</a> ·
  <a href="#outputs">Outputs</a>
</p>

**VITTA** is a self-supervised method for hyperspectral image denoising,
missing-band completion and blind noisy pansharpening. It fits each scene
directly from the available measurements, without a clean reference or a pretrained checkpoint.

[![VITTA reverse diffusion loop with variational noise estimation, a temporal Tucker prior and reliability-guided sampling](assets/framework.png)](assets/framework.png)

*Figure 2. VITTA estimates measurement reliability and uses a temporal Tucker
model to share spatial and spectral information across reverse diffusion steps.*

## Results

Each example reproduces one entry from Tables 1–3. Click a dataset to view its YAML configuration.

| Task | Dataset | Steps | PSNR ↑ (dB) | SSIM ↑ | SAM ↓ (rad) |
|:---|:---|---:|---:|---:|---:|
| Denoising | [Pavia University](configs/denoising_paviau.yaml) | 1,000 | 31.517 | 0.8871 | 0.1062 |
| Missing-band completion | [Houston 2018](configs/bandmiss_houston18.yaml) | 1,000 | 33.558 | 0.8587 | 0.1375 |
| Pansharpening | [Chikusei](configs/pansharpening_chikusei.yaml) | 581 | 29.139 | 0.8080 | 0.1193 |

[![Visual comparisons from Figure 3. Rows show Pavia University band 90, Houston 2018 band 28 and Chikusei band 84.](assets/comparisons.png)](assets/comparisons.png)

*Figure 3. The red boxes mark the regions shown in the insets. “Ours” denotes VITTA.*

## Installation

Tested on Linux with Python 3.11, PyTorch 2.5.1, CUDA 12.1 and one RTX 4090 per run.
Run these commands from the repository root.

```bash
conda create -n vitta python=3.11 -y
conda activate vitta
python -m pip install -r requirements.txt
```

## Data

**Source scenes** &nbsp; [Pavia University](https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes) · [Houston 2018](https://www.grss-ieee.org/community/technical-committees/2018-ieee-grss-data-fusion-contest/) ([MAT version](https://github.com/YuxiangZhang-BIT/Data-CSHSI)) · [Chikusei](https://naotoyokoya.com/Download)

The three examples use the preprocessed MAT files bundled under `data/`.

```text
data/
├── PaviaU/mixture_v4/paviau_256.mat
├── Houston/bandmiss_mixture_v4/houston18_128.mat
└── Chikusei/pansharpening_mixture_v4/chikusei_256.mat
```

Use **bands × height × width** for HSI cubes. Preserve the scale of the degraded
observations generated from clean images in [0, 1]. The loader does not support MATLAB v7.3.

| Dataset | Required variables | Optional reference |
|:---|:---|:---|
| Pavia University | `inputs` (103 × 256 × 256) | `gt` |
| Houston 2018 | `inputs` (48 × 128 × 128) and either `bandmiss_mask` or `bandmiss_indices` | `gt` |
| Chikusei | `N_LRHS` (128 × 64 × 64), `I_PAN` (256 × 256), `ratio` = 4 | `I_GT` (128 × 256 × 256) |

For **Houston 2018**, use a length-48 mask (1 = missing) or a bandwise constant
mask cube. Indices are zero-based. If both variables are present, they must agree.
For **Chikusei**, VITTA estimates the PAN spectral response from the observations.

## Run

Set both paths in your shell, then choose one of the three examples.
The configurations follow Appendix K, Tables 6–7, with restoration seed `3407`.

```bash
export DATA_ROOT="$PWD/data"
export OUTPUT_ROOT="$PWD/results"
```

### Denoising · Pavia University

```bash
python main.py --config configs/denoising_paviau.yaml
```

### Missing-band completion · Houston 2018

```bash
python main.py --config configs/bandmiss_houston18.yaml
```

### Pansharpening · Chikusei

```bash
python main.py --config configs/pansharpening_chikusei.yaml
```

## Outputs

Each configuration defines an `output_dir` under `OUTPUT_ROOT`.

| File | Contents |
|:---|:---|
| `restoration.mat` | Restored HSI in `output` (C × H × W) and `x_recon` (H × W × C) |
| `metrics.json` | Run settings, timings, diagnostics and available reference scores |
| `*.log` | Run log and final evaluation summary |

**Reference images are optional.** The program saves the reconstruction before
reading the reference. It scores the final cube once, averaging PSNR and SSIM
over bands and SAM over pixels. Append `--skip_gt_metrics` to any command to
skip reference loading and evaluation entirely.

## Citation

If you use VITTA in your research, please cite our paper.

```bibtex
@inproceedings{pang2027vitta,
  title     = {Self-Supervised Variational Diffusion with Temporal {Tucker} Modeling
               for Hyperspectral Image Restoration},
  author    = {Pang, Li and Liu, Suyuan and Meng, Deyu and Cao, Xiangyong},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=EjgiqKhfDt}
}
```
