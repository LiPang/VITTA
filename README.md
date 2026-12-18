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

[![VITTA framework](assets/framework.png)](assets/framework.png)

## Installation

```bash
git clone https://github.com/LiPang/VITTA.git
cd VITTA
conda create -n vitta python=3.11 -y
conda activate vitta
python -m pip install -r requirements.txt
```

## Examples

The [Pavia University](https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes), [Houston 2018](https://www.grss-ieee.org/community/technical-committees/2018-ieee-grss-data-fusion-contest/) and [Chikusei](https://naotoyokoya.com/Download) samples are included in [`data/`](data/).

```bash
export DATA_ROOT="$PWD/data"
export OUTPUT_ROOT="$PWD/results"

# Denoising · Pavia University
python main.py --config configs/denoising_paviau.yaml

# Missing-band completion · Houston 2018
python main.py --config configs/bandmiss_houston18.yaml

# Pansharpening · Chikusei
python main.py --config configs/pansharpening_chikusei.yaml
```

Each run saves `restoration.mat` and `metrics.json` under `results/`.

## Citation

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
