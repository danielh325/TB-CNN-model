<div align="center">

# Domain Generalization for TB Screening

**Helping a chest X-ray model hold up at hospitals it was not trained on**

<img alt="Python" src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white">
<img alt="TensorFlow" src="https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white">
<img alt="Jupyter" src="https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white">

[Paper](https://sciforum.net/paper/33925) · [Follow-up work](https://github.com/danielh325/eunchan_tb) · [Portfolio](https://danielh325.github.io/eunchan/)

</div>

## Overview

Computer-aided TB detection often gets worse when the hospital or X-ray machine changes. This project trains a DenseNet-121 with **MixStyle** and multi-level augmentation, so it relies less on the look of one site's images. It needs no extra labels or data.

TB caused about 10.8 million infections and 1.25 million deaths in 2023, and many cases in low-resource settings go undetected.

## Highlights

- **Shenzhen accuracy rose from 66% to 89%** on images from an unseen hospital.
- **Pakistan accuracy rose from 71% to 78%** on a second unseen site.

## Results

External accuracy, as published in the paper:

| Unseen site | Images (normal / TB) | Baseline | With MixStyle + augmentation |
|---|---|---|---|
| Shenzhen | 234 / 41 | 66% | **89%** |
| Pakistan | 514 / 2,494 | 71% | **78%** |

On Shenzhen the gain came from fewer false positives (TB precision 0.31 → 0.60, recall 1.00 → 0.95). On Pakistan it came from more true positives (TB recall 0.71 → 0.79).

## How it works

- **Backbone:** DenseNet-121, pretrained on ImageNet.
- **Head:** GAP + GMP → concat → BN → Dropout → Dense(256) → BN → Dropout → Dense(1, sigmoid).
- **MixStyle (p = 0.5, α = 0.3):** mixes channel-wise mean and variance across samples after the backbone, during training only.
- **Augmentation:** horizontal flip, ±3° rotation, ±5–10% zoom and shift, ±10–15% brightness and contrast.
- **Training (20 epochs):** freeze the backbone and train the head, then unfreeze at a lower learning rate. Adam, ReduceLROnPlateau, EarlyStopping and ModelCheckpoint.
- **Class imbalance:** class-weighted BCE with a higher penalty for missed TB.
- **Data:** about 3,500 normal and 700 TB images for train, validation and test, resized to 224×224 with ImageNet normalization.

## Tech stack

Python · TensorFlow/Keras · scikit-learn · Jupyter

## Getting started

```bash
git clone https://github.com/danielh325/TB-CNN-model.git
cd TB-CNN-model
jupyter notebook FII_NX3Intl_Eunchan_Hwang.ipynb
```

The datasets are not included. Download them separately and update the paths in the notebook.

## Project structure

```
FII_NX3Intl_Eunchan_Hwang.ipynb   training, external validation and single-image inference
CITATION.cff                      how to cite this work
```

## Limitations

- The outputs saved in the notebook come from separate runs, so they do not match the published numbers exactly.
- Results cover two external sites. Research code, not for clinical use.

---

<div align="center">

**Eunchan (Daniel) Hwang** · BME + CS at Duke

[Portfolio](https://danielh325.github.io/eunchan/) · [GitHub](https://github.com/danielh325) · [LinkedIn](https://www.linkedin.com/in/eunchan-hwang) · [Google Scholar](https://scholar.google.com/citations?user=YrZVmdQAAAAJ) · [Email](mailto:eunchan.hwang@duke.edu)

</div>
