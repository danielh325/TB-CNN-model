<div align="center">

# Domain Generalization of Tuberculosis Detection in Chest X-Rays through MixStyle and Multi-Layer Augmentation

**Training a TB detector to rely less on the look of one hospital’s X-rays**

[Eunchan Hwang](https://eunchan.dev), Duke University · 1st International Online Conference on Diagnostics 2026 (MDPI)

<a href="https://danielh325.github.io/tb/"><img alt="Live site: ChestRead" src="https://img.shields.io/badge/Live%20site-ChestRead-161719?style=flat-square"></a>
<a href="https://sciforum.net/paper/33925"><img alt="Paper: Sciforum" src="https://img.shields.io/badge/Paper-Sciforum-0B4F8A?style=flat-square"></a>
<a href="https://doi.org/10.2139/ssrn.5644210"><img alt="Preprint: SSRN 5644210" src="https://img.shields.io/badge/Preprint-SSRN%205644210-B31B1B?style=flat-square"></a>
<a href="https://colab.research.google.com/github/danielh325/TB-CNN-model/blob/main/FII_NX3Intl_Eunchan_Hwang.ipynb"><img alt="Colab: Open notebook" src="https://img.shields.io/badge/Colab-Open%20notebook-F9AB00?style=flat-square"></a>
<a href="https://github.com/danielh325/TB-CNN-model/releases/tag/v1.0.0"><img alt="Code: v1.0.0" src="https://img.shields.io/badge/Code-v1.0.0-2E7D32?style=flat-square"></a>
<a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-6A1B9A?style=flat-square"></a>

<img src="docs/results.png" alt="Accuracy at two unseen hospitals. Shenzhen: 66% baseline, 89% with MixStyle and augmentation. Pakistan: 71% and 78%." width="85%">

</div>

**In short:** TB detectors often get worse when the hospital or X-ray machine changes. This project trains a DenseNet-121 with MixStyle and image augmentation, and external accuracy rose **from 66% to 89%** at one site and **from 71% to 78%** at another. It needs no extra labels.

**[Try it in your browser](https://danielh325.github.io/tb/)**: open a chest X-ray and get a TB score, 18 other findings, outlines you can check and a draft note. The X-ray never leaves your device.

**Built with** Python · TensorFlow · DenseNet-121 · MixStyle · Gradio

## News

- **2026-12-25** · Code release v1.0.0.
- **2026-09-18** · Published on Sciforum for the 1st International Online Conference on Diagnostics.
- **Follow-up:** [our MICCAI 2026 workshop paper](https://github.com/danielh325/eunchan_tb) continues this work with a chest X-ray foundation model.

## What is released

- [x] One notebook with training, external testing and a small Gradio demo
- [x] Dataset downloads inside the notebook
- [x] [ChestRead](https://danielh325.github.io/tb/), a chest X-ray reader that runs in the browser (`docs/`, tested with `node --test docs/`)
- [x] Weights of the model on that page, as ONNX (`docs/models/tb.onnx`)
- [ ] Weights of the models in the paper

## Results

External accuracy, as published in the paper:

| Unseen site | Baseline | With MixStyle + augmentation |
|---|---|---|
| Shenzhen | 66% | **89%** |
| Pakistan | 71% | **78%** |

### The model on the live page

The page uses a newer model, trained with the scripts in `tools/`. It keeps the DenseNet-121 and MixStyle design, starts from chest X-ray weights, and learns with lungs pasted onto other backgrounds so it cannot lean on labels and film edges. Evidence outside the lungs was penalised.

| Test on 3,008 X-rays from Pakistan, never used in training | Result |
|---|---|
| ROC-AUC | 0.961 (95% range 0.954–0.968) |
| At the default cut-off | Finds 90 of 100 with TB, wrongly flags 11 of 100 without |
| ROC-AUC when it sees only the lungs | 0.925 |
| ROC-AUC with the lungs hidden | 0.781 (0.5 would mean it reads only the lungs) |
| Strongest evidence falls on the lungs | More than 99 of 100 TB X-rays |

These numbers cannot be compared with the table above. The cut-off was picked on the same Pakistan X-rays, and the last three rows use a sample of 499.

### Checking where it looked

Grad-CAM turned out to be no better than chance on this model. Each method picked a tenth of the picture, that part was painted grey, and the X-ray was scored again (32 TB X-rays from Pakistan, average score 90). A larger fall means the map found what mattered.

| Map | Score falls by |
|---|---|
| **Cover test** (on the page): hide 49 spots in turn and score each time. This table favours it, since both paint grey | **38** |
| **Evidence** (on the page): the exact share of each spot in the score, as in [HiResCAM](https://arxiv.org/abs/2011.08891) | **31** |
| LayerCAM | 26 |
| Integrated gradients | 25 |
| Grad-CAM++ | 24 |
| RISE | 19 |
| Random part of the lungs | 14 |
| Grad-CAM | 13 |

On the page you can also cover the outlined area, drag the cover around and watch the score change. In 100 TB X-rays, covering the outline lowered the score by 20 on average, and the same shape on the other side by 11. None of the maps has been compared with a radiologist’s marks.

## Method

1. **Backbone:** DenseNet-121, pretrained on ImageNet.
2. **MixStyle (p = 0.5, α = 0.3):** mixes channel-wise mean and variance between images after the backbone, during training only.
3. **Augmentation:** horizontal flip, small rotations, zoom, shift, brightness and contrast.
4. **Training:** train the head with the backbone frozen, then unfreeze at a lower learning rate. Class-weighted loss, with a higher penalty for missed TB.

## Getting started

The quickest way is [Google Colab](https://colab.research.google.com/github/danielh325/TB-CNN-model/blob/main/FII_NX3Intl_Eunchan_Hwang.ipynb) with a T4 GPU. To run it locally:

```bash
git clone https://github.com/danielh325/TB-CNN-model.git
cd TB-CNN-model
pip install -r requirements.txt
jupyter notebook FII_NX3Intl_Eunchan_Hwang.ipynb
```

Some cells use Kaggle paths (`/kaggle/input`, `/kaggle/working`). Change those to your own folders outside Kaggle.

## Data

The notebook downloads these with `kagglehub`. Please follow each dataset's terms.

| Dataset | Used for |
|---|---|
| [TB Chest X-ray Database](https://www.kaggle.com/datasets/tawsifurrahman/tuberculosis-tb-chest-xray-dataset) | Training and internal test (3,500 normal, 700 TB) |
| [Chest X-ray collection with Shenzhen TB images](https://www.kaggle.com/datasets/jtiptj/chest-xray-pneumoniacovid19tuberculosis) | External test 1 |
| [TB Chest X-rays, Pakistan](https://www.kaggle.com/datasets/yasserhessein/tuberculosis-chest-x-rays-images) | External test 2 (514 normal, 2,494 TB) |

## Project structure

```
FII_NX3Intl_Eunchan_Hwang.ipynb   training, external tests and the demo
requirements.txt                  dependencies
docs/                             ChestRead, the page, its models and sample X-rays
tools/                            training, checks and export for the model on the page (see tools/README.md)
```

## Limitations

- **The saved notebook run is not the published run.** Its accuracy, its AUC and its Shenzhen image counts differ from the paper. Compare both before building on the accuracy gain.
- **Decision thresholds differ between tests in the notebook:** 0.9 for both models on Shenzhen, and 0.5 (baseline) against 0.3 (MixStyle) on Pakistan. Accuracy depends on that choice.
- **The page compares TB with healthy lungs only.** Other lung diseases can also raise its score, and that has not been measured. Sick and healthy X-rays in these datasets were also taken in different ways, which makes any score look better than it would in a clinic.
- Two external sites. Research code, not for clinical use.

## Citation

```bibtex
@inproceedings{hwang2026mixstyle,
  author       = {Hwang, Eunchan},
  title        = {Domain Generalization of Tuberculosis Detection in Chest X-Rays through MixStyle and Multi-Layer Augmentation},
  booktitle    = {Proceedings of the 1st International Online Conference on Diagnostics},
  year         = {2026},
  month        = sep,
  organization = {MDPI},
  address      = {Basel, Switzerland},
  url          = {https://sciforum.net/paper/33925}
}
```

MixStyle comes from [Zhou et al., ICLR 2021](https://arxiv.org/abs/2104.02008). The other findings on the page come from [TorchXRayVision](https://github.com/mlmed/torchxrayvision). Thanks to the authors of the public datasets above.

## License

[MIT](LICENSE) for the code. The datasets and sample X-rays belong to their own authors. `docs/vendor/` holds ONNX Runtime Web and dicomParser (both MIT), and `docs/models/findings.onnx` is from TorchXRayVision (Apache 2.0).

---

<div align="center">

Questions or bugs? [Open an issue](https://github.com/danielh325/TB-CNN-model/issues). If this helped you, a star helps others find it.

**[Eunchan Hwang](https://eunchan.dev)** · BME + CS at Duke<br>
[GitHub](https://github.com/danielh325) · [LinkedIn](https://www.linkedin.com/in/eunchan-hwang) · [Google Scholar](https://scholar.google.com/citations?user=YrZVmdQAAAAJ) · [Email](mailto:eunchan.hwang@duke.edu)

</div>
