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

<img src="docs/results.png" alt="AUC in five places the model never trained on, new model against the first one on the page. Shenzhen, China: 0.98 against 0.71. Montgomery, US: 0.93 against 0.84. Delhi, India: 0.91 against 0.94. Pakistan: 0.90 against 0.96. Brazil: 0.88 against 0.81." width="85%">

</div>

**In short:** TB detectors often get worse when the hospital or the X-ray machine changes. The paper in this repo trains a DenseNet-121 with MixStyle to cope with that. The live page now runs a newer and larger model, tested on 4,656 X-rays from five places it never trained on. In Shenzhen its AUC is **0.977**, up from 0.706 for the first model on the page.

**[Try it in your browser](https://danielh325.github.io/tb/)**: open a chest X-ray and get a TB score, 18 other findings, outlines you can check and a draft note. The X-ray never leaves your device.

**Built with** Python · TensorFlow · PyTorch · RAD-DINO · DenseNet-121 · MixStyle · ONNX Runtime Web

## News

- **2026-12-26** · New model on the page, taught with doctors’ marks and tested in five outside places. The old Shenzhen headline is gone, see [the paper’s results](#the-papers-results).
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

### Outside tests

AUC is 1 when perfect and 0.5 when guessing, with its 95% range in brackets. None of these places was used in training or to set the cut-off.

| Place | X-rays (with TB) | AUC | TB found | Others cleared | AUC of the first model on the page |
|---|---|---|---|---|---|
| Shenzhen, China | 327 (167) | **0.977 (0.960–0.989)** | 97 of 100 | 80 of 100 | 0.706 |
| Montgomery, US | 73 (31) | **0.929 (0.844–0.988)** | 84 of 100 | 95 of 100 | 0.839 |
| Delhi, India | 176 (74) | **0.913 (0.868–0.953)** | 84 of 100 | 86 of 100 | 0.941 |
| Pakistan ¹ | 3,008 (2,494) | **0.905 (0.893–0.915)** | 79 of 100 | 89 of 100 | 0.962 |
| Brazil ¹ | 1,072 (633) | **0.880 (0.832–0.921)** | 76 of 100 | 97 of 100 | 0.806 |

¹ Weaker evidence. The sick and healthy X-rays there were made in different ways, so a model can score well without reading the lungs. In Brazil every healthy X-ray is at least 3,295 pixels wide and every TB X-ray at most 732. In Pakistan the TB X-rays look like scanned films and the healthy ones like one digital machine.

- **The model** is [RAD-DINO](https://huggingface.co/microsoft/rad-dino), tuned on 3,600 X-rays from [TBX11K](https://mmcheng.net/tb/) to mark the spots where doctors drew boxes around TB. It is shown only the area around the lungs. The scores above come from the 57 MB file the page downloads.
- **At the default cut-off,** in Shenzhen, Montgomery and Delhi together (576 X-rays), it finds 92 of 100 people with TB and clears 84 of 100 without. The first model found 35. WHO asks a triage test for [at least 90 and 70](https://pmc.ncbi.nlm.nih.gov/articles/PMC11046618), though that takes a study in patients, not a test on public data.
- **Not better everywhere.** The first model scored higher in Delhi and in Pakistan. In Pakistan it still reached 0.78 with the lungs hidden, so part of that score came from outside the lungs.
- **TB against other lung illness** is the harder question. In 1,000 X-rays from TBX11K kept out of training the AUC is 0.986, against 0.597 for the first model. These come from the same source as the training X-rays, so expect less elsewhere.
- **Not the full sets.** The TBX11K download gives labels for 400 of the 800 Shenzhen and Montgomery X-rays and for 176 from Delhi. Only those are used.
- **For scale,** [a September 2026 audit](https://arxiv.org/pdf/2609.21763) tested general chest X-ray models that were never taught TB. On the full Shenzhen set CheXficient got 0.950, MedSigLIP 0.907 and BioMedCLIP 0.813. On Montgomery they got 0.969, 0.976 and 0.890. A model trained on TBX11K fell to 0.629 on both of its outside sets. The X-rays differ from the ones here, so this is a rough guide.

### When the picture gets worse

The same X-rays, changed. AUC on up to 240 X-rays per place, measured before the model was packed for the page.

| Change | Shenzhen | Montgomery | Delhi |
|---|---|---|---|
| Unchanged | 0.97 | 0.92 | 0.92 |
| Blurred to 112 pixels | 0.94 | 0.86 | 0.88 |
| Darker | 0.97 | 0.92 | 0.92 |
| Brighter | 0.96 | 0.92 | 0.92 |
| Low contrast | 0.97 | 0.91 | 0.92 |
| Noise added | 0.95 | 0.86 | 0.91 |
| Turned 10 degrees | 0.96 | 0.90 | 0.91 |
| **Lungs hidden** | 0.49 | 0.54 | 0.56 |

With the lungs hidden the model is close to guessing, so it is not reading labels or film edges. Blur and noise cost the most.

### Do the marks match the doctors?

Doctors drew boxes around TB in 200 X-rays from TBX11K that were kept out of training.

| Where the strongest mark falls | Inside a doctor’s box |
|---|---|
| **Evidence** map on the page: how suspicious each spot looks | **95 of 100** |
| **Cover test** on the page: hide 25 spots in turn and score again (60 of the 200, where Evidence got 93) | 43 of 100 |
| Always the most usual spot for TB | 68 of 100 |
| First model on the page | 32 of 100 |
| A random point in the lungs | 21 of 100 |

The outlines cover 70% of the area the doctors marked. You can also hide the outlined area on the page and watch the score. In 105 TB X-rays from Shenzhen that lowered it by 34 points on average, and hiding the same shape on the other side by 6.

Trust the Evidence map for where the TB is. The cover test shows what moves the score, and when TB is in two places, hiding one leaves the other.

### The paper’s results

The paper reports accuracy in Pakistan rising from 71% to 78% with MixStyle and augmentation. It also reports 66% to 89% on a set it calls Shenzhen. That set needs checking: the saved notebook used 1,991 images for it, while the real Shenzhen set has 662. Until that is settled, please use the outside tests above.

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
| [Chest X-ray collection](https://www.kaggle.com/datasets/jtiptj/chest-xray-pneumoniacovid19tuberculosis) | External test 1, called Shenzhen in the paper |
| [TB Chest X-rays, Pakistan](https://www.kaggle.com/datasets/yasserhessein/tuberculosis-chest-x-rays-images) | External test 2 (514 normal, 2,494 TB) |

The model on the page used these as well. Its X-rays are not in this repo, and each set has to be downloaded from its authors.

| Dataset | Used for | Terms |
|---|---|---|
| [TBX11K](https://mmcheng.net/tb/) | Training (3,600), validation (1,800), and the labelled Shenzhen, Montgomery and Delhi X-rays | None stated |
| [TICR, Brazil](https://www2.fc.unesp.br/~clayton.pereira/datasets/TICR/) | Outside test (1,072) | Academic research only |
| [Pakistan](https://data.mendeley.com/datasets/8j2g3csprk/2), the same X-rays as above | Outside test (3,008) | CC BY 4.0 |

## Project structure

```
FII_NX3Intl_Eunchan_Hwang.ipynb   training, external tests and the demo
requirements.txt                  dependencies
docs/                             ChestRead, the page, its models and sample X-rays
tools/                            training, tests and export for the model on the page (see tools/README.md)
```

## Limitations

- **The saved notebook run is not the published run.** Its accuracy, its AUC and its Shenzhen image counts differ from the paper. Compare both before building on the accuracy gain.
- **Decision thresholds differ between tests in the notebook:** 0.9 for both models on Shenzhen, and 0.5 (baseline) against 0.3 (MixStyle) on Pakistan. Accuracy depends on that choice.
- **Public X-rays are not a clinic.** Sets like these hold more TB and clearer cases than a screening day would, and in Pakistan and Brazil the sick and healthy X-rays were made in different ways.
- **The page is for X-rays of people 15 and older, from the front.** Results for children were not measured separately. Expect misses and false alarms: one of the five sample cases on the page is a false alarm.
- Research code, not for clinical use.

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

MixStyle comes from [Zhou et al., ICLR 2021](https://arxiv.org/abs/2104.02008). The other findings on the page come from [TorchXRayVision](https://github.com/mlmed/torchxrayvision). The model on the page is a tuned [RAD-DINO](https://huggingface.co/microsoft/rad-dino) (Pérez-García et al.). Thanks to the authors of the public datasets above.

## License

[MIT](LICENSE) for the code. The datasets and sample X-rays belong to their own authors. `docs/vendor/` holds ONNX Runtime Web and dicomParser (both MIT), and `docs/models/findings.onnx` is from TorchXRayVision (Apache 2.0). `docs/models/tb.onnx` is tuned from RAD-DINO (MIT) on TBX11K, whose authors state no licence for the data.

---

<div align="center">

Questions or bugs? [Open an issue](https://github.com/danielh325/TB-CNN-model/issues). If this helped you, a star helps others find it.

**[Eunchan Hwang](https://eunchan.dev)** · BME + CS at Duke<br>
[GitHub](https://github.com/danielh325) · [LinkedIn](https://www.linkedin.com/in/eunchan-hwang) · [Google Scholar](https://scholar.google.com/citations?user=YrZVmdQAAAAJ) · [Email](mailto:eunchan.hwang@duke.edu)

</div>
