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

<img src="docs/results.png" alt="AUC in five places the model never trained on, new model against the first one on the page. Shenzhen, China: 0.97 against 0.70. Montgomery, US: 0.93 against 0.85. Delhi, India: 0.89 against 0.93. Pakistan: 0.90 against 0.96. Brazil: 0.88 against 0.81." width="85%">

</div>

**In short:** TB detectors often get worse when the hospital or the X-ray machine changes. The paper in this repo trains a DenseNet-121 with MixStyle to cope with that. The live page now runs a newer and larger model, tested on 5,158 X-rays from five places it never trained on. On the full Shenzhen set its AUC is **0.965**, up from 0.696 for the first model on the page.

**[Try it in your browser](https://danielh325.github.io/tb/)**: open a chest X-ray and get a TB score, 18 other findings, outlines you can check and a draft note. The X-ray never leaves your device.

**Built with** Python · TensorFlow · PyTorch · RAD-DINO · DenseNet-121 · MixStyle · ONNX Runtime Web

## News

- **2026-12-26** · Tested again on the full Shenzhen, Montgomery and Delhi sets, and on 3,000 X-rays from India’s national TB survey. Every test now shows accuracy, precision, recall and F1. The full sets are a little harder: Shenzhen’s AUC went from 0.977 to 0.965. The page now also turns X-rays saved as negatives the right way round.
- **2026-12-26** · Fixed a bug that came with the new model. For a few hours the page gave wrong scores for pictures over 1,280 pixels. The test results were scored separately and were not affected.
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

None of these places was used in training or to set the cut-off.

| Place | X-rays (with TB) | AUC (95% range) | Accuracy | Precision | Recall | F1 | Specificity |
|---|---|---|---|---|---|---|---|
| Shenzhen, China | 662 (336) | **0.965 (0.951–0.977)** | 0.851 | 0.797 | 0.946 | 0.865 | 0.751 |
| Montgomery, US | 138 (58) | **0.927 (0.869–0.973)** | 0.899 | 0.940 | 0.810 | 0.870 | 0.963 |
| Delhi, India | 278 (125) | **0.894 (0.851–0.931)** | 0.856 | 0.846 | 0.832 | 0.839 | 0.876 |
| Pakistan ¹ | 3,008 (2,494) | **0.905 (0.893–0.915)** | 0.809 | 0.973 | 0.792 | 0.873 | 0.893 |
| Brazil ¹ | 1,072 (633) | **0.880 (0.832–0.921)** | 0.849 | 0.978 | 0.761 | 0.856 | 0.975 |

**How to read it.** AUC is 1 when perfect and 0.5 when guessing. The other columns use one cut-off for every place, set on other X-rays. Accuracy is the share it gets right. Precision is the share of its alarms that are TB. Recall is the share of TB it finds. F1 combines precision and recall. Specificity is the share of X-rays without TB that it clears.

¹ Weaker evidence. The sick and healthy X-rays there were made in different ways, so a model can score well without reading the lungs. In Brazil every healthy X-ray is at least 3,295 pixels wide and every TB X-ray at most 732. In Pakistan the TB X-rays look like scanned films and the healthy ones like one digital machine. So many of the Pakistan X-rays have TB that calling all of them TB would give an accuracy of 0.83 and an F1 of 0.91. AUC is the fairer number there.

- **The model** is [RAD-DINO](https://huggingface.co/microsoft/rad-dino), tuned on 3,600 X-rays from [TBX11K](https://mmcheng.net/tb/) to mark the spots where doctors drew boxes around TB. It is shown only the area around the lungs. The scores come from the 57 MB file the page downloads.
- **Shenzhen, Montgomery and Delhi together** (1,078 X-rays): AUC 0.935, accuracy 0.858, precision 0.820, recall 0.904, F1 0.860. That means it finds 90 of 100 people with TB and clears 82 of 100 without. The page rounds scores to whole numbers, so it shows 91 found and 19 wrongly flagged. WHO asks a triage test for [at least 90 and 70](https://pmc.ncbi.nlm.nih.gov/articles/PMC11046618), though that takes a study in patients, not a test on public data.
- **No copies found.** Every X-ray from Shenzhen, Montgomery, Delhi, Pakistan and the India survey was compared with the 5,400 TBX11K X-rays used for training and validation. None was a copy. The check finds 138 of 150 made-up copies, so a few could still slip through. Brazil was not checked.
- **For scale,** [a September 2026 audit](https://arxiv.org/pdf/2609.21763) tested general chest X-ray models that were never taught TB, on the same two full sets. In Shenzhen CheXficient got an AUC of 0.950, MedSigLIP 0.907 and BioMedCLIP 0.813, against 0.965 here. In Montgomery they got 0.969, 0.976 and 0.890, against 0.927 here.

### TB or another lung illness

This is the harder question. These 1,800 X-rays were kept out of training but come from the same source as the training X-rays, so expect less elsewhere. Both rows share the same 200 with TB.

| Test | X-rays (with TB) | AUC (95% range) | Accuracy | Precision | Recall | F1 | Specificity |
|---|---|---|---|---|---|---|---|
| TBX11K, TB or healthy | 1,000 (200) | 0.994 (0.986–0.999) | 0.981 | 0.937 | 0.970 | 0.953 | 0.984 |
| TBX11K, TB or other illness | 1,000 (200) | 0.986 (0.977–0.993) | 0.916 | 0.713 | 0.970 | 0.822 | 0.902 |

### India’s national TB survey

The [IN-CXR](https://nirt.res.in/incxr) X-rays are marked only normal or abnormal. Abnormal can be anything, such as a large heart, and the marks do not say who had TB. So this is a check on new machines and people, not a TB test. It uses 1,500 of each, picked at random from [a copy on Kaggle](https://www.kaggle.com/datasets/mohdabdulrahman1/indian-tb-and-normal-x-rays).

| Counting “abnormal” as TB | AUC (95% range) | Accuracy | Precision | Recall | F1 | Specificity |
|---|---|---|---|---|---|---|
| New model | 0.624 (0.605–0.644) | 0.582 | 0.856 | 0.197 | 0.321 | 0.967 |
| First model on the page | 0.679 (0.659–0.698) | 0.537 | 0.930 | 0.079 | 0.146 | 0.994 |

- It flags 20 of 100 abnormal X-rays and 3 of 100 normal ones. False alarms stay rare. How much TB it misses there cannot be told from these marks.
- About nine in ten of these files are saved as negatives, with bright lungs and dark bones. They were turned back before scoring, and the page now does the same for any X-ray you open. None of the X-rays from Shenzhen, Montgomery or Delhi are affected.

### Other models on the same X-rays

| Model | Place | AUC (95% range) | Accuracy | Precision | Recall | F1 | Specificity |
|---|---|---|---|---|---|---|---|
| Our [MICCAI 2026 model](https://github.com/danielh325/eunchan_tb) | Shenzhen, China | 0.961 (0.945–0.973) | 0.896 | 0.903 | 0.890 | 0.897 | 0.902 |
| Our [MICCAI 2026 model](https://github.com/danielh325/eunchan_tb) | Montgomery, US | 0.974 (0.943–0.994) | 0.906 | 0.826 | 0.983 | 0.898 | 0.850 |
| First model on the page | Shenzhen, China | 0.696 (0.657–0.734) | 0.579 | 0.861 | 0.202 | 0.328 | 0.966 |
| First model on the page | Montgomery, US | 0.854 (0.782–0.916) | 0.659 | 0.923 | 0.207 | 0.338 | 0.988 |
| First model on the page | Delhi, India | 0.926 (0.889–0.955) | 0.856 | 0.929 | 0.736 | 0.821 | 0.954 |
| First model on the page | Pakistan ¹ | 0.962 (0.955–0.968) | 0.896 | 0.977 | 0.896 | 0.934 | 0.897 |
| First model on the page | Brazil ¹ | 0.806 (0.760–0.850) | 0.729 | 0.726 | 0.867 | 0.790 | 0.528 |

- **Our MICCAI model is ahead in Montgomery, and on accuracy and F1 in Shenzhen.** The page’s model has the slightly higher AUC in Shenzhen and finds more of the TB there, at the price of more false alarms. The two were trained on different X-rays.
- **The first model scored higher in Delhi and in Pakistan** on AUC. In Pakistan it still reached 0.78 with the lungs hidden, so part of that score came from outside the lungs.

### When the picture gets worse

The same X-rays, changed. Up to 240 per place, about half with TB. The first three columns are AUC, the rest are for all of them together.

| Change | Shenzhen | Montgomery | Delhi | Accuracy | Precision | Recall | F1 | Specificity |
|---|---|---|---|---|---|---|---|---|
| Unchanged | 0.96 | 0.93 | 0.89 | 0.86 | 0.84 | 0.88 | 0.86 | 0.84 |
| Blurred to 112 pixels | 0.93 | 0.87 | 0.84 | 0.78 | 0.73 | 0.85 | 0.79 | 0.71 |
| Darker | 0.97 | 0.93 | 0.89 | 0.84 | 0.80 | 0.88 | 0.84 | 0.79 |
| Brighter | 0.94 | 0.93 | 0.89 | 0.86 | 0.85 | 0.86 | 0.85 | 0.86 |
| Low contrast | 0.96 | 0.92 | 0.89 | 0.85 | 0.83 | 0.86 | 0.84 | 0.83 |
| Noise added | 0.94 | 0.84 | 0.89 | 0.79 | 0.73 | 0.89 | 0.80 | 0.70 |
| Turned 10 degrees | 0.96 | 0.92 | 0.88 | 0.86 | 0.85 | 0.85 | 0.85 | 0.86 |
| **Lungs hidden** | 0.43 | 0.43 | 0.63 | 0.50 | 0.47 | 0.35 | 0.40 | 0.64 |

- **Blur and noise cost the most,** mainly as false alarms. Specificity drops from 0.84 to about 0.70, while recall hardly moves. Brightness, contrast and a small turn change little.
- **With the lungs hidden it does little better than guessing** overall, so most of the score comes from the lungs. In Delhi it still gets 0.63, so something outside them helps a little there.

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
| [TBX11K](https://mmcheng.net/tb/) | Training (3,600) and validation (1,800) | None stated |
| [Shenzhen and Montgomery](https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/index.html), US National Library of Medicine | Outside test (662 and 138) | Credit and [two](https://doi.org/10.1109/TMI.2013.2284099) [papers](https://doi.org/10.1109/TMI.2013.2290491) to cite, no passing on |
| [Delhi, sets A and B](https://www.kaggle.com/datasets/vbookshelf/da-and-db-tb-chest-x-ray-datasets), a copy on Kaggle | Outside test (278) | None stated |
| [India’s survey](https://www.kaggle.com/datasets/mohdabdulrahman1/indian-tb-and-normal-x-rays), a copy on Kaggle | Outside check (3,000) | None stated |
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
