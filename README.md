<div align="center">

# Domain Generalization of Tuberculosis Detection in Chest X-Rays through MixStyle and Multi-Layer Augmentation

<a href="https://eunchan.dev"><b>Eunchan Hwang</b></a><br>
Duke University

**1st International Online Conference on Diagnostics, 2026 · MDPI**

<a href="https://sciforum.net/paper/33925"><img alt="Paper: Sciforum" src="https://img.shields.io/badge/Paper-Sciforum-0B4F8A?style=flat-square"></a>
<a href="https://doi.org/10.2139/ssrn.5644210"><img alt="Preprint: SSRN 5644210" src="https://img.shields.io/badge/Preprint-SSRN%205644210-B31B1B?style=flat-square"></a>
<a href="https://colab.research.google.com/github/danielh325/TB-CNN-model/blob/main/FII_NX3Intl_Eunchan_Hwang.ipynb"><img alt="Colab: Open notebook" src="https://img.shields.io/badge/Colab-Open%20notebook-F9AB00?style=flat-square&logo=googlecolab&logoColor=white"></a>
<a href="https://github.com/danielh325/TB-CNN-model/releases/tag/v1.0.0"><img alt="Code: v1.0.0" src="https://img.shields.io/badge/Code-v1.0.0-2E7D32?style=flat-square&logo=github&logoColor=white"></a>

</div>

**In short:** TB detectors often get worse when the hospital or X-ray machine changes. This project trains a DenseNet-121 with MixStyle and image augmentation so it relies less on the look of one site's images. It needs no extra labels.

```mermaid
flowchart LR
  A[Chest X-ray<br/>224 × 224] --> B[Augmentation<br/>flip, rotate, zoom, contrast]
  B --> C[DenseNet-121<br/>ImageNet weights]
  C --> D[MixStyle<br/>mixes image style<br/>training only]
  D --> E[Average + max pooling<br/>Dense 256]
  E --> F[TB or normal]
```

## News

- **2026-12-25** · Code release v1.0.0.
- **2026-09-18** · Published on Sciforum for the 1st International Online Conference on Diagnostics.
- **Follow-up:** [our MICCAI 2026 workshop paper](https://github.com/danielh325/eunchan_tb) continues this work with a chest X-ray foundation model.

## What is released

- [x] One notebook with training, external testing and a small Gradio demo
- [x] Dataset downloads inside the notebook
- [ ] Trained weights (not in this release)

## Results

External accuracy, as published in the paper:

| Unseen site | Baseline | With MixStyle + augmentation |
|---|---|---|
| Shenzhen | 66% | **89%** |
| Pakistan | 71% | **78%** |

## Method

- **Backbone:** DenseNet-121, pretrained on ImageNet.
- **MixStyle (p = 0.5, α = 0.3):** mixes channel-wise mean and variance between images after the backbone, during training only.
- **Augmentation:** horizontal flip, small rotations, zoom, shift, brightness and contrast.
- **Training:** train the head with the backbone frozen, then unfreeze at a lower learning rate. Class-weighted loss, with a higher penalty for missed TB.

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

## Limitations

- **The saved notebook run is not the published run.** Its accuracy, its AUC and its Shenzhen image counts differ from the paper. Compare both before building on the accuracy gain.
- **Decision thresholds differ between tests in the notebook:** 0.9 for both models on Shenzhen, and 0.5 (baseline) against 0.3 (MixStyle) on Pakistan. Accuracy depends on that choice.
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

## Acknowledgements

MixStyle comes from [Zhou et al., ICLR 2021](https://arxiv.org/abs/2104.02008). Thanks to the authors of the public datasets above.

## License

No license has been chosen for this code yet, so please ask before reusing it.

## Contact

Questions and bug reports are welcome in [Issues](https://github.com/danielh325/TB-CNN-model/issues), or email [eunchan.hwang@duke.edu](mailto:eunchan.hwang@duke.edu). If this work helps yours, a star helps other people find it.

---

<div align="center">

**Eunchan (Daniel) Hwang** · BME + CS at Duke

[Portfolio](https://eunchan.dev) · [GitHub](https://github.com/danielh325) · [LinkedIn](https://www.linkedin.com/in/eunchan-hwang) · [Google Scholar](https://scholar.google.com/citations?user=YrZVmdQAAAAJ) · [Email](mailto:eunchan.hwang@duke.edu)

</div>
