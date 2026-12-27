# How the model on the page was made

Run these from this folder, in this order. Written for a Mac with Apple silicon. On other machines change `mps` to `cuda`.

**You need:** `tbx/TBX11K.zip` from [TBX11K](https://mmcheng.net/tb/), with its box files in `boxes/`. The [Shenzhen and Montgomery](https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/index.html) pictures in `nlm/`, the [Delhi](https://www.kaggle.com/datasets/vbookshelf/da-and-db-tb-chest-x-ray-datasets) set unpacked in `delhi/` and the [India survey](https://www.kaggle.com/datasets/mohdabdulrahman1/indian-tb-and-normal-x-rays) in `india/`. The two Kaggle datasets from the main README, unpacked as `kaggle_tb/` and `kaggle_pk/`. `ticr/TICR.tar.gz` from [TICR](https://www2.fc.unesp.br/~clayton.pereira/datasets/TICR/). [RAD-DINO](https://huggingface.co/microsoft/rad-dino) in `raddino/`, and the DenseNet weights from TorchXRayVision in `weights/`. Step 6 also wants a folder `other_pictures/` with any pictures that are not chest X-rays.

| Step | Script | What it does |
|---|---|---|
| 1 | `cache_pictures.py`, `index_tbx11k.py`, `index_outside.py`, `unpack_brazil.py` | Lists the X-rays and their labels |
| 2 | `prepare.py <name>`, once per source | Turns negatives the right way round, outlines the lungs and cuts each X-ray down to them. Then `overlap.py <names>` looks for test X-rays that are also in the training data |
| 3 | `rad.py`, `features.py <names>`, `first_fit.py` | Checks the graphics chip gives the same answers as the processor, then fits a first simple model on RAD-DINO’s features |
| 4 | `train_big.py 1200 6 a` | Tunes RAD-DINO on the doctors’ boxes in TBX11K |
| 5 | `lung_box.py`, `export.py`, `export_big.py cells-a-1200.pt` | Teaches the findings model to find the lungs, then makes the two browser models |
| 6 | `reference_scores.py`, `normal_ranges.py` | Finds the normal range of the 18 findings |
| 7 | `page_crops.py <names>`, `page_scores.py 0 1 <names>`, `page_scores.py join` | Scores every test X-ray the way the page does, with the file the page downloads |
| 8 | `outside.py cells-a-1200.pt`, `results.py web cells-a-1200` | Sets the cut-off, then measures each outside place once: AUC, accuracy, precision, recall, F1 and specificity |
| 9 | `marks.py out-cells-a-1200.npz`, `page_checks.py 0 1`, `page_checks.py report` | Compares the marks with the doctors’ boxes |
| 10 | `controls.py 0 1 Shenzhen,Montgomery,Delhi`, `controls.py join` | Repeats the test on blurred, darker, noisy and turned copies, and with the lungs hidden |
| 11 | `samples.py`, `make_page_data.py web`, `chart.py web` | Writes `docs/data.js` and the chart |

**To skip the training,** use the two files saved here: `cells-a-1200.pt` holds the changes made to RAD-DINO in step 4, and `box.pt` the lung finder from step 5.

**What was kept apart.** Only the training part of TBX11K taught the TB model. TBX11K validation and three sources in the Kaggle TB database picked the settings and the cut-off. Shenzhen, Montgomery, Delhi, Pakistan and Brazil did neither. They did play one part: a smaller model for the page was dropped after it scored worse on them. At that point only 576 of the X-rays from Shenzhen, Montgomery and Delhi had been used. The full sets and the India survey came later and changed nothing in the model or the cut-off. The Brazil and Pakistan scores date from before negatives were turned back.

**A trap worth knowing.** On this Mac’s graphics chip, half precision garbled the resizing of RAD-DINO’s position table, and the first model trained that way failed on the outside X-rays. `rad.py` now computes the table on the processor and checks the result.

`pool.py`, `cells.py` and `report.py` are shared helpers.
