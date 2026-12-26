# How the model on the page was made

Run these from this folder, in this order. They expect the two Kaggle datasets from the main README unpacked here (`kaggle_tb/`, `kaggle_pk/`) and the DenseNet weights from TorchXRayVision in `weights/`. Step 5 also wants a folder `other_pictures/` with any pictures that are not chest X-rays. Written for a Mac with Apple silicon. On other machines change `mps` to `cuda`.

| Step | Script | What it does |
|---|---|---|
| 1 | `cache_pictures.py` | Shrinks every X-ray to 224 × 224 |
| 2 | `outline_lungs.py` | Outlines the lungs, needed for training and for the checks |
| 3 | `train.py chest 1 6` | Trains the TB model |
| 4 | `export.py findings`, `export.py tb chest` | Makes the two browser models |
| 5 | `reference_scores.py`, `normal_ranges.py` | Finds the normal range of the 18 findings |
| 6 | `results.py chest` | Tests on Pakistan and sets the 0 to 100 score |
| 7 | `make_page_data.py` | Writes `docs/data.js` and the sample cases |

Checks on the maps, after step 6:

| Script | Question |
|---|---|
| `check_lungs.py chest` | Does the model read the lungs? |
| `compare_maps.py chest 32`, then `compare_table.py chest 32` | Which of seven maps finds what matters to the score? |
| `cover_test.py chest 100` | How far does the score fall when the outlined area is covered? |
| `covers.py chest 40`, `healthy_swap.py chest 40` | Does the answer depend on what the cover looks like? |
