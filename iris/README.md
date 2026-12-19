# Iris recognition

Compares two eye images with the Daugman method:
localisation → unwrapping → Gabor iris code → Hamming distance with rotation.

## Files

| File | Content |
|---|---|
| `iris.py` | All the functions, one per step |
| `main.py` | Compares two images and saves the figures |
| `evaluate.py` | Runs the system on the whole MMU database: distance distributions, EER |
| `run.sh` | Creates the environment and runs everything |
| `environment.yml` | Conda environment |
| `MMU-Iris-Database` | Iris database. Not provided with the project |

Functions in `iris.py`:

| Step | Function | Returns |
|---|---|---|
| 1 | `find_iris(img)` | centre `(cx, cy)`, pupil radius `rp` (min), iris radius `rs` (max) |
| 2 | `unwrap_iris(img, cx, cy, rp, rs)` | unwrapped N×M iris image + valid-pixel mask |
| 3 | `iris_code(unwrapped, valid)` | 2N×M binary code (K1 real, K2 imaginary) + mask |
| 4 | `compare_codes(code1, mask1, code2, mask2)` | distance (0 to 1) and rotation angle (degrees) of image 2 relative to image 1, positive = counter-clockwise |
| 5 | `compare_iris(path1, path2)` | everything above for two images, plus the highlighted images |

## Dataset

The MMU Iris Database is not included.
Download it from https://www.kaggle.com/datasets/naureenmohammad/mmu-iris-dataset and unzip it.
By default the scripts expect it in this folder (`./MMU-Iris-Database`).

## Quick start

```bash
chmod +x run.sh
./run.sh                          # or: ./run.sh /path/to/MMU-Iris-Database
```

This creates the conda environment the first time, compares four example pairs
(same image, same eye, same person's other eye, different persons), then evaluates
the whole database (about a minute).
All results go to `output/`.

## Manual usage

```bash
conda env create -f environment.yml
conda activate iris-recognition
```

(or `pip install numpy matplotlib opencv-python`)

Compare two images:

```bash
python main.py ../MMU-Iris-Database/1/left/aeval1.bmp ../MMU-Iris-Database/1/left/aeval2.bmp
```

Output: the distance, the rotation angle, both centres and radii (printed), and
`output/iris1.png`, `output/iris2.png` (iris zone highlighted: pupil green, iris red)
and `output/comparison.png` (all the steps).

Evaluate on the whole database:

```bash
python evaluate.py ../MMU-Iris-Database --overlays
```

Output: statistics and EER (printed), `output/evaluation.png`, `output/distances.csv`,
and with `--overlays` every image with its detected iris in `output/overlays/`.

## Interpreting the distance

0 means identical codes. Two unrelated irises give a little under 0.5: about half
of their bits differ, and the rotation search keeps the best of 41 shifts.
Two images are considered the same iris if the distance is below the threshold
found by `evaluate.py`.
