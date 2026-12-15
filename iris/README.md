# Iris recognition – Biometric Identification, Part 2 Exercise 3

Compares two eye images with the Daugman method from the T6 slides:
localisation → unwrapping → Gabor iris code → Hamming distance with rotation.

## Files

| File | Content |
|---|---|
| `iris.py` | All the functions, one per step of the exercise |
| `main.py` | Compares two images (step 6) and saves the figures |
| `evaluate.py` | Runs the system on the whole MMU database: distance distributions, EER |
| `environment.yml` | Conda environment |

Functions in `iris.py`:

| Step | Function | Returns |
|---|---|---|
| 2 | `find_iris(img)` | centre `(cx, cy)`, pupil radius `rp` (min), iris radius `rs` (max) |
| 3 | `unwrap_iris(img, cx, cy, rp, rs)` | unwrapped N×M iris image + valid-pixel mask |
| 4 | `iris_code(unwrapped, valid)` | 2N×M binary code (K1 real, K2 imaginary) + mask |
| 5 | `compare_codes(code1, mask1, code2, mask2)` | distance (0 to 1) and rotation angle (degrees) |
| 6 | `compare_iris(path1, path2)` | everything above for two images, plus the highlighted images |

## Installation

```bash
conda env create -f environment.yml
conda activate iris-recognition
```

(or `pip install numpy matplotlib opencv-python`)

## Usage

The MMU Iris Database is not included (its licence forbids redistribution).
Download it from https://www.kaggle.com/datasets/naureenmohammad/mmu-iris-dataset and unzip it.

Compare two images:

```bash
python main.py ../MMU-Iris-Database/1/left/aeval1.bmp ../MMU-Iris-Database/1/left/aeval2.bmp
```

Output: the distance, the rotation angle, both centres and radii (printed), and
`output/iris1.png`, `output/iris2.png` (iris zone highlighted: pupil green, iris red)
and `output/comparison.png` (all the steps).

Evaluate on the whole database (about a minute):

```bash
python evaluate.py ../MMU-Iris-Database --overlays
```

Output: statistics and EER (printed), `output/evaluation.png`, `output/distances.csv`,
and with `--overlays` every image with its detected iris in `output/overlays/`.

## Interpreting the distance

0 means identical codes. Two unrelated irises give a little under 0.5: about half
of their bits differ, and the rotation search keeps the best of 41 shifts. Two images are considered the same iris if the distance is
below the threshold found by `evaluate.py`.
