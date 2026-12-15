"""
Evaluate the system on the whole MMU database (no training: every parameter is fixed).

    python evaluate.py <MMU-Iris-Database folder> [--out output] [--overlays]

- Every image is processed once (steps 2-4).
- Genuine pairs : two images of the same eye (same person, same side), all pairs.
- Impostor pairs: first image of an eye vs first image of every other eye
                  (the left and right eyes of one person count as different eyes).
- Prints mean/std of both distributions, the decidability d', the EER and its threshold,
  and saves a histogram + FAR/FRR figure and a CSV with every comparison.
- With --overlays, saves every image with its detected iris (to check localisation).
"""
import argparse
import csv
import glob
import itertools
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from iris import compare_codes, load_gray, process


def load_database(root):
    """List of (eye_id, path), eye_id = '<person>_<left|right>'."""
    items = []
    for path in sorted(glob.glob(os.path.join(root, "*", "*", "*.bmp"))):
        person = os.path.basename(os.path.dirname(os.path.dirname(path)))
        side = os.path.basename(os.path.dirname(path))
        items.append((f"{person}_{side}", path))
    return items


def main():
    parser = argparse.ArgumentParser(description="Evaluate on the MMU iris database.")
    parser.add_argument("database")
    parser.add_argument("--out", default="output")
    parser.add_argument("--overlays", action="store_true")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # 1. Steps 2-4 for every image
    items = load_database(args.database)
    print(f"{len(items)} images, {len({e for e, _ in items})} eyes")
    data = []
    for eye, path in items:
        it = process(load_gray(path))
        data.append((eye, path, it))
        if args.overlays:
            os.makedirs(os.path.join(args.out, "overlays"), exist_ok=True)
            name = f"{eye}_{os.path.splitext(os.path.basename(path))[0]}.png"
            cv2.imwrite(os.path.join(args.out, "overlays", name), it["highlighted"])

    # 2. Genuine and impostor pairs
    genuine = [(i, j) for i, j in itertools.combinations(range(len(data)), 2)
               if data[i][0] == data[j][0]]
    firsts = {}
    for k, (eye, _, _) in enumerate(data):
        firsts.setdefault(eye, k)                      # first image of each eye
    impostor = list(itertools.combinations(firsts.values(), 2))

    # 3. Compare (step 5)
    rows = []
    for label, pairs in (("genuine", genuine), ("impostor", impostor)):
        for i, j in pairs:
            a, b = data[i][2], data[j][2]
            d, angle = compare_codes(a["code"], a["mask"], b["code"], b["mask"])
            rows.append((label, data[i][1], data[j][1], d, angle))
    with open(os.path.join(args.out, "distances.csv"), "w", newline="") as f:
        csv.writer(f).writerows([("pair", "image1", "image2", "distance", "angle")] + rows)

    g = np.array([r[3] for r in rows if r[0] == "genuine"])
    im = np.array([r[3] for r in rows if r[0] == "impostor"])

    # 4. Error rates for every threshold t: accept if distance <= t
    t = np.linspace(0, 1, 1001)
    frr = np.array([(g > x).mean() for x in t])       # genuine rejected
    far = np.array([(im <= x).mean() for x in t])     # impostor accepted
    k = np.argmin(np.abs(far - frr))
    eer, thr = (far[k] + frr[k]) / 2, t[k]
    dprime = abs(im.mean() - g.mean()) / np.sqrt((im.var() + g.var()) / 2)

    print(f"Genuine  pairs: {len(g):5d}  mean {g.mean():.3f}  std {g.std():.3f}")
    print(f"Impostor pairs: {len(im):5d}  mean {im.mean():.3f}  std {im.std():.3f}")
    print(f"Decidability d' = {dprime:.2f}")
    print(f"EER = {100 * eer:.2f} %  at threshold {thr:.3f}")
    for x in (0.30, 0.35, 0.40):
        print(f"  threshold {x:.2f}: FAR {100 * (im <= x).mean():5.2f} %   "
              f"FRR {100 * (g > x).mean():5.2f} %")

    # 5. Figure: distributions + FAR/FRR curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
    bins = np.linspace(0, 0.6, 61)
    ax1.hist(g, bins, alpha=0.6, density=True, label="genuine (same eye)")
    ax1.hist(im, bins, alpha=0.6, density=True, label="impostor (different eyes)")
    ax1.axvline(thr, color="k", ls="--", label=f"EER threshold {thr:.3f}")
    ax1.set_xlabel("distance (normalised Hamming)")
    ax1.set_ylabel("density")
    ax1.legend()
    ax2.plot(t, 100 * far, label="FAR")
    ax2.plot(t, 100 * frr, label="FRR")
    ax2.plot(thr, 100 * eer, "ko", label=f"EER {100 * eer:.2f} %")
    ax2.set_xlim(0, 0.6)
    ax2.set_xlabel("threshold")
    ax2.set_ylabel("error rate (%)")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "evaluation.png"), dpi=110)
    print(f"Results saved in {args.out}/")


if __name__ == "__main__":
    main()
