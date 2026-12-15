"""
Compare two iris images.

    python main.py <eye_image_1> <eye_image_2> [--out output]

Prints the distance, the rotation angle, the centres and the radii, and saves:
    <out>/iris1.png, <out>/iris2.png   images with the iris zone highlighted
    <out>/comparison.png               figure with every step for both images
"""
import argparse
import os

import cv2
import matplotlib
matplotlib.use("Agg")                     # save figures without opening a window
import matplotlib.pyplot as plt

from iris import compare_iris


def save_figure(res, path):
    """One row per image: highlighted iris, unwrapped iris, iris code."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 5.5),
                             gridspec_kw={"width_ratios": [1, 2, 2]})
    for row, key, img_key in ((0, "iris1", "image1"), (1, "iris2", "image2")):
        it = res[key]
        axes[row, 0].imshow(cv2.cvtColor(res[img_key], cv2.COLOR_BGR2RGB))
        axes[row, 0].set_title(f"centre {it['centre']}, radii {it['radii']}")
        axes[row, 1].imshow(it["unwrapped"], cmap="gray", aspect="auto")
        axes[row, 1].set_title("unwrapped iris (N x M)")
        axes[row, 2].imshow(it["code"] * it["mask"] + 0.5 * ~it["mask"],  # invalid bits grey
                            cmap="gray", aspect="auto", interpolation="nearest")
        axes[row, 2].set_title("iris code: K1 (top), K2 (bottom)")
        for ax in axes[row]:
            ax.axis("off")
    fig.suptitle(f"distance = {res['distance']:.3f}   rotation = {res['angle']:+.1f} deg")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Compare two iris images.")
    parser.add_argument("image1")
    parser.add_argument("image2")
    parser.add_argument("--out", default="output", help="output folder")
    args = parser.parse_args()

    res = compare_iris(args.image1, args.image2)

    print(f"Distance          : {res['distance']:.4f}")
    print(f"Rotation angle    : {res['angle']:+.1f} degrees")
    print(f"Centre 1, Centre 2: {res['centre1']}, {res['centre2']}")
    print(f"Radius 1 (min,max): {res['radius1']}")
    print(f"Radius 2 (min,max): {res['radius2']}")

    os.makedirs(args.out, exist_ok=True)
    cv2.imwrite(os.path.join(args.out, "iris1.png"), res["image1"])
    cv2.imwrite(os.path.join(args.out, "iris2.png"), res["image2"])
    save_figure(res, os.path.join(args.out, "comparison.png"))
    print(f"Images saved in   : {args.out}/")


if __name__ == "__main__":
    main()
