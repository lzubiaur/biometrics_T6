# Biometric Identification
## Practical exercise – Part 2 Exercise 3: Iris recognition

**Authors:** Mihnea Stefan Ungureanu – Celius Irambona – Laurent Zubiaur
**Date:** 22/12/2026

> Notes for assembling the final document (delete before submitting):
> - `[[TODO …]]` marks what is still missing (figures, the visual localisation count). All numbers come from `iris/output/log.txt` (run of 17/12/2026, reproduced).
> - Target length: 6–8 pages. The code excerpts below are shortened; the full commented code is in the code zip.
> - The MMU database licence asks to acknowledge it in the report (done in the Introduction and in the References).

---

## Abstract

We implement an iris comparison system that follows the Daugman method presented in the course slides. Given two eye images, it returns the centre of each iris, its pupil and limbic radii, both images with the iris zone highlighted, the distance between the two irises and their rotation angle. The iris is located by convolving the image with the circular masks of the slides, unwrapped into an N×M rectangle with the polar conversion, and encoded with the real and imaginary parts of a Gabor filter into a 2-bit-per-pixel iris code. Two codes are compared with a normalised Hamming distance computed for several circular shifts, which compensates for rotation. The system has no training phase. On the MMU Iris Database (45 persons, 90 eyes, 450 images), genuine comparisons give a mean distance of 0.205 and impostor comparisons 0.417, with an equal error rate of 4.34 % at a threshold of 0.376.

## 1. Introduction

The iris is the coloured ring between the pupil and the white sclera. Its texture (crypts, furrows, the collarette) is formed randomly during embryonic development, so it differs between persons and even between the two eyes of the same person. It is also stable after adolescence, which makes it one of the most accurate biometric traits [1]. Most commercial systems are based on Daugman's method [1, 2]. Its main stages are image acquisition, localisation of the iris, polar representation, iris code generation with Gabor filters, and matching with a Hamming distance.

Unlike fingerprint systems, iris systems do not usually classify the iris first. Two irises are compared directly through their codes. The comparison also has to compensate for four degrees of freedom (slide p13):
- **shift and scale**: handled by working relative to the detected centre and radii;
- **pupil dilation**: the slides propose storing several templates taken under different lighting. We use instead the radial normalisation of the polar conversion (slide p27): the radius is rescaled between the pupil and the limbic border, which compensates for a linear dilation only;
- **rotation**: handled by a brute-force search over circular shifts of the code.

The aim of this exercise is to implement a function that compares two iris images and returns the distance, both centres, both radii and both images with the iris zone highlighted. Following the exercise steps, the system is split into five functions:
1. iris localisation;
2. unwrapping;
3. iris code generation;
4. code comparison;
5. a general function that chains the other four.

We use the MMU Iris Database [4] from Multimedia University. It contains 450 grey-level images of 320×240 pixels: 45 persons, left and right eye, 5 images per eye. The images were taken under near-infrared light, and the pupil contains one or two bright reflections from the camera's light source. In many images the upper eyelid and the eyelashes cover the top of the iris.

*Figure 1. Sample images of the MMU database (e.g. `1/left/aeval1.bmp`, `40/right/tonghlr1.bmp`).* [[TODO figure]]

The code is written in Python 3 with NumPy, OpenCV and Matplotlib and runs on a CPU. The environment is given in `environment.yml`, and `run.sh` creates it and runs the whole project.

## 2. System overview

```
eye image ─► find_iris ─► (cx, cy, rp, rs) ─► unwrap_iris ─► N×M image ─► iris_code ─► 2N×M bits
                                                                                         │
eye image ─► ……………………… same steps ……………………………………………………………………………………………► 2N×M bits ─┤
                                                                                         ▼
                                                              compare_codes ─► distance, angle
```

The parameters are fixed values, chosen once for the MMU images:

| Parameter | Value | Meaning |
|---|---|---|
| Pupil radii | 15 – 40 px | candidate radii for the pupil mask |
| Iris radii | 40 – 80 px | candidate radii for the limbic mask |
| N × M | 32 × 256 | unwrapped image: 32 radial samples, 256 angular samples (1.41° per column) |
| Gabor | 21×21, σ = 4, λ = 12, γ = 1, θ = 0 | filter of slide p30 |
| Max. shift | ±20 columns = ±28° | rotation search |

## 3. Functions

### 3.1 Iris localisation – `find_iris` (step 1)

**Input:** grey image. **Output:** centre (cx, cy), pupil radius rp (the minimum iris radius) and limbic radius rs (the maximum iris radius).

The slides (p24) locate the iris by convolving the image with one mask per candidate radius and keeping the radius that gives the minimum value. The pupillary border is found first, then the limbic border.

**Pre-processing.** A morphological opening (7×7) removes the small bright reflections inside the pupil, which would otherwise break the "dark disc" shape. A 5×5 Gaussian blur then reduces noise. This smoothed image is only used for localisation. The unwrapping uses the original image so that no texture is lost.

**Pupil.** For each radius r, the mask is a square of half size 1.5r:
- the disc d ≤ r is +1 (black in the slide);
- the ring r < d ≤ 1.5r is −1 (white);
- the corners d > 1.5r are 0 (ignored).

Each zone is divided by its number of pixels, so the response is *mean(disc) − mean(ring)* and responses for different radii can be compared (with plain ±1 weights, larger masks would always give larger values). The response is most negative where a dark disc is surrounded by brighter pixels. We convolve the image with every mask (`cv2.filter2D`) and keep the position and radius of the global minimum. Positions where the mask does not fit inside the image are ignored.

This differs from the slide mask in two ways, both needed on the MMU images:
- **Log grey levels.** The search runs on log(1 + I) instead of I. In these images the iris/sclera step (about 75 → 150) is larger than the pupil/iris step (about 15 → 75). On plain grey levels the whole iris looks like the best "dark disc" and the pupil is missed: with the first version the pupil radius was stuck at the 40 px limit in about 80 % of the images and the EER was 22 %. After the logarithm the response measures the contrast *ratio*, and the pupil (×5) beats the iris (×2).
- **Ring instead of the whole square.** Only the ring next to the disc is −1. The corners of a large square often reach the sclera or the eyelids, which would bias the response.

```python
def pupil_mask(r):
    h = int(1.5 * r)
    y, x = np.mgrid[-h:h + 1, -h:h + 1]
    d2 = x ** 2 + y ** 2
    inside, ring = d2 <= r ** 2, (d2 > r ** 2) & (d2 <= h ** 2)
    mask = np.zeros(d2.shape, np.float32)
    mask[inside], mask[ring] = 1.0 / inside.sum(), -1.0 / ring.sum()
    return mask

log_img = np.log1p(smooth)
for r in PUPIL_RADII:
    resp = cv2.filter2D(log_img, -1, pupil_mask(r))
    ...  # keep (x, y, r) of the minimum response
```

**Limbic border.** The limbic mask of the slides has three zones: a black ring (+1), a grey inner disc (0) and a white outside (−1). We assume that the pupil and the iris are concentric, so the mask is only applied at the pupil centre. The convolution is therefore evaluated at that one point and not over the whole image. For each radius R:
- the ring R−5 < d ≤ R (iris) is +1;
- the ring R < d ≤ R+5 (sclera) is −1;
- everything else is 0.

Compared with the slide mask, the −1 zone is limited to a 5 px ring instead of everything outside R, so that eyelids and skin far from the border do not count. The response is *mean(iris ring) − mean(sclera ring)*. It is most negative where the dark iris meets the bright sclera. Only the left and right 90° sectors are used, because the top and bottom of the iris are often covered by eyelids and eyelashes, which would create false edges. This is the same choice Daugman makes [1]. R must also be at least rp + 15.

```python
lateral = np.abs(yy - cy) <= np.abs(xx - cx)          # left and right sectors only
for R in IRIS_RADII:
    ring = lateral & (d > R - 5) & (d <= R)            # +1
    out  = lateral & (d > R) & (d <= R + 5)            # -1
    val  = smooth[ring].mean() - smooth[out].mean()    # keep R with minimum val
```

### 3.2 Unwrapping – `unwrap_iris` (step 2)

**Input:** image, cx, cy, rp, rs. **Output:** N×M unwrapped iris and a mask of valid pixels.

Slide p25 maps each image pixel (x, y) to the rectangle (x′, y′). As slide p26 shows, this leaves holes in the rectangle because several output pixels receive no input pixel. We therefore use the inverse conversion of slide p27: for every output pixel (x′, y′) we compute the image position it comes from:

α = 2π·x′/M − π  r = rp + (rs − rp)·y′/(N − 1)  x = r·sin α + cx  y = r·cos α + cy

The grey level is then read with bilinear interpolation (`cv2.remap`, the whole image in one call). Row 0 is the pupil border and row N−1 is the limbic border. Normalising the radius between rp and rs compensates for pupil dilation and scale. We divide by M instead of the slide's M − 1. With M − 1, the first and last columns would both be the angle ±π (the same pixels twice). With M, one column is exactly 360/M degrees, which the rotation search in step 4 needs.

Not all pixels of the rectangle are real iris. The valid-pixel mask removes:
- the top 90° sector (|α| > 135°), which is usually covered by the upper eyelid;
- pixels that fall outside the image;
- very bright pixels (≥ 240), which are reflections.

These pixels are ignored when two codes are compared.

```python
yp, xp = np.mgrid[0:N, 0:M]
alpha = 2 * np.pi * xp / M - np.pi
r = rp + (rs - rp) * yp / (N - 1)
map_x, map_y = r * np.sin(alpha) + cx, r * np.cos(alpha) + cy
unwrapped = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR)
valid = (np.abs(alpha) < 3 * np.pi / 4) & inside_image & (unwrapped < 240)
```

### 3.3 Iris code – `iris_code` (step 3)

**Input:** unwrapped image and its mask. **Output:** 2N×M binary code and its mask.

The Gabor filter of slide p30 is a Gaussian envelope multiplied by a cosine wave:

g(x, y) = exp(−(x′² + γ²y′²) / 2σ²) · cos(2π·x′/λ + ψ), x′ = x cos θ + y sin θ, y′ = −x sin θ + y cos θ

`cv2.getGaborKernel` implements exactly this formula:
- ψ = 0 gives the real (even) part and ψ = π/2 gives the imaginary (odd) part;
- θ = 0, so the wave runs along the angular direction, where the iris texture (radial furrows, crypts) changes most;
- λ = 12 px is the wavelength and σ = 4 px the size of the Gaussian;
- the mean of each kernel is subtracted, so that a uniform zone gives 0 and the sign depends only on the texture.

After subtracting the mean grey level, the unwrapped image is convolved with both kernels. As in slides p28–29, each pixel gives two bits:

K1(x, y) = 1 if Real(Conv(I, G)) > 0 else 0  K2(x, y) = 1 if Imag(Conv(I, G)) > 0 else 0

The two bits say in which quadrant of the complex plane the local phase lies (slide p29). The code is K1 stacked on top of K2 (2N × M = 64 × 256 = 16 384 bits). The angular axis is circular, so before filtering the image is padded with *wrap* on the left and right. The radial axis is not circular, so it is padded by repeating the edge rows.

```python
P = np.pad(I, ((0, 0), (pad, pad)), mode="wrap")     # angle is circular
P = np.pad(P, ((pad, pad), (0, 0)), mode="edge")     # radius is not
re = cv2.filter2D(P, -1, real_k)[pad:-pad, pad:-pad]
im = cv2.filter2D(P, -1, imag_k)[pad:-pad, pad:-pad]
code = np.vstack([re > 0, im > 0]); mask = np.vstack([valid, valid])
```

The exercise allows any coding method, for instance a simple binarisation of the grey levels. We kept the Gabor phase because it is the method of the course and of Daugman. It is also insensitive to illumination: the sign of a zero-mean filter's response does not change when the image becomes brighter or gains contrast.

*Figure 2. One image through the pipeline: detected iris, unwrapped image, iris code (`output/same_eye/comparison.png`).* [[TODO figure]]

### 3.4 Code comparison – `compare_codes` (step 4)

**Input:** two codes and their masks. **Output:** distance and rotation angle.

A rotation of the eye (head tilt) becomes a horizontal circular shift of the unwrapped image and therefore of the code. Slide p32 compares code X with code Y shifted by c columns:

D(X, Y, c) = √( Σx Σy (X(x, y) − Y(x − c, y))² ), with x − c taken modulo M

For bits, (X − Y)² is 1 when the bits differ and 0 otherwise, so D² is the number of different bits. We count only the bits that are valid in both codes and divide by that number. The result is the normalised Hamming distance used by Daugman [1]:

HD(c) = |(X ⊕ Y_c) ∩ maskX ∩ maskY_c| / |maskX ∩ maskY_c|

It is 0 for identical codes and about 0.5 for unrelated ones. It does not depend on how many bits are hidden by the eyelid. We try every shift c from −20 to +20 columns (±28°) with `np.roll` and keep the minimum.

The selected shift gives the rotation angle. If image 2 is rotated counter-clockwise by k columns, its code moves by +k columns (α grows counter-clockwise on screen), and the best shift is the correction that moves it back, c = −k. The function therefore returns **angle = −c · 360/M**: the rotation of image 2 relative to image 1, positive = counter-clockwise (the convention of `cv2.getRotationMatrix2D`). We checked this by rotating `1/left/aeval1.bmp` by ±7.0° and ±14.1° around the iris centre: the estimated angle was exactly the applied one, with distances below 0.05.

```python
for c in range(-max_shift, max_shift + 1):
    c2, m2 = np.roll(code2, c, axis=1), np.roll(mask2, c, axis=1)   # Y(x - c, y)
    both = mask1 & m2
    hd = np.count_nonzero((code1 != c2) & both) / np.count_nonzero(both)
    ...  # keep the minimum hd and its c
return best_hd, -best_c * 360.0 / M      # rotation of image 2 w.r.t. image 1
```

### 3.5 General function – `compare_iris` (step 5)

`compare_iris(path1, path2)` runs steps 1–3 on each image (`process`), compares the two codes, and returns a dictionary with the distance, the angle, both centres, both radius pairs (rp, rs) and both images with the iris highlighted (pupil border in green, limbic border in red, centre marked with a cross). `main.py` calls it from the command line, prints the results and saves the figures.

```
$ python main.py MMU-Iris-Database/1/left/aeval1.bmp MMU-Iris-Database/1/left/aeval2.bmp
Distance          : 0.1397
Rotation angle    : +1.4 degrees
Centre 1, Centre 2: (155, 119), (167, 121)
Radius 1 (min,max): (23, 55)
Radius 2 (min,max): (24, 56)
```

## 4. Results

### 4.1 Example comparisons

| Image 1 | Image 2 | Case | Distance | Angle |
|---|---|---|---|---|
| 1/left/aeval1 | 1/left/aeval2 | same eye | 0.140 | +1.4° |
| 1/left/aeval1 | 1/right/aevar1 | same person, other eye | 0.437 | +14.1° |
| 1/left/aeval1 | 6/left/christinel1 | different persons | 0.407 | −1.4° |
| 1/left/aeval1 | 1/left/aeval1 | same image | 0.000 | 0.0° |

*Figure 3. Output of `main.py` for a genuine and an impostor pair (`output/same_eye/comparison.png`, `output/different/comparison.png`).* [[TODO figure]]

The genuine pair (0.140) is far below the two impostor pairs (0.407 and 0.437). The left and right eyes of the same person are as different as two different persons, as expected from the random formation of the iris texture. The angle of an impostor pair has no meaning: it is just the shift that happens to give the lowest distance.

### 4.2 Localisation

`evaluate.py --overlays` saves every image with its detected circles. Checked visually: [[TODO]] / 450 images are correctly located (a check of 250 of them found no gross error). The detected pupil radius goes from 17 to 40 px (mean 24.9) and the limbic radius from 45 to 70 px (mean 56.7); neither stops at a search limit, except 5 genuinely dilated pupils at 40 px.

The difficult cases are:
- very dilated pupils (e.g. `10/left/fional1`, `14/left/liujwl2`), where the iris ring is thin;
- narrow eyelid openings that hide most of the iris (person 16, left eye);
- the eye looking sideways (`2/left/bryanl5`), where the pupil and iris are not concentric circles.

### 4.3 Evaluation on the whole database

The method has no training phase: every parameter is fixed, so the whole database can be used to measure performance. We compare:
- **genuine pairs**: every pair of images of the same eye, 90 eyes × C(5, 2) = 900 pairs;
- **impostor pairs**: the first image of each eye against the first image of every other eye, C(90, 2) = 4 005 pairs.

The left and right eyes of the same person count as different eyes.

| | Pairs | Mean distance | Std |
|---|---|---|---|
| Genuine | 900 | 0.205 | 0.072 |
| Impostor | 4 005 | 0.417 | 0.022 |

Decidability d′ = |μ_imp − μ_gen| / √((σ²_imp + σ²_gen)/2) = 3.97

| Threshold | FAR | FRR |
|---|---|---|
| 0.30 | 0.00 % | 11.00 % |
| 0.35 | 0.57 % | 6.22 % |
| 0.40 | 20.37 % | 2.67 % |
| 0.376 (EER threshold) | EER = 4.34 % | |

*Figure 4. Left: distance distributions of genuine and impostor pairs. Right: FAR and FRR as a function of the threshold (`output/evaluation.png`).* [[TODO figure]]

As in the course (Theory 2), FAR is the fraction of impostor pairs accepted (distance ≤ threshold) and FRR the fraction of genuine pairs rejected. The EER is the point where both are equal.

Comments on the figure:
- **Impostors.** The distribution is narrow (σ = 0.022) and centred at 0.417, clearly below 0.5. Two effects lower it. First, neighbouring bits are strongly correlated: the 21×21 Gabor kernel covers most of the 32 rows, so many bits repeat the same information. Treating the impostor distances as a binomial gives p(1 − p)/σ² ≈ 480 independent bits out of 16 384. Second, the minimum over 41 shifts of a distance with so few degrees of freedom is noticeably lower than the mean of a single comparison.
- **Genuine pairs.** The distribution is wider (σ = 0.072). 801 of the 900 genuine pairs are below 0.3, but a tail reaches the impostor zone. The 39 genuine pairs above the EER threshold come mostly from a few eyes: the difficult cases of §4.2 (dilated pupils, eyelids, sideways gaze). 820 of the 900 genuine pairs have an estimated rotation within ±3°.
- **Overlap.** The lowest impostor distance is 0.308 and the highest genuine distance 0.447. The overlap is small: 99 % of impostors are above 0.356 and 95 % of genuine pairs below 0.367. This gives the EER of 4.34 % and d′ = 3.97. A threshold of 0.35 gives almost no false acceptances (0.57 %) at the cost of 6.22 % false rejections, which suits a security application.

## 5. Conclusions

- We implemented the full Daugman pipeline of the course in about 150 lines of Python: mask-convolution localisation, polar unwrapping, a Gabor-phase iris code and a masked Hamming distance with rotation search. Each step is one function and maps directly onto a slide.
- The system needs no training. The only "learning" is choosing the decision threshold, which the genuine and impostor distributions give directly (EER 4.34 % at 0.376).
- The rotation search compensates for head tilt and also returns the rotation angle between the two images.
- Localisation was the critical step. The pupil mask of the slides, applied to raw grey levels, locked onto the whole iris (EER 22 %). Working on log grey levels and comparing the disc with a ring around it fixed this (EER 4.34 %). A wrong circle gives a wrong unwrapped image, and the comparison fails even when the coding is correct. The MMU images are small (iris diameter ~100 px, the lower limit given on slide p12) and often partly covered by eyelids.
- Possible improvements:
  - detect the eyelids instead of removing a fixed top sector;
  - allow non-concentric pupil and iris circles;
  - use several Gabor scales;
  - store several templates per eye to handle pupil dilation (slide p13), the main cause of the remaining genuine errors.

## References

[1] J. Daugman, "How Iris Recognition Works", *IEEE Transactions on Circuits and Systems for Video Technology*, 14(1), 2004.
[2] J. Daugman, US Patent 5,291,560, "Biometric personal identification system based on iris analysis", 1994.
[3] F. Serratosa, *Biometric Identification – T6 Iris recognition*, course slides, URV, 2026.
[4] MMU Iris Database, Multimedia University. https://www.kaggle.com/datasets/naureenmohammad/mmu-iris-dataset
