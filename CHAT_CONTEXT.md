# Context for editing `report.md` (Part 2 Exercise 3, iris recognition)

This file holds what the repo does not contain: the course material the report must
follow, how the implementation lines up with it, and checks made outside the repo.
For the code, the report, the README, the results (`iris/output/log.txt`,
`distances.csv`, figures) and the assignment statement
(`Practical exercise Part 2 Exercise 3.pdf`), read the repo itself.

## 1. Course and deliverable
- Course: *Biometric Identification*, Francesc Serratosa, URV, MESIIA master. Topic T6, Iris recognition.
- The report becomes a PDF. The statement requires: **title, authors, abstract,
  introduction, explanation of the functions (including the functions), results,
  conclusions**. The authors must be able to explain every function in an oral exam,
  so the report should not describe anything the code does not do.
- The statement numbers the steps 1–6 (step 1 = get the database). The report numbers
  the functions 1–5: statement step 2 = `find_iris`, 3 = `unwrap_iris`,
  4 = `iris_code`, 5 = `compare_codes`, 6 = `compare_iris`.
- The MMU licence asks for the database to be acknowledged in the report.
- Target length 6–8 pages. Plain, short sentences, British spelling, slides cited as "slide pN".

## 2. Course slides (Theory 6, Iris recognition): what they say
The slides are not in this repo. These are the parts the report cites.

- **p6 Bibliography:** [1] Daugman, "How Iris Recognition Works", IEEE TCSVT 14(1), 2004;
  [2] Daugman's patent 5,291,560; [3] K. Roy & P. Bhattacharya, *Iris Recognition. A Machine
  Learning Approach*, 2008.
- **p8 Anatomy:** structure unique (genetic main structure, embryonic small details); stable
  after adolescence; liveness through hippus (pupil oscillation ~0.5 Hz) and fast reaction to light.
- **p11 Daugman main scheme:** acquisition → localisation → polar representation
  (demarcated zones) → Gabor filters → IrisCode → matching.
- **p12 Acquisition:** iris diameter 100–200 px; distance 15–75 cm; infrared (monochrome)
  light for contrast and to remove reflections easily.
- **p13 Normalisation, four degrees of freedom:** shift, scaling, rotation, pupil dilation.
  Compensation: shift and scaling → centre the pupil; rotation → brute-force search,
  shifting the iris signature in θ; pupil dilation → **several templates with different
  light conditions**.
- **p16 Quality:** defocus = low-frequency response; eyelashes, hair = high-frequency response.
- **p24 Localisation:** convolve with masks of several radii, one pair of masks per radius;
  the radius whose convolution gives the **minimum** is kept. Pupillary border first, then
  the limbic border. White = −1, black = +1, grey = 0.
  - Pupil mask: square; disc of radius r = +1; **rest of the square = −1**.
  - Limbic mask: ring of outer radius R = +1; inner disc = 0; **everything outside = −1**.
- **p25 Forward conversion:** α = atan2(x−x0, y−y0) ∈ [−π, π]; r = √((x−x0)² + (y−y0)²);
  x′ = (M−1)(α+π)/2π; y′ = (N−1)(r−rp)/(rs−rp). rs = sclera (limbic) radius, rp = pupil radius.
- **p26:** problem with p25: not all pixels of the new image are filled.
- **p27 Inverse conversion:** α = 2πx′/(M−1) − π; r = rp + (rs−rp)·y′/(N−1);
  x = r·sin α + x0; y = r·cos α + y0.
- **p28–29 Iris code:** K1 = 1 if Real(Conv(I, G)) > 0 else 0; K2 = 1 if Imag(Conv(I, G)) > 0 else 0.
- **p30 Gabor, real part:** g = exp(−(x′² + γ²y′²)/2σ²)·cos(2πx′/λ + ψ),
  x′ = x cos θ + y sin θ, y′ = −x sin θ + y cos θ. Parameters λ wavelength, θ orientation,
  ψ phase offset, σ Gaussian sigma, γ aspect ratio. Imaginary part: sin instead of cos.
- **p31:** matching pipeline: normalisation & cropping → angular conversion → feature
  extraction → matching with rotation.
- **p32 Matching with rotation:** codes X, Y of N×M; circular shift c in columns;
  D(X, Y, c) = √(Σ_x Σ_y (X(x, y) − Y(x−c, y))²), indices taken circularly (written on the
  slide as two sums, for c ≥ 0 and c < 0). The minimum over c gives the distance; c gives the rotation.
- **Introduction to Part 5 (course notes):** iris systems do not normally classify the iris
  first, unlike fingerprint systems; the method follows Daugman's patent, which most current
  systems are based on; the Gabor filters are not covered in detail in the course.

**Theory 2 (Evaluation), for §4.3:**
- FRR = type I error = false non-match rate (FNMR): an authorised individual is rejected.
- FAR = type II error = false match rate (FMR): a non-authorised individual is accepted.
- EER = equal error rate, the point where FRR = FAR.
- Lowering the threshold lowers FAR but raises FRR, and the reverse. The course discusses
  separability between the genuine and impostor distributions.
- Decidability d′ is **not** in the slides. It comes from Daugman [1].

## 3. Implementation compared with the slides
Every point below is deliberate and should be explained in the report, not hidden.

| Step | Slide | Implementation | Why |
|---|---|---|---|
| Pupil mask | p24: disc +1, rest of square −1 | disc +1, ring r<d≤1.5r −1, corners 0; each zone divided by its area | corners reach sclera/eyelids; area normalisation makes radii comparable |
| Pupil search image | p24: the image | **log(1 + I)** of the opened + blurred image | see the history in §5: on raw grey levels the whole iris wins |
| Limbic mask | p24: ring +1, inside 0, outside −1 | +1 ring R−5..R, −1 ring R..R+5, rest 0; only the left/right 90° sectors; only at the pupil centre; R ≥ rp+15 | eyelids hide the top and bottom (Daugman does the same); concentric circles assumed |
| Unwrapping | p27 with M−1 | same formula with **M** | with M−1 the angle ±π is sampled twice; with M one column = 360/M degrees exactly |
| Demarcated zones | p11 | valid mask: drops the top 90° (upper eyelid), pixels outside the image, reflections ≥ 240 | the comparison ignores these bits |
| Code | p28–30 | `cv2.getGaborKernel`, θ=0 (along the angle), ψ=0 and π/2, kernels made zero-mean, angle padded circularly | follows the slide |
| Distance | p32: D | normalised masked Hamming distance HD = D² / number of valid bits | independent of how many bits are hidden; 0 = same, ~0.5 = unrelated |
| Rotation | p13 / p32: all shifts | shifts −20..+20 columns (±28°) | head tilt is small |
| Pupil dilation | p13: several templates | only the radial normalisation of p27 (linear rubber sheet) | single template; templates listed as an improvement |

The dataset has no training split because nothing is learnt. Every parameter is fixed,
so the whole database is used for evaluation, and only the threshold is chosen from the
distributions.

**Questions the oral exam may raise (not bugs):**
- With ψ = π/2, `getGaborKernel` gives −sin rather than sin. `cv2.filter2D` computes a
  correlation, not a convolution. Both flip the sign of K2 the same way for every image,
  so the Hamming distance does not change.
- Masked pixels (the top sector, out-of-image zeros) still enter the 21×21 filter near
  the border of the valid zone, so the bits there are slightly contaminated.
- The opening (erosion then dilation) removes small **bright** spots, the reflections in the pupil.
- Angle convention: α = 0 points down, α = ±π points up, and α grows counter-clockwise on
  screen. A counter-clockwise rotation of image 2 by k columns moves its code by +k. The best
  shift is c = −k, so the function returns −c·360/M: the rotation of image 2 relative to
  image 1, positive = counter-clockwise (as in `cv2.getRotationMatrix2D`).

## 4. Checks made outside the repo (17/12/2026)
- **Reproducibility:** a fresh environment (OpenCV 4.x, NumPy 2.x) re-ran `main.py` and
  `evaluate.py`. The output was identical to `iris/output/log.txt`.
- **Extra example pairs** (not in `log.txt`):
  - 1/left/aeval1 vs 1/right/aevar1 (same person, other eye): distance 0.4372, +14.1°,
    centres (155,119)/(185,129), radii (23,55)/(23,49);
  - aeval1 vs itself: 0.0000, 0.0°.
- **Rotation test:** `1/left/aeval1` rotated by −14.06°, −7.03°, +7.03° and +14.06° around
  the iris centre. The estimated angle was exactly the applied one, with distances ≤ 0.05.
  This confirms the sign convention.
- **Localisation statistics** (all 450 images):
  - rp from 17 to 40 px (mean 24.9); 5 images reach the 40 px limit, all of them genuinely dilated pupils;
  - rs from 45 to 70 px (mean 56.7), never at a limit;
  - rs/rp between 1.60 and 3.29.
  - Visual check of 250 of the 450 overlays: no gross error. The full "X / 450" count is
    still for the authors to do.
- **Dataset:** folder 4 is missing, so the data is 45 persons, 90 eyes, 450 images.
- **Distributions** (from `distances.csv`):
  - genuine: max 0.447, 801/900 below 0.3, 95 % below 0.367;
  - impostor: min 0.308, max 0.487, 99 % above 0.356.
- **Impostor mean 0.417, not ~0.5:**
  - degrees of freedom p(1−p)/σ² ≈ 480 of 16 384 bits: the bits are strongly correlated
    (the 21×21 kernel covers most of the 32 rows);
  - the minimum over 41 shifts of a distance with so few degrees of freedom lowers the mean further.
- **Genuine errors:** 39 pairs above the EER threshold (0.376), concentrated in a few eyes:
  - 16/left: dilated pupil, narrow eyelid opening;
  - 10/left and 10/right (fional1, fionar5): dilated pupils;
  - 14/left (liujwl2): dilated pupil;
  - 2/left (bryanl5): eye looking sideways, so the circles are not concentric;
  - also 36/left and 37/left (thomasl2).
- **Genuine angles:** 820 of the 900 genuine pairs have an estimated rotation within ±3°.

## 5. History of the work (to explain the numbers and the report's wording)
1. In the first version, the pupil search used raw grey levels and a "rest of the square = −1" mask.
   - The pupil radius was stuck at 40 px in ~80 % of the images: the whole iris was taken as the pupil.
   - Result: EER 22.0 %, d′ 1.67.
   - Cause: in the MMU near-infrared images the iris/sclera step (~75 → 150) is larger than the
     pupil/iris step (~15 → 75).
2. **Fix 1:** search on log(1 + I) (a contrast ratio: pupil ×5 beats iris ×2), and a disc
   against ring mask. Result: EER 4.34 %, d′ 3.97.
3. **Fix 2:** the rotation angle returned −c·360/M instead of +c·360/M. The distances were unchanged.
4. **Report review (17/12/2026):**
   - §3.1 and §3.4 were rewritten to match the code after both fixes;
   - pupil dilation is attributed to slide p13 correctly;
   - all numbers were filled in;
   - §4.2 and §4.3 comments were written from the checks in §4.
   - Remaining work in the report:
     - insert Figures 1–4 (PNGs in `iris/output/`);
     - add the X / 450 localisation count;
     - delete the "Notes for assembling" block;
     - export to PDF.

## 6. Guidance on the mathematics
Keep the formulas that **are** the method and map onto a slide:
- the inverse polar conversion (p27);
- K1/K2 (p28);
- the normalised Hamming distance;
- the Gabor formula (p30), one line;
- d′, one line next to its value.

The p32 D(X, Y, c) can be reduced to one sentence ("for bits, D² counts the differing bits"),
followed by HD. Do not add derivations or extra equations.

## 7. Rules for edits
- Do not invent or round results differently: use `iris/output/log.txt`, `distances.csv`
  and §4 above.
- Whenever the report says the method follows a slide, check it against §2. Wherever the
  code differs from the slide, state it as a deliberate change (§3).
