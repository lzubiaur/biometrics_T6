# Course notes for Part 2 Exercise 3 (iris recognition)

Everything below comes from the course lectures (F. Serratosa, *Biometric Identification*,
URV, MESIIA), as extracted in `Biometrics/Theory_txt/`. Each point gives its source:
`T6 pN` = Theory6_Iris slide N, `T2 pN` = Theory2_Evaluation, `T1 pN` = Theory1_Biometrics,
`Intro5` = Introduction to Part 5 (course notes).

Note: the masks of T6 p24, the Gabor formula of T6 p30 and the matching formula of T6 p32
are images on the slides. Their text was transcribed from the images when the lectures
were extracted.

The last section lists what the implementation and report use that the lectures do
**not** cover, so you know which parts you must justify yourself.

---

## 1. Biometric systems in general (T1)

- **Identification / recognition** answers "Who am I?". The sample is compared with the
  patterns in the database, and the answer is "he/she is …", "no match" or "N matches".
  Several comparisons are needed. (T1 p15–16)
- **Verification** answers "Am I the person I claim to be?". The sample is compared only
  with the template of the claimed identity, and the answer is yes or no. Only one
  comparison is needed. (T1 p15, p17)
- **Two main parts:** enrolment (capture and register a characteristic) and
  identification (capture and compare it with registered characteristics). (T1 p18)
- **Capture stage:** the quality of the captured data is very important ("the less noise,
  the better"). The sample is usually an image. (T1 p21)
- **Feature extraction stage:** unique data are extracted and a *template* is created.
  The templates of two people should be different, and those of different samples of the
  same person should be similar. (T1 p23)
- **Comparison stage:** the comparison should tolerate the small changes between samples
  of the same person, yet distinguish different people. Its output is a degree of
  similarity, and **a threshold is set to give a definite yes/no answer**. (T1 p25)
- **The iris as a trait:** an example of *uniqueness* ("highly unique, even between
  identical twins", T1 p29) and of *permanence* ("patterns remain largely unchanged over
  life", T1 p30).

## 2. Evaluation (T2), used in report §4.3

- **Reasons for errors:** information limitation (not all the information of the trait),
  representation limitation (the representation reduces the information), invariance
  limitation (the data are not truly invariant). (T2 p4)
- **Errors come from three modules:** capture, feature extraction (template creation),
  comparison. (T2 p5)
- **FRR (False Rejection Rate):** also called type I error or False Non-Match Rate (FNMR).
  It counts the instances where an authorised individual is falsely rejected. (T2 p8)
- **FAR (False Acceptance Rate):** also called type II error or False Match Rate (FMR).
  It counts the instances where a non-authorised individual is falsely accepted. (T2 p8)
- **Computing them:** FRR uses NFR (number of false rejections) and NAA (number of
  authorised attempts); FAR uses NFA (number of false acceptances) and NIA (number of
  impostor attempts). (T2 p9) In the report: genuine pairs are the authorised attempts
  and impostor pairs the impostor attempts.
- **Threshold and matching distance:** the decision compares the distance with a threshold. (T2 p10)
- **EER (Equal Error Rate):** also called the crossover rate, the point where FRR = FAR. (T2 p11)
- **The threshold depends on the application:** (T2 p13)
  - in a bank vault, unauthorised people must not get in, so FAR is lowered and FRR rises;
  - at a motorway toll, authorised people must get through, so FRR is lowered and FAR rises.
- **Separability between genuine and impostors** (title of T2 p14; the content of the
  slide is a figure). The report's histogram of genuine and impostor distances shows this.
- **ROC and DET curves:** each point is a different threshold; the DET curve plots FRR
  against FAR, and the EER is on it. (T2 p15–16) The report plots FAR and FRR against
  the threshold instead.
- **Published FAR/FRR must be treated with care:** they are often laboratory tests under
  controlled conditions. (T2 p12)

## 3. The iris (T6)

### 3.1 Anatomy and history (T6 p8–9)
- The structure is unique to an individual. The main structure is genetically determined;
  the small particularities depend on the embryonic conditions.
- It is almost stable with age: vasculature in place at birth, musculature mature at about
  2 years, pigmentation changing until adolescence. After adolescence the iris is very
  stable, except for some illnesses.
- **Liveness:** the pupil diameter oscillates constantly (hippus, 0.5 Hz) and reacts fast
  to light (0.1 s). (T6 p8, p15)
- **History:**
  - 1936: Burch proposes iris patterns for identification;
  - 1987: Flom and Safir, patent;
  - 1993: **Daugman's method, used in most commercial products now**;
  - 1996: Wildes;
  - 2000: CASIA. (T6 p9)
- Iris systems do **not normally apply a classification** step, unlike fingerprint
  systems. The course follows Daugman's patent (1994) "because most of today's systems are
  based on this patent". Daugman uses Gabor filters to generate the register that represents
  the iris; the course does not go into the details of Gabor filters. (Intro5)

### 3.2 The Daugman method: main scheme (T6 p11, p33)
Acquisition → image → **localisation** → **polar representation** (demarcated zones) →
**Gabor filters** → **IrisCode** → **matching**.
These are the five functions of the implementation (report §2).

### 3.3 Acquisition (T6 p12–16)
- High resolution: an iris diameter (1 cm) of **100 to 200 pixels**; distance 15–75 cm. (p12)
  The MMU irises are about 100–140 px in diameter (rs ≈ 45–70 px), near the lower limit.
- **Infrared light** (monochrome): less invasive, greater contrast, reflections easy to
  eliminate. (p12) The MMU images are infrared; the bright spots in the pupil are the
  reflections the code removes.
- The image must be centred and well oriented. (p12)
- **Quality:** a defocused image gives a low-frequency response; eyelashes, hair and dirt
  give a high-frequency response. (p16)

### 3.4 Normalisation: four degrees of freedom (T6 p13–14)
| Degree of freedom | Meaning (slide) | Compensation (slide) | In the implementation |
|---|---|---|---|
| Shift | offset of the eye in the plane parallel to the camera | centre the pupil | everything is computed from the detected centre (cx, cy) |
| Scaling | offset of the camera optical axis | centre the pupil | the radius is rescaled between rp and rs (p27) |
| Rotation | deviation in angular position | **brute-force search, shifting the iris signature in θ** | circular shift of the code, `compare_codes` |
| Pupil dilation | non-linear deformation of the pupil due to light (p14: "non-linear iris deformation") | **several templates with different light conditions** | not done; one template per image (listed as an improvement) |

### 3.5 Localisation (T6 p24), report §3.1, `find_iris`
- The image is **convolved with masks of several radii**, with **one pair of masks per radius**.
- **The radius is the one whose convolution gives the minimum value.**
- **First the pupillary border, then the limbic border.**
- Mask values: white = −1, black = +1, grey = 0.
  - **Pupillary mask** (one per radius r): a square; the disc of radius r is +1 (black)
    and the rest of the square is −1 (white).
  - **Limbic mask** (one per radius R): a ring of outer radius R is +1 (black); the inner
    disc is 0 (grey, ignored); outside the ring is −1 (white).
- What each mask looks for (transcription of the slide): the pupil is a dark disc with
  a bright surround; the limbic border is a dark iris ring with the bright sclera outside.

### 3.6 Polar representation (T6 p25–27), report §3.2, `unwrap_iris`
Inputs: rs (sclera radius), rp (pupil radius), centre (x0, y0), output size N × M.
- **Forward conversion (p25)**, from image pixel (x, y) to rectangle pixel (x′, y′):
  - α = atan2(x − x0, y − y0) ∈ [−π, π]
  - r = √((x − x0)² + (y − y0)²)
  - x′ = (M − 1)·(α + π)/2π ∈ [0, M − 1] (column = angle)
  - y′ = (N − 1)·(r − rp)/(rs − rp) ∈ [0, N − 1] (row = radius between pupil and sclera)
- **Problem (p26):** "not all pixels in the new image are filled with information".
- **Inverse conversion (p27)**, from rectangle pixel (x′, y′) back to the image:
  - α = 2π·x′/(M − 1) − π
  - r = rp + (rs − rp)·y′/(N − 1)
  - x = r·sin(α) + x0
  - y = r·cos(α) + y0
- The rectangle contains only the iris: row 0 is the pupil border and row N − 1 the
  sclera border. "Demarcated zones" (p11) are the parts of it that are really iris.

### 3.7 Iris code (T6 p28–30), report §3.3, `iris_code`
- The iris image I is convolved with the **real part** and with the **imaginary part** of a
  Gabor filter G. Each pixel gives two bits: (p28)
  - **K1 = 1 if Real(Conv(I, G)) > 0, else K1 = 0**
  - **K2 = 1 if Imag(Conv(I, G)) > 0, else K2 = 0**
- **Gabor filter, real part, in the spatial domain (p30):**
  g(x, y; λ, θ, ψ, σ, γ) = exp(−(x′² + γ²y′²) / (2σ²)) · cos(2π·x′/λ + ψ),
  with x′ = x cos θ + y sin θ and y′ = −x sin θ + y cos θ.
  The imaginary part has the same expression with sin instead of cos.
  - x, y: spatial position of the filter
  - λ: wavelength of the cosine factor
  - θ: orientation of the filter
  - ψ: phase offset
  - σ: sigma of the Gaussian envelope
  - γ: spatial aspect ratio
- The assignment statement adds: "Any method can be used, for instance a binarization."

### 3.8 Matching with rotation (T6 p31–32), report §3.4, `compare_codes`
- The matching pipeline (p31): normalisation & cropping → angular conversion → feature
  extraction → matching with rotation.
- X and Y are iris codes of N rows × M columns. Y is shifted circularly by c columns, and
  the columns that leave one side come back on the other (M − c and c on the slide). (p32)
- For 0 ≤ c < M:
  D(X, Y, c) = √( Σ_{x=c}^{M−1} Σ_{y=0}^{N−1} (X(x, y) − Y(x − c, y))² + Σ_{x=0}^{c−1} Σ_{y=0}^{N−1} (X(x, y) − Y(M − c + x, y))² )
- For −M < c < 0: the same, with the roles of X and Y exchanged and −c instead of c.
- The c with the minimum D gives the distance, and c gives the rotation (c·360/M degrees).
- This is the brute-force rotation search of p13.

---

## 4. What the implementation and the report use that the lectures do not contain
These are not in the lectures. In the oral exam they are your own choices to justify.
They are listed here only so you know where the lectures stop.

**Localisation (§3.1):**
- the morphological opening and the Gaussian blur before localisation;
- the **log** grey levels for the pupil search;
- the pupil mask with a −1 ring and 0 corners, instead of a whole −1 square;
- normalising each mask zone by its number of pixels;
- the limbic mask restricted to a 5 px outer ring and to the left and right sectors;
- the concentric-circle assumption.

**Unwrapping (§3.2):**
- dividing by M instead of M − 1;
- bilinear interpolation;
- the valid-pixel mask: top sector, outside the image, reflections ≥ 240.

**Iris code (§3.3):**
- the Gabor parameter values (21×21, σ = 4, λ = 12, γ = 1, θ = 0);
- making the kernels zero-mean;
- circular padding;
- stacking K1 on top of K2.

**Matching (§3.4):**
- the **normalised Hamming distance** with masks (dividing D² by the number of valid bits)
  and its ~0.5 value for unrelated irises;
- limiting the shift to ±20 columns;
- the sign convention of the angle.

**Evaluation (§4.3):**
- **decidability d′** (from Daugman's paper [1], not from the slides);
- the choice of genuine and impostor pairs;
- the "degrees of freedom" argument for the impostor mean.

**References:** Daugman's paper [1] and patent [2] are the slides' basic bibliography
(T6 p6). Statements the report attributes to Daugman (for example, using only the lateral
sectors for the limbic border) come from those references, not from the slides.
