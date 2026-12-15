"""
Iris recognition - Daugman method as presented in the T6 slides.

Pipeline (one function per step of the exercise):
    find_iris      step 2  centre, pupil radius (min) and iris radius (max)     slide p24
    unwrap_iris    step 3  rectangular "unwrapped" iris image                     slide p27
    iris_code      step 4  binary iris code with a Gabor filter                   slides p28-30
    compare_codes  step 5  distance + rotation angle between two codes            slide p32
    compare_iris   step 6  whole comparison of two eye images
"""
import cv2
import numpy as np

# ---------------------------------------------------------------- parameters
# Chosen for the MMU images (320x240, pupil radius ~20-30 px, iris ~45-60 px).
PUPIL_RADII = range(15, 41)      # candidate pupil radii (pixels)
IRIS_RADII = range(40, 81)       # candidate iris (limbic) radii (pixels)
RING_WIDTH = 5                   # width of the +1 / -1 rings of the limbic mask
N_RADIAL, M_ANGULAR = 32, 256    # unwrapped image: N rows (radius) x M columns (angle)
GABOR = dict(ksize=21, sigma=4.0, lambd=12.0, gamma=1.0)   # slide p30 parameters
MAX_SHIFT = 20                   # rotation search: +-20 columns = +-28 degrees


def load_gray(path):
    """Read an image file as an 8-bit grey-level image."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return img


# ---------------------------------------------------------------- step 2
def pupil_mask(r):
    """Slide p24 pupil mask: disc of radius r = +1 (black), rest of the square = -1 (white).

    Each zone is divided by its number of pixels, so the response is
    mean(inside) - mean(outside) and different radii can be compared."""
    h = int(1.5 * r)                                  # half size of the square
    y, x = np.mgrid[-h:h + 1, -h:h + 1]
    inside = x ** 2 + y ** 2 <= r ** 2
    return np.where(inside, 1.0 / inside.sum(), -1.0 / (~inside).sum()).astype(np.float32)


def find_iris(img):
    """Return (cx, cy, rp, rs): iris centre, pupil radius (min) and iris radius (max)."""
    # Remove the small bright reflections in the pupil (opening) and smooth the noise.
    # This image is only used to localise; the unwrapping uses the original image.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    smooth = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)
    smooth = cv2.GaussianBlur(smooth, (5, 5), 0).astype(np.float32)
    H, W = smooth.shape

    # Pupil: convolve with the mask of every radius; the minimum gives centre and radius
    # (dark disc surrounded by brighter pixels).
    best_val, cx, cy, rp = np.inf, 0, 0, 0
    for r in PUPIL_RADII:
        resp = cv2.filter2D(smooth, -1, pupil_mask(r))   # mask is symmetric: conv = corr
        b = int(1.5 * r)
        inner = resp[b:H - b, b:W - b]                   # only where the mask fits in the image
        y, x = np.unravel_index(np.argmin(inner), inner.shape)
        if inner[y, x] < best_val:
            best_val, cx, cy, rp = inner[y, x], x + b, y + b, r

    # Limbic border: ring mask centred on the pupil centre (pupil and iris assumed
    # concentric, so the convolution is only evaluated at that point).
    # +1 ring just inside R (iris), -1 ring just outside R (sclera), 0 elsewhere.
    # Only the left and right 90-degree sectors are used: top and bottom are often
    # covered by the eyelids and eyelashes.
    yy, xx = np.mgrid[0:H, 0:W]
    d = np.hypot(xx - cx, yy - cy)
    lateral = np.abs(yy - cy) <= np.abs(xx - cx)
    best_val, rs = np.inf, min(IRIS_RADII)
    for R in IRIS_RADII:
        if R < rp + 15:                                  # iris must be clearly larger than pupil
            continue
        ring = lateral & (d > R - RING_WIDTH) & (d <= R)
        out = lateral & (d > R) & (d <= R + RING_WIDTH)
        if not ring.any() or not out.any():
            continue
        val = smooth[ring].mean() - smooth[out].mean()   # dark iris / bright sclera -> negative
        if val < best_val:
            best_val, rs = val, R
    return int(cx), int(cy), int(rp), int(rs)


# ---------------------------------------------------------------- step 3
def unwrap_iris(img, cx, cy, rp, rs, N=N_RADIAL, M=M_ANGULAR):
    """Slide p27: for every pixel (x', y') of the N x M output, take the image pixel
        alpha = 2*pi*x'/M - pi,   r = rp + (rs - rp) * y'/(N-1)
        x = r*sin(alpha) + cx,    y = r*cos(alpha) + cy
    (going from output to input fills every output pixel, the problem of slide p26).
    We divide by M instead of M-1 so that the first and last columns are not the same
    angle: one column = exactly 360/M degrees, which the rotation search needs.

    Returns the unwrapped image and a mask of valid pixels."""
    yp, xp = np.mgrid[0:N, 0:M].astype(np.float32)
    alpha = 2 * np.pi * xp / M - np.pi
    r = rp + (rs - rp) * yp / (N - 1)
    map_x = (r * np.sin(alpha) + cx).astype(np.float32)
    map_y = (r * np.cos(alpha) + cy).astype(np.float32)
    unwrapped = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    H, W = img.shape
    valid = ((np.abs(alpha) < 3 * np.pi / 4)             # drop top 90 deg (upper eyelid)
             & (map_x >= 0) & (map_x <= W - 1) & (map_y >= 0) & (map_y <= H - 1)
             & (unwrapped < 240))                        # drop specular reflections
    return unwrapped, valid


# ---------------------------------------------------------------- step 4
def gabor_kernels(ksize, sigma, lambd, gamma):
    """Real and imaginary Gabor kernels (slide p30, theta = 0: the wave runs along
    the angle direction). The imaginary part is the same with psi = pi/2."""
    real = cv2.getGaborKernel((ksize, ksize), sigma, 0, lambd, gamma, psi=0)
    imag = cv2.getGaborKernel((ksize, ksize), sigma, 0, lambd, gamma, psi=np.pi / 2)
    real -= real.mean()          # zero mean: a uniform zone gives response 0
    imag -= imag.mean()
    return real.astype(np.float32), imag.astype(np.float32)


def iris_code(unwrapped, valid, gabor=GABOR):
    """Slides p28-29: K1 = Real(Conv(I, G)) > 0, K2 = Imag(Conv(I, G)) > 0.

    Returns the code (2N x M bits: K1 on top of K2) and its mask (2N x M)."""
    I = unwrapped.astype(np.float32)
    I -= I[valid].mean() if valid.any() else I.mean()
    pad = gabor["ksize"] // 2
    # The angle axis is circular -> wrap left/right; radius axis -> repeat the edge rows
    P = np.pad(I, ((0, 0), (pad, pad)), mode="wrap")
    P = np.pad(P, ((pad, pad), (0, 0)), mode="edge")
    real_k, imag_k = gabor_kernels(**gabor)
    re = cv2.filter2D(P, -1, real_k)[pad:-pad, pad:-pad]
    im = cv2.filter2D(P, -1, imag_k)[pad:-pad, pad:-pad]
    code = np.vstack([re > 0, im > 0])
    mask = np.vstack([valid, valid])
    return code, mask


# ---------------------------------------------------------------- step 5
def compare_codes(code1, mask1, code2, mask2, max_shift=MAX_SHIFT):
    """Slide p32: shift code2 circularly by c columns (Y(x - c, y)) and keep the best c.

    For bits, (X - Y)^2 is 1 when the bits differ, so the slide's D^2 is the number
    of different bits. We divide it by the number of bits compared (valid in both
    codes): the normalised Hamming distance, 0 = identical, ~0.5 = unrelated.

    Returns (distance, angle in degrees)."""
    best_hd, best_c = 1.0, 0
    for c in range(-max_shift, max_shift + 1):
        c2 = np.roll(code2, c, axis=1)
        m2 = np.roll(mask2, c, axis=1)
        both = mask1 & m2
        n = np.count_nonzero(both)
        if n == 0:
            continue
        hd = np.count_nonzero((code1 != c2) & both) / n
        if hd < best_hd:
            best_hd, best_c = hd, c
    return best_hd, best_c * 360.0 / code1.shape[1]


# ---------------------------------------------------------------- step 6
def draw_iris(img, cx, cy, rp, rs):
    """Colour copy of the image with the iris zone highlighted."""
    out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    cv2.circle(out, (cx, cy), rp, (0, 255, 0), 1)        # pupil border: green
    cv2.circle(out, (cx, cy), rs, (0, 0, 255), 1)        # limbic border: red
    cv2.drawMarker(out, (cx, cy), (255, 0, 0), cv2.MARKER_CROSS, 6)
    return out


def process(img):
    """Steps 2 to 4 for one image."""
    cx, cy, rp, rs = find_iris(img)
    unwrapped, valid = unwrap_iris(img, cx, cy, rp, rs)
    code, mask = iris_code(unwrapped, valid)
    return dict(centre=(cx, cy), radii=(rp, rs), unwrapped=unwrapped,
                code=code, mask=mask, highlighted=draw_iris(img, cx, cy, rp, rs))


def compare_iris(path1, path2):
    """Step 6: compare two eye images and return all the information."""
    a, b = process(load_gray(path1)), process(load_gray(path2))
    distance, angle = compare_codes(a["code"], a["mask"], b["code"], b["mask"])
    return dict(distance=distance, angle=angle,
                centre1=a["centre"], centre2=b["centre"],
                radius1=a["radii"], radius2=b["radii"],
                image1=a["highlighted"], image2=b["highlighted"],
                iris1=a, iris2=b)
