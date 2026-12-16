"""
Iris recognition based on the Daugman method.

Pipeline (one function per step):
    find_iris      step 1  centre, pupil radius (min) and iris radius (max)
    unwrap_iris    step 2  rectangular "unwrapped" iris image
    iris_code      step 3  binary iris code with a Gabor filter
    compare_codes  step 4  distance + rotation angle between two codes
    compare_iris   step 5  whole comparison of two eye images
"""
import cv2
import numpy as np

# ---------------------------------------------------------------- parameters
# Chosen for the MMU images (320x240, pupil radius ~20-30 px, iris ~45-60 px).
PUPIL_RADII = range(15, 41)      # candidate pupil radii (pixels)
IRIS_RADII = range(40, 81)       # candidate iris (limbic) radii (pixels)
RING_WIDTH = 5                   # width of the +1 / -1 rings of the limbic mask
N_RADIAL, M_ANGULAR = 32, 256    # unwrapped image: N rows (radius) x M columns (angle)
GABOR = dict(ksize=21, sigma=4.0, lambd=12.0, gamma=1.0)   # Gabor filter parameters
MAX_SHIFT = 20                   # rotation search: +-20 columns = +-28 degrees


def load_gray(path):
    """Read an image file as an 8-bit grey-level image."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return img


# ---------------------------------------------------------------- step 1
def pupil_mask(r):
    """Pupil mask in a square of half size 1.5r:
        disc d <= r          = +1  (pupil)
        ring r < d <= 1.5r   = -1  (what surrounds the pupil: the iris)
        corners d > 1.5r     =  0  (ignored: they often reach the sclera or eyelids)

    Each zone is divided by its number of pixels, so the response is
    mean(disc) - mean(ring) and different radii can be compared."""
    h = int(1.5 * r)                                  # half size of the square
    y, x = np.mgrid[-h:h + 1, -h:h + 1]
    d2 = x ** 2 + y ** 2
    inside = d2 <= r ** 2
    ring = (d2 > r ** 2) & (d2 <= h ** 2)
    mask = np.zeros(d2.shape, np.float32)
    mask[inside] = 1.0 / inside.sum()
    mask[ring] = -1.0 / ring.sum()
    return mask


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
    # The search uses the logarithm of the grey levels, so the response measures the
    # contrast RATIO between disc and ring, not the difference. In these images the
    # iris/sclera step (~75 -> ~150) is larger than the pupil/iris step (~15 -> ~75),
    # so on plain grey levels the whole iris wins; as a ratio the pupil (x5) beats
    # the iris (x2).
    log_img = np.log1p(smooth)
    best_val, cx, cy, rp = np.inf, 0, 0, 0
    for r in PUPIL_RADII:
        resp = cv2.filter2D(log_img, -1, pupil_mask(r))  # mask is symmetric: conv = corr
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


# ---------------------------------------------------------------- step 2
def unwrap_iris(img, cx, cy, rp, rs, N=N_RADIAL, M=M_ANGULAR):
    """For every pixel (x', y') of the N x M output, take the image pixel
        alpha = 2*pi*x'/M - pi,   r = rp + (rs - rp) * y'/(N-1)
        x = r*sin(alpha) + cx,    y = r*cos(alpha) + cy
    Going from output to input fills every output pixel (no holes).
    Dividing by M (not M-1) makes one column exactly 360/M degrees, without
    repeating the angle -pi/+pi, which the rotation search needs.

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


# ---------------------------------------------------------------- step 3
def gabor_kernels(ksize, sigma, lambd, gamma):
    """Real and imaginary Gabor kernels
        g = exp(-(x'^2 + gamma^2 y'^2) / (2 sigma^2)) * cos(2 pi x'/lambda + psi)
    with theta = 0 (the wave runs along the angle direction); psi = 0 gives the real
    part and psi = pi/2 the imaginary part."""
    real = cv2.getGaborKernel((ksize, ksize), sigma, 0, lambd, gamma, psi=0)
    imag = cv2.getGaborKernel((ksize, ksize), sigma, 0, lambd, gamma, psi=np.pi / 2)
    real -= real.mean()          # zero mean: a uniform zone gives response 0
    imag -= imag.mean()
    return real.astype(np.float32), imag.astype(np.float32)


def iris_code(unwrapped, valid, gabor=GABOR):
    """K1 = Real(Conv(I, G)) > 0, K2 = Imag(Conv(I, G)) > 0.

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


# ---------------------------------------------------------------- step 4
def compare_codes(code1, mask1, code2, mask2, max_shift=MAX_SHIFT):
    """Shift code2 circularly by c columns (Y(x - c, y)) and keep the best c.

    D(X, Y, c)^2 = sum (X(x, y) - Y(x - c, y))^2 is the number of different bits.
    We divide it by the number of bits compared (valid in both codes): the
    normalised Hamming distance, 0 = identical, ~0.5 = unrelated.

    Returns (distance, angle in degrees).
    The angle is the rotation of image 2 relative to image 1, positive =
    counter-clockwise on screen (the same convention as cv2.getRotationMatrix2D).
    The angle alpha of unwrap_iris grows counter-clockwise on screen, so a
    rotation of image 2 by +k columns moves its code by +k columns; the best
    shift c is the correction that moves it back (c = -k), so the rotation is -c."""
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
    return best_hd, -best_c * 360.0 / code1.shape[1]


# ---------------------------------------------------------------- step 5
def draw_iris(img, cx, cy, rp, rs):
    """Colour copy of the image with the iris zone highlighted."""
    out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    cv2.circle(out, (cx, cy), rp, (0, 255, 0), 1)        # pupil border: green
    cv2.circle(out, (cx, cy), rs, (0, 0, 255), 1)        # limbic border: red
    cv2.drawMarker(out, (cx, cy), (255, 0, 0), cv2.MARKER_CROSS, 6)
    return out


def process(img):
    """Steps 1 to 3 for one image."""
    cx, cy, rp, rs = find_iris(img)
    unwrapped, valid = unwrap_iris(img, cx, cy, rp, rs)
    code, mask = iris_code(unwrapped, valid)
    return dict(centre=(cx, cy), radii=(rp, rs), unwrapped=unwrapped,
                code=code, mask=mask, highlighted=draw_iris(img, cx, cy, rp, rs))


def compare_iris(path1, path2):
    """Step 5: compare two eye images and return all the information."""
    a, b = process(load_gray(path1)), process(load_gray(path2))
    distance, angle = compare_codes(a["code"], a["mask"], b["code"], b["mask"])
    return dict(distance=distance, angle=angle,
                centre1=a["centre"], centre2=b["centre"],
                radius1=a["radii"], radius2=b["radii"],
                image1=a["highlighted"], image2=b["highlighted"],
                iris1=a, iris2=b)
