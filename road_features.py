"""Image preparation and features: identical to the training notebook."""
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage
from scipy.stats import skew
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import canny, graycomatrix, graycoprops, hog, local_binary_pattern

GROUPS = ['color', 'texture', 'shape', 'domain']


def border_box(arr, max_frac=0.15):
    """Find uniform black/white bars (screenshot bars, frames) around an image. Returns (left, top, right, bottom)."""
    g = arr.mean(axis=2)
    h, w = g.shape
    def is_bar(mean, std):
        return ((mean < 15) | (mean > 240)) & (std < 3)
    rows, cols = is_bar(g.mean(1), g.std(1)), is_bar(g.mean(0), g.std(0))
    def lead(b, limit):
        n = 0
        while n < min(len(b), limit) and b[n]:
            n += 1
        return n
    t, b = lead(rows, int(h * max_frac)), lead(rows[::-1], int(h * max_frac))
    l, r = lead(cols, int(w * max_frac)), lead(cols[::-1], int(w * max_frac))
    return l, t, w - r, h - b


def extract(img):
    """img: 128x128x3 uint8. Returns the four feature groups as lists."""
    hsv, gray = rgb2hsv(img), rgb2gray(img)
    g8 = (gray * 255).astype(np.uint8)
    # (a)+(b) colour: HSV histograms + mean / std / skewness of each channel
    color = []
    for ch, bins in enumerate([16, 8, 8]):
        x = hsv[..., ch].ravel()
        color += list(np.histogram(x, bins=bins, range=(0, 1))[0] / x.size)
        with np.errstate(all='ignore'):
            sk = float(np.nan_to_num(skew(x)))
        color += [x.mean(), x.std(), sk]
    # (c) texture: LBP histogram + GLCM statistics
    lbp = local_binary_pattern(g8, 8, 1, 'uniform')
    texture = list(np.histogram(lbp, bins=10, range=(0, 10))[0] / lbp.size)
    glcm = graycomatrix(g8 // 8, [1], [0, np.pi / 2], levels=32, symmetric=True, normed=True)
    texture += [float(np.nan_to_num(graycoprops(glcm, p).mean())) for p in
                ['contrast', 'homogeneity', 'energy', 'correlation']]
    # (d) shape: HOG
    shape = list(hog(gray, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2)))
    # domain-specific features for ROADS: look at the lower half of the photo, where the road surface is
    low_h, low_g = hsv[64:], gray[64:]
    road_h, road_g = hsv[64:, 16:112], gray[64:, 16:112]
    hue, sat, val = low_h[..., 0], low_h[..., 1], low_h[..., 2]
    domain = [road_h[..., 1].mean(),                                          # how colourful the road is
              road_h[..., 2].mean(),                                          # brightness of the road
              road_g.std(),                                                   # patchy / uneven surface
              (low_g < 0.25).mean(),                                          # dark patches: potholes, shadows
              ((hue > 0.05) & (hue < 0.17) & (sat > 0.2) & (val > 0.35)).mean(),   # sand / earth colour
              ((sat < 0.15) & (val > 0.2) & (val < 0.75)).mean(),            # grey asphalt colour
              canny(low_g, sigma=2).mean(),                                   # cracks / broken edges
              ndimage.laplace(low_g).var(),                                   # surface roughness
              gray[:43].mean() - low_g.mean()]                                # sky vs road (camera context)
    return {'color': color, 'texture': texture, 'shape': shape, 'domain': [float(d) for d in domain]}


def feature_vector(img):
    f = extract(img)
    return np.array(sum((f[g] for g in GROUPS), []), dtype=np.float32)


def load_image(source):
    """Open an uploaded photo the way the notebook cleans it: orientation, RGB, max 1024 px, borders cropped."""
    with Image.open(source) as im:
        im.draft('RGB', (1024, 1024))
        im = ImageOps.exif_transpose(im).convert('RGB')
    im.thumbnail((1024, 1024))
    l, t, r, b = border_box(np.array(im))
    if (l, t, r, b) != (0, 0, im.size[0], im.size[1]) and r - l > 50 and b - t > 50:
        im = im.crop((l, t, r, b))
    return im


def model_input(im):
    im = im.copy()
    im.thumbnail((256, 256))
    return feature_vector(np.array(im.resize((128, 128))))
