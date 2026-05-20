"""Image Preprocessing comparison
"""
import cv2
import numpy as np
from pathlib import Path

ROOT = Path(__file__).parent
OUT = ROOT / 'outputs'
OUT.mkdir(exist_ok=True)

sample = ROOT.parent / 'datasets' / 'images' / 'checkerboard.png'
if not sample.exists():
    from datasets.generate_samples import create_checkerboard
    sample.parent.mkdir(parents=True, exist_ok=True)
    create_checkerboard(str(sample))

img = cv2.imread(str(sample))
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Gaussian blur
g = cv2.GaussianBlur(gray, (7,7), 1.5)
cv2.imwrite(str(OUT / 'gaussian.png'), g)

# Median blur
m = cv2.medianBlur(gray, 5)
cv2.imwrite(str(OUT / 'median.png'), m)

# Bilateral filter (preserves edges)
b = cv2.bilateralFilter(img, 9, 75, 75)
cv2.imwrite(str(OUT / 'bilateral.png'), b)

# Thresholding (global)
_, th = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
cv2.imwrite(str(OUT / 'threshold.png'), th)

# Adaptive threshold
ath = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, 4)
cv2.imwrite(str(OUT / 'adaptive_threshold.png'), ath)

# Morphology: close
k = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
closed = cv2.morphologyEx(th, cv2.MORPH_CLOSE, k)
cv2.imwrite(str(OUT / 'morph_close.png'), closed)

# Sharpening kernel
kernel = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
sharp = cv2.filter2D(gray, -1, kernel)
cv2.imwrite(str(OUT / 'sharpen.png'), sharp)

# Contrast enhancement using CLAHE
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
cl = clahe.apply(gray)
cv2.imwrite(str(OUT / 'clahe.png'), cl)

print('Saved comparison outputs to', OUT)
