"""OpenCV Basics POC

Runs several simple operations and writes outputs to ./outputs
"""
import os
import cv2
import numpy as np
from pathlib import Path

ROOT = Path(__file__).parent
OUT = ROOT / 'outputs'
OUT.mkdir(exist_ok=True)

# Load or generate sample image
sample = ROOT.parent / 'datasets' / 'images' / 'checkerboard.png'
if not sample.exists():
    # create sample if missing
    from datasets.generate_samples import create_checkerboard
    sample.parent.mkdir(parents=True, exist_ok=True)
    create_checkerboard(str(sample))

img = cv2.imread(str(sample))
if img is None:
    raise RuntimeError('Failed to load sample image: ' + str(sample))

print('Loaded image shape:', img.shape)

# Grayscale conversion
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
cv2.imwrite(str(OUT / 'gray.png'), gray)

# Resize (scale down by half)
resized = cv2.resize(img, (img.shape[1]//2, img.shape[0]//2))
cv2.imwrite(str(OUT / 'resized.png'), resized)

# Crop center region
h, w = img.shape[:2]
crop = img[h//4: h*3//4, w//4: w*3//4]
cv2.imwrite(str(OUT / 'crop.png'), crop)

# Blur (Gaussian)
blur = cv2.GaussianBlur(img, (7,7), 1.5)
cv2.imwrite(str(OUT / 'gaussian_blur.png'), blur)

# Edge detection (Canny)
edges = cv2.Canny(gray, 50, 150)
cv2.imwrite(str(OUT / 'edges.png'), edges)

# Contour detection (find in binary image)
_, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
contour_img = img.copy()
cv2.drawContours(contour_img, contours, -1, (0,255,0), 2)
cv2.imwrite(str(OUT / 'contours.png'), contour_img)

# Histogram equalization (grayscale)
equalized = cv2.equalizeHist(gray)
cv2.imwrite(str(OUT / 'equalized.png'), equalized)

print('Outputs written to', OUT)

# Explanation prints for interview prep
print('\nQuick notes:')
print('- Images are arrays: shape=(H,W,channels).')
print('- Grayscale reduces channels to single intensity channel.')
print('- Blurring removes high-frequency noise; useful before thresholding.')
print('- Canny detects edges using gradients and non-maximum suppression.')
print('- Contours are found on binary masks; useful for shape analysis.')
print('- Histogram equalization improves global contrast by redistributing intensities.')
