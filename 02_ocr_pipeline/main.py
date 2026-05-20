"""Simple OCR preprocessing pipeline using OpenCV + pytesseract
"""
import os
from pathlib import Path
import cv2
import numpy as np
try:
    import pytesseract
except Exception:
    pytesseract = None

ROOT = Path(__file__).parent
OUT = ROOT / 'outputs'
OUT.mkdir(exist_ok=True)

sample = ROOT.parent / 'datasets' / 'images' / 'document_noisy.png'
if not sample.exists():
    from datasets.generate_samples import create_text_image
    sample.parent.mkdir(parents=True, exist_ok=True)
    create_text_image(str(sample))

img = cv2.imread(str(sample))
if img is None:
    raise RuntimeError('Failed to load sample document: ' + str(sample))

cv2.imwrite(str(OUT / 'input.png'), img)

# Grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Denoise using median blur (good for salt-and-pepper noise)
denoised = cv2.medianBlur(gray, 3)

# Adaptive thresholding handles variable lighting
th = cv2.adaptiveThreshold(denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                           cv2.THRESH_BINARY, 11, 2)

# Morphology: open to remove small noise, then close to join characters
k = cv2.getStructuringElement(cv2.MORPH_RECT, (2,2))
opened = cv2.morphologyEx(th, cv2.MORPH_OPEN, k)
closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, k)

cv2.imwrite(str(OUT / 'gray.png'), gray)
cv2.imwrite(str(OUT / 'denoised.png'), denoised)
cv2.imwrite(str(OUT / 'adaptive_threshold.png'), th)
cv2.imwrite(str(OUT / 'morphology.png'), closed)

# Simple deskew: compute moments on thresholded image
coords = np.column_stack(np.where(closed > 0))
angle = 0.0
if coords.size:
    rect = cv2.minAreaRect(coords)
    angle = rect[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    (h,w) = closed.shape
    M = cv2.getRotationMatrix2D((w//2,h//2), angle, 1.0)
    deskewed = cv2.warpAffine(closed, M, (w,h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    cv2.imwrite(str(OUT / 'deskewed.png'), deskewed)
else:
    deskewed = closed

extracted = ''
if pytesseract is None:
    extracted = '[pytesseract not installed in env]'
else:
    # pass image as PIL-like array (pytesseract accepts OpenCV images)
    extracted = pytesseract.image_to_string(deskewed)

print('Estimated deskew angle: {:.2f}'.format(angle))
print('\nExtracted text:')
print(extracted)
