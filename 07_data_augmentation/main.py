import cv2
import numpy as np
from pathlib import Path
from torchvision import transforms

ROOT = Path(__file__).parent
OUT = ROOT / 'outputs'
OUT.mkdir(exist_ok=True)

sample = ROOT.parent / 'datasets' / 'images' / 'checkerboard.png'
if not sample.exists():
    from datasets.generate_samples import create_checkerboard
    sample.parent.mkdir(parents=True, exist_ok=True)
    create_checkerboard(str(sample))

img = cv2.imread(str(sample))

cv2.imwrite(str(OUT / 'orig.png'), img)

# Flip
cv2.imwrite(str(OUT / 'flip_h.png'), cv2.flip(img, 1))
cv2.imwrite(str(OUT / 'flip_v.png'), cv2.flip(img, 0))

# Rotation (OpenCV)
(h,w) = img.shape[:2]
M = cv2.getRotationMatrix2D((w//2,h//2), 30, 1.0)
rot = cv2.warpAffine(img, M, (w,h))
cv2.imwrite(str(OUT / 'rot_30.png'), rot)

# Brightness adjust
bright = cv2.convertScaleAbs(img, alpha=1.2, beta=30)
cv2.imwrite(str(OUT / 'bright.png'), bright)

# Scaling (resize)
small = cv2.resize(img, (w//2, h//2))
cv2.imwrite(str(OUT / 'small.png'), small)

# Random crop
cy = h//4; cx = w//4
crop = img[cy:cy+ h//2, cx:cx + w//2]
cv2.imwrite(str(OUT / 'crop.png'), crop)

print('Saved augmentations to', OUT)
