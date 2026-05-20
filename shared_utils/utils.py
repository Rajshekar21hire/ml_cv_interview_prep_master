import os
import cv2

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def save_image(path, img):
    ensure_dir(os.path.dirname(path) or '.')
    cv2.imwrite(path, img)
