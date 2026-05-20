"""
Generate small sample images used by POCs. Run this once if you don't have sample images.
"""
import os
import numpy as np
import cv2

OUT = os.path.join(os.path.dirname(__file__), 'images')
os.makedirs(OUT, exist_ok=True)

def create_checkerboard(path, size=256):
    n = size//8
    board = np.zeros((size, size), dtype=np.uint8)
    s = size // n
    for i in range(n):
        for j in range(n):
            if (i+j)%2==0:
                board[i*s:(i+1)*s, j*s:(j+1)*s] = 255
    cv2.imwrite(path, board)

def create_text_image(path, size=(600,200)):
    img = 255 * np.ones((size[1], size[0],3), dtype=np.uint8)
    cv2.putText(img, 'Sample Document: 12345', (10,100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,0),2)
    # add noise
    noise = (np.random.randn(*img.shape) * 10).astype(np.int16)
    noisy = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    cv2.imwrite(path, noisy)

if __name__ == '__main__':
    create_checkerboard(os.path.join(OUT, 'checkerboard.png'))
    create_text_image(os.path.join(OUT, 'document_noisy.png'))
    print('Sample images created in', OUT)
