"""YOLOv8 inference example using ultralytics
"""
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).parent
OUT = ROOT / 'outputs'
OUT.mkdir(exist_ok=True)

sample = ROOT / 'sample_objects.png'
if not sample.exists():
    # create a simple synthetic image with shapes to detect
    img = 255 * np.ones((512, 512, 3), dtype=np.uint8)
    cv2.rectangle(img, (50,50), (200,200), (0,0,255), -1)  # red box
    cv2.circle(img, (350,150), 60, (0,255,0), -1)  # green circle
    cv2.rectangle(img, (250,300), (450,450), (255,0,0), -1)  # blue box
    cv2.imwrite(str(sample), img)

try:
    from ultralytics import YOLO
except Exception as e:
    print('Please install ultralytics: pip install ultralytics')
    raise

# load a small pretrained model
model = YOLO('yolov8n.pt')

res = model.predict(str(sample), save=False)
# res is a list of Results; take first
boxes = res[0].boxes
img = cv2.imread(str(sample))

for box in boxes.data.tolist():
    x1, y1, x2, y2, conf, cls = box
    x1,y1,x2,y2 = map(int, [x1,y1,x2,y2])
    cv2.rectangle(img, (x1,y1), (x2,y2), (0,255,255), 2)
    cv2.putText(img, f'{int(cls)}:{conf:.2f}', (x1, y1-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255),1)

cv2.imwrite(str(OUT / 'yolo_result.png'), img)
print('Saved result to', OUT / 'yolo_result.png')
