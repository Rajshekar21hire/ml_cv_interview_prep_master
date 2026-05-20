import numpy as np
import cv2
from pathlib import Path

ROOT = Path(__file__).parent
OUT = ROOT / 'outputs'
OUT.mkdir(exist_ok=True)

# Synthetic keypoints for a stick figure (x,y)
kp = {
    'nose': (250,80),
    'left_shoulder': (200,140),
    'right_shoulder': (300,140),
    'left_elbow': (180,200),
    'right_elbow': (320,200),
    'left_wrist': (170,260),
    'right_wrist': (330,260),
    'left_hip': (220,260),
    'right_hip': (280,260),
    'left_knee': (220,340),
    'right_knee': (280,340),
    'left_ankle': (220,420),
    'right_ankle': (280,420)
}

img = 255 * np.ones((512,512,3), dtype=np.uint8)

# draw keypoints
for name, (x,y) in kp.items():
    cv2.circle(img, (x,y), 6, (0,0,255), -1)
    cv2.putText(img, name, (x+6,y-6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (50,50,50),1)

# skeleton edges
edges = [
    ('nose','left_shoulder'), ('nose','right_shoulder'),
    ('left_shoulder','left_elbow'), ('left_elbow','left_wrist'),
    ('right_shoulder','right_elbow'), ('right_elbow','right_wrist'),
    ('left_shoulder','left_hip'), ('right_shoulder','right_hip'),
    ('left_hip','left_knee'), ('left_knee','left_ankle'),
    ('right_hip','right_knee'), ('right_knee','right_ankle')
]
for a,b in edges:
    x1,y1 = kp[a]
    x2,y2 = kp[b]
    cv2.line(img, (x1,y1), (x2,y2), (0,255,0), 2)

cv2.imwrite(str(OUT / 'synthetic_pose.png'), img)
print('Saved synthetic pose to', OUT / 'synthetic_pose.png')

print('\nNotes:')
print('- Keypoints are 2D (x,y) image coordinates. Pose estimation predicts these from RGB frames.')
print('- 3D/6D pose requires depth or multi-view info; common for robotics.')
