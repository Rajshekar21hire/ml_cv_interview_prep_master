# 04 - YOLO Object Detection (Ultralytics YOLOv8)

This POC shows how to run inference with a pretrained YOLOv8 model (requires `ultralytics`).

Run:

```bash
python main.py
```

Notes:
- If `ultralytics` is not installed the script will prompt; install with `pip install ultralytics`.
- This example uses a small synthetic image if no sample image is provided.

Interview tips: explain IoU, confidence thresholds, NMS, and trade-offs between model size and speed.
