# 02 - OCR Preprocessing Pipeline

This POC demonstrates a small OCR preprocessing pipeline and uses `pytesseract` to extract text.

Prerequisites:
- Install Tesseract on your system and make sure `tesseract` is on PATH. On Windows install from: https://github.com/tesseract-ocr/tesseract

Run:

```bash
python main.py
```

Outputs are saved in `outputs/` and console prints the extracted text.

Interview tips: explain why each preprocessing step helps OCR reliability.
