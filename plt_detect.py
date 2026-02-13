import cv2
import easyocr
import numpy as np
from ultralytics import YOLO


class PlateDetector:
    def __init__(self, model_path="yolov8n.pt", use_custom_model=False):
        if use_custom_model:

            self.model = YOLO(model_path)
        else:
            self.model = YOLO(model_path)

        self.reader = easyocr.Reader(['en'], gpu=True)

    def detect(self, image, conf=0.4):
        results = self.model(image, conf=conf)
        return results[0].boxes.xyxy.cpu().numpy()

    def detect_plates(self, image, conf=0.25):
        results = self.model(image, conf=conf)
        boxes = results[0].boxes.xyxy.cpu().numpy()
        confidences = results[0].boxes.conf.cpu().numpy()
        return boxes, confidences

    def preprocess_plate(self, plate_img):

        gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)

        denoised = cv2.bilateralFilter(gray, 11, 17, 17)

        thresh = cv2.adaptiveThreshold(
            denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        morph = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

        return morph

    def extract_text(self, plate_img, preprocess=True):
        if preprocess:

            processed = self.preprocess_plate(plate_img)

            result_orig = self.reader.readtext(plate_img, detail=0)

            result_proc = self.reader.readtext(processed, detail=0)

            text_orig = ' '.join(result_orig).strip()
            text_proc = ' '.join(result_proc).strip()

            return text_orig if len(text_orig) >= len(text_proc) else text_proc
        else:
            result = self.reader.readtext(plate_img, detail=0)
            return ' '.join(result).strip()

    def clean_plate_text(self, text):

        cleaned = ''.join(c for c in text if c.isalnum() or c.isspace())
        cleaned = ' '.join(cleaned.split())
        return cleaned.upper()

    def detect_and_extract(self, image, roi=None):

        if roi is not None:
            x1, y1, x2, y2 = roi
            search_image = image[y1:y2, x1:x2].copy()
            offset_x, offset_y = x1, y1
        else:
            search_image = image
            offset_x, offset_y = 0, 0

        boxes, confidences = self.detect_plates(search_image)

        results = []
        for box, conf in zip(boxes, confidences):
            bx1, by1, bx2, by2 = map(int, box)

            abs_box = (bx1 + offset_x, by1 + offset_y,
                       bx2 + offset_x, by2 + offset_y)

            plate_img = search_image[by1:by2, bx1:bx2]

            if plate_img.shape[0] < 20 or plate_img.shape[1] < 40:
                continue

            text = self.extract_text(plate_img)
            cleaned_text = self.clean_plate_text(text)

            results.append({
                'box': abs_box,
                'confidence': float(conf),
                'text': cleaned_text,
                'raw_text': text
            })

        return results
