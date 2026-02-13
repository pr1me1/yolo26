import os

import cv2
import easyocr
import numpy as np
from ultralytics import YOLO


class ImprovedPlateDetector:
    def __init__(self):

        self.model_path = self.get_license_plate_model()
        self.model = YOLO(self.model_path)

        try:
            self.reader = easyocr.Reader(['en'], gpu=True)
        except:
            print("GPU not available, using CPU for OCR (slower)")
            self.reader = easyocr.Reader(['en'], gpu=False)

        print(f"✓ Detector initialized with model: {self.model_path}")

    def get_license_plate_model(self):
        model_dir = "models"
        os.makedirs(model_dir, exist_ok=True)

        custom_model = os.path.join(model_dir, "license_plate_detector.pt")

        if os.path.exists(custom_model):
            print("✓ Using custom license plate model")
            return custom_model

        return "yolov8n.pt"

    def detect_plates_opencv(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        plates = []

        edges = cv2.Canny(gray, 50, 200)
        contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:

            x, y, w, h = cv2.boundingRect(contour)

            aspect_ratio = w / h if h > 0 else 0

            if (2.0 <= aspect_ratio <= 6.0 and
                    w > 60 and h > 15 and
                    w < image.shape[1] * 0.8 and
                    h < image.shape[0] * 0.4):

                roi_edges = edges[y:y + h, x:x + w]
                edge_density = np.sum(roi_edges) / (w * h * 255)

                if edge_density > 0.15:
                    plates.append({
                        'box': (x, y, x + w, y + h),
                        'confidence': min(0.9, edge_density * 2),
                        'method': 'opencv'
                    })

        return plates

    def detect_plates_yolo(self, image, conf=0.25):
        results = self.model(image, conf=conf, verbose=False)

        plates = []
        if len(results) > 0 and len(results[0].boxes) > 0:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            confidences = results[0].boxes.conf.cpu().numpy()

            for box, conf in zip(boxes, confidences):
                x1, y1, x2, y2 = map(int, box)
                plates.append({
                    'box': (x1, y1, x2, y2),
                    'confidence': float(conf),
                    'method': 'yolo'
                })

        return plates

    def detect_plates_hybrid(self, image, conf=0.25):

        yolo_plates = self.detect_plates_yolo(image, conf)

        if len(yolo_plates) > 0:
            print(f"✓ YOLO detected {len(yolo_plates)} plate(s)")
            return yolo_plates

        print("YOLO found no plates, trying OpenCV method...")
        opencv_plates = self.detect_plates_opencv(image)

        if len(opencv_plates) > 0:
            print(f"OpenCV detected {len(opencv_plates)} potential plate(s)")
        else:
            print("No plates detected by either method")

        return opencv_plates

    def preprocess_plate(self, plate_img):
        if plate_img.shape[1] < 100:
            scale = 100 / plate_img.shape[1]
            plate_img = cv2.resize(plate_img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

        gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)

        denoised = cv2.bilateralFilter(gray, 11, 17, 17)

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(denoised)

        _, thresh1 = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        thresh2 = cv2.adaptiveThreshold(
            enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )

        return [enhanced, thresh1, thresh2]

    def extract_text(self, plate_img):
        if plate_img.size == 0:
            return ""

        preprocessed_images = self.preprocess_plate(plate_img)

        all_images = [plate_img] + preprocessed_images

        best_text = ""
        best_confidence = 0

        for img in all_images:
            try:

                results = self.reader.readtext(img, detail=1)

                if results:

                    for (bbox, text, conf) in results:
                        if conf > best_confidence and len(text.strip()) > 0:
                            best_text = text
                            best_confidence = conf
            except:
                continue

        return self.clean_plate_text(best_text)

    def clean_plate_text(self, text):
        if not text:
            return ""

        cleaned = ''.join(c for c in text if c.isalnum() or c.isspace())
        cleaned = ' '.join(cleaned.split())
        return cleaned.upper()

    def detect_and_extract(self, image, roi=None, conf=0.25, use_hybrid=True):

        if roi is not None:
            x1, y1, x2, y2 = roi
            search_image = image[y1:y2, x1:x2].copy()
            offset_x, offset_y = x1, y1
            print(f"Searching in ROI: ({x1}, {y1}) to ({x2}, {y2})")
        else:
            search_image = image
            offset_x, offset_y = 0, 0
            print("Searching in full image")

        if use_hybrid:
            plates = self.detect_plates_hybrid(search_image, conf)
        else:
            plates = self.detect_plates_yolo(search_image, conf)

        results = []
        for plate in plates:
            x1, y1, x2, y2 = plate['box']

            abs_x1 = x1 + offset_x
            abs_y1 = y1 + offset_y
            abs_x2 = x2 + offset_x
            abs_y2 = y2 + offset_y

            plate_img = search_image[y1:y2, x1:x2]

            if plate_img.shape[0] < 15 or plate_img.shape[1] < 30:
                print(f"Skipping small detection: {plate_img.shape}")
                continue

            print(f"Extracting text from plate...")
            text = self.extract_text(plate_img)

            results.append({
                'box': (abs_x1, abs_y1, abs_x2, abs_y2),
                'confidence': plate['confidence'],
                'text': text,
                'method': plate['method']
            })

            print(f"Detected: '{text}' (confidence: {plate['confidence']:.2f})")

        return results
