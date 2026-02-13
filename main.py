import json
import os
import sys
from datetime import datetime

import cv2
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QPixmap, QImage, QFont
from PyQt5.QtWidgets import (QApplication, QWidget, QPushButton, QVBoxLayout,
                             QHBoxLayout, QFileDialog, QLabel, QTextEdit,
                             QGroupBox, QSlider, QCheckBox, QMessageBox,
                             QTableWidget, QTableWidgetItem, QSplitter,
                             QProgressBar)

from roi_det import ImprovedPlateDetector
from roi_widg import ROIWidget


class DetectionThread(QThread):
    finished = pyqtSignal(list)
    progress = pyqtSignal(str)

    def __init__(self, detector, image, roi, conf, use_hybrid):
        super().__init__()
        self.detector = detector
        self.image = image
        self.roi = roi
        self.conf = conf
        self.use_hybrid = use_hybrid

    def run(self):
        self.progress.emit("Detecting license plates...")
        results = self.detector.detect_and_extract(
            self.image, self.roi, self.conf, self.use_hybrid
        )
        self.finished.emit(results)


class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Auto License Plate Detection System")
        self.resize(1400, 900)

        self.image = None
        self.original_image = None
        self.detector = None
        self.detection_results = []
        self.save_dir = "detected_plates"
        self.detection_thread = None

        os.makedirs(self.save_dir, exist_ok=True)

        self.init_ui()
        self.initialize_detector()

    def init_ui(self):
        main_layout = QHBoxLayout()

        left_panel = QVBoxLayout()

        self.label = ROIWidget()
        self.label.setMinimumSize(800, 600)
        left_panel.addWidget(self.label)

        btn_layout1 = QHBoxLayout()

        self.btn_load = QPushButton("Load Image")
        self.btn_load.clicked.connect(self.load_image)
        self.btn_load.setToolTip("Load an image file")

        self.btn_auto_detect = QPushButton("Auto-Detect Plates")
        self.btn_auto_detect.clicked.connect(self.auto_detect)
        self.btn_auto_detect.setEnabled(False)
        self.btn_auto_detect.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold;")

        self.btn_detect_roi = QPushButton("🔍 Detect in ROI Only")
        self.btn_detect_roi.clicked.connect(self.detect_roi)
        self.btn_detect_roi.setEnabled(False)

        btn_layout1.addWidget(self.btn_load)
        btn_layout1.addWidget(self.btn_auto_detect)
        btn_layout1.addWidget(self.btn_detect_roi)

        btn_layout2 = QHBoxLayout()

        self.btn_clear_roi = QPushButton("Clear ROI")
        self.btn_clear_roi.clicked.connect(self.clear_roi)

        self.btn_reset = QPushButton("Reset Image")
        self.btn_reset.clicked.connect(self.reset_image)
        self.btn_reset.setEnabled(False)

        self.btn_save = QPushButton("Save Results")
        self.btn_save.clicked.connect(self.save_results)
        self.btn_save.setEnabled(False)

        btn_layout2.addWidget(self.btn_clear_roi)
        btn_layout2.addWidget(self.btn_reset)
        btn_layout2.addWidget(self.btn_save)

        left_panel.addLayout(btn_layout1)
        left_panel.addLayout(btn_layout2)

        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        left_panel.addWidget(self.progress_bar)

        self.status_label = QLabel("Initializing detector...")
        self.status_label.setStyleSheet("padding: 5px; background-color: #f0f0f0;")
        left_panel.addWidget(self.status_label)

        right_panel = QVBoxLayout()

        info_group = QGroupBox("How It Works")
        info_layout = QVBoxLayout()
        info_text = QLabel(
            "<b>AUTO-DETECT MODE (Recommended):</b><br>"
            "• System automatically finds all license plates<br>"
            "• No ROI needed - scans entire image<br>"
            "• Uses hybrid YOLO + OpenCV detection<br><br>"
            "<b>ROI MODE (Optional):</b><br>"
            "• Draw a box to limit search area<br>"
            "• Useful for specific regions or multiple attempts<br>"
            "• Can improve speed on large images"
        )
        info_text.setWordWrap(True)
        info_layout.addWidget(info_text)
        info_group.setLayout(info_layout)
        right_panel.addWidget(info_group)

        settings_group = QGroupBox("Detection Settings")
        settings_layout = QVBoxLayout()

        conf_layout = QHBoxLayout()
        conf_layout.addWidget(QLabel("Confidence:"))
        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setMinimum(10)
        self.conf_slider.setMaximum(70)
        self.conf_slider.setValue(25)
        self.conf_slider.setTickInterval(10)
        self.conf_slider.setTickPosition(QSlider.TicksBelow)
        self.conf_label = QLabel("0.25")
        self.conf_slider.valueChanged.connect(
            lambda v: self.conf_label.setText(f"{v / 100:.2f}")
        )
        conf_layout.addWidget(self.conf_slider)
        conf_layout.addWidget(self.conf_label)
        settings_layout.addLayout(conf_layout)

        self.hybrid_check = QCheckBox("Enable Hybrid Detection (YOLO + OpenCV)")
        self.hybrid_check.setChecked(True)
        self.hybrid_check.setToolTip("Use both YOLO and OpenCV for better detection")
        settings_layout.addWidget(self.hybrid_check)

        settings_group.setLayout(settings_layout)
        right_panel.addWidget(settings_group)

        results_group = QGroupBox("📊 Detection Results")
        results_layout = QVBoxLayout()

        self.results_table = QTableWidget()
        self.results_table.setColumnCount(5)
        self.results_table.setHorizontalHeaderLabels(['#', 'Plate Text', 'Confidence', 'Method', 'Location'])
        self.results_table.horizontalHeader().setStretchLastSection(True)
        self.results_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.results_table.setSelectionBehavior(QTableWidget.SelectRows)
        results_layout.addWidget(self.results_table)

        results_group.setLayout(results_layout)
        right_panel.addWidget(results_group)

        log_group = QGroupBox("Detection Log")
        log_layout = QVBoxLayout()
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(150)
        log_layout.addWidget(self.log_text)
        log_group.setLayout(log_layout)
        right_panel.addWidget(log_group)

        splitter = QSplitter(Qt.Horizontal)
        left_widget = QWidget()
        left_widget.setLayout(left_panel)
        right_widget = QWidget()
        right_widget.setLayout(right_panel)

        splitter.addWidget(left_widget)
        splitter.addWidget(right_widget)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 1)

        main_layout.addWidget(splitter)
        self.setLayout(main_layout)

    def initialize_detector(self):

        try:
            self.log("Initializing license plate detector...")
            self.detector = ImprovedPlateDetector()
            self.status_label.setText("✓ Ready! Load an image to begin.")
            self.log("✓ Detector initialized successfully")
        except Exception as e:
            self.log(f"✗ Error initializing detector: {e}")
            QMessageBox.critical(self, "Error", f"Failed to initialize detector:\n{e}")

    def log(self, message):

        timestamp = datetime.now().strftime("%H:%M:%S")
        self.log_text.append(f"[{timestamp}] {message}")

    def load_image(self):

        file, _ = QFileDialog.getOpenFileName(
            self, "Select Image", "",
            "Images (*.png *.jpg *.jpeg *.bmp);;All Files (*)"
        )
        if file:
            self.image = cv2.imread(file)
            if self.image is None:
                QMessageBox.warning(self, "Error", "Failed to load image!")
                return

            self.original_image = self.image.copy()
            self.show_image(self.image)
            self.btn_auto_detect.setEnabled(True)
            self.btn_detect_roi.setEnabled(True)
            self.btn_reset.setEnabled(True)
            self.status_label.setText(f"✓ Image loaded - Click 'Auto-Detect' to find plates")
            self.log(f"Loaded: {os.path.basename(file)} ({self.image.shape[1]}x{self.image.shape[0]})")

            self.detection_results = []
            self.results_table.setRowCount(0)

    def show_image(self, img):

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, _ = rgb.shape
        qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg)

        scaled_pixmap = pixmap.scaled(
            self.label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        self.label.setPixmap(scaled_pixmap)
        self.label.original_size = (w, h)

    def clear_roi(self):

        self.label.clear_roi()
        self.log("ROI cleared")

    def reset_image(self):

        if self.original_image is not None:
            self.image = self.original_image.copy()
            self.show_image(self.image)
            self.detection_results = []
            self.results_table.setRowCount(0)
            self.log("Image reset")

    def auto_detect(self):

        if self.image is None or self.detector is None:
            return

        self.log("=" * 50)
        self.log("🤖 STARTING AUTO-DETECTION")
        self.log("=" * 50)
        self.status_label.setText("🔍 Detecting plates automatically...")

        self.run_detection(roi=None)

    def detect_roi(self):

        if self.image is None or self.detector is None:
            return

        if not self.label.has_roi():
            QMessageBox.warning(
                self, "No ROI",
                "Please draw an ROI first by clicking and dragging on the image,\n"
                "or use 'Auto-Detect Plates' to scan the entire image."
            )
            return

        roi_rect = self.label.get_scaled_roi()
        if roi_rect is None:
            QMessageBox.warning(self, "Error", "Invalid ROI!")
            return

        self.log("=" * 50)
        self.log("DETECTING IN ROI")
        self.log("=" * 50)
        self.status_label.setText("🔍 Detecting in ROI...")

        self.run_detection(roi=roi_rect)

    def run_detection(self, roi=None):
        if self.detection_thread and self.detection_thread.isRunning():
            return

        conf = self.conf_slider.value() / 100
        use_hybrid = self.hybrid_check.isChecked()

        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)

        self.btn_auto_detect.setEnabled(False)
        self.btn_detect_roi.setEnabled(False)

        self.detection_thread = DetectionThread(
            self.detector, self.image, roi, conf, use_hybrid
        )
        self.detection_thread.finished.connect(self.on_detection_complete)
        self.detection_thread.progress.connect(self.log)
        self.detection_thread.start()

    def on_detection_complete(self, results):

        self.progress_bar.setVisible(False)
        self.btn_auto_detect.setEnabled(True)
        self.btn_detect_roi.setEnabled(True)

        self.detection_results = results

        if not results:
            self.log("✗ No license plates detected")
            self.status_label.setText("✗ No plates found - Try adjusting confidence or drawing an ROI")
            QMessageBox.information(
                self, "No Detections",
                "No license plates detected.\n\n"
                "Tips:\n"
                "• Lower the confidence threshold\n"
                "• Ensure plates are clearly visible\n"
                "• Try drawing an ROI around the plate area\n"
                "• Enable hybrid detection mode"
            )
            return

        result_image = self.image.copy()
        for i, result in enumerate(results):
            x1, y1, x2, y2 = result['box']
            text = result['text'] or "?"
            conf = result['confidence']
            method = result.get('method', 'unknown')

            if method == 'yolo':
                color = (0, 255, 0)
            else:
                color = (255, 165, 0)

            cv2.rectangle(result_image, (x1, y1), (x2, y2), color, 3)

            label = f"#{i + 1}: {text}"
            (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(result_image, (x1, y1 - label_h - 10), (x1 + label_w, y1), color, -1)
            cv2.putText(result_image, label, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

            conf_text = f"{conf:.0%} ({method})"
            cv2.putText(result_image, conf_text, (x1, y2 + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        self.image = result_image
        self.show_image(self.image)

        self.update_results_table()

        self.log(f"✓ Detected {len(results)} plate(s)")
        self.status_label.setText(f"✓ Found {len(results)} license plate(s)!")
        self.btn_save.setEnabled(True)

    def update_results_table(self):
        self.results_table.setRowCount(len(self.detection_results))

        for i, result in enumerate(self.detection_results):

            self.results_table.setItem(i, 0, QTableWidgetItem(str(i + 1)))

            text = result['text'] or "(unreadable)"
            text_item = QTableWidgetItem(text)
            font = QFont()
            font.setBold(True)
            if not result['text']:
                font.setItalic(True)
            text_item.setFont(font)
            self.results_table.setItem(i, 1, text_item)

            conf_item = QTableWidgetItem(f"{result['confidence']:.0%}")
            self.results_table.setItem(i, 2, conf_item)

            method_item = QTableWidgetItem(result.get('method', 'unknown').upper())
            self.results_table.setItem(i, 3, method_item)

            x1, y1, x2, y2 = result['box']
            loc_item = QTableWidgetItem(f"({x1},{y1})")
            self.results_table.setItem(i, 4, loc_item)

    def save_results(self):

        if not self.detection_results:
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        img_path = os.path.join(self.save_dir, f"result_{timestamp}.jpg")
        cv2.imwrite(img_path, self.image)

        for i, result in enumerate(self.detection_results):
            x1, y1, x2, y2 = result['box']
            plate_img = self.original_image[y1:y2, x1:x2]
            plate_path = os.path.join(self.save_dir, f"plate_{timestamp}_{i + 1}.jpg")
            cv2.imwrite(plate_path, plate_img)

        json_path = os.path.join(self.save_dir, f"results_{timestamp}.json")
        with open(json_path, 'w') as f:
            json.dump({
                'timestamp': timestamp,
                'image_size': list(self.original_image.shape[:2]),
                'detections': self.detection_results
            }, f, indent=2)

        self.log(f"Results saved to {self.save_dir}/")
        QMessageBox.information(
            self, "Saved",
            f"✓ Results saved successfully!\n\n"
            f"Annotated image: {os.path.basename(img_path)}\n"
            f"Plates: {len(self.detection_results)} images\n"
            f"Data: {os.path.basename(json_path)}"
        )


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle('Fusion')

    win = MainWindow()
    win.show()
    sys.exit(app.exec_())
