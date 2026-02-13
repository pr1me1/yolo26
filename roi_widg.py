from PyQt5.QtCore import Qt, QRect, QPoint
from PyQt5.QtGui import QPainter, QPen, QColor, QBrush
from PyQt5.QtWidgets import QLabel


class ROIWidget(QLabel):
    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("border: 2px solid #ccc; background-color: #f5f5f5;")

        self.start = None
        self.end = None
        self.roi_rect = None
        self.drawing = False
        self.original_size = None

        self.setMouseTracking(True)
        self.setMinimumSize(400, 300)

    def mousePressEvent(self, event):

        if event.button() == Qt.LeftButton:
            self.start = event.pos()
            self.end = event.pos()
            self.drawing = True
            self.update()

    def mouseMoveEvent(self, event):

        if self.drawing:
            self.end = event.pos()
            self.update()

    def mouseReleaseEvent(self, event):

        if event.button() == Qt.LeftButton and self.drawing:
            self.end = event.pos()
            self.roi_rect = QRect(self.start, self.end).normalized()
            self.drawing = False
            self.update()

    def paintEvent(self, event):

        super().paintEvent(event)

        if self.start and self.end:
            painter = QPainter(self)
            painter.setRenderHint(QPainter.Antialiasing)

            if self.roi_rect or self.drawing:
                overlay_color = QColor(0, 0, 0, 100)
                painter.fillRect(self.rect(), overlay_color)

                roi = QRect(self.start, self.end).normalized()

                painter.setCompositionMode(QPainter.CompositionMode_Clear)
                painter.fillRect(roi, QColor(0, 0, 0, 0))
                painter.setCompositionMode(QPainter.CompositionMode_SourceOver)

                pen = QPen(QColor(0, 255, 0), 3, Qt.SolidLine)
                painter.setPen(pen)
                painter.drawRect(roi)

                self.draw_handles(painter, roi)

                width = abs(self.end.x() - self.start.x())
                height = abs(self.end.y() - self.start.y())

                text = f"ROI: {width}x{height}px"
                painter.setPen(QPen(Qt.white))
                painter.setBrush(QBrush(QColor(0, 0, 0, 180)))

                text_rect = painter.fontMetrics().boundingRect(text)
                text_rect.adjust(-5, -2, 5, 2)
                text_rect.moveTopLeft(QPoint(roi.left() + 5, roi.top() - 25))

                painter.drawRect(text_rect)
                painter.drawText(text_rect, Qt.AlignCenter, text)

    def draw_handles(self, painter, rect):

        handle_size = 8
        handle_color = QColor(0, 255, 0)

        painter.setBrush(QBrush(handle_color))
        painter.setPen(QPen(Qt.white, 2))

        painter.drawEllipse(rect.topLeft(), handle_size, handle_size)

        painter.drawEllipse(rect.topRight(), handle_size, handle_size)

        painter.drawEllipse(rect.bottomLeft(), handle_size, handle_size)

        painter.drawEllipse(rect.bottomRight(), handle_size, handle_size)

    def clear_roi(self):

        self.start = None
        self.end = None
        self.roi_rect = None
        self.drawing = False
        self.update()

    def get_scaled_roi(self):
        if self.roi_rect is None or self.original_size is None:
            return None

        pixmap = self.pixmap()
        if pixmap is None:
            return None

        pixmap_width = pixmap.width()
        pixmap_height = pixmap.height()

        orig_width, orig_height = self.original_size
        scale_x = orig_width / pixmap_width
        scale_y = orig_height / pixmap_height

        x1 = int(self.roi_rect.left() * scale_x)
        y1 = int(self.roi_rect.top() * scale_y)
        x2 = int(self.roi_rect.right() * scale_x)
        y2 = int(self.roi_rect.bottom() * scale_y)

        x1 = max(0, min(x1, orig_width))
        x2 = max(0, min(x2, orig_width))
        y1 = max(0, min(y1, orig_height))
        y2 = max(0, min(y2, orig_height))

        if x1 > x2:
            x1, x2 = x2, x1
        if y1 > y2:
            y1, y2 = y2, y1

        return (x1, y1, x2, y2)

    def has_roi(self):

        return self.roi_rect is not None
