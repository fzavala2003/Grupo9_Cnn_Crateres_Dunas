import os
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, 
    QPushButton, QFrame, QGroupBox, QTableWidget,
    QTableWidgetItem, QTextEdit, QProgressBar,
    QComboBox, QSpinBox, QDoubleSpinBox, QScrollArea,
    QGridLayout, QStackedWidget
)
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap, QColor

class ImagePreviewWidget(QWidget):
    def __init__(self, image_path, parent=None):
        super().__init__(parent)
        self.image_path = image_path
        self.image_name = os.path.basename(image_path)
        self.selected = False
        self.setup_ui()
        
    def setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(3, 3, 3, 3)
        layout.setSpacing(3)
        
        self.image_frame = QFrame()
        self.image_frame.setFixedSize(120, 120)
        self.image_frame.setStyleSheet("""
            QFrame {
                background-color: #1a1a1a;
                border: 2px solid #404040;
                border-radius: 6px;
            }
        """)
        
        frame_layout = QVBoxLayout(self.image_frame)
        frame_layout.setContentsMargins(3, 3, 3, 3)
        
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setFixedSize(114, 114)
        
        self.load_image()
        
        frame_layout.addWidget(self.image_label)
        
        self.name_label = QLabel()
        self.name_label.setAlignment(Qt.AlignCenter)
        self.name_label.setMaximumWidth(120)
        self.update_name_label()
        
        layout.addWidget(self.image_frame)
        layout.addWidget(self.name_label)
        
    def load_image(self):
        try:
            pixmap = QPixmap(self.image_path)
            if not pixmap.isNull():
                scaled_pixmap = pixmap.scaled(
                    140, 140, 
                    Qt.KeepAspectRatio, 
                    Qt.SmoothTransformation
                )
                self.image_label.setPixmap(scaled_pixmap)
            else:
                self.image_label.setText("Error")
                self.image_label.setStyleSheet("color: #ff4444; font-weight: bold;")
        except Exception:
            self.image_label.setText("Error")
            self.image_label.setStyleSheet("color: #ff4444; font-weight: bold;")
            
    def update_name_label(self):
        if len(self.image_name) > 20:
            display_name = self.image_name[:17] + "..."
        else:
            display_name = self.image_name
            
        self.name_label.setText(display_name)
        self.name_label.setToolTip(self.image_name)
        self.name_label.setStyleSheet("""
            QLabel {
                color: #e0e0e0;
                font-size: 11px;
                font-family: 'Consolas', monospace;
                padding: 2px;
            }
        """)
        
    def set_selected(self, selected):
        self.selected = selected
        if selected:
            self.image_frame.setStyleSheet("""
                QFrame {
                    background-color: #1a1a1a;
                    border: 3px solid #4CAF50;
                    border-radius: 8px;
                }
            """)
        else:
            self.image_frame.setStyleSheet("""
                QFrame {
                    background-color: #1a1a1a;
                    border: 3px solid #404040;
                    border-radius: 8px;
                }
            """)