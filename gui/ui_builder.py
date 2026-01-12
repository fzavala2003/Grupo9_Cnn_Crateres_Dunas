from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, 
    QPushButton, QFrame, QGroupBox, QProgressBar,
    QComboBox, QSpinBox, QDoubleSpinBox, QScrollArea,
    QGridLayout, QStackedWidget
)
from PySide6.QtCore import Qt

from widgets import ImagePreviewWidget

class UIBuilder:
    @staticmethod
    def create_preview_group(parent):
        group = QGroupBox("Vista Previa")
        group.setStyleSheet("""
            QGroupBox {
                font-size: 14px;
                font-weight: bold;
                color: #ffffff;
                border: 2px solid #404040;
                border-radius: 8px;
                margin-top: 10px;
                padding-top: 15px;
                background-color: #252525;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 15px;
                padding: 0 10px 0 10px;
                color: #4CAF50;
            }
        """)
        
        layout = QVBoxLayout()
        layout.setSpacing(10)
        layout.setContentsMargins(5, 5, 5, 5)
        
        top_controls = QHBoxLayout()
        
        parent.back_to_batch_btn = QPushButton("← Volver al Lote")
        parent.back_to_batch_btn.clicked.connect(parent.show_batch_view)
        parent.back_to_batch_btn.setVisible(False)
        parent.back_to_batch_btn.setStyleSheet("""
            QPushButton {
                background-color: #FF9800;
                color: white;
                border: none;
                padding: 8px 15px;
                border-radius: 5px;
                font-size: 12px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #F57C00;
            }
        """)
        
        top_controls.addWidget(parent.back_to_batch_btn)
        top_controls.addStretch()
        
        layout.addLayout(top_controls)
        
        parent.preview_stack = QStackedWidget()
        parent.preview_stack.setMinimumHeight(300)
        
        parent.single_preview_widget = QWidget()
        single_layout = QVBoxLayout(parent.single_preview_widget)
        single_layout.setContentsMargins(5, 5, 5, 5)
        
        parent.image_label = QLabel()
        parent.image_label.setAlignment(Qt.AlignCenter)
        parent.image_label.setMinimumSize(400, 300)
        parent.image_label.setText(
            "<div style='margin-top: 100px; font-size: 16px; color: #888; line-height: 1.5;'>"
            "Arrastra una imagen aquí<br><br>"
            "O haz clic en 'Cargar Imagen'<br><br>"
            "<small>Formatos: PNG, JPG, JPEG, BMP, TIFF</small>"
            "</div>"
        )
        parent.image_label.setWordWrap(True)
        parent.image_label.setTextFormat(Qt.RichText)
        parent.image_label.setStyleSheet("""
            QLabel {
                background-color: #1a1a1a;
                border: 3px dashed #555555;
                border-radius: 10px;
            }
        """)
        
        single_layout.addWidget(parent.image_label)
        parent.preview_stack.addWidget(parent.single_preview_widget)
        
        parent.batch_preview_widget = QWidget()
        batch_layout = QVBoxLayout(parent.batch_preview_widget)
        batch_layout.setContentsMargins(0, 0, 0, 0)
        batch_layout.setSpacing(0)
        
        parent.batch_scroll = QScrollArea()
        parent.batch_scroll.setWidgetResizable(True)
        parent.batch_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        parent.batch_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        
        parent.batch_container = QWidget()
        parent.batch_grid = QGridLayout(parent.batch_container)
        parent.batch_grid.setAlignment(Qt.AlignTop)
        parent.batch_grid.setSpacing(10)
        parent.batch_grid.setContentsMargins(10, 10, 10, 10)
        
        parent.batch_scroll.setWidget(parent.batch_container)
        
        batch_frame = QFrame()
        batch_frame_layout = QVBoxLayout(batch_frame)
        batch_frame_layout.setContentsMargins(0, 0, 0, 0)
        batch_frame_layout.addWidget(parent.batch_scroll)
        
        batch_layout.addWidget(batch_frame, 1)
        parent.preview_stack.addWidget(parent.batch_preview_widget)
        
        layout.addWidget(parent.preview_stack, 1)
        
        parent.image_info_label = QLabel("No hay imagen cargada")
        parent.image_info_label.setAlignment(Qt.AlignCenter)
        parent.image_info_label.setStyleSheet("""
            QLabel {
                color: #888888;
                font-size: 12px;
                padding: 5px;
                background-color: #2a2a2a;
                border-radius: 5px;
                margin-top: 10px;
            }
        """)
        layout.addWidget(parent.image_info_label)
        
        controls_frame = QFrame()
        controls_frame.setFixedHeight(80)
        controls_layout = QGridLayout(controls_frame)
        controls_layout.setSpacing(10)
        controls_layout.setContentsMargins(5, 5, 5, 5)
        
        parent.load_btn = QPushButton("Cargar Imagen")
        parent.load_btn.clicked.connect(parent.load_image)
        parent.load_btn.setToolTip("Cargar una imagen individual")
        
        parent.load_batch_btn = QPushButton("Cargar Lote")
        parent.load_batch_btn.clicked.connect(parent.load_batch_images)
        parent.load_batch_btn.setToolTip("Cargar múltiples imágenes")
        
        parent.clear_btn = QPushButton("Limpiar")
        parent.clear_btn.clicked.connect(parent.clear_all)
        parent.clear_btn.setEnabled(False)
        parent.clear_btn.setToolTip("Limpiar todas las imágenes")
        
        parent.zoom_in_btn = QPushButton("+")
        parent.zoom_in_btn.clicked.connect(parent.zoom_in)
        parent.zoom_in_btn.setEnabled(False)
        parent.zoom_in_btn.setToolTip("Acercar")
        
        parent.zoom_out_btn = QPushButton("-")
        parent.zoom_out_btn.clicked.connect(parent.zoom_out)
        parent.zoom_out_btn.setEnabled(False)
        parent.zoom_out_btn.setToolTip("Alejar")
        
        parent.reset_zoom_btn = QPushButton("Reset")
        parent.reset_zoom_btn.clicked.connect(parent.reset_zoom)
        parent.reset_zoom_btn.setEnabled(False)
        parent.reset_zoom_btn.setToolTip("Restablecer zoom")
        
        controls_layout.addWidget(parent.load_btn, 0, 0)
        controls_layout.addWidget(parent.load_batch_btn, 0, 1)
        controls_layout.addWidget(parent.clear_btn, 0, 2)
        
        controls_layout.addWidget(parent.zoom_in_btn, 1, 0)
        controls_layout.addWidget(parent.zoom_out_btn, 1, 1)
        controls_layout.addWidget(parent.reset_zoom_btn, 1, 2)
        
        layout.addWidget(controls_frame)
        
        group.setLayout(layout)
        
        return group

    @staticmethod
    def create_prediction_group(parent):
        group = QGroupBox("Predicción")
        group.setStyleSheet("""
            QGroupBox {
                font-size: 14px;
                font-weight: bold;
                color: #ffffff;
                border: 2px solid #404040;
                border-radius: 8px;
                margin-top: 10px;
                padding-top: 15px;
                background-color: #252525;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 15px;
                padding: 0 10px 0 10px;
                color: #4CAF50;
            }
        """)
        
        layout = QVBoxLayout()
        layout.setSpacing(10)
        
        parent.result_label = QLabel("Esperando imagen...")
        parent.result_label.setAlignment(Qt.AlignCenter)
        parent.result_label.setStyleSheet("""
            QLabel {
                font-size: 22px;
                font-weight: bold;
                padding: 15px;
                background-color: #2a2a2a;
                border-radius: 10px;
                margin: 5px;
                color: #e0e0e0;
            }
        """)
        layout.addWidget(parent.result_label)
        
        parent.batch_result_label = QLabel()
        parent.batch_result_label.setAlignment(Qt.AlignCenter)
        parent.batch_result_label.setVisible(False)
        parent.batch_result_label.setStyleSheet("""
            QLabel {
                font-size: 16px;
                padding: 10px;
                background-color: #2a2a2a;
                border-radius: 10px;
                margin: 5px;
                color: #e0e0e0;
            }
        """)
        layout.addWidget(parent.batch_result_label)
        
        parent.confidence_label = QLabel("Confianza: --%")
        parent.confidence_label.setAlignment(Qt.AlignCenter)
        parent.confidence_label.setStyleSheet("""
            QLabel {
                font-size: 18px;
                font-weight: bold;
                padding: 8px;
            }
        """)
        layout.addWidget(parent.confidence_label)
        
        parent.predict_btn = QPushButton("Clasificar Imagen")
        parent.predict_btn.clicked.connect(parent.predict_current)
        parent.predict_btn.setEnabled(False)
        parent.predict_btn.setMinimumHeight(45)
        parent.predict_btn.setStyleSheet("""
            QPushButton {
                background-color: #4CAF50;
                color: white;
                border: none;
                padding: 12px;
                border-radius: 8px;
                font-size: 16px;
                font-weight: bold;
                min-height: 45px;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
            QPushButton:disabled {
                background-color: #666666;
            }
        """)
        layout.addWidget(parent.predict_btn)
        
        parent.progress_bar = QProgressBar()
        parent.progress_bar.setVisible(False)
        parent.progress_bar.setTextVisible(True)
        parent.progress_bar.setStyleSheet("""
            QProgressBar {
                border: 1px solid #404040;
                border-radius: 5px;
                text-align: center;
                color: white;
                background-color: #1a1a1a;
                height: 20px;
                font-size: 12px;
            }
            QProgressBar::chunk {
                background-color: #4CAF50;
                border-radius: 5px;
            }
        """)
        layout.addWidget(parent.progress_bar)
        
        group.setLayout(layout)
        
        return group