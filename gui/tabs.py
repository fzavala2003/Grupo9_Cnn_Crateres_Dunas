from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, 
    QPushButton, QGroupBox, QTableWidget, QTableWidgetItem,
    QTextEdit, QComboBox, QDoubleSpinBox, QScrollArea,
    QHeaderView, QFileDialog, QMessageBox
)
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas

class HistoryTab:
    @staticmethod
    def create_history_tab(parent):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        filter_group = QGroupBox("Filtros")
        filter_layout = QHBoxLayout()
        
        filter_layout.addWidget(QLabel("Clase:"))
        parent.filter_class_combo = QComboBox()
        parent.filter_class_combo.addItem("Todas las clases")
        parent.filter_class_combo.addItems(parent.class_names)
        parent.filter_class_combo.currentTextChanged.connect(parent.filter_history)
        filter_layout.addWidget(parent.filter_class_combo)
        
        filter_layout.addWidget(QLabel("Confianza mínima:"))
        parent.filter_confidence_spin = QDoubleSpinBox()
        parent.filter_confidence_spin.setRange(0, 100)
        parent.filter_confidence_spin.setValue(70.0)
        parent.filter_confidence_spin.setSuffix("%")
        parent.filter_confidence_spin.valueChanged.connect(parent.filter_history)
        filter_layout.addWidget(parent.filter_confidence_spin)
        
        filter_layout.addStretch()
        filter_group.setLayout(filter_layout)
        layout.addWidget(filter_group)
        
        parent.history_table = QTableWidget()
        parent.history_table.setColumnCount(6)
        parent.history_table.setHorizontalHeaderLabels([
            "Hora", "Imagen", "Clase", "Confianza", "Tamaño", "Acciones"
        ])
        
        header = parent.history_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(4, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(5, QHeaderView.ResizeToContents)
        
        parent.history_table.setSelectionBehavior(QTableWidget.SelectRows)
        
        layout.addWidget(parent.history_table)
        
        button_layout = QHBoxLayout()
        
        parent.clear_history_btn = QPushButton("Limpiar Historial")
        parent.clear_history_btn.clicked.connect(parent.clear_history)
        
        parent.export_btn = QPushButton("Exportar CSV")
        parent.export_btn.clicked.connect(parent.export_history)
        
        parent.load_sample_btn = QPushButton("Cargar Ejemplo")
        parent.load_sample_btn.clicked.connect(parent.load_sample_image)
        
        button_layout.addWidget(parent.clear_history_btn)
        button_layout.addWidget(parent.export_btn)
        button_layout.addWidget(parent.load_sample_btn)
        button_layout.addStretch()
        
        layout.addLayout(button_layout)
        
        return tab

class StatsTab:
    @staticmethod
    def create_stats_tab(parent):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        controls_layout = QHBoxLayout()
        
        parent.refresh_stats_btn = QPushButton("Actualizar Gráficos")
        parent.refresh_stats_btn.clicked.connect(parent.update_statistics)
        
        parent.save_stats_btn = QPushButton("Guardar Gráficos")
        parent.save_stats_btn.clicked.connect(parent.save_statistics)
        
        controls_layout.addWidget(parent.refresh_stats_btn)
        controls_layout.addWidget(parent.save_stats_btn)
        controls_layout.addStretch()
        
        layout.addLayout(controls_layout)
        
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        
        parent.stats_widget = QWidget()
        parent.stats_layout = QVBoxLayout(parent.stats_widget)
        
        parent.stats_figure = plt.figure(figsize=(10, 12))
        parent.stats_canvas = FigureCanvas(parent.stats_figure)
        parent.stats_layout.addWidget(parent.stats_canvas)
        
        scroll_area.setWidget(parent.stats_widget)
        layout.addWidget(scroll_area)
        
        return tab

class ModelTab:
    @staticmethod
    def create_info_tab(parent):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        parent.info_text = QTextEdit()
        parent.info_text.setReadOnly(True)
        parent.info_text.setStyleSheet("""
            QTextEdit {
                background-color: #1a1a1a;
                color: #e0e0e0;
                border: 1px solid #404040;
                border-radius: 5px;
                font-family: 'Consolas', 'Monospace';
                font-size: 12px;
                padding: 10px;
            }
        """)
        parent.info_text.setPlainText("Cargando información del modelo...")
        
        reload_btn = QPushButton("🔄 Recargar Modelo")
        reload_btn.clicked.connect(parent.reload_model)
        
        layout.addWidget(parent.info_text)
        layout.addWidget(reload_btn)
        
        return tab