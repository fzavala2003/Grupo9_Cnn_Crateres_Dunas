import os
import numpy as np
import random
from datetime import datetime
from PIL import Image

from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QFileDialog, QMessageBox,
    QTabWidget, QSplitter, QTableWidgetItem
)
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap, QFont, QColor

from config import Config
from ui_builder import UIBuilder
from tabs import HistoryTab, StatsTab, ModelTab
from model_manager import ModelManager
from workers import PredictionWorker, BatchPredictionWorker

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.model_manager = ModelManager()
        self.class_names = self.model_manager.class_names
        
        self.model = None
        self.predictions_history = []
        self.current_image = None
        self.current_image_pixmap = None
        self.batch_images = []
        self.batch_preview_widgets = []
        self.current_mode = "single"
        self.batch_results = []
        self.zoom_level = 1.0
        self.confidence_threshold = 70.0
        
        self.setup_ui()
        self.load_model()
        
    def setup_ui(self):
        self.setWindowTitle("Clasificador de Dunas y Cráteres - Proyecto IA")
        self.setGeometry(100, 100, 1200, 700)
        
        self.apply_dark_style()
        
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(10)
        
        splitter = QSplitter(Qt.Horizontal)
        
        left_widget = QWidget()
        left_widget.setMinimumWidth(500)
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(5, 5, 5, 5)
        left_layout.setSpacing(10)
        
        preview_group = UIBuilder.create_preview_group(self)
        left_layout.addWidget(preview_group, 3)
        
        prediction_group = UIBuilder.create_prediction_group(self)
        left_layout.addWidget(prediction_group, 2)
        
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(5, 5, 5, 5)
        right_layout.setSpacing(10)
        
        self.tabs = QTabWidget()
        self.tabs.setStyleSheet("""
            QTabWidget::pane {
                border: 1px solid #404040;
                background-color: #252525;
                border-radius: 5px;
            }
            QTabBar::tab {
                background-color: #2d2d2d;
                color: #b0b0b0;
                padding: 8px 15px;
                margin-right: 2px;
                border-top-left-radius: 5px;
                border-top-right-radius: 5px;
                font-weight: bold;
            }
            QTabBar::tab:selected {
                background-color: #4CAF50;
                color: white;
            }
            QTabBar::tab:hover {
                background-color: #3d3d3d;
            }
        """)
        
        history_tab = HistoryTab.create_history_tab(self)
        self.tabs.addTab(history_tab, "Historial")
        
        stats_tab = StatsTab.create_stats_tab(self)
        self.tabs.addTab(stats_tab, "Estadísticas")
        
        info_tab = ModelTab.create_info_tab(self)
        self.tabs.addTab(info_tab, "Modelo")
        
        right_layout.addWidget(self.tabs)
        
        splitter.addWidget(left_widget)
        splitter.addWidget(right_widget)
        splitter.setSizes([600, 800])
        
        main_layout.addWidget(splitter)
        
        self.statusBar().showMessage("Aplicación lista. Carga una imagen para comenzar.")
        
    def apply_dark_style(self):
        self.setStyleSheet("""
            QMainWindow {
                background-color: #1e1e1e;
            }
            QWidget {
                background-color: #1e1e1e;
                color: #e0e0e0;
                selection-background-color: #4CAF50;
                selection-color: white;
            }
            QPushButton {
                background-color: #2d2d2d;
                color: white;
                border: 1px solid #404040;
                padding: 8px 15px;
                border-radius: 5px;
                font-size: 13px;
                font-weight: bold;
                min-height: 30px;
            }
            QPushButton:hover {
                background-color: #3d3d3d;
                border-color: #4CAF50;
            }
            QPushButton:pressed {
                background-color: #4CAF50;
            }
            QPushButton:disabled {
                background-color: #2a2a2a;
                color: #666666;
                border-color: #333333;
            }
            QLabel {
                color: #e0e0e0;
                font-size: 12px;
            }
            QComboBox {
                background-color: #1a1a1a;
                color: #e0e0e0;
                border: 1px solid #404040;
                border-radius: 5px;
                padding: 5px;
                min-height: 25px;
            }
            QComboBox:hover {
                border-color: #4CAF50;
            }
            QComboBox QAbstractItemView {
                background-color: #1a1a1a;
                color: #e0e0e0;
                selection-background-color: #4CAF50;
            }
            QSpinBox, QDoubleSpinBox {
                background-color: #1a1a1a;
                color: #e0e0e0;
                border: 1px solid #404040;
                border-radius: 5px;
                padding: 5px;
            }
            QTableWidget {
                background-color: #1a1a1a;
                color: #e0e0e0;
                gridline-color: #404040;
                border: 1px solid #404040;
                border-radius: 5px;
                alternate-background-color: #252525;
            }
            QHeaderView::section {
                background-color: #2d2d2d;
                color: white;
                padding: 8px;
                border: 1px solid #404040;
                font-weight: bold;
            }
            QListWidget {
                background-color: #1a1a1a;
                color: #e0e0e0;
                border: 1px solid #404040;
                border-radius: 5px;
            }
            QListWidget::item {
                padding: 5px;
                border-bottom: 1px solid #2a2a2a;
            }
            QListWidget::item:selected {
                background-color: #4CAF50;
                color: white;
            }
        """)
        
    def load_model(self):
        self.statusBar().showMessage("Cargando modelo...")
        
        success, message = self.model_manager.load_model()
        if success:
            self.model = self.model_manager.model
            info_text = self.model_manager.generate_model_info()
            self.info_text.setPlainText(info_text)
            
            self.filter_class_combo.clear()
            self.filter_class_combo.addItem("Todas las clases")
            self.filter_class_combo.addItems(self.class_names)
            
            self.statusBar().showMessage(f"Modelo cargado: {len(self.class_names)} clases")
        else:
            QMessageBox.warning(self, "Modelo no encontrado", message)
            
    def reload_model(self):
        reply = QMessageBox.question(
            self, "Recargar Modelo",
            "¿Recargar el modelo desde el archivo?",
            QMessageBox.Yes | QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            self.load_model()
            
    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            valid_images = []
            for url in urls:
                file_path = url.toLocalFile()
                if file_path.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif')):
                    valid_images.append(file_path)
            
            if valid_images:
                event.acceptProposedAction()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        valid_images = []
        
        for url in urls:
            file_path = url.toLocalFile()
            if file_path.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif')):
                valid_images.append(file_path)
        
        if valid_images:
            if len(valid_images) == 1:
                self.current_mode = "single"
                self.display_image(valid_images[0])
            else:
                self.load_batch_from_paths(valid_images)
    
    def load_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Seleccionar Imagen",
            "",
            "Imágenes (*.png *.jpg *.jpeg *.bmp *.tiff *.tif);;Todos los archivos (*)"
        )
        
        if file_path:
            self.current_mode = "single"
            self.display_image(file_path)
            
    def load_batch_images(self):
        file_paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Seleccionar Múltiples Imágenes",
            "",
            "Imágenes (*.png *.jpg *.jpeg *.bmp *.tiff *.tif)"
        )
        
        if file_paths:
            self.load_batch_from_paths(file_paths)
            
    def load_batch_from_paths(self, file_paths):
        if not file_paths:
            return
            
        self.batch_images = []
        self.batch_images = file_paths.copy()
        
        self.current_mode = "batch"
        self.clear_batch_preview()
        self.show_batch_view()
        
        row, col = 0, 0
        max_cols = 4
        
        valid_images = []
        for i, image_path in enumerate(file_paths):
            if os.path.exists(image_path):
                valid_images.append(image_path)
                from widgets import ImagePreviewWidget
                preview_widget = ImagePreviewWidget(image_path)
                self.batch_preview_widgets.append(preview_widget)
                
                self.batch_grid.addWidget(preview_widget, row, col)
                
                col += 1
                if col >= max_cols:
                    col = 0
                    row += 1
        
        self.batch_images = valid_images
        
        if valid_images:
            self.predict_btn.setText(f"Clasificar Lote ({len(valid_images)} imágenes)")
            self.predict_btn.setEnabled(True)
            self.clear_btn.setEnabled(True)
            
            self.result_label.setVisible(False)
            self.batch_result_label.setVisible(True)
            
            total_size = 0
            for f in valid_images:
                if os.path.exists(f):
                    total_size += os.path.getsize(f)
            
            self.batch_result_label.setText(
                f"Lote cargado: {len(valid_images)} imágenes\n"
                f"Tamaño total: {total_size / 1024:.1f} KB"
            )
            
            self.statusBar().showMessage(f"Lote cargado: {len(valid_images)} imágenes válidas")
        else:
            self.predict_btn.setEnabled(False)
            self.batch_result_label.setText("No se encontraron imágenes válidas")
            self.statusBar().showMessage("Error: No hay imágenes válidas en el lote")
            
        self.image_info_label.setText(f"Lote: {len(valid_images)} imágenes cargadas")
        self.back_to_batch_btn.setVisible(False)
        
    def show_batch_view(self):
        self.current_mode = "batch"
        self.preview_stack.setCurrentIndex(1)
        self.back_to_batch_btn.setVisible(False)
        self.batch_result_label.setVisible(True)
        self.result_label.setVisible(False)
        self.predict_btn.setText(f"Clasificar Lote ({len(self.batch_images)} imágenes)")
        
    def clear_batch_preview(self):
        for widget in self.batch_preview_widgets:
            widget.deleteLater()
        
        self.batch_preview_widgets = []
        self.batch_images = []
        self.batch_results = []
        
    def load_sample_image(self):
        test_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "Dataset", "test")
        
        if os.path.exists(test_dir):
            image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
            sample_images = []
            
            for root, dirs, files in os.walk(test_dir):
                for file in files:
                    if any(file.lower().endswith(ext) for ext in image_extensions):
                        sample_images.append(os.path.join(root, file))
                        
            if sample_images:
                sample_image = random.choice(sample_images)
                self.current_mode = "single"
                self.display_image(sample_image)
                self.statusBar().showMessage(f"Imagen de ejemplo cargada: {os.path.basename(sample_image)}")
            else:
                QMessageBox.information(self, "No hay imágenes de ejemplo", 
                    "No se encontraron imágenes en el directorio de test.")
        else:
            QMessageBox.warning(self, "Directorio no encontrado", 
                f"No se encontró el directorio de test:\n{test_dir}")
                
    def display_image(self, file_path):
        try:
            self.current_mode = "single"
            self.current_image = file_path
            
            self.preview_stack.setCurrentIndex(0)
            self.batch_result_label.setVisible(False)
            self.result_label.setVisible(True)
            
            pixmap = QPixmap(file_path)
            if pixmap.isNull():
                raise ValueError("No se pudo cargar la imagen")
                
            self.current_image_pixmap = pixmap
            self.zoom_level = 1.0
            
            img_size = f"{pixmap.width()} x {pixmap.height()} px"
            file_size = os.path.getsize(file_path) / 1024
            self.image_info_label.setText(
                f"{os.path.basename(file_path)} | "
                f"{img_size} | "
                f"{file_size:.1f} KB"
            )
            
            self.show_scaled_image()
            
            self.predict_btn.setEnabled(True)
            self.predict_btn.setText("Clasificar Imagen")
            self.clear_btn.setEnabled(True)
            self.zoom_in_btn.setEnabled(True)
            self.zoom_out_btn.setEnabled(True)
            self.reset_zoom_btn.setEnabled(True)
            
            self.result_label.setText("Imagen cargada")
            self.confidence_label.setText("Confianza: --%")
            
            self.statusBar().showMessage(f"Imagen cargada: {os.path.basename(file_path)}")
            
        except Exception as e:
            QMessageBox.warning(self, "Error", f"No se pudo cargar la imagen:\n{str(e)}")
            
    def show_scaled_image(self):
        if self.current_image_pixmap:
            label_size = self.image_label.size()
            available_width = label_size.width() - 20
            available_height = label_size.height() - 20
            
            pixmap_size = self.current_image_pixmap.size()
            pixmap_width = pixmap_size.width()
            pixmap_height = pixmap_size.height()
            
            width_ratio = available_width / pixmap_width
            height_ratio = available_height / pixmap_height
            scale_ratio = min(width_ratio, height_ratio, 1.0) * self.zoom_level
            
            scaled_width = int(pixmap_width * scale_ratio)
            scaled_height = int(pixmap_height * scale_ratio)
            
            scaled_pixmap = self.current_image_pixmap.scaled(
                scaled_width, scaled_height,
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
            
            self.image_label.setPixmap(scaled_pixmap)
            
    def zoom_in(self):
        self.zoom_level = min(3.0, self.zoom_level * 1.2)
        self.show_scaled_image()
        
    def zoom_out(self):
        self.zoom_level = max(0.1, self.zoom_level * 0.8)
        self.show_scaled_image()
        
    def reset_zoom(self):
        self.zoom_level = 1.0
        self.show_scaled_image()
        
    def clear_all(self):
        if self.current_mode == "single":
            self.image_label.clear()
            self.image_label.setText(
                "<div style='margin-top: 140px; font-size: 16px; color: #888; line-height: 1.5;'>"
                "Arrastra una imagen aquí<br><br>"
                "O haz clic en 'Cargar Imagen'<br><br>"
                "<small>Formatos: PNG, JPG, JPEG, BMP, TIFF</small>"
                "</div>"
            )
            self.image_info_label.setText("No hay imagen cargada")
            self.current_image = None
            self.current_image_pixmap = None
            self.zoom_level = 1.0
        else:
            self.clear_batch_preview()
            self.preview_stack.setCurrentIndex(0)
            self.batch_result_label.setVisible(False)
            self.result_label.setVisible(True)
            self.back_to_batch_btn.setVisible(False)
        
        self.predict_btn.setEnabled(False)
        self.predict_btn.setText("Clasificar Imagen")
        self.clear_btn.setEnabled(False)
        self.zoom_in_btn.setEnabled(False)
        self.zoom_out_btn.setEnabled(False)
        self.reset_zoom_btn.setEnabled(False)
        self.back_to_batch_btn.setVisible(False)
        
        self.result_label.setText("Esperando imagen...")
        self.confidence_label.setText("Confianza: --%")
        
        self.current_mode = "single"
        
        self.statusBar().showMessage("Imágenes limpiadas")
        
    def predict_current(self):
        if not self.model:
            QMessageBox.warning(self, "Modelo no cargado", "Primero carga el modelo.")
            return
            
        if self.current_mode == "single":
            self.predict_single_image()
        else:
            self.predict_batch()
            
    def predict_single_image(self):
        if not self.current_image or not self.model:
            QMessageBox.warning(self, "Error", "No hay imagen para clasificar.")
            return
            
        print(f"Clasificando imagen: {self.current_image}")
        self.predict_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        
        self.worker = PredictionWorker(self.current_image, self.model, self.class_names)
        self.worker.prediction_finished.connect(self.on_prediction_finished)
        self.worker.error_occurred.connect(self.on_prediction_error)
        self.worker.progress_update.connect(self.on_progress_update)
        self.worker.start()
        
    def predict_batch(self):
        if not self.model:
            QMessageBox.warning(self, "Modelo no cargado", "El modelo no está cargado.")
            return

        available_images = []
        
        if hasattr(self, 'batch_images') and self.batch_images:
            available_images = [img for img in self.batch_images if os.path.exists(img)]
        
        if not available_images and hasattr(self, 'batch_preview_widgets') and self.batch_preview_widgets:
            available_images = [widget.image_path for widget in self.batch_preview_widgets 
                            if hasattr(widget, 'image_path') and os.path.exists(widget.image_path)]
        
        if not available_images:
            QMessageBox.warning(self, "Lote vacío", 
                            "No hay imágenes válidas para procesar.\n"
                            "Carga imágenes primero haciendo clic en 'Cargar Lote'.")
            return

        images_to_process = available_images
        
        reply = QMessageBox.question(
            self,
            "Procesar Lote",
            f"¿Procesar {len(images_to_process)} imágenes?\n\n"
            "Esto puede tomar varios segundos.",
            QMessageBox.Yes | QMessageBox.No
        )

        if reply != QMessageBox.Yes:
            return

        print(f"Clasificando lote de {len(images_to_process)} imágenes")
        self.predict_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, len(images_to_process))
        self.progress_bar.setValue(0)

        self.batch_worker = BatchPredictionWorker(
            images_to_process,
            self.model,
            self.class_names
        )

        self.batch_worker.batch_progress.connect(self.on_batch_progress)
        self.batch_worker.batch_finished.connect(self.on_batch_finished)
        self.batch_worker.batch_error.connect(self.on_batch_error)

        self.batch_worker.start()
        
    def on_progress_update(self, value):
        """Actualiza la barra de progreso para predicción individual"""
        self.progress_bar.setValue(value)
        
    def on_prediction_finished(self, result):
        """Maneja el resultado de la predicción individual"""
        print(f"Predicción finalizada: {result}")
        
        class_name = result['class'].upper()
        confidence = result['confidence']
        
        if confidence > 85:
            color = "#4CAF50"
            level = "MUY ALTA"
        elif confidence > 70:
            color = "#FF9800"
            level = "ALTA"
        else:
            color = "#F44336"
            level = "BAJA"
        
        self.result_label.setText(f"Resultado: {class_name}")
        
        confidence_html = f"""
        <div style='text-align: center;'>
            <span style='font-size: 20px; color: {color}; font-weight: bold;'>
                {confidence:.2f}% ({level})
            </span>
        </div>
        """
        self.confidence_label.setText(confidence_html)
        
        self.add_to_history(result)
        self.update_statistics()
        
        self.predict_btn.setEnabled(True)
        self.progress_bar.setVisible(False)
        
        full_message = f"{class_name} ({confidence:.1f}%)"
        self.statusBar().showMessage(full_message)
        
    def on_batch_progress(self, current, total, filename):
        self.progress_bar.setValue(current)
        percentage = (current / total) * 100
        self.statusBar().showMessage(f"Procesando: {current}/{total} ({percentage:.1f}%) - {filename}")
        
    def on_batch_finished(self, results):
        """Maneja la finalización del procesamiento por lotes"""
        print(f"Lote finalizado: {len(results)} resultados")
        self.batch_results = results
        
        for result in results:
            self.add_to_history(result)
        
        total = len(results)
        if total > 0:
            valid_results = [r for r in results if r['class'] != 'error']
            valid_count = len(valid_results)
            
            if valid_count > 0:
                confidences = [r['confidence'] for r in valid_results]
                avg_confidence = np.mean(confidences)
                
                class_counts = {}
                for cls in self.class_names:
                    class_counts[cls] = sum(1 for r in valid_results if r['class'] == cls)
                
                result_text = f"Lote procesado: {total} imágenes\n"
                if valid_count < total:
                    result_text += f"{total - valid_count} con error\n"
                result_text += f"Confianza promedio: {avg_confidence:.1f}%\n"
                
                for cls, count in class_counts.items():
                    result_text += f"{cls.upper()}: {count} "
                
                self.batch_result_label.setText(result_text)
                
                summary = f"Lote procesado: {total} imágenes | "
                summary += f"Promedio: {avg_confidence:.1f}% | "
                summary += " | ".join([f"{cls}: {count}" for cls, count in class_counts.items()])
                
                self.statusBar().showMessage(summary)
        
        self.tabs.setCurrentIndex(0)
        
        self.progress_bar.setVisible(False)
        self.predict_btn.setEnabled(True)
        
    def on_prediction_error(self, error_msg):
        print(f"Error en predicción: {error_msg}")
        QMessageBox.critical(self, "Error en Predicción", 
            f"Error detallado:\n\n{error_msg}")
        self.predict_btn.setEnabled(True)
        self.progress_bar.setVisible(False)
        self.statusBar().showMessage("Error en la predicción")
        
    def on_batch_error(self, error_msg):
        print(f"Error en lote: {error_msg}")
        QMessageBox.critical(self, "Error en Lote",
            f"Error durante el procesamiento por lotes:\n\n{error_msg}")
        self.progress_bar.setVisible(False)
        self.predict_btn.setEnabled(True)
        
    def add_to_history(self, result):
        """Añade predicción al historial - CORREGIDO"""
        self.predictions_history.append(result)
        
        row = self.history_table.rowCount()
        self.history_table.insertRow(row)
        
        filename = os.path.basename(result['image_path'])
        
        if self.current_mode == "batch":
            icon = "📁"
        else:
            icon = "🖼️"
        
        self.history_table.setItem(row, 0, QTableWidgetItem(result['timestamp']))
        self.history_table.setItem(row, 1, QTableWidgetItem(f"{icon} {filename}"))
        
        class_item = QTableWidgetItem(result['class'].upper())
        class_item.setTextAlignment(Qt.AlignCenter)
        if result['class'] == 'error':
            class_item.setForeground(QColor('#FF4444'))
        else:
            if result['class'] == 'crater':
                class_item.setForeground(QColor('#FF6B6B'))
            elif result['class'] == 'duna':
                class_item.setForeground(QColor('#4ECDC4'))
        self.history_table.setItem(row, 2, class_item)
        
        if result['class'] == 'error':
            conf_text = "ERROR"
        else:
            conf_text = f"{result['confidence']:.2f}%"
        
        conf_item = QTableWidgetItem(conf_text)
        conf_item.setTextAlignment(Qt.AlignCenter)
        
        if result['class'] != 'error':
            if result['confidence'] >= 80:
                conf_item.setForeground(QColor('#4CAF50'))
            elif result['confidence'] >= 60:
                conf_item.setForeground(QColor('#FF9800'))
            else:
                conf_item.setForeground(QColor('#FF4444'))
        
        self.history_table.setItem(row, 3, conf_item)
        
        if 'image_size' in result:
            size_text = f"{result['image_size'][0]}×{result['image_size'][1]}"
        else:
            size_text = "N/A"
        
        size_item = QTableWidgetItem(size_text)
        size_item.setTextAlignment(Qt.AlignCenter)
        self.history_table.setItem(row, 4, size_item)
        
        from PySide6.QtWidgets import QWidget, QHBoxLayout, QPushButton
        action_widget = QWidget()
        action_layout = QHBoxLayout(action_widget)
        action_layout.setContentsMargins(5, 2, 5, 2)
        
        view_btn = QPushButton("👁️")
        view_btn.setFixedSize(30, 25)
        view_btn.clicked.connect(lambda checked=False, r=row: self.show_image_from_history(r))
        view_btn.setToolTip("Ver imagen")
        
        delete_btn = QPushButton("🗑️")
        delete_btn.setFixedSize(30, 25)
        delete_btn.clicked.connect(lambda checked=False, r=row: self.delete_history_row(r))
        delete_btn.setToolTip("Eliminar entrada")
        
        action_layout.addWidget(view_btn)
        action_layout.addWidget(delete_btn)
        action_layout.addStretch()
        
        self.history_table.setCellWidget(row, 5, action_widget)
        
        self.history_table.scrollToBottom()
        
    def show_image_from_history(self, row):
        if 0 <= row < len(self.predictions_history):
            result = self.predictions_history[row]
            if os.path.exists(result['image_path']):
                self.current_mode = "single"
                self.display_image(result['image_path'])
                self.tabs.setCurrentIndex(0)
                
    def delete_history_row(self, row):
        if 0 <= row < len(self.predictions_history):
            reply = QMessageBox.question(
                self, "Eliminar Entrada",
                f"¿Eliminar la predicción #{row + 1} del historial?",
                QMessageBox.Yes | QMessageBox.No
            )
            
            if reply == QMessageBox.Yes:
                self.predictions_history.pop(row)
                self.history_table.removeRow(row)
                self.update_statistics()
                self.statusBar().showMessage("Entrada eliminada del historial")
                
    def filter_history(self):
        class_filter = self.filter_class_combo.currentText()
        min_confidence = self.filter_confidence_spin.value()
        
        for row in range(self.history_table.rowCount()):
            show_row = True
            
            if class_filter != "Todas las clases":
                item = self.history_table.item(row, 2)
                if item and item.text().lower() != class_filter.upper():
                    show_row = False
            
            if show_row:
                item = self.history_table.item(row, 3)
                if item:
                    conf_text = item.text()
                    if conf_text != "ERROR":
                        try:
                            confidence = float(conf_text.replace('%', '').strip())
                            if confidence < min_confidence:
                                show_row = False
                        except:
                            pass
            
            self.history_table.setRowHidden(row, not show_row)
            
    def clear_history(self):
        if not self.predictions_history:
            return
            
        reply = QMessageBox.question(
            self, "Limpiar Historial",
            f"¿Estás seguro de que quieres eliminar todas las {len(self.predictions_history)} predicciones del historial?",
            QMessageBox.Yes | QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            self.predictions_history.clear()
            self.history_table.setRowCount(0)
            self.update_statistics()
            self.statusBar().showMessage("Historial limpiado")
            
    def export_history(self):
        if not self.predictions_history:
            QMessageBox.warning(self, "Historial Vacío", "No hay predicciones para exportar.")
            return
            
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Exportar Historial",
            f"predicciones_dunas_crateres_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            "Archivos CSV (*.csv);;Archivos Excel (*.xlsx);;Archivos JSON (*.json)"
        )
        
        if file_path:
            try:
                import pandas as pd
                
                data = []
                for pred in self.predictions_history:
                    data.append({
                        'timestamp': pred['timestamp'],
                        'image': os.path.basename(pred['image_path']),
                        'class': pred['class'],
                        'confidence': pred['confidence'],
                        'crater_prob': pred['probabilities'][0] * 100,
                        'duna_prob': pred['probabilities'][1] * 100,
                        'image_size': f"{pred.get('image_size', ('N/A', 'N/A'))[0]}x{pred.get('image_size', ('N/A', 'N/A'))[1]}"
                    })
                
                df = pd.DataFrame(data)
                
                if file_path.endswith('.csv'):
                    df.to_csv(file_path, index=False, encoding='utf-8-sig')
                elif file_path.endswith('.xlsx'):
                    df.to_excel(file_path, index=False)
                elif file_path.endswith('.json'):
                    df.to_json(file_path, orient='records', indent=2)
                else:
                    df.to_csv(file_path, index=False, encoding='utf-8-sig')
                    
                QMessageBox.information(self, "Exportación Exitosa", 
                    f"Historial exportado a:\n{file_path}\n\n"
                    f"Total de registros: {len(self.predictions_history)}")
                    
            except Exception as e:
                QMessageBox.critical(self, "Error de Exportación", 
                    f"No se pudo exportar el historial:\n\n{str(e)}")
                    
    def update_statistics(self):
        try:
            self.stats_figure.clear()
            
            if not self.predictions_history:
                ax = self.stats_figure.add_subplot(111)
                ax.text(0.5, 0.5, "No hay datos de predicción\n\n"
                        "Carga y clasifica imágenes\n"
                        "para ver estadísticas",
                       ha='center', va='center', transform=ax.transAxes,
                       fontsize=14, color='gray')
                ax.set_axis_off()
                self.stats_canvas.draw()
                return
            
            ax1 = self.stats_figure.add_subplot(221)
            ax2 = self.stats_figure.add_subplot(222)
            ax3 = self.stats_figure.add_subplot(223)
            ax4 = self.stats_figure.add_subplot(224)
            
            valid_predictions = [p for p in self.predictions_history if p['class'] != 'error']
            classes = [p['class'] for p in valid_predictions]
            confidences = [p['confidence'] for p in valid_predictions]
            
            if not valid_predictions:
                ax1.text(0.5, 0.5, "No hay predicciones válidas",
                        ha='center', va='center', transform=ax1.transAxes)
                ax1.set_axis_off()
                ax2.set_axis_off()
                ax3.set_axis_off()
                ax4.set_axis_off()
                self.stats_canvas.draw()
                return
            
            class_counts = {cls: classes.count(cls) for cls in self.class_names}
            colors = ['#ff6b6b', '#4ecdc4']
            
            wedges, texts, autotexts = ax1.pie(class_counts.values(), 
                                              labels=class_counts.keys(), 
                                              autopct='%1.1f%%',
                                              colors=colors, 
                                              startangle=90)
            
            for text in texts:
                text.set_color('white')
                text.set_fontsize(10)
            for autotext in autotexts:
                autotext.set_color('white')
                autotext.set_fontweight('bold')
                
            ax1.set_title('Distribución de Clases Predichas', fontsize=12, 
                         fontweight='bold', color='white')
            
            avg_conf = []
            for cls in self.class_names:
                cls_conf = [p['confidence'] for p in valid_predictions if p['class'] == cls]
                avg_conf.append(np.mean(cls_conf) if cls_conf else 0)
            
            bars = ax2.bar(self.class_names, avg_conf, color=colors, edgecolor='white', linewidth=2)
            ax2.set_title('Confianza Promedio por Clase', fontsize=12, 
                         fontweight='bold', color='white')
            ax2.set_ylabel('Confianza (%)', color='white')
            ax2.set_ylim([0, 100])
            ax2.tick_params(axis='x', colors='white')
            ax2.tick_params(axis='y', colors='white')
            
            for bar, val in zip(bars, avg_conf):
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height + 1,
                        f'{val:.1f}%', ha='center', va='bottom', color='white', fontweight='bold')
            
            ax3.hist(confidences, bins=15, edgecolor='white', color='#4CAF50', alpha=0.7)
            ax3.set_title('Distribución de Confianzas', fontsize=12, 
                         fontweight='bold', color='white')
            ax3.set_xlabel('Confianza (%)', color='white')
            ax3.set_ylabel('Frecuencia', color='white')
            ax3.tick_params(axis='x', colors='white')
            ax3.tick_params(axis='y', colors='white')
            
            last_n = min(20, len(confidences))
            recent_conf = confidences[-last_n:]
            recent_classes = classes[-last_n:]
            
            x = range(last_n)
            colors_scatter = ['#ff6b6b' if c == 'crater' else '#4ecdc4' for c in recent_classes]
            
            scatter = ax4.scatter(x, recent_conf, c=colors_scatter, s=100, alpha=0.6, edgecolors='white')
            ax4.set_title('Evolución (Últimas Predicciones)', fontsize=12, 
                         fontweight='bold', color='white')
            ax4.set_xlabel('Número de Predicción', color='white')
            ax4.set_ylabel('Confianza (%)', color='white')
            ax4.set_ylim([0, 100])
            ax4.tick_params(axis='x', colors='white')
            ax4.tick_params(axis='y', colors='white')
            
            from matplotlib.patches import Patch
            legend_elements = [Patch(facecolor='#ff6b6b', edgecolor='white', label='Crater'),
                              Patch(facecolor='#4ecdc4', edgecolor='white', label='Duna')]
            ax4.legend(handles=legend_elements, loc='upper right', 
                      facecolor='#2d2d2d', edgecolor='white', labelcolor='white')
            
            for ax in [ax1, ax2, ax3, ax4]:
                ax.set_facecolor('#2d2d2d')
                
            self.stats_figure.patch.set_facecolor('#1e1e1e')
            self.stats_figure.tight_layout()
            self.stats_canvas.draw()
            
        except Exception as e:
            print(f"Error actualizando estadísticas: {e}")
        
    def save_statistics(self):
        if not self.predictions_history:
            QMessageBox.warning(self, "Sin datos", "No hay estadísticas para guardar.")
            return
            
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Guardar Gráficos de Estadísticas",
            f"estadisticas_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
            "Imágenes PNG (*.png);;Imágenes JPG (*.jpg);;Imágenes PDF (*.pdf)"
        )
        
        if file_path:
            try:
                self.stats_figure.savefig(file_path, dpi=300, facecolor='#1e1e1e', 
                                         edgecolor='none', bbox_inches='tight')
                QMessageBox.information(self, "Gráficos Guardados", 
                    f"Gráficos guardados en:\n{file_path}")
            except Exception as e:
                QMessageBox.critical(self, "Error", 
                    f"No se pudieron guardar los gráficos:\n\n{str(e)}")
                    
    def closeEvent(self, event):
        reply = QMessageBox.question(
            self, 'Salir',
            '¿Estás seguro de que quieres salir de la aplicación?',
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            if self.predictions_history:
                try:
                    history_dir = os.path.join(os.path.dirname(__file__), "..", "exports")
                    os.makedirs(history_dir, exist_ok=True)
                    
                    history_file = os.path.join(
                        history_dir, 
                        f"historial_backup_{datetime.now().strftime('%Y%m%d_%H%M')}.json"
                    )
                    
                    import json
                    with open(history_file, 'w') as f:
                        json.dump(self.predictions_history, f, indent=2)
                except:
                    pass
                    
            event.accept()
        else:
            event.ignore()