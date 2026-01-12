import os
import numpy as np
from datetime import datetime
from PIL import Image
from tensorflow.keras.preprocessing.image import img_to_array
from PySide6.QtCore import QThread, Signal

from config import Config

class PredictionWorker(QThread):
    prediction_finished = Signal(dict)
    error_occurred = Signal(str)
    progress_update = Signal(int)
    
    def __init__(self, image_path, model, class_names):
        super().__init__()
        self.image_path = image_path
        self.model = model
        self.class_names = class_names
        
    def run(self):
        try:
            self.progress_update.emit(10)
            
            img = Image.open(self.image_path).convert('RGB')
            img = img.resize(Config.IMAGE_SIZE)
            
            self.progress_update.emit(30)
            
            img_array = img_to_array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)
            
            self.progress_update.emit(50)
            
            predictions = self.model.predict(img_array, verbose=0)
            
            self.progress_update.emit(80)
            
            pred_class_idx = np.argmax(predictions[0])
            confidence = float(predictions[0][pred_class_idx])
            class_name = self.class_names[pred_class_idx]
            
            self.progress_update.emit(100)
            
            result = {
                'class': class_name,
                'confidence': confidence * 100,
                'probabilities': predictions[0].tolist(),
                'image_path': self.image_path,
                'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'image_size': img.size
            }
            self.prediction_finished.emit(result)
            
        except Exception as e:
            print(f"Error en PredictionWorker: {e}")
            self.error_occurred.emit(str(e))

class BatchPredictionWorker(QThread):
    batch_progress = Signal(int, int, str)
    batch_finished = Signal(list)
    batch_error = Signal(str)
    
    def __init__(self, image_paths, model, class_names):
        super().__init__()
        self.image_paths = image_paths
        self.model = model
        self.class_names = class_names
        
    def run(self):
        try:
            results = []
            total = len(self.image_paths)
            
            for i, image_path in enumerate(self.image_paths):
                filename = os.path.basename(image_path)
                self.batch_progress.emit(i + 1, total, filename)
                
                try:
                    img = Image.open(image_path).convert('RGB')
                    img = img.resize(Config.IMAGE_SIZE)
                    
                    img_array = img_to_array(img) / 255.0
                    img_array = np.expand_dims(img_array, axis=0)
                    
                    predictions = self.model.predict(img_array, verbose=0)
                    
                    pred_class_idx = np.argmax(predictions[0])
                    confidence = float(predictions[0][pred_class_idx]) * 100
                    class_name = self.class_names[pred_class_idx]
                    
                    results.append({
                        'image_path': image_path,
                        'class': class_name,
                        'confidence': confidence,
                        'probabilities': predictions[0].tolist(),
                        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        'image_size': img.size
                    })
                    
                except Exception as e:
                    print(f"Error procesando {image_path}: {str(e)}")
                    results.append({
                        'image_path': image_path,
                        'class': 'error',
                        'confidence': 0.0,
                        'probabilities': [0.0, 0.0],
                        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        'error': str(e)
                    })
            
            self.batch_finished.emit(results)
            
        except Exception as e:
            print(f"Error en BatchPredictionWorker: {e}")
            self.batch_error.emit(str(e))