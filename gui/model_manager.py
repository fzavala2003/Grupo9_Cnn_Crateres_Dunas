import os
import json
from datetime import datetime
from tensorflow.keras.models import load_model

from config import Config

class ModelManager:
    def __init__(self):
        self.model = None
        self.class_names = Config.load_model_config()
        
    def load_model(self):
        """Carga el modelo entrenado"""
        try:
            if os.path.exists(Config.MODEL_PATH):
                print(f"Cargando modelo desde: {Config.MODEL_PATH}")
                self.model = load_model(Config.MODEL_PATH)
                return True, "Modelo cargado correctamente"
            else:
                error_msg = f"No se encontró el modelo en:\n{Config.MODEL_PATH}"
                print(error_msg)
                return False, error_msg
                
        except Exception as e:
            error_msg = f"Error al cargar modelo:\n{str(e)}"
            print(error_msg)
            return False, error_msg
            
    def generate_model_info(self):
        """Genera información detallada del modelo"""
        try:
            if not self.model:
                return "Modelo no cargado"
                
            model_size = os.path.getsize(Config.MODEL_PATH) / (1024 * 1024)
            
            info = f"""
{'='*60}
🤖 INFORMACIÓN DEL MODELO DE CLASIFICACIÓN
{'='*60}

📁 MODELO:
• Archivo: {os.path.basename(Config.MODEL_PATH)}
• Tamaño: {model_size:.2f} MB
• Ruta: {Config.MODEL_PATH}
• Última modificación: {datetime.fromtimestamp(os.path.getmtime(Config.MODEL_PATH))}

🏗️  ARQUITECTURA:
• Base: MobileNetV2 (Transfer Learning)
• Capas totales: {len(self.model.layers)}
• Parámetros: {self.model.count_params():,}
• Tamaño entrada: {Config.IMAGE_SIZE[0]}x{Config.IMAGE_SIZE[1]}x3
• Número de clases: {len(self.class_names)}

🎯 CLASES:
{chr(10).join([f'  • {i+1}. {cls}' for i, cls in enumerate(self.class_names)])}

⚙️  COMPILACIÓN:
• Optimizador: Adam (learning_rate=1e-3)
• Función de pérdida: categorical_crossentropy
• Métricas: accuracy

✅ ESTADO: Modelo cargado correctamente y listo para usar.

{'='*60}
💡 Consejo: Puedes usar imágenes de hasta 10MB en formatos PNG, JPG, JPEG.
{'='*60}
            """
            return info
            
        except Exception as e:
            return f"Error generando información del modelo: {str(e)}"