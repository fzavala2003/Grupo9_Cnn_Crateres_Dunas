import os
import json
from datetime import datetime

class Config:
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    MODEL_PATH = os.path.join(BASE_DIR, "model", "best_model.keras")
    CONFIG_PATH = os.path.join(BASE_DIR, "model", "model_config.json")
    IMAGE_SIZE = (224, 224)
    
    @staticmethod
    def load_model_config():
        try:
            if os.path.exists(Config.CONFIG_PATH):
                with open(Config.CONFIG_PATH, 'r') as f:
                    config = json.load(f)
                    return config.get('class_names', ['crater', 'duna'])
            else:
                config = {
                    'class_names': ['crater', 'duna'],
                    'image_size': Config.IMAGE_SIZE,
                    'model_architecture': 'MobileNetV2',
                    'created_at': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                }
                os.makedirs(os.path.dirname(Config.CONFIG_PATH), exist_ok=True)
                with open(Config.CONFIG_PATH, 'w') as f:
                    json.dump(config, f, indent=4)
                return config['class_names']
        except Exception as e:
            print(f"Error cargando configuración: {e}")
            return ['crater', 'duna']