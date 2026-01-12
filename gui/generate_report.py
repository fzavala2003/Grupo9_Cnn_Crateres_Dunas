# -*- coding: utf-8 -*-
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import pandas as pd
from PIL import Image
import json
from datetime import datetime

# Añadir el directorio padre al path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def generate_model_report():
    """
    Genera un reporte completo del modelo en formato PDF/HTML
    """
    # Rutas
    model_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "model")
    dataset_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "Dataset")
    report_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "reports")
    
    model_path = os.path.join(model_dir, "best_model.keras")
    config_path = os.path.join(model_dir, "model_config.json")
    
    # Crear directorio de reportes si no existe
    os.makedirs(report_dir, exist_ok=True)
    
    print("=" * 60)
    print("📊 GENERANDO REPORTE COMPLETO DEL MODELO")
    print("=" * 60)
    
    try:
        # 1. Cargar modelo y configuración
        print("📥 Cargando modelo...")
        model = load_model(model_path)
        
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        class_names = config.get('class_names', ['crater', 'duna'])
        image_size = config.get('image_size', (224, 224))
        
        # 2. Evaluar en dataset de test
        print("🧪 Evaluando en dataset de test...")
        test_dir = os.path.join(dataset_dir, "test")
        
        if not os.path.exists(test_dir):
            print(f"⚠️  Directorio de test no encontrado: {test_dir}")
            return
        
        test_datagen = ImageDataGenerator(rescale=1./255)
        test_gen = test_datagen.flow_from_directory(
            test_dir,
            target_size=image_size,
            batch_size=32,
            class_mode='categorical',
            shuffle=False
        )
        
        # Evaluación
        test_loss, test_acc = model.evaluate(test_gen, verbose=0)
        print(f"✅ Accuracy en test: {test_acc:.4f}")
        print(f"📉 Loss en test: {test_loss:.4f}")
        
        # Predicciones
        test_gen.reset()
        y_pred_probs = model.predict(test_gen, verbose=0)
        y_pred = np.argmax(y_pred_probs, axis=1)
        y_true = test_gen.classes
        
        # 3. Generar métricas
        print("📈 Calculando métricas...")
        report = classification_report(y_true, y_pred, 
                                      target_names=class_names,
                                      output_dict=True)
        
        cm = confusion_matrix(y_true, y_pred)
        
        # 4. Crear figura con múltiples subplots
        print("🎨 Generando visualizaciones...")
        fig = plt.figure(figsize=(20, 16))
        fig.patch.set_facecolor('#f0f0f0')
        
        # Layout de la figura
        gs = fig.add_gridspec(4, 3, hspace=0.3, wspace=0.3)
        
        # 4.1 Matriz de confusión
        ax1 = fig.add_subplot(gs[0, 0])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=class_names, yticklabels=class_names,
                    cbar_kws={'label': 'Número de muestras'})
        ax1.set_title('Matriz de Confusión', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Predicho', fontsize=12)
        ax1.set_ylabel('Real', fontsize=12)
        
        # 4.2 Accuracy por clase
        ax2 = fig.add_subplot(gs[0, 1])
        class_accuracy = cm.diagonal() / cm.sum(axis=1)
        colors = ['#ff6b6b', '#4ecdc4']
        bars = ax2.bar(range(len(class_names)), class_accuracy, 
                      color=colors, edgecolor='black', linewidth=2)
        ax2.set_xticks(range(len(class_names)))
        ax2.set_xticklabels(class_names, fontsize=12)
        ax2.set_title('Accuracy por Clase', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Accuracy', fontsize=12)
        ax2.set_ylim([0, 1])
        ax2.grid(True, alpha=0.3, linestyle='--')
        
        # Añadir valores en barras
        for bar, acc in zip(bars, class_accuracy):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                    f'{acc:.2%}', ha='center', va='bottom', fontweight='bold')
        
        # 4.3 Distribución de clases
        ax3 = fig.add_subplot(gs[0, 2])
        class_distribution = np.bincount(y_true, minlength=len(class_names))
        wedges, texts, autotexts = ax3.pie(class_distribution, 
                                          labels=class_names, 
                                          autopct='%1.1f%%',
                                          colors=colors, 
                                          startangle=90,
                                          explode=[0.05, 0.05])
        ax3.set_title('Distribución de Clases en Test', fontsize=14, fontweight='bold')
        
        # 4.4 Reporte de clasificación (tabla)
        ax4 = fig.add_subplot(gs[1, :])
        ax4.axis('off')
        
        # Crear tabla del reporte
        report_df = pd.DataFrame(report).transpose()
        table_data = []
        columns = ['Precision', 'Recall', 'F1-Score', 'Support']
        
        for idx, row in report_df.iterrows():
            if idx in class_names:
                table_data.append([
                    f'{row["precision"]:.3f}',
                    f'{row["recall"]:.3f}',
                    f'{row["f1-score"]:.3f}',
                    f'{int(row["support"])}'
                ])
        
        # Añadir promedios
        table_data.append([
            f'{report_df.loc["macro avg", "precision"]:.3f}',
            f'{report_df.loc["macro avg", "recall"]:.3f}',
            f'{report_df.loc["macro avg", "f1-score"]:.3f}',
            f'{int(report_df.loc["macro avg", "support"])}'
        ])
        
        table_data.append([
            f'{report_df.loc["weighted avg", "precision"]:.3f}',
            f'{report_df.loc["weighted avg", "recall"]:.3f}',
            f'{report_df.loc["weighted avg", "f1-score"]:.3f}',
            f'{int(report_df.loc["weighted avg", "support"])}'
        ])
        
        # Crear tabla
        table = ax4.table(cellText=table_data,
                         rowLabels=class_names + ['Macro Avg', 'Weighted Avg'],
                         colLabels=columns,
                         loc='center',
                         cellLoc='center',
                         colWidths=[0.2, 0.2, 0.2, 0.2])
        
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1.2, 2)
        
        # Estilo de la tabla
        for i in range(len(class_names)):
            for j in range(4):
                table[(i+1, j)].set_facecolor('#f0f0f0')
        
        ax4.set_title('Reporte de Clasificación Detallado', 
                     fontsize=14, fontweight='bold', y=1.05)
        
        # 4.5 Curva ROC (simplificada)
        ax5 = fig.add_subplot(gs[2, 0])
        
        # Para binario, calcular TPR y FPR
        if len(class_names) == 2:
            from sklearn.metrics import roc_curve, auc
            
            # ROC para clase 1
            fpr, tpr, _ = roc_curve(y_true, y_pred_probs[:, 1])
            roc_auc = auc(fpr, tpr)
            
            ax5.plot(fpr, tpr, color='#4CAF50', lw=2, 
                    label=f'ROC curve (AUC = {roc_auc:.3f})')
            ax5.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
            ax5.set_xlim([0.0, 1.0])
            ax5.set_ylim([0.0, 1.05])
            ax5.set_xlabel('False Positive Rate', fontsize=12)
            ax5.set_ylabel('True Positive Rate', fontsize=12)
            ax5.set_title('Curva ROC', fontsize=14, fontweight='bold')
            ax5.legend(loc="lower right")
            ax5.grid(True, alpha=0.3)
        
        # 4.6 Distribución de probabilidades
        ax6 = fig.add_subplot(gs[2, 1:])
        
        # Histograma de probabilidades para cada clase
        for i, cls in enumerate(class_names):
            cls_probs = y_pred_probs[y_true == i, i]
            ax6.hist(cls_probs, bins=20, alpha=0.7, label=f'{cls} (real)',
                    color=colors[i], edgecolor='black')
        
        ax6.set_xlabel('Probabilidad Predicha', fontsize=12)
        ax6.set_ylabel('Frecuencia', fontsize=12)
        ax6.set_title('Distribución de Probabilidades por Clase Real', 
                     fontsize=14, fontweight='bold')
        ax6.legend()
        ax6.grid(True, alpha=0.3)
        
        # 4.7 Información del modelo
        ax7 = fig.add_subplot(gs[3, :])
        ax7.axis('off')
        
        # Información del modelo como texto
        model_info = f"""
        {'='*60}
        INFORME DEL MODELO DE CLASIFICACIÓN - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        {'='*60}
        
        📊 RESULTADOS EN DATASET DE TEST:
        • Accuracy Global: {test_acc:.4f} ({test_acc*100:.2f}%)
        • Loss: {test_loss:.4f}
        • Total de Muestras: {len(y_true)}
        
        🏗️  ARQUITECTURA DEL MODELO:
        • Base: MobileNetV2 con Transfer Learning
        • Capas Totales: {len(model.layers)}
        • Parámetros Entrenables: {model.count_params():,}
        • Tamaño de Entrada: {image_size[0]}x{image_size[1]}x3
        • Número de Clases: {len(class_names)}
        
        📁 DATASET:
        • Directorio de Test: {test_dir}
        • Muestras por Clase: {dict(zip(class_names, np.bincount(y_true)))}
        
        ⚙️  CONFIGURACIÓN:
        • Batch Size: 32
        • Optimizador: Adam (lr=1e-3)
        • Función de Pérdida: Categorical Crossentropy
        • Última Modificación del Modelo: {datetime.fromtimestamp(os.path.getmtime(model_path)).strftime('%Y-%m-%d %H:%M:%S')}
        
        {'='*60}
        """
        
        ax7.text(0.02, 0.98, model_info, fontsize=10, fontfamily='monospace',
                verticalalignment='top', transform=ax7.transAxes)
        
        # 5. Guardar reporte
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        report_filename = f"model_report_{timestamp}.png"
        report_path = os.path.join(report_dir, report_filename)
        
        plt.suptitle('INFORME COMPLETO DEL MODELO DE CLASIFICACIÓN', 
                    fontsize=18, fontweight='bold', y=1.02)
        
        plt.tight_layout()
        plt.savefig(report_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"\n✅ Reporte generado exitosamente!")
        print(f"📄 Archivo: {report_path}")
        print(f"📊 Accuracy del modelo: {test_acc*100:.2f}%")
        print(f"📈 Número de muestras: {len(y_true)}")
        
        # 6. Generar también un reporte en texto
        text_report_path = os.path.join(report_dir, f"model_report_{timestamp}.txt")
        with open(text_report_path, 'w', encoding='utf-8') as f:
            f.write("=" * 70 + "\n")
            f.write("INFORME DEL MODELO DE CLASIFICACIÓN\n")
            f.write("=" * 70 + "\n\n")
            
            f.write(f"Fecha de generación: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write("RESULTADOS EN TEST:\n")
            f.write(f"• Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)\n")
            f.write(f"• Loss: {test_loss:.4f}\n")
            f.write(f"• Total de muestras: {len(y_true)}\n\n")
            
            f.write("MATRIZ DE CONFUSIÓN:\n")
            f.write(str(cm) + "\n\n")
            
            f.write("REPORTE DE CLASIFICACIÓN:\n")
            f.write(classification_report(y_true, y_pred, target_names=class_names))
            f.write("\n")
            
            f.write("INFORMACIÓN DEL MODELO:\n")
            f.write(f"• Arquitectura: MobileNetV2\n")
            f.write(f"• Capas: {len(model.layers)}\n")
            f.write(f"• Parámetros: {model.count_params():,}\n")
            f.write(f"• Clases: {', '.join(class_names)}\n")
            f.write(f"• Tamaño de entrada: {image_size}\n")
        
        print(f"📝 Reporte de texto: {text_report_path}")
        
        return {
            'accuracy': test_acc,
            'loss': test_loss,
            'confusion_matrix': cm,
            'classification_report': report,
            'image_path': report_path,
            'text_path': text_report_path
        }
        
    except Exception as e:
        print(f"❌ Error generando reporte: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    generate_model_report()