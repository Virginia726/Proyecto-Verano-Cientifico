import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import torchvision.models as models
from sklearn.metrics import roc_auc_score

# =========================================================================
# 1. COMPONENTE DE CARGA Y PROCESAMIENTO DE DATOS (NIH Dataset)
# =========================================================================
class NIHDatasetMultietiqueta(Dataset):
    def __init__(self, csv_ruta, img_dir, transform=None, max_samples=100):
        # Carga del archivo de metadatos clínicos
        df_completo = pd.read_csv(csv_ruta)
        
        # Submuestreo controlado para optimización de recursos en CPU/GPU local
        self.df = df_completo.head(min(max_samples, len(df_completo))).copy()
        self.img_dir = img_dir
        self.transform = transform
        
        # Extracción y ordenamiento de etiquetas únicas (patologías)
        todas_las_etiquetas = set()
        for l in self.df['Finding Labels'].dropna():
            for label in l.split('|'):
                todas_las_etiquetas.add(label)
        
        self.clases = sorted(list(todas_las_etiquetas))
        print(f" Contexto Clínico -> Clases detectadas ({len(self.clases)}): {self.clases}")
        print(f" Volumen de datos indexado: {len(self.df)} muestras.")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_name = self.df.iloc[idx]['Image Index']
        img_path = os.path.join(self.img_dir, img_name)
        
        # Carga perezosa (Lazy Loading) para optimización de memoria RAM
        try:
            with Image.open(img_path) as img:
                imagen = img.convert("RGB")
                if self.transform:
                    imagen = self.transform(imagen)
        except FileNotFoundError:
            # Matriz de respaldo (Zero-tensor) en caso de ausencia física del archivo
            imagen = torch.zeros(3, 224, 224)
        
        # Codificación One-Hot para clasificación multietiqueta
        vector_etiquetas = torch.zeros(len(self.clases))
        enfermedades_paciente = self.df.iloc[idx]['Finding Labels'].split('|')
        
        for enf in enfermedades_paciente:
            if enf in self.clases:
                index = self.clases.index(enf)
                vector_etiquetas[index] = 1.0
            
        return imagen, vector_etiquetas

# Preprocesamiento y normalización estándar para arquitecturas Vision Transformer (ViT)
transformar_vit = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# =========================================================================
# 2. CONFIGURACIÓN E INICIALIZACIÓN DEL EXPERIMENTO
# =========================================================================
if __name__ == "__main__":
    print("=============================================================")
    print("INICIALIZANDO PIPELINE DE ENTRENAMIENTO: SWIN TRANSFORMER")
    print("=============================================================")

    # Definición de hiperparámetros e instancias de ruta
    CSV_NIH = "data/deteccion/Data_Entry_2017_v2020.csv"
    CARPETA_IMGS = "data/deteccion/train"
    EPOCHS = 3 
    BATCH_SIZE = 1

    # Inicialización del dataset y cargador de lotes (DataLoader)
    dataset_entrenamiento = NIHDatasetMultietiqueta(csv_ruta=CSV_NIH, img_dir=CARPETA_IMGS, transform=transformar_vit, max_samples=50)
    train_loader = DataLoader(dataset_entrenamiento, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    # Configuración de la arquitectura de la red (Swin-T backbone preentrenado)
    modelo_transformer = models.swin_t(weights='IMAGENET1K_V1')
    
    # Adaptación de la capa de salida (Head Layer) para clasificación multietiqueta lineal
    num_caracteristicas = modelo_transformer.head.in_features
    modelo_transformer.head = nn.Linear(num_caracteristicas, len(dataset_entrenamiento.clases))

    # Asignación del hardware de cómputo (Cuda/CPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modelo_transformer = modelo_transformer.to(device)
    print(f" Entorno de cómputo activo: {device}")

    # Funciones de optimización y pérdida (BCEWithLogits es requerida para targets independientes)
    criterio_perdida = nn.BCEWithLogitsLoss()
    optimizador = optim.AdamW(modelo_transformer.parameters(), lr=1e-4)

    # Bucle principal de optimización por épocas
    print(f"\nEjecutando bucle de optimización forward/backward por {EPOCHS} épocas...")
    modelo_transformer.train()
    
    for epoch in range(EPOCHS):
        running_loss = 0.0
        todas_las_predicciones = []
        todas_las_etiquetas_reales = []

        for i, (imagenes, etiquetas) in enumerate(train_loader):
            imagenes, etiquetas = imagenes.to(device), etiquetas.to(device)
            
            # Reajuste de gradientes
            optimizador.zero_grad()
            
            # Inferencia y cálculo de la función de coste
            outputs = modelo_transformer(imagenes)
            loss = criterio_perdida(outputs, etiquetas)
            
            # Computación del gradiente y optimización de pesos
            loss.backward()
            optimizador.step()
            
            running_loss += loss.item()
            
            # Almacenamiento de tensores transformados a probabilidades (Sigmoid) para métricas
            todas_las_predicciones.append(torch.sigmoid(outputs).detach().cpu().numpy())
            todas_las_etiquetas_reales.append(etiquetas.cpu().numpy())
            
        # Consolidación estadística de la época
        epoch_loss = running_loss / len(train_loader)
        todas_las_predicciones = np.vstack(todas_las_predicciones)
        todas_las_etiquetas_reales = np.vstack(todas_las_etiquetas_reales)
        
        print(f"\n================ METRICAS DEL MODELO: EPOCA [{epoch+1}/{EPOCHS}] ================")
        print(f" Función de Pérdida Global (BCE Loss): {epoch_loss:.4f}")
        
        # Evaluación matemática del desempeño multietiqueta (AUC-ROC por clase)
        try:
            auc_scores = []
            for idx, clase_nombre in enumerate(dataset_entrenamiento.clases):
                if len(np.unique(todas_las_etiquetas_reales[:, idx])) > 1:
                    score = roc_auc_score(todas_las_etiquetas_reales[:, idx], todas_las_predicciones[:, idx])
                    auc_scores.append(score)
                    print(f"   -> Área Bajo la Curva ROC (AUC-ROC) [{clase_nombre}]: {score:.4f}")
                else:
                    print(f"   -> Área Bajo la Curva ROC (AUC-ROC) [{clase_nombre}]: Instancias insuficientes para evaluación estructural")
            
            if auc_scores:
                print(f" Mean AUC-ROC Score (Rendimiento Medio General): {np.mean(auc_scores):.4f}")
        except Exception as error_metrica:
            print(f"⚠️ Error en el procesamiento sintáctico de sklearn: {error_metrica}")
            
        # Serialización y salvaguarda de los estados óptimos del modelo (Weights checkpoint)
        ruta_checkpoint = f"swin_transformer_checkpoint_epoch_{epoch+1}.pth"
        torch.save(modelo_transformer.state_dict(), ruta_checkpoint)
        print(f" Checkpoint guardado exitosamente: '{ruta_checkpoint}'")
        print("========================================================================\n")

    print("EJECUCIÓN DEL EXPERIMENTO FINALIZADA EN SU TOTALIDAD.")