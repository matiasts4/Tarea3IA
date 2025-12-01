"""
Tarea 3 - Inteligencia Artificial
Clasificacion de Imagenes con Redes Neuronales Convolucionales (CNNs)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score, accuracy_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from PIL import Image
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)
torch.manual_seed(42)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Usando dispositivo: {device}")

print("=" * 80)
print("TAREA 3: CLASIFICACION DE IMAGENES CON CNN")
print("=" * 80)

# =============================================================================
# 1. CARGA Y ORGANIZACION DE DATOS
# =============================================================================
print("\n" + "=" * 80)
print("1. CARGA Y ORGANIZACION DE DATOS")
print("=" * 80)

DATA_DIR = "Imagenes"
CATEGORIES = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Residential", "SeaLake"]
IMG_SIZE = 64

CATEGORY_NAMES_ES = {
    "AnnualCrop": "Cultivos",
    "Forest": "Bosques", 
    "HerbaceousVegetation": "Veg. Herbacea",
    "Residential": "Residenciales",
    "SeaLake": "Lagos"
}


def load_data(data_dir, categories, img_size):
    """Carga todas las imagenes y sus etiquetas"""
    images = []
    labels = []
    
    for label_idx, category in enumerate(categories):
        category_path = os.path.join(data_dir, category)
        if not os.path.exists(category_path):
            print(f"Advertencia: No se encontro la carpeta {category_path}")
            continue
            
        files = [f for f in os.listdir(category_path) if f.endswith(('.jpg', '.jpeg', '.png'))]
        print(f"Cargando {len(files)} imagenes de {category}...")
        
        for img_name in files:
            img_path = os.path.join(category_path, img_name)
            try:
                img = Image.open(img_path).convert('RGB')
                img = img.resize((img_size, img_size))
                img_array = np.array(img) / 255.0
                images.append(img_array)
                labels.append(label_idx)
            except Exception as e:
                print(f"Error cargando {img_path}: {e}")
    
    return np.array(images), np.array(labels)

print("\nCargando imagenes...")
X, y = load_data(DATA_DIR, CATEGORIES, IMG_SIZE)
print(f"\nTotal de imagenes cargadas: {len(X)}")
print(f"Forma de las imagenes: {X.shape}")
print(f"Numero de clases: {len(CATEGORIES)}")

print("\nDistribucion de clases:")
for i, cat in enumerate(CATEGORIES):
    count = np.sum(y == i)
    print(f"  {CATEGORY_NAMES_ES[cat]}: {count} imagenes ({100*count/len(y):.1f}%)")

# =============================================================================
# DIVISION DE DATOS
# =============================================================================
print("\n" + "-" * 60)
print("Division de datos en conjuntos disjuntos")
print("-" * 60)

# 70% Entrenamiento, 15% Validacion, 15% Prueba
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp)

print(f"\nConjunto de Entrenamiento: {X_train.shape[0]} imagenes ({100*len(X_train)/len(X):.1f}%)")
print(f"Conjunto de Validacion: {X_val.shape[0]} imagenes ({100*len(X_val)/len(X):.1f}%)")
print(f"Conjunto de Prueba: {X_test.shape[0]} imagenes ({100*len(X_test)/len(X):.1f}%)")


# Convertir a tensores de PyTorch (cambiar de HWC a CHW)
X_train_t = torch.FloatTensor(X_train).permute(0, 3, 1, 2)
X_val_t = torch.FloatTensor(X_val).permute(0, 3, 1, 2)
X_test_t = torch.FloatTensor(X_test).permute(0, 3, 1, 2)
y_train_t = torch.LongTensor(y_train)
y_val_t = torch.LongTensor(y_val)
y_test_t = torch.LongTensor(y_test)

BATCH_SIZE = 32
train_dataset = TensorDataset(X_train_t, y_train_t)
val_dataset = TensorDataset(X_val_t, y_val_t)
test_dataset = TensorDataset(X_test_t, y_test_t)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# =============================================================================
# 2. ARQUITECTURA CNN BASE
# =============================================================================
print("\n" + "=" * 80)
print("2. ARQUITECTURA CNN BASE")
print("=" * 80)

class CNNBase(nn.Module):
    """Arquitectura CNN base sin dropout"""
    def __init__(self, num_classes=5):
        super(CNNBase, self).__init__()
        
        # Bloque 1: 64x64 -> 32x32
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        
        # Bloque 2: 32x32 -> 16x16
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        
        # Bloque 3: 16x16 -> 8x8
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        
        # Clasificador
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.classifier(x)
        return x


model_base = CNNBase(num_classes=len(CATEGORIES)).to(device)
print("\nARQUITECTURA CNN BASE:")
print("-" * 60)
print(model_base)

total_params = sum(p.numel() for p in model_base.parameters())
print(f"\nTotal de parametros: {total_params:,}")

print("\n" + "-" * 60)
print("RESUMEN DE HIPERPARAMETROS:")
print("-" * 60)
print(f"  - Bloques convolucionales: 3")
print(f"  - Filtros por bloque: 32 -> 64 -> 128")
print(f"  - Kernel size: 3x3")
print(f"  - Pooling: MaxPooling 2x2")
print(f"  - Capas densas: 256 -> 128 -> {len(CATEGORIES)}")
print(f"  - Learning rate: 0.001")
print(f"  - Batch size: {BATCH_SIZE}")
print(f"  - Epochs maximos: 50")

# =============================================================================
# FUNCION DE ENTRENAMIENTO
# =============================================================================

def train_model(model, train_loader, val_loader, epochs=50, lr=0.001, patience=10):
    """Entrena el modelo con early stopping"""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()
        
        train_loss /= len(train_loader)
        train_acc = train_correct / train_total
        
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
        
        val_loss /= len(val_loader)
        val_acc = val_correct / val_total
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        
        scheduler.step(val_loss)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = model.state_dict().copy()
        else:
            patience_counter += 1
        
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoca {epoch+1:3d}/{epochs} - Loss: {train_loss:.4f}/{val_loss:.4f} - Acc: {train_acc:.4f}/{val_acc:.4f}")
        
        if patience_counter >= patience:
            print(f"Early stopping en epoca {epoch+1}")
            break
    
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    return history


print("\n" + "-" * 60)
print("Entrenando modelo base...")
print("-" * 60)
history_base = train_model(model_base, train_loader, val_loader, epochs=30, lr=0.001)
print("Entrenamiento del modelo base completado.")

# =============================================================================
# 3. ARQUITECTURA CNN CON DROPOUT
# =============================================================================
print("\n" + "=" * 80)
print("3. ARQUITECTURA CNN CON DROPOUT")
print("=" * 80)

class CNNDropout(nn.Module):
    """Arquitectura CNN con dropout para regularizacion"""
    def __init__(self, num_classes=5):
        super(CNNDropout, self).__init__()
        
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.25)
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.25)
        )
        
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.25)
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.classifier(x)
        return x

model_dropout = CNNDropout(num_classes=len(CATEGORIES)).to(device)
print("\nARQUITECTURA CNN CON DROPOUT:")
print("-" * 60)
print(model_dropout)

print("\n" + "-" * 60)
print("CONFIGURACION DE DROPOUT:")
print("-" * 60)
print("  - Despues de cada bloque convolucional: 0.25 (25%)")
print("  - Entre capas densas: 0.5 (50%)")

print("\n" + "-" * 60)
print("Entrenando modelo con dropout...")
print("-" * 60)
history_dropout = train_model(model_dropout, train_loader, val_loader, epochs=30, lr=0.001)
print("Entrenamiento del modelo con dropout completado.")


# =============================================================================
# 4. COMPARACION DE DESEMPENO
# =============================================================================
print("\n" + "=" * 80)
print("4. COMPARACION DE DESEMPENO")
print("=" * 80)

def evaluate_model(model, test_loader):
    """Evalua el modelo en el conjunto de prueba"""
    model.eval()
    all_preds = []
    all_labels = []
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    return np.array(all_preds), np.array(all_labels), total_loss / len(test_loader)

print("\n" + "-" * 60)
print("Evaluacion en conjunto de PRUEBA")
print("-" * 60)

y_pred_base, y_true, loss_base = evaluate_model(model_base, test_loader)
y_pred_dropout, _, loss_dropout = evaluate_model(model_dropout, test_loader)

acc_base = accuracy_score(y_true, y_pred_base)
f1_base = f1_score(y_true, y_pred_base, average='macro')
precision_base = precision_score(y_true, y_pred_base, average='macro')
recall_base = recall_score(y_true, y_pred_base, average='macro')

acc_dropout = accuracy_score(y_true, y_pred_dropout)
f1_dropout = f1_score(y_true, y_pred_dropout, average='macro')
precision_dropout = precision_score(y_true, y_pred_dropout, average='macro')
recall_dropout = recall_score(y_true, y_pred_dropout, average='macro')

print("\n" + "=" * 65)
print("COMPARACION DE METRICAS EN CONJUNTO DE PRUEBA")
print("=" * 65)
print(f"\n{'Metrica':<20} {'Modelo Base':<15} {'Modelo Dropout':<15} {'Diferencia':<15}")
print("-" * 65)
print(f"{'Loss':<20} {loss_base:<15.4f} {loss_dropout:<15.4f} {loss_dropout-loss_base:<+15.4f}")
print(f"{'Accuracy':<20} {acc_base:<15.4f} {acc_dropout:<15.4f} {acc_dropout-acc_base:<+15.4f}")
print(f"{'F1-Score (Macro)':<20} {f1_base:<15.4f} {f1_dropout:<15.4f} {f1_dropout-f1_base:<+15.4f}")
print(f"{'Precision (Macro)':<20} {precision_base:<15.4f} {precision_dropout:<15.4f} {precision_dropout-precision_base:<+15.4f}")
print(f"{'Recall (Macro)':<20} {recall_base:<15.4f} {recall_dropout:<15.4f} {recall_dropout-recall_base:<+15.4f}")

target_names = [CATEGORY_NAMES_ES[cat] for cat in CATEGORIES]

print("\n" + "=" * 60)
print("REPORTE DE CLASIFICACION - MODELO BASE")
print("=" * 60)
print(classification_report(y_true, y_pred_base, target_names=target_names))

print("\n" + "=" * 60)
print("REPORTE DE CLASIFICACION - MODELO CON DROPOUT")
print("=" * 60)
print(classification_report(y_true, y_pred_dropout, target_names=target_names))


# =============================================================================
# VISUALIZACIONES
# =============================================================================
print("\n" + "=" * 80)
print("GENERANDO VISUALIZACIONES...")
print("=" * 80)

fig = plt.figure(figsize=(20, 16))

ax1 = fig.add_subplot(2, 3, 1)
ax1.plot(history_base['train_loss'], label='Entrenamiento', linewidth=2)
ax1.plot(history_base['val_loss'], label='Validacion', linewidth=2)
ax1.set_title('Modelo Base - Loss por Epoca', fontsize=12, fontweight='bold')
ax1.set_xlabel('Epoca')
ax1.set_ylabel('Loss')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2 = fig.add_subplot(2, 3, 2)
ax2.plot(history_base['train_acc'], label='Entrenamiento', linewidth=2)
ax2.plot(history_base['val_acc'], label='Validacion', linewidth=2)
ax2.set_title('Modelo Base - Accuracy por Epoca', fontsize=12, fontweight='bold')
ax2.set_xlabel('Epoca')
ax2.set_ylabel('Accuracy')
ax2.legend()
ax2.grid(True, alpha=0.3)

ax3 = fig.add_subplot(2, 3, 3)
cm_base = confusion_matrix(y_true, y_pred_base)
sns.heatmap(cm_base, annot=True, fmt='d', cmap='Blues', ax=ax3,
            xticklabels=[cat[:8] for cat in target_names],
            yticklabels=[cat[:8] for cat in target_names])
ax3.set_title('Modelo Base - Matriz de Confusion', fontsize=12, fontweight='bold')
ax3.set_xlabel('Prediccion')
ax3.set_ylabel('Real')

ax4 = fig.add_subplot(2, 3, 4)
ax4.plot(history_dropout['train_loss'], label='Entrenamiento', linewidth=2)
ax4.plot(history_dropout['val_loss'], label='Validacion', linewidth=2)
ax4.set_title('Modelo Dropout - Loss por Epoca', fontsize=12, fontweight='bold')
ax4.set_xlabel('Epoca')
ax4.set_ylabel('Loss')
ax4.legend()
ax4.grid(True, alpha=0.3)

ax5 = fig.add_subplot(2, 3, 5)
ax5.plot(history_dropout['train_acc'], label='Entrenamiento', linewidth=2)
ax5.plot(history_dropout['val_acc'], label='Validacion', linewidth=2)
ax5.set_title('Modelo Dropout - Accuracy por Epoca', fontsize=12, fontweight='bold')
ax5.set_xlabel('Epoca')
ax5.set_ylabel('Accuracy')
ax5.legend()
ax5.grid(True, alpha=0.3)

ax6 = fig.add_subplot(2, 3, 6)
cm_dropout = confusion_matrix(y_true, y_pred_dropout)
sns.heatmap(cm_dropout, annot=True, fmt='d', cmap='Greens', ax=ax6,
            xticklabels=[cat[:8] for cat in target_names],
            yticklabels=[cat[:8] for cat in target_names])
ax6.set_title('Modelo Dropout - Matriz de Confusion', fontsize=12, fontweight='bold')
ax6.set_xlabel('Prediccion')
ax6.set_ylabel('Real')

plt.tight_layout()
plt.savefig('resultados_comparacion.png', dpi=150, bbox_inches='tight')
print("Grafica guardada como 'resultados_comparacion.png'")
plt.show()


# Grafica comparativa
fig2, axes = plt.subplots(2, 2, figsize=(14, 10))

axes[0, 0].plot(history_base['train_loss'], 'b-', label='Base - Train', linewidth=2)
axes[0, 0].plot(history_base['val_loss'], 'b--', label='Base - Val', linewidth=2)
axes[0, 0].plot(history_dropout['train_loss'], 'g-', label='Dropout - Train', linewidth=2)
axes[0, 0].plot(history_dropout['val_loss'], 'g--', label='Dropout - Val', linewidth=2)
axes[0, 0].set_title('Comparacion de Loss', fontsize=12, fontweight='bold')
axes[0, 0].set_xlabel('Epoca')
axes[0, 0].set_ylabel('Loss')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

axes[0, 1].plot(history_base['train_acc'], 'b-', label='Base - Train', linewidth=2)
axes[0, 1].plot(history_base['val_acc'], 'b--', label='Base - Val', linewidth=2)
axes[0, 1].plot(history_dropout['train_acc'], 'g-', label='Dropout - Train', linewidth=2)
axes[0, 1].plot(history_dropout['val_acc'], 'g--', label='Dropout - Val', linewidth=2)
axes[0, 1].set_title('Comparacion de Accuracy', fontsize=12, fontweight='bold')
axes[0, 1].set_xlabel('Epoca')
axes[0, 1].set_ylabel('Accuracy')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

gap_loss_base = np.array(history_base['val_loss']) - np.array(history_base['train_loss'])
gap_loss_dropout = np.array(history_dropout['val_loss']) - np.array(history_dropout['train_loss'])
axes[1, 0].plot(gap_loss_base, 'b-', label='Modelo Base', linewidth=2)
axes[1, 0].plot(gap_loss_dropout, 'g-', label='Modelo Dropout', linewidth=2)
axes[1, 0].axhline(y=0, color='r', linestyle='--', alpha=0.5)
axes[1, 0].set_title('Brecha Val-Train Loss (Indicador de Sobreajuste)', fontsize=12, fontweight='bold')
axes[1, 0].set_xlabel('Epoca')
axes[1, 0].set_ylabel('Val Loss - Train Loss')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

metrics_names = ['Accuracy', 'F1-Score', 'Precision', 'Recall']
base_metrics = [acc_base, f1_base, precision_base, recall_base]
dropout_metrics = [acc_dropout, f1_dropout, precision_dropout, recall_dropout]

x = np.arange(len(metrics_names))
width = 0.35

bars1 = axes[1, 1].bar(x - width/2, base_metrics, width, label='Modelo Base', color='steelblue')
bars2 = axes[1, 1].bar(x + width/2, dropout_metrics, width, label='Modelo Dropout', color='seagreen')
axes[1, 1].set_ylabel('Valor')
axes[1, 1].set_title('Comparacion de Metricas en Test', fontsize=12, fontweight='bold')
axes[1, 1].set_xticks(x)
axes[1, 1].set_xticklabels(metrics_names)
axes[1, 1].legend()
axes[1, 1].set_ylim([0, 1])
axes[1, 1].grid(True, alpha=0.3, axis='y')

for bar in bars1:
    height = bar.get_height()
    axes[1, 1].annotate(f'{height:.3f}', xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9)
for bar in bars2:
    height = bar.get_height()
    axes[1, 1].annotate(f'{height:.3f}', xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('comparacion_modelos.png', dpi=150, bbox_inches='tight')
print("Grafica guardada como 'comparacion_modelos.png'")
plt.show()


# =============================================================================
# ANALISIS DE SOBREAJUSTE
# =============================================================================
print("\n" + "-" * 60)
print("ANALISIS DE SOBREAJUSTE:")
print("-" * 60)

final_train_acc_base = history_base['train_acc'][-1]
final_val_acc_base = history_base['val_acc'][-1]
gap_base = final_train_acc_base - final_val_acc_base

final_train_acc_dropout = history_dropout['train_acc'][-1]
final_val_acc_dropout = history_dropout['val_acc'][-1]
gap_dropout = final_train_acc_dropout - final_val_acc_dropout

print(f"\nModelo Base:")
print(f"  - Accuracy Entrenamiento (final): {final_train_acc_base:.4f}")
print(f"  - Accuracy Validacion (final): {final_val_acc_base:.4f}")
print(f"  - Brecha (Train - Val): {gap_base:.4f}")

print(f"\nModelo con Dropout:")
print(f"  - Accuracy Entrenamiento (final): {final_train_acc_dropout:.4f}")
print(f"  - Accuracy Validacion (final): {final_val_acc_dropout:.4f}")
print(f"  - Brecha (Train - Val): {gap_dropout:.4f}")

if gap_dropout < gap_base:
    print(f"\n[OK] El modelo con Dropout muestra MENOR sobreajuste (brecha reducida en {gap_base-gap_dropout:.4f})")
else:
    print(f"\n[!] El modelo base muestra menor brecha en este caso particular")

print("\n" + "=" * 80)
print("FIN DEL ANALISIS")
print("=" * 80)

# Guardar modelos
torch.save(model_base.state_dict(), 'modelo_cnn_base.pth')
torch.save(model_dropout.state_dict(), 'modelo_cnn_dropout.pth')
print("\nModelos guardados como 'modelo_cnn_base.pth' y 'modelo_cnn_dropout.pth'")
