import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import numpy as np
import matplotlib
matplotlib.use("Agg")  # backend headless: evita el crash de TkAgg en Windows
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import json
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
import yaml
from collections import Counter

# =============================================================================
# Configuracion Inicial
# =============================================================================
# Estructura esperada del dataset (formato ImageFolder de torchvision), en
# UNA SOLA carpeta (no train/test separados):
#   ./Dataset/A/*.jpg
#   ./Dataset/B/*.jpg
#   ...
# 24 clases (se excluyen J y Z, que requieren movimiento y no se pueden
# representar en una imagen estática). El split train/val se hace de forma
# ESTRATIFICADA dentro de load_datasets(), y el dataset está DESBALANCEADO
# (número distinto de imágenes por letra), por lo que se usan pesos de
# clase en la función de pérdida.
DATASET_DIR = "./Dataset"
MODEL_SAVE_DIR = "./models"
CHECKPOINT_PATH = os.path.join(MODEL_SAVE_DIR, "checkpoint_final.pth")
IMG_SIZE = (180, 180)
SEED = 123
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Número de procesos para cargar/aumentar imágenes en paralelo mientras la
# GPU entrena. Con num_workers=0 todo el trabajo de CPU (resize, rotación,
# color jitter, etc.) se hace en un solo hilo y de forma bloqueante antes de
# cada paso de la GPU: eso es lo que probablemente causaba los ~19 min/época.
# Regla usada: núcleos físicos - 2 (se deja margen para el proceso principal,
# el sistema operativo y la coordinación de la GPU), con un techo de 8 para
# no generar overhead de más procesos de los que realmente ayudan.
NUM_WORKERS = min(8, max((os.cpu_count() or 2) - 2, 1))
PIN_MEMORY = torch.cuda.is_available()

# Normalización ImageNet: debe coincidir EXACTAMENTE con la que usa
# Reconocimiento.py al predecir, o el modelo recibe píxeles en una escala
# distinta a la que aprendió.
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]


# =============================================================================
# Modelo CNN
# =============================================================================
class CNNModel(nn.Module):
    def __init__(self, num_classes, channels_1=64, channels_2=128, channels_3=256,
                 fc_hidden=512, dropout_rates=[0.2, 0.3, 0.4, 0.5, 0.3],
                 bn_momentum=0.1, kernel_size=3):
        super(CNNModel, self).__init__()

        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, channels_1, kernel_size=kernel_size, padding=1),
            nn.BatchNorm2d(channels_1, momentum=bn_momentum),
            nn.ReLU(),
            nn.Conv2d(channels_1, channels_1, kernel_size=kernel_size, padding=1),
            nn.BatchNorm2d(channels_1, momentum=bn_momentum),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(dropout_rates[0]),

            nn.Conv2d(channels_1, channels_2, kernel_size=kernel_size, padding=1),
            nn.BatchNorm2d(channels_2, momentum=bn_momentum),
            nn.ReLU(),
            nn.Conv2d(channels_2, channels_2, kernel_size=kernel_size, padding=1),
            nn.BatchNorm2d(channels_2, momentum=bn_momentum),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(dropout_rates[1]),

            nn.Conv2d(channels_2, channels_3, kernel_size=kernel_size, padding=1),
            nn.BatchNorm2d(channels_3, momentum=bn_momentum),
            nn.ReLU(),
            nn.Conv2d(channels_3, channels_3, kernel_size=kernel_size, padding=1),
            nn.BatchNorm2d(channels_3, momentum=bn_momentum),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(dropout_rates[2]),
        )

        with torch.no_grad():
            dummy_input = torch.zeros(1, 3, *IMG_SIZE)
            dummy_output = self.conv_layers(dummy_input)
            flatten_dim = dummy_output.view(1, -1).shape[1]

        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flatten_dim, fc_hidden),
            nn.ReLU(),
            nn.Dropout(dropout_rates[3]),
            nn.Linear(fc_hidden, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rates[4]),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x


# =============================================================================
# Preparacion de los datos
# =============================================================================
def load_datasets(batch_size, augmentation_params, val_split=0.2):
    """Carga y prepara los datasets con augmentation dinámico, usando un
    split estratificado (misma proporción de cada letra en train y val)."""

    train_transform = transforms.Compose([
        transforms.Resize(IMG_SIZE),
        transforms.RandomHorizontalFlip(p=augmentation_params['flip_h']),
        transforms.RandomRotation(int(augmentation_params['rotation'])),
        transforms.RandomResizedCrop(IMG_SIZE, scale=(augmentation_params['crop_scale_min'],
                                                      augmentation_params['crop_scale_max'])),
        transforms.ColorJitter(brightness=augmentation_params['brightness'],
                              contrast=augmentation_params['contrast'],
                              saturation=augmentation_params['saturation'],
                              hue=augmentation_params['hue']),
        transforms.ToTensor(),
        transforms.Normalize(mean=NORM_MEAN, std=NORM_STD),
    ])

    val_transform = transforms.Compose([
        transforms.Resize(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=NORM_MEAN, std=NORM_STD),
    ])

    if not os.path.exists(DATASET_DIR):
        raise FileNotFoundError(f"Dataset no encontrado en {DATASET_DIR}")

    base_dataset = datasets.ImageFolder(DATASET_DIR)
    class_names = base_dataset.classes
    num_classes = len(class_names)

    targets = [label for _, label in base_dataset.samples]
    all_indices = list(range(len(base_dataset)))

    train_indices, val_indices = train_test_split(
        all_indices,
        test_size=val_split,
        stratify=targets,
        random_state=SEED
    )

    train_dataset = datasets.ImageFolder(DATASET_DIR, transform=train_transform)
    val_dataset = datasets.ImageFolder(DATASET_DIR, transform=val_transform)

    train_dataset = Subset(train_dataset, train_indices)
    val_dataset = Subset(val_dataset, val_indices)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY,
        persistent_workers=NUM_WORKERS > 0,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size,
        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY,
        persistent_workers=NUM_WORKERS > 0,
    )

    # Pesos de clase para compensar el desbalanceo del dataset, calculados
    # SOLO sobre el split de entrenamiento (no sobre val, para no filtrar
    # información) y usados luego en CrossEntropyLoss.
    train_targets = [targets[i] for i in train_indices]
    class_counts = np.array([train_targets.count(i) for i in range(num_classes)])
    class_weights = class_counts.sum() / (num_classes * np.maximum(class_counts, 1))
    class_weights = torch.tensor(class_weights, dtype=torch.float32)

    return train_loader, val_loader, class_names, num_classes, class_weights


def print_class_distribution(dataset_dir, class_names):
    """Imprime cuántas imágenes hay por letra, para verificar el dataset."""
    base_dataset = datasets.ImageFolder(dataset_dir)
    counts = Counter([label for _, label in base_dataset.samples])
    print("\nDistribución de imágenes por letra:")
    for idx, name in enumerate(class_names):
        print(f"  {name}: {counts.get(idx, 0)} imágenes")
    print(f"  Total: {sum(counts.values())} imágenes | {len(class_names)} clases\n")


# =============================================================================
# Funcion Optuna
# =============================================================================
def objective(trial, num_classes, epochs=30):
    """Función objetivo para optimización bayesiana con 30+ hiperparámetros."""

    hyperparams = {
        'learning_rate': trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True),
        'weight_decay': trial.suggest_float('weight_decay', 1e-5, 1e-3, log=True),
        'optimizer': trial.suggest_categorical('optimizer', ['Adam', 'SGD', 'AdamW']),
        'momentum': trial.suggest_float('momentum', 0.7, 0.99),
        'beta1': trial.suggest_float('beta1', 0.8, 0.99),
        'beta2': trial.suggest_float('beta2', 0.99, 0.999),
        'epsilon': trial.suggest_float('epsilon', 1e-8, 1e-6, log=True),

        'lr_scheduler_factor': trial.suggest_float('lr_scheduler_factor', 0.3, 0.8),
        'lr_scheduler_patience': trial.suggest_int('lr_scheduler_patience', 2, 10),

        'batch_size': trial.suggest_categorical('batch_size', [8, 16, 32, 64]),
        'channels_1': trial.suggest_categorical('channels_1', [32, 64, 128]),
        'channels_2': trial.suggest_categorical('channels_2', [64, 128, 256]),
        'channels_3': trial.suggest_categorical('channels_3', [128, 256, 512]),
        'fc_hidden': trial.suggest_categorical('fc_hidden', [256, 512, 1024]),
        'bn_momentum': trial.suggest_float('bn_momentum', 0.01, 0.3),
        'kernel_size': trial.suggest_categorical('kernel_size', [3, 5]),

        'dropout_1': trial.suggest_float('dropout_1', 0.1, 0.4),
        'dropout_2': trial.suggest_float('dropout_2', 0.1, 0.5),
        'dropout_3': trial.suggest_float('dropout_3', 0.2, 0.6),
        'dropout_4': trial.suggest_float('dropout_4', 0.3, 0.7),
        'dropout_5': trial.suggest_float('dropout_5', 0.1, 0.5),

        'flip_h': trial.suggest_float('flip_h', 0.0, 0.7),
        'rotation': trial.suggest_int('rotation', 5, 45),
        'crop_scale_min': trial.suggest_float('crop_scale_min', 0.7, 0.95),
        'crop_scale_max': trial.suggest_float('crop_scale_max', 0.95, 1.0),
        'brightness': trial.suggest_float('brightness', 0.0, 0.3),
        'contrast': trial.suggest_float('contrast', 0.0, 0.4),
        'saturation': trial.suggest_float('saturation', 0.0, 0.3),
        'hue': trial.suggest_float('hue', 0.0, 0.1),

        'label_smoothing': trial.suggest_float('label_smoothing', 0.0, 0.2),
        'gradient_clip': trial.suggest_float('gradient_clip', 0.5, 2.0),
    }

    try:
        augmentation_params = {
            'flip_h': hyperparams['flip_h'],
            'rotation': hyperparams['rotation'],
            'crop_scale_min': hyperparams['crop_scale_min'],
            'crop_scale_max': hyperparams['crop_scale_max'],
            'brightness': hyperparams['brightness'],
            'contrast': hyperparams['contrast'],
            'saturation': hyperparams['saturation'],
            'hue': hyperparams['hue'],
        }

        train_loader, val_loader, _, _, class_weights = load_datasets(
            hyperparams['batch_size'], augmentation_params
        )
        class_weights = class_weights.to(DEVICE)

        dropout_rates = [
            hyperparams['dropout_1'], hyperparams['dropout_2'], hyperparams['dropout_3'],
            hyperparams['dropout_4'], hyperparams['dropout_5'],
        ]

        model = CNNModel(
            num_classes,
            channels_1=hyperparams['channels_1'],
            channels_2=hyperparams['channels_2'],
            channels_3=hyperparams['channels_3'],
            fc_hidden=hyperparams['fc_hidden'],
            dropout_rates=dropout_rates,
            bn_momentum=hyperparams['bn_momentum'],
            kernel_size=hyperparams['kernel_size']
        ).to(DEVICE)

        if hyperparams['optimizer'] == 'Adam':
            optimizer = optim.Adam(model.parameters(), lr=hyperparams['learning_rate'],
                                    weight_decay=hyperparams['weight_decay'],
                                    betas=(hyperparams['beta1'], hyperparams['beta2']),
                                    eps=hyperparams['epsilon'])
        elif hyperparams['optimizer'] == 'AdamW':
            optimizer = optim.AdamW(model.parameters(), lr=hyperparams['learning_rate'],
                                     weight_decay=hyperparams['weight_decay'],
                                     betas=(hyperparams['beta1'], hyperparams['beta2']),
                                     eps=hyperparams['epsilon'])
        else:
            optimizer = optim.SGD(model.parameters(), lr=hyperparams['learning_rate'],
                                   weight_decay=hyperparams['weight_decay'],
                                   momentum=hyperparams['momentum'])

        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=hyperparams['label_smoothing'])
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min',
            factor=hyperparams['lr_scheduler_factor'],
            patience=hyperparams['lr_scheduler_patience']
        )

        best_val_acc = 0.0
        patience_counter = 0

        for epoch in range(epochs):
            model.train()
            for images, labels in train_loader:
                images, labels = images.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), hyperparams['gradient_clip'])
                optimizer.step()

            model.eval()
            val_loss = 0
            val_correct = 0
            total = 0

            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    val_loss += loss.item()
                    _, predicted = torch.max(outputs.data, 1)
                    total += labels.size(0)
                    val_correct += (predicted == labels).sum().item()

            val_accuracy = val_correct / total
            val_loss /= len(val_loader)
            scheduler.step(val_loss)

            # IMPORTANTE: optuna.TrialPruned hereda de Exception, así que se
            # captura ANTES del except genérico de abajo. Si no se relanza
            # aquí, el pruning nunca ocurre de verdad: el trial se trata
            # como un error y se le asigna 0.0 en vez de cortarse limpio.
            trial.report(val_accuracy, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

            if val_accuracy > best_val_acc:
                best_val_acc = val_accuracy
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= 5:
                    break

        return best_val_acc

    except optuna.TrialPruned:
        # Se relanza sin pasar por el except genérico, para que Optuna
        # maneje el pruning correctamente (no se cuenta como error).
        raise
    except Exception as e:
        print(f"Error en trial {trial.number}: {str(e)}")
        return 0.0


# =============================================================================
# Optimizacion Bayesiana
# =============================================================================
def optimize_hyperparameters(num_classes, n_trials=5, epochs_per_trial=5):
    study = optuna.create_study(
        study_name='cnn_optimization',
        direction='maximize',
        sampler=TPESampler(seed=SEED),
        pruner=MedianPruner(n_startup_trials=3, n_warmup_steps=5)
    )

    print("=" * 80)
    print("OPTIMIZACIÓN BAYESIANA PARA LOS HIPERPARÁMETROS")
    print("=" * 80)
    print(f"Trials: {n_trials} | Épocas/Trial: {epochs_per_trial}")
    print(f"Total de épocas: {n_trials * epochs_per_trial}")
    print("=" * 80 + "\n")

    study.optimize(
        lambda trial: objective(trial, num_classes, epochs_per_trial),
        n_trials=n_trials,
        show_progress_bar=True,
        n_jobs=1
    )
    return study


# =============================================================================
# Analisis de Resultados
# =============================================================================
def print_results(study):
    print("\n" + "=" * 80)
    print("RESULTADOS FINALES")
    print("=" * 80)
    print(f"\nMejor Accuracy: {study.best_value:.4f}")
    print(f"Trial ganador: #{study.best_trial.number}")

    print("\n" + "─" * 80)
    print("MEJORES HIPERPARÁMETROS")
    print("─" * 80)

    categories = {
        'Optimizador': ['optimizer', 'learning_rate', 'weight_decay', 'momentum', 'beta1', 'beta2', 'epsilon'],
        'Scheduler': ['lr_scheduler_factor', 'lr_scheduler_patience'],
        'Arquitectura': ['channels_1', 'channels_2', 'channels_3', 'fc_hidden', 'bn_momentum', 'kernel_size', 'batch_size'],
        'Dropout': ['dropout_1', 'dropout_2', 'dropout_3', 'dropout_4', 'dropout_5'],
        'Data Augmentation': ['flip_h', 'rotation', 'crop_scale_min', 'crop_scale_max',
                             'brightness', 'contrast', 'saturation', 'hue'],
        'Regularización': ['label_smoothing', 'gradient_clip']
    }

    for category, params in categories.items():
        print(f"\n{category}:")
        for param in params:
            if param in study.best_params:
                value = study.best_params[param]
                if isinstance(value, float):
                    print(f"  {param:25s}: {value:.6f}")
                else:
                    print(f"  {param:25s}: {value}")

    print("\n" + "─" * 80)
    print("HIPERPARÁMETROS MÁS IMPORTANTES")
    print("─" * 80)
    try:
        importance = optuna.importance.get_param_importances(study)
        for i, (param, imp) in enumerate(sorted(importance.items(), key=lambda x: x[1], reverse=True)[:15], 1):
            print(f"{i:2d}. {param:25s}: {imp:.4f}")
    except Exception:
        print("No se pudo calcular importancia")


def save_best_params(study, output_path='best_hyperparameters.yaml'):
    with open(output_path, 'w') as f:
        yaml.dump(study.best_params, f, default_flow_style=False)
    print(f"\n✓ Hiperparámetros guardados en: {output_path}")


# =============================================================================
# Entrenamiento Final (con checkpoint reanudable)
# =============================================================================
def train_final_model(class_names, num_classes, best_params, epochs=15):

    print("\n" + "=" * 80)
    print("ENTRENAMIENTO FINAL CON HIPERPARÁMETROS OPTIMIZADOS")
    print("=" * 80)

    augmentation_params = {
        'flip_h': best_params['flip_h'],
        'rotation': best_params['rotation'],
        'crop_scale_min': best_params['crop_scale_min'],
        'crop_scale_max': best_params['crop_scale_max'],
        'brightness': best_params['brightness'],
        'contrast': best_params['contrast'],
        'saturation': best_params['saturation'],
        'hue': best_params['hue'],
    }

    train_loader, val_loader, class_names, num_classes, class_weights = load_datasets(
        best_params['batch_size'], augmentation_params
    )
    class_weights = class_weights.to(DEVICE)

    dropout_rates = [
        best_params['dropout_1'], best_params['dropout_2'], best_params['dropout_3'],
        best_params['dropout_4'], best_params['dropout_5'],
    ]

    model = CNNModel(
        num_classes,
        channels_1=best_params['channels_1'],
        channels_2=best_params['channels_2'],
        channels_3=best_params['channels_3'],
        fc_hidden=best_params['fc_hidden'],
        dropout_rates=dropout_rates,
        bn_momentum=best_params['bn_momentum'],
        kernel_size=best_params['kernel_size']
    ).to(DEVICE)

    if best_params['optimizer'] == 'Adam':
        optimizer = optim.Adam(model.parameters(), lr=best_params['learning_rate'],
                                weight_decay=best_params['weight_decay'],
                                betas=(best_params['beta1'], best_params['beta2']),
                                eps=best_params['epsilon'])
    elif best_params['optimizer'] == 'AdamW':
        optimizer = optim.AdamW(model.parameters(), lr=best_params['learning_rate'],
                                 weight_decay=best_params['weight_decay'],
                                 betas=(best_params['beta1'], best_params['beta2']),
                                 eps=best_params['epsilon'])
    else:  # SGD
        optimizer = optim.SGD(model.parameters(), lr=best_params['learning_rate'],
                               weight_decay=best_params['weight_decay'],
                               momentum=best_params['momentum'])

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=best_params['label_smoothing'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min',
        factor=best_params['lr_scheduler_factor'],
        patience=best_params['lr_scheduler_patience']
    )

    best_val_loss = float('inf')
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    patience_counter = 0
    start_epoch = 0
    EARLY_STOP_PATIENCE = 5  # dataset pequeño -> alto riesgo de sobreajuste en 100 épocas

    # ---- Reanudar desde checkpoint si existe (ej. si el proceso se cortó) ----
    if os.path.exists(CHECKPOINT_PATH):
        print(f"\n↻ Checkpoint encontrado en {CHECKPOINT_PATH}, reanudando entrenamiento...")
        ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
        model.load_state_dict(ckpt['model_state'])
        optimizer.load_state_dict(ckpt['optimizer_state'])
        scheduler.load_state_dict(ckpt['scheduler_state'])
        best_val_loss = ckpt['best_val_loss']
        history = ckpt['history']
        patience_counter = ckpt['patience_counter']
        start_epoch = ckpt['epoch'] + 1
        print(f"  Reanudando desde la época {start_epoch + 1} "
              f"(mejor val_loss guardado: {best_val_loss:.4f})\n")

    for epoch in range(start_epoch, epochs):
        model.train()
        train_loss = 0
        train_correct = 0

        loop = tqdm(train_loader, desc=f"Época {epoch+1}/{epochs}", leave=False)
        for images, labels in loop:
            images, labels = images.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), best_params['gradient_clip'])
            optimizer.step()

            train_loss += loss.item()
            train_correct += (outputs.argmax(1) == labels).sum().item()
            loop.set_postfix(loss=loss.item())

        train_acc = train_correct / len(train_loader.dataset)
        train_loss /= len(train_loader)
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)

        model.eval()
        val_loss = 0
        val_correct = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                val_correct += (outputs.argmax(1) == labels).sum().item()

        val_acc = val_correct / len(val_loader.dataset)
        val_loss /= len(val_loader)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        print(f"Época {epoch+1}/{epochs} | Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(MODEL_SAVE_DIR, "best_model.pth"))
            print(f"[✓] Modelo mejorado guardado")
        else:
            patience_counter += 1

        scheduler.step(val_loss)

        # ---- Checkpoint de la época actual (permite reanudar si se corta) ----
        torch.save({
            'epoch': epoch,
            'model_state': model.state_dict(),
            'optimizer_state': optimizer.state_dict(),
            'scheduler_state': scheduler.state_dict(),
            'best_val_loss': best_val_loss,
            'patience_counter': patience_counter,
            'history': history,
        }, CHECKPOINT_PATH)

        if patience_counter >= EARLY_STOP_PATIENCE:
            print(f"[!] Early stopping en época {epoch+1} (sin mejora en {EARLY_STOP_PATIENCE} épocas)")
            break

    # Cargamos los pesos del mejor checkpoint (menor val_loss), no los de la
    # última época, para evaluar y guardar el mejor modelo real.
    model.load_state_dict(torch.load(os.path.join(MODEL_SAVE_DIR, "best_model.pth")))
    torch.save(model.state_dict(), os.path.join(MODEL_SAVE_DIR, "modelo_final.pth"))
    with open(os.path.join(MODEL_SAVE_DIR, "history.json"), "w") as f:
        json.dump(history, f)

    # Acopla el entrenamiento con Reconocimiento.py: guarda el orden EXACTO
    # de clases usado para entrenar.
    with open(os.path.join(MODEL_SAVE_DIR, "class_names.json"), "w") as f:
        json.dump(class_names, f, ensure_ascii=False, indent=2)

    # El entrenamiento terminó con éxito (no se cortó a la mitad): ya no
    # hace falta el checkpoint de reanudación.
    if os.path.exists(CHECKPOINT_PATH):
        os.remove(CHECKPOINT_PATH)

    print("Modelo, historial y class_names.json guardados")

    model.eval()
    y_true = []
    y_pred = []

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(DEVICE, non_blocking=True)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            y_pred.extend(preds)
            y_true.extend(labels.numpy())

    print("\n[REPORTE DE CLASIFICACIÓN]")
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.title("Matriz de Confusión - Modelo Final")
    plt.xlabel("Predicción")
    plt.ylabel("Etiqueta Real")
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_SAVE_DIR, "confusion_matrix.png"), dpi=300)
    plt.close()

    plt.figure(figsize=(14, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss', linewidth=2)
    plt.plot(history['val_loss'], label='Val Loss', linewidth=2)
    plt.xlabel('Época')
    plt.ylabel('Loss')
    plt.title('Pérdida durante el entrenamiento')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)

    plt.subplot(1, 2, 2)
    plt.plot(history['train_acc'], label='Train Acc', linewidth=2)
    plt.plot(history['val_acc'], label='Val Acc', linewidth=2)
    plt.xlabel('Época')
    plt.ylabel('Accuracy')
    plt.title('Precisión durante el entrenamiento')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_SAVE_DIR, "training_history.png"), dpi=300)
    plt.close()

    return model


if __name__ == "__main__":
    print(f"Dispositivo: {DEVICE}")
    print(f"CUDA disponible: {torch.cuda.is_available()}")
    print(f"num_workers para DataLoader: {NUM_WORKERS}\n")

    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    print("Cargando dataset...")
    augmentation_params = {
        'flip_h': 0.5, 'rotation': 10,
        'crop_scale_min': 0.9, 'crop_scale_max': 1.0,
        'brightness': 0.1, 'contrast': 0.1, 'saturation': 0.0, 'hue': 0.0,
    }
    train_loader, val_loader, class_names, num_classes, _ = load_datasets(
        batch_size=32, augmentation_params=augmentation_params
    )
    print(f"Clases ({num_classes}): {class_names}")
    print_class_distribution(DATASET_DIR, class_names)
    print(f"Train: {len(train_loader.dataset)} imágenes | Val: {len(val_loader.dataset)} imágenes")
    print("Dataset cargado exitosamente\n")

    study = optimize_hyperparameters(
        num_classes=num_classes,
        n_trials=5,
        epochs_per_trial=5
    )

    print_results(study)
    save_best_params(study)

    final_model = train_final_model(
        class_names=class_names,
        num_classes=num_classes,
        best_params=study.best_params,
        epochs=15
    )

    print("\n" + "=" * 70)
    print("✓ PROCESO COMPLETADO")
    print("=" * 70)