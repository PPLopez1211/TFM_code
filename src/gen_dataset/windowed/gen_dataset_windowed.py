import os
import numpy as np
from src.gen_dataset.windowed.Generador_Ventanas import Generador_Ventanas
from src.config.paths import dataset_SVR
from src.config.paths import dataset_windowed


# ---------- CARGA DEL DATASET ORIGINAL ----------
En = np.load(dataset_SVR / 'En.npy')
Tn = np.load(dataset_SVR / 'Tn.npy')
print('Dataset original cargado')


W_values = [1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90]
for W in W_values:
    X_train_w, y_train_w, X_test_w, y_test_w = Generador_Ventanas(En, Tn, W)
    print(f'Tensores de entrenamiento y test generados con ventanas de tamaño W={W}')

    carpeta = str(dataset_windowed / f'W{W}')
    os.makedirs(carpeta, exist_ok=True)

    np.save(os.path.join(carpeta, f'X_train_W{W}.npy'), X_train_w.astype(np.float16))
    np.save(os.path.join(carpeta, f'y_train_W{W}.npy'), y_train_w.astype(np.float16))
    np.save(os.path.join(carpeta, f'X_test_W{W}.npy'),  X_test_w.astype(np.float16))
    np.save(os.path.join(carpeta, f'y_test_W{W}.npy'),  y_test_w.astype(np.float16))

    print(f'Tensores y vectores objetivo completos guardados en {carpeta}')

    # Liberar memoria antes de la siguiente iteración
    del X_train_w, y_train_w, X_test_w, y_test_w