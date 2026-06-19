import numpy as np
import os

def Sampler_GRU(X_train_w, y_train_w, X_test_w, y_test_w, ids_targets_test, n_samples_list, W, carpeta):
    """
    Dados los tensores de entrada completos, esta función samplea esos tensores tomando un número determinado de ventanas
    en el grupo de entrenamieno. Además guarda todos estos subtensores en archivos .npy, con un nombre que incluye el número
    de samples y el tamaño de ventana (W). El test se guarda completo, sin samplear, ya que se usará para evaluar todos los modelos.
    
    Parámetros de entrada:
    X_train_w, X_test_w: tensores (3D) completos de entrenamiento y test (sin samplear).
    y_train_w, y_test_w: tensores (1D)completos densidades objetivo (sin samplear).
    n_samples_list: lista de volúmenes, p.ej. [1000, 5000, 10000, 50000]
    W: tamaño de ventana usado (se incluye en el nombre del archivo)
    carpeta: nombre de la carpeta donde se guardarán los archivos .npy (se crea si no existe).
    """
    # Crear carpeta si no existe.
    os.makedirs(carpeta, exist_ok=True)

    # Test se guarda una sola vez, completo.
    np.save(os.path.join(carpeta, f'X_test_W{W}.npy'), X_test_w)
    np.save(os.path.join(carpeta, f'y_test_W{W}.npy'), y_test_w)
    np.save(os.path.join(carpeta, f'ids_targets_test_W{W}.npy'), ids_targets_test)

    print(f'Test guardado: {X_test_w.shape}')

    # Train: un archivo por volumen de samples (N).
    N_total = len(X_train_w)
    for N in n_samples_list:
        # Solo si queremos tomar menos samples que el total disponible.
        if N > N_total:
            print(f'Aviso: N={N} supera el total disponible ({N_total}), se omite.')
            continue
        idx = np.random.choice(N_total, size=N, replace=False)
        X_sub = X_train_w[idx]
        y_sub = y_train_w[idx]
        np.save(os.path.join(carpeta, f'X_train_W{W}_N{N}.npy'), X_sub)
        np.save(os.path.join(carpeta, f'y_train_W{W}_N{N}.npy'), y_sub)
        print(f'Train N={N} guardado: {X_sub.shape}')