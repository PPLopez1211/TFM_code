import numpy as np

def Generador_Ventanas(En, Tn, W):
    """
    Genera ventanas de tamaño W para cada instante de En y Tn.
    El target de cada ventana es la densidad electrónica del último instante de la ventana.

    Casos:
    - Caso 1: Primeros W-1 instantes globales → relleno con ceros por la izquierda.
    - Caso 2: Inicio de descarga → los pasos que caerían en la descarga anterior se rellenan con ceros.
    - Caso 3: Bulk → ventana completa sin relleno.

    Parámetros de entrada:
    - En : (N_train, F) — matriz de entrenamiento completa normalizada
    - Tn : (N_test,  F) — matriz de test completa normalizada
    - W  : int — tamaño de ventana en instantes (ms)

    Retorna:
    - X_train_w     : (N_train, W, F-1)
    - y_train_w     : (N_train,)
    - X_test_w      : (N_test,  W, F-1)
    - y_test_w      : (N_test,)
    """

    def ventanas_grupo(X, W):
        N, F = X.shape
        F_in = F - 1                      # columnas de entrada (sin la densidad)
        y    = X[:, -1]                   # densidad electrónica: última columna
        X_in = X[:, :-1]                  # señales de entrada

        descarga = np.arange(N) // 501    # índice de descarga de cada fila

        Xw = np.zeros((N, W, F_in))       # tensor de salida, inicializado a cero
        yw = y.copy()                     # target: densidad del instante i (último de la ventana)

        for i in range(N):
            for w in range(W):
                # Posición de la fila que ocupa el paso w dentro de la ventana
                # El último paso (w=W-1) es el instante i, el primero (w=0) es i-(W-1)
                fila = i - (W - 1) + w

                if fila < 0:
                    # Caso 1: antes del inicio global → cero (ya inicializado)
                    continue
                if descarga[fila] != descarga[i]:
                    # Caso 2: pertenece a otra descarga → cero (ya inicializado)
                    continue
                # Caso 3: bulk → copia la fila
                Xw[i, w, :] = X_in[fila]

        return Xw, yw

    X_train_w, y_train_w = ventanas_grupo(En, W)
    X_test_w,  y_test_w  = ventanas_grupo(Tn, W)

    return X_train_w, y_train_w, X_test_w, y_test_w