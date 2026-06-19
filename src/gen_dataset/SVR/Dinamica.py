import numpy as np

def Dinamica(En, mask_Enc, mask_Enc_N, Tn, mask_Tnc, Delta_t):
    """
    Añade dinámica a las matrices En y Tn concatenando las señales de entrada
    del instante Delta_t anterior a cada fila.

    Parámetros de entrada:
    - En        : matriz de entrenamiento normalizada (N_train, F)
    - mask_Enc  : máscara booleana de calentamiento sobre En
    - mask_Enc_N: máscara booleana de sampleo sobre En
    - Tn        : matriz de test normalizada (N_test, F)
    - mask_Tnc  : máscara booleana de calentamiento sobre Tn
    - Delta_t   : lista de delays a aplicar

    Parámetros de salida:
    - Enc_N_d_dic : dict {delay: matriz train submuestreada con dinámica}
    - Enc_d_dic   : dict {delay: matriz train calentamiento con dinámica}
    - Tnc_d_dic   : dict {delay: matriz test calentamiento con dinámica}
    """

    def añadir_dinamica(X, delay):
        """Añade el vector de características de Delta_t instantes atrás a cada fila de X."""
        N, F = X.shape
        n_descargas = N // 501

        # Máscara de instantes prohibidos (primeros Delta_t de cada descarga)
        prohibido = np.zeros(N, dtype=bool)
        for j in range(n_descargas):
            prohibido[j * 501 : j * 501 + delay] = True

        # Señales de entrada
        X_in = X[:, :-1]   # (N, F-1)

        # Vector dinámico: señales de Delta_t instantes atrás
        # Para instantes prohibidos → ceros
        X_delayed = np.zeros_like(X_in)
        X_delayed[~prohibido] = X_in[np.where(~prohibido)[0] - delay]

        # Concatenar: [X_delayed | X_completo]
        X_d = np.hstack([X_delayed, X])   # (N, 2F-1)

        return X_d

    Enc_N_d_dic = {}
    Enc_d_dic   = {}
    Tnc_d_dic   = {}

    for delay in Delta_t:
        En_d = añadir_dinamica(En, delay)
        Enc_N_d_dic[delay] = En_d[mask_Enc_N == 1]
        Enc_d_dic[delay]   = En_d[mask_Enc   == 1]

        Tn_d = añadir_dinamica(Tn, delay)
        Tnc_d_dic[delay]   = Tn_d[mask_Tnc   == 1]

    return Enc_N_d_dic, Enc_d_dic, Tnc_d_dic