import numpy as np


def Sampler_SVR(mask_Enc, N_samples, random_state=None):
    """
    Selecciona aleatoriamente 'N_samples' filas únicas de entre las que
    tienen valor 1 en mask_Enc.

    Parámetros de entrada:
    - mask_Enc: array-like de forma (n_muestras,) con valores 0 y 1
    - N_samples: int, número de unos a seleccionar (sin repetición)
    - random_state: None | int | np.random.Generator — semilla o generador para reproducibilidad

    Parámetros de salida:
    - mask_Enc_N: np.ndarray de forma (n_muestras,) con exactamente N_samples unos, todos ellos en posiciones
    que ya eran 1 en mask_Enc
    """

    mask_Enc = np.asarray(mask_Enc)

    # Índices donde mask_Enc vale 1
    indices_activos = np.where(mask_Enc == 1)[0]
    n_activos = len(indices_activos)

    if not isinstance(N_samples, int) or N_samples < 0:
        raise ValueError("N_samples debe ser un entero no negativo")
    if N_samples > n_activos:
        raise ValueError(f"N_samples ({N_samples}) no puede ser mayor que el número de unos en mask_Enc ({n_activos})")

    if isinstance(random_state, np.random.Generator):
        rng = random_state
    else:
        rng = np.random.default_rng(random_state)

    # Selecciona N_samples índices de entre los activos
    indices_seleccionados = rng.choice(indices_activos, size=N_samples, replace=False)

    # Construye la máscara resultado
    mask_Enc_N = np.zeros_like(mask_Enc)
    mask_Enc_N[indices_seleccionados] = 1

    return mask_Enc_N