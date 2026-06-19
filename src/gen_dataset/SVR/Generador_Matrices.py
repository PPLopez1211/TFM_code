import numpy as np
from pathlib import Path
from scipy.io import loadmat

def Generador_Matrices(nshots_train, nshots_test, ruta):
    """
    Construye las matrices de entrenamiento E y test T a partir de los archivos .mat.

    Parámetros de entrada:
    - nshots_train : lista de enteros con los nshots del grupo de entrenamiento.
    - nshots_test  : lista de enteros con los nshots del grupo de test.
    - ruta         : str o Path, ruta de la carpeta que contiene los archivos .mat.

    Parámetros de salida:
    - E : matriz de entrenamiento (N_train * 501, 26)
    - T : matriz de test          (N_test  * 501, 26)
    """

    ruta = Path(ruta)


    # Función auxiliar para cargar un archivo .mat y extraer las señales relevantes.
    def cargar_descarga(nshot):
        """Carga un archivo .mat y devuelve la matriz de señales (501, 26)."""
        # Cargar el archivo .mat correspondiente al nshot.
        ruta_archivo = ruta / f'res_1ms_{nshot}.mat'
        struct       = loadmat(ruta_archivo)['res_struct_1ms']
        # Función auxiliar para convertir un escalar a un vector columna de 501 filas.
        def escalar_a_vector(key):
            val = np.asarray(struct[key][0, 0]).squeeze()
            if val.size == 0:
                val = 0.0
            elif val.ndim == 0:
                val = val.item()
            else:
                val = val.flat[0]
            if np.isnan(val):
                val = 0.0
            return val * np.ones((501, 1))
        # Función auxiliar para extraer una señal temporal, reemplazando NaN por 0.
        def serie_temporal(key):
            s = np.asarray(struct[key][0, 0]).squeeze()
            s = s[:, 1]
            s[np.isnan(s)] = 0
            return s

        Li_v         = escalar_a_vector('Li')
        B_v          = escalar_a_vector('B')
        mag_conf_C_v = escalar_a_vector('mag_conf_C')
        mag_conf_H_v = escalar_a_vector('mag_conf_H')
        mag_conf_V_v = escalar_a_vector('mag_conf_V')
        input_ECH1_v = escalar_a_vector('input_ECH1')
        input_ECH2_v = escalar_a_vector('input_ECH2')
        input_NBI1_v = escalar_a_vector('input_NBI1')
        input_NBI2_v = escalar_a_vector('input_NBI2')

        OHI      = serie_temporal('OHI')
        IACCEL1_ = serie_temporal('IACCEL1_')
        IACCEL2_ = serie_temporal('IACCEL2_')
        UACCEL1_ = serie_temporal('UACCEL1_')
        UACCEL2_ = serie_temporal('UACCEL2_')

        ECH1 = serie_temporal('ECH1')
        ECH2 = serie_temporal('ECH2')

        ECRH_angles = np.asarray(struct['ECRH_angles'][0, 0]).squeeze()
        if ECRH_angles.size == 0:
            ECRH_angles = np.zeros(4)
        ECRH_angles[np.isnan(ECRH_angles)] = 0
        ECRH_angles_v1 = ECRH_angles[0] * np.ones((501, 1))
        ECRH_angles_v2 = ECRH_angles[1] * np.ones((501, 1))
        ECRH_angles_v3 = ECRH_angles[2] * np.ones((501, 1))
        ECRH_angles_v4 = ECRH_angles[3] * np.ones((501, 1))

        HYDROGEN   = serie_temporal('HYDROGEN')
        DEUTERIUM  = serie_temporal('DEUTERIUM')
        HELIUM     = serie_temporal('HELIUM')
        HELIUM2    = serie_temporal('HELIUM2')
        ACTON275   = serie_temporal('ACTON275')
        Densidad2_ = serie_temporal('Densidad2_')

        señales = [
            Li_v, B_v, mag_conf_C_v, mag_conf_H_v, mag_conf_V_v,
            OHI, IACCEL1_, IACCEL2_, UACCEL1_, UACCEL2_,
            ECH1, ECH2, input_ECH1_v, input_ECH2_v, input_NBI1_v, input_NBI2_v,
            ECRH_angles_v1, ECRH_angles_v2, ECRH_angles_v3, ECRH_angles_v4,
            HYDROGEN, DEUTERIUM, HELIUM, HELIUM2, ACTON275, Densidad2_
        ]

        señales = [np.asarray(s).reshape(-1, 1) for s in señales]
        return np.hstack(señales)

    E = np.vstack([cargar_descarga(n) for n in nshots_train])
    T = np.vstack([cargar_descarga(n) for n in nshots_test])

    return E, T