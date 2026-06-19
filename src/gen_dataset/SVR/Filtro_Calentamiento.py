import os
import numpy as np
from pathlib import Path
from scipy.io import loadmat


def Filtro_Calentamiento(ruta, nshots, umbral, umbral_densidad):
    """
    Filtra los nshots de la carpeta especificada en ruta. Devuelve una lista con los nshots
    de las descargas que cumplen las condiciones especificadas en el filtro.

    Parámetros de entrada:
    - ruta             : str, ruta de la carpeta que contiene los archivos .mat
    - nshots           : list, lista de enteros con los nshots a filtrar
    - umbral           : float, fracción de la media global que debe superar el máximo de cada señal de calentamiento.
    - umbral_densidad  : float, fracción de la media global que debe superar el máximo de densidad electrónica.

    Retorna
    - nshots_filtrados : list, lista de enteros con los nshots que cumplen el criterio de umbral.
    """
    # Convertir a objeto Path para facilitar la manipulación de rutas.
    ruta = Path(ruta)
    # Número total de descargas a analizar.
    N_descargas = len(nshots)

    # Función auxiliar para cargar una señal específica de un archivo .mat dado su nombre de clave.
    def cargar_señal(struct, key):
        s = np.asarray(struct[key][0, 0]).squeeze()
        s = s[:, 1]
        s[np.isnan(s)] = 0
        return s

    # ---------- PRIMERA PASADA: cargar datos y acumular medias ----------
    datos_archivos = []
    medias = {k: 0.0 for k in ['Densidad2_', 'ECH1', 'ECH2', 'GR', 'GR2',
                                 'IACCEL1_', 'IACCEL2_', 'UACCEL1_', 'UACCEL2_']}

    for nshot in nshots:
        try:
            ruta_archivo = ruta / f'res_1ms_{nshot}.mat'
            struct = loadmat(ruta_archivo)['res_struct_1ms']
            señales = {k: cargar_señal(struct, k) for k in medias}

            for k, s in señales.items():
                medias[k] += np.sum(s) / (501 * N_descargas)

            datos_archivos.append({
                'nshot': nshot,
                **{f'{k}_max': np.max(s) for k, s in señales.items()}
            })

        except Exception as e:
            print(f"Error en nshot {nshot}: {e}")

    # ---------- SEGUNDA PASADA: aplicar filtro ----------
    nshots_filtrados = []
    for d in datos_archivos:
        condicion_densidad = d['Densidad2__max'] >= umbral_densidad * medias['Densidad2_']

        condicion_ECH  = (d['ECH1_max']     >= umbral * medias['ECH1']     and
                          d['ECH2_max']     >= umbral * medias['ECH2'])
        condicion_GR   = (d['GR_max']       >= umbral * medias['GR']       and
                          d['GR2_max']      >= umbral * medias['GR2'])
        condicion_NBI1 = (d['IACCEL1__max'] >= umbral * medias['IACCEL1_'] and
                          d['UACCEL1__max'] >= umbral * medias['UACCEL1_'])
        condicion_NBI2 = (d['IACCEL2__max'] >= umbral * medias['IACCEL2_'] and
                          d['UACCEL2__max'] >= umbral * medias['UACCEL2_'])

        condicion_NBI = condicion_NBI1 or condicion_NBI2

        condicion_pasa = condicion_ECH or (condicion_NBI and not condicion_GR)

        if condicion_densidad and condicion_pasa:
            nshots_filtrados.append(d['nshot'])

    return nshots_filtrados