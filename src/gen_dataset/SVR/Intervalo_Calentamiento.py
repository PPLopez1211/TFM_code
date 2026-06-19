import numpy as np

def Intervalo_Calentamiento(En, Tn):
    """
    Esta función recibe la matriz de entrenamiento normalizada, En, y la matriz de test normalizada, Tn, y toma de cada
    descarga solo aquel intervalo donde se esté produciendo calentamiento. Para ello, se analizan las señales de calentamiento
    ECR: ECH1 y ECH2, y las de calentamiento NBI: IACCEL1-, UACCEL1_, IACCEL2_ y UACCEL2_. Se calcula la media de todas las 
    señales para cada descarga y se toma el intervalo que empieza en el instante que alguna de las señales anteriores supera 
    un cierto umbral de su media y termina cuando se produce que todas las señales vuelven a estar por debajo de ese umbral.
    Esto elimina filas de la matriz En y Tn y construye unas nuevas matrices Enc y Tnc.i
   Parámetros de entrada:
    - En: Matriz de entrenamiento normalizada.
    - Tn: Matriz de test normalizada.
    Parámetros de salida:
    - mask_Enc: Vector binario de la misma longitud que el número de filas de En, con 1 en las filas donde hay calentamiento
    y 0 en las demás.
    - mask_Tnc: Vector binario de la misma longitud que el número de filas de Tn, con 1 en las filas donde hay calentamiento
    y 0 en las demás.
    """

    # ---------- CÁLCULO VALORES MEDIOS SEÑALES ----------
    ECH1_En    = En[:, 10];  ECH2_En    = En[:, 11]
    IACCEL1_En = En[:, 6];   UACCEL1_En = En[:, 8]
    IACCEL2_En = En[:, 7];   UACCEL2_En = En[:, 9]

    ECH1_Tn    = Tn[:, 10];  ECH2_Tn    = Tn[:, 11]
    IACCEL1_Tn = Tn[:, 6];   UACCEL1_Tn = Tn[:, 8]
    IACCEL2_Tn = Tn[:, 7];   UACCEL2_Tn = Tn[:, 9]

    ECH1_ave    = np.mean(np.concatenate((ECH1_En,    ECH1_Tn)))
    ECH2_ave    = np.mean(np.concatenate((ECH2_En,    ECH2_Tn)))
    IACCEL1_ave = np.mean(np.concatenate((IACCEL1_En, IACCEL1_Tn)))
    UACCEL1_ave = np.mean(np.concatenate((UACCEL1_En, UACCEL1_Tn)))
    IACCEL2_ave = np.mean(np.concatenate((IACCEL2_En, IACCEL2_Tn)))
    UACCEL2_ave = np.mean(np.concatenate((UACCEL2_En, UACCEL2_Tn)))

    thr_ECH1    = 2.4 * ECH1_ave
    thr_ECH2    = 2.4 * ECH2_ave
    thr_IACCEL1 = 2.4 * IACCEL1_ave
    thr_UACCEL1 = 2.4 * UACCEL1_ave
    thr_IACCEL2 = 2.4 * IACCEL2_ave
    thr_UACCEL2 = 2.4 * UACCEL2_ave

    # IACCEL1 solo cuenta si UACCEL1 también supera el umbral (y viceversa para NBI2)
    # pero UACCEL no entra directamente en la máscara
    NBI1_En = (IACCEL1_En > thr_IACCEL1) & (UACCEL1_En > thr_UACCEL1)
    NBI2_En = (IACCEL2_En > thr_IACCEL2) & (UACCEL2_En > thr_UACCEL2)
    NBI1_Tn = (IACCEL1_Tn > thr_IACCEL1) & (UACCEL1_Tn > thr_UACCEL1)
    NBI2_Tn = (IACCEL2_Tn > thr_IACCEL2) & (UACCEL2_Tn > thr_UACCEL2)

    mask_Enc = (
        (ECH1_En > thr_ECH1) |
        (ECH2_En > thr_ECH2) |
        NBI1_En              |
        NBI2_En
    ).astype(int)

    mask_Tnc = (
        (ECH1_Tn > thr_ECH1) |
        (ECH2_Tn > thr_ECH2) |
        NBI1_Tn              |
        NBI2_Tn
    ).astype(int)

    return mask_Enc, mask_Tnc