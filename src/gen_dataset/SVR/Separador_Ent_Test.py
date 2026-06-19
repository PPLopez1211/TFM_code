import numpy as np

def Separador_Ent_Test(nshots, porcentaje_train=0.7):
    """
    Separa los nshots en grupos de entrenamiento y test.

    Parámetros de entrada:
    - nshots           : lista de enteros con los nshots que han pasado el filtro de calentamiento.
    - porcentaje_train : fracción de los nshots que irán al grupo de entrenamiento.

    Parámetros de salida:
    - nshots_train : lista de enteros con los nshots del grupo de entrenamiento.
    - nshots_test  : lista de enteros con los nshots del grupo de test.
    """

    n_total  = len(nshots)
    n_train  = int(np.floor(porcentaje_train * n_total))

    idx_train = np.random.choice(n_total, size=n_train, replace=False)
    idx_test  = np.setdiff1d(np.arange(n_total), idx_train)

    nshots_train = [nshots[i] for i in idx_train]
    nshots_test  = [nshots[i] for i in idx_test]

    return nshots_train, nshots_test