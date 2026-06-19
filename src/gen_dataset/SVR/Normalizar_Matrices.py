import numpy as np


def Normalizar_Matrices(E, T):
    """
    Normaliza por columnas las matrices de entrenamiento (E) y test (T) teniendo en cuenta que 
    para normalizar T se necesitan lo valores máximos y mínimos de cada columna de E.
    
    Parámetros
    - E: np.array, matriz de entrenamiento sin normalizar.
    - T: np.array, matriz de test sin normalizar.
    Retorna
    - En: np.array, matriz de entrenamiento normalizada.
    - Tn: np.array, matriz de test normalizada.
    """

    # Devuelve un vector fila con los valores mínimos de cada columna de E.
    min_E = np.min(E, axis=0)                   
    max_E = np.max(E, axis=0)
    # Normalizamos E (0 a 1). # Resulta que si le restas a una matriz E un vector fila min_E, los valores se restan por columnas.
    # Es decir, el primer elemento de min_E se le resta a toda la primera columna de E y así...
    En = (E - min_E) / (max_E - min_E)          
    # Normalizamos T usando min y max de E
    Tn = (T - min_E) / (max_E - min_E)

    return En, Tn