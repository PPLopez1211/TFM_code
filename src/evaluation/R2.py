def R2(y_obj, y_pred, nshots, idx):
    """
    Calcula el coeficiente de determinación (R^2) entre las densidades reales y las predichas para
    cada descarga por separado.

    Parámetros de entrada:
    - y_obj   : array de densidades reales.
    - y_pred  : array de densidades proyectadas por el modelo.
    - nshots  : lista de enteros con los nshots del grupo de test.
    - idx     : array de índices que indica qué fila de Tn corresponde a cada fila de Tnc.
    """

    import numpy as np

    y_obj  = np.array(y_obj)
    y_pred = np.array(y_pred)
    nshots = np.array(nshots, dtype=int)

    R2_list = []

    for i, nshot in enumerate(nshots):
        start = i * 501
        end   = start + 501
        indices = np.where((idx >= start) & (idx < end))[0]

        y_obj_i  = y_obj[indices]
        y_pred_i = y_pred[indices]

        ss_res = np.sum((y_obj_i - y_pred_i) ** 2)
        ss_tot = np.sum((y_obj_i - np.mean(y_obj_i)) ** 2)
        R2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
        R2_list.append((nshot, R2))

    R2_nshots = np.array([item[0] for item in R2_list], dtype=int)
    R2_values = np.array([item[1] for item in R2_list])
    R2_matrix = np.column_stack((R2_nshots, R2_values))

    R2_mean = np.nanmean(R2_values)
    R2_std  = np.nanstd(R2_values)

    max_R2_index = np.nanargmax(R2_values)
    min_R2_index = np.nanargmin(R2_values)

    return {
        "R2_matrix": R2_matrix,
        "R2_mean":   R2_mean,
        "R2_std":    R2_std,
        "max_R2":    (R2_values[max_R2_index], R2_nshots[max_R2_index]),
        "min_R2":    (R2_values[min_R2_index], R2_nshots[min_R2_index])
    }