import os
import glob
import pickle
import joblib

def save_model(carpeta, model, EV_model, heating_signals, densities, references, N, model_type, d=None, W=None):
    """
    Guarda el modelo entrenado y un diccionario con la evaluación del modelo.

    Parámetros de entrada:
    - carpeta     : Ruta de la carpeta donde se desea guardar el modelo y los datos.
    - model       : El modelo entrenado que se desea guardar.
    - evaluacion_modelo: Diccionario con las métricas de evaluación del modelo en los datos de entrenamiento y prueba.
    - heating_signals: Señales de calentamiento para las muestras de test.
    - densities   : Densidades reales y predichas del grupo de test.
    - references  : Referencias adicionales del grupo de test.
    - N           : Número de muestras de entrenamiento.
    - model_type  : Tipo de modelo: 'SVR', 'GRU' o 'LSTM'.
    - W           : Tamaño de ventana (solo para GRU y LSTM, None para SVR).
    """

    os.makedirs(carpeta, exist_ok=True)

    R2_mean     = int(round(EV_model['R2_mean_test'] * 1000))
    R2_mean_str = f'{R2_mean:04d}'

    # Construcción del nombre base según modelo
    if model_type == 'SVR':
        base_name = f'model_SVR_D{d}_N{N}_R2{R2_mean_str}'
    elif model_type in ('GRU', 'LSTM'):
        if W is None:
            raise ValueError(f"W es obligatorio para model_type='{model_type}'")
        base_name = f'model_{model_type}_W{W}_N{N}_R2{R2_mean_str}'
    else:
        raise ValueError(f"model_type '{model_type}' no reconocido. Usa 'SVR', 'GRU' o 'LSTM'.")

    # Número de archivo
    existing_files = glob.glob(str(carpeta / f'*_model_{model_type}_*.{"pkl" if model_type == "SVR" else "keras"}'))
    file_number    = len(existing_files) + 1

    # Guardar modelo
    if model_type == 'SVR':
        model_filename = carpeta / f'{file_number}_{base_name}.pkl'
        joblib.dump(model, model_filename)
    else:
        model_filename = carpeta / f'{file_number}_{base_name}.keras'
        model.save(model_filename)

    # Guardar evaluación
    data_to_save = {
        'EV_model': EV_model,
        'heating_signals':   heating_signals,
        'densities':         densities,
        'references':        references
    }
    data_filename = carpeta / f'{file_number}_EV{base_name}.pkl'
    with open(data_filename, 'wb') as f:
        pickle.dump(data_to_save, f)

    print(f"Modelo guardado en '{model_filename}'.")
    print(f"Datos guardados en '{data_filename}'.")