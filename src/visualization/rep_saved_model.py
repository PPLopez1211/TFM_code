import pickle
import joblib
import numpy as np
from pathlib import Path
from src.visualization.rep_ramdon import rep_random
from src.visualization.rep_best_worst import rep_best_worst
from src.config.paths import models_SVR
from src.config.paths import models_GRU
from src.config.paths import models_LSTM




# ---------- CARGA DE DATOS DEL MODELO ----------
# Mejor SVR:
# 'Estudio_Delay' / '11_EVmodel_SVR_D80_N20000_R2-189.pkl'
# Mejor GRU:
# 'Estudio_W' / '9_EVmodel_GRU_W70_N232322_R2-662.pkl'
# '1_EVmodel_GRU_W70_N232322_R2-007.pkl'
# Mejor LSTM:
# 'Estudio_W' / '10_EVmodel_LSTM_W80_N232322_R2-861.pkl'
# '1_EVmodel_LSTM_W80_N232322_R20215.pkl'

data_filename = Path(models_LSTM) / '1_EVmodel_LSTM_W80_N232322_R20215.pkl'
with open(data_filename, 'rb') as f:
    data = pickle.load(f)

EV_model = data['EV_model']
heating_signals   = data['heating_signals']
densities         = data['densities']
references        = data['references']
print(f"Datos cargados correctamente desde '{data_filename}'")

# model = joblib.load(models_SVR / 'Estudio_Delay' / '1_model_SVR_D80_N20000_R2-189.pkl')
# print('Mejores hiperparámetros:', model.get_params())




# ---------- IMPRIMIR RESULTADOS DEL TEST DEL MODELO ----------
# Imprimir resultados
R2_matrix_train = EV_model['R2_matrix_train']
R2_mediana_train = np.median(R2_matrix_train[:,1].astype(float))
R2_matrix_test = EV_model['R2_matrix_test']
R2_mediana_test = np.median(R2_matrix_test[:,1].astype(float))
elapsed = EV_model['training_time']
hours, rem = divmod(elapsed, 3600)
minutes, seconds = divmod(rem, 60)
print(f"Tiempo de entrenamiento: {int(hours):02d}:{int(minutes):02d}:{seconds:05.2f} (hh:mm:ss.ss)")
print('----- R2s globales de training y test: -----')
print('R2_train =', EV_model['R2_train'])
print('R2_test =', EV_model['R2_test'])
print('----- Evaluación por descarga del modelo en los datos de train: -----')
print('R2_mean =', EV_model['R2_mean_train'])
print('R2_std =', EV_model['R2_std_train'])
print(f'R2_mediana_train = {R2_mediana_train}')
print('max_R2 =', EV_model['max_R2_train'])
print('min_R2 =', EV_model['min_R2_train'])
print('----- Evaluación por descarga del modelo en los datos de test: -----')
print('R2_mean =', EV_model['R2_mean_test'])
print('R2_std =', EV_model['R2_std_test'])
print(f'R2_mediana_test = {R2_mediana_test}')
print('max_R2 =', EV_model['max_R2_test'])
print('min_R2 =', EV_model['min_R2_test'])
for grupo, R2_matrix in [('train', EV_model['R2_matrix_train']), ('test', EV_model['R2_matrix_test'])]:
    nshots = R2_matrix[:, 0].astype(int)
    r2vals = R2_matrix[:, 1].astype(float)
    orden = np.argsort(r2vals)

    n_bad = np.sum(r2vals < 0)
    print(f'\nDescargas con R^2 < 0 en el grupo de {grupo}: {n_bad}')

    peores_idx = orden[:10]
    mejores_idx = orden[-10:][::-1]

    print(f'\n----- 10 mejores descargas en {grupo} -----')
    print(f'{"nshot":>0}  {"R^2":>12}')
    for idx in mejores_idx:
        print(f'{int(nshots[idx]):>10}  {r2vals[idx]:>12.4f}')

    print(f'\n----- 10 peores descargas en {grupo} -----')
    print(f'{"nshot":>0}  {"R^2":>12}')
    for idx in peores_idx:
        print(f'{int(nshots[idx]):>10}  {r2vals[idx]:>12.4f}')




# ---------- REPRESENTACIÓN GRÁFICA ----------
#Para visualizar el rendimiento del modelo se pueden hacer gráficos de la densidad real vs la densidad proyectada.
#Se pueden hacer gráficos de dispersión, gráficos de líneas, etc. También se pueden hacer gráficos de los residuos
#(diferencia entre la densidad real y la proyectada) para ver si hay algún patrón en los errores del modelo.
y_train_glob = densities['y_train_glob']
y_test_glob = densities['y_test_glob']
y_train_pred = densities['y_train_pred']
y_test_pred = densities['y_test_pred']
idx_Enc = references['idx_Enc']
idx_Tnc = references['idx_Tnc']
nshots_train = references['nshots_train']
nshots_test = references['nshots_test']

rep_random(heating_signals, y_test_glob, y_test_pred, idx_Tnc, nshots_test, EV_model, 1)
rep_best_worst(heating_signals, y_test_glob, y_test_pred, idx_Tnc, nshots_test, EV_model, 1, 1)