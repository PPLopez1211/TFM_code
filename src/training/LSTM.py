import numpy as np
import time
import tensorflow as tf
from src.evaluation.R2 import R2
from src.config.paths import dataset_SVR
from src.config.paths import dataset_windowed
from src.config.paths import models_LSTM
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, LayerNormalization, Attention
from tensorflow.keras.layers import Input, Attention
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from src.save.save_model import save_model


# ---------- CARGA DEL DATASET ----------
W = 80
N = 'full'
mask_Enc_N = np.load(dataset_SVR / f'mask_Enc_N{N}.npy')
mask_Enc   = np.load(dataset_SVR / f'mask_Enc_Nfull.npy')
mask_Tnc   = np.load(dataset_SVR / f'mask_Tnc_Nfull.npy')
N = np.sum(mask_Enc_N)
nshots_test  = np.load(dataset_SVR / f'nshots_test.npy',  allow_pickle=True)
nshots_train = np.load(dataset_SVR / f'nshots_train.npy', allow_pickle=True)
En = np.load(dataset_SVR / 'En.npy')
Tn = np.load(dataset_SVR / 'Tn.npy')
X_train_glob = np.load(dataset_windowed / f'W{W}/X_train_W{W}.npy')
y_train_glob = np.load(dataset_windowed / f'W{W}/y_train_W{W}.npy')
X_test_glob  = np.load(dataset_windowed / f'W{W}/X_test_W{W}.npy')
y_test_glob  = np.load(dataset_windowed / f'W{W}/y_test_W{W}.npy')
X_train_N    = X_train_glob[mask_Enc_N == 1]
y_train_obj_N = y_train_glob[mask_Enc_N == 1]
X_train      = X_train_glob[mask_Enc == 1]
y_train_obj  = y_train_glob[mask_Enc == 1]
X_test       = X_test_glob[mask_Tnc == 1]
y_test_obj   = y_test_glob[mask_Tnc == 1]
idx_Enc_N = np.where(mask_Enc_N == 1)[0]
idx_Enc   = np.where(mask_Enc == 1)[0]
idx_Tnc   = np.where(mask_Tnc == 1)[0]
print('Datos cargados y máscara aplicada.')




# 1. Inicializas como una lista vacía
weights_list = []
for i in np.arange(len(nshots_train)):
    nshot = nshots_train[i]
    start = i * 501
    end   = start + 501
    indices = np.where((idx_Enc >= start) & (idx_Enc < end))[0]
    # OJO: Asegúrate de que 'idx' esté definido en tu código. 
    # Supongo que quisiste poner np.sum(indices) o una variable externa.
    weights_i = (1 / len(indices)) * np.ones(len(indices))
    # 2. Vas agregando el sub-array a la lista
    weights_list.append(weights_i)
    
# 3. Concatenas todo de una sola vez al terminar el bucle
weights = np.concatenate(weights_list)

# 4. Normalizas
weights = weights / np.mean(weights)



# --------- ENTRENAMIENTO DEL MODELO: LSTM; Long Short-Term Memory ----------
# Número de señales de entrada.
F = X_train.shape[2]
# --- Definir el modelo ---
model = Sequential([
    # Capa LSTM con 64 unidades, input_shape=(W, F) porque cada muestra es una ventana de W pasos y F señales. Se puede prpobar 32 o 128.
    LSTM(128, input_shape=(W, F)),
    # Dropout desactiva aleatoriamente el 20% de las neuronas en cada paso de entrenamiento, para evitar overfitting.
    Dropout(0.2),
    # Capas densas intermedias
    Dense(64, activation='relu'),
    Dropout(0.2),
    Dense(32, activation='relu'),
    # Salida
    Dense(1)
])
# Compilamos el modelo con el optimizador Adam, la función de pérdida MSE (error cuadrático medio) y
# la métrica MAE (error absoluto medio).
model.compile(optimizer='adam', loss='mse', metrics=['mae'])
model.summary()
# --- Callbacks ---
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=15,               # más paciencia para modelos profundos
    restore_best_weights=True
)
reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,                # reduce el lr a la mitad cuando no mejora
    patience=5,                # después de 5 épocas sin mejora
    min_lr=1e-6,
    verbose=1
)
# --- Entrenar ---
tic = time.perf_counter()
history = model.fit(
    X_train_N, y_train_obj_N,
    epochs=200,                # más épocas para modelos profundos
    sample_weight=weights,     # pesos para cada muestra
    batch_size=512,            # batch más grande para mejor estimación del gradiente
    validation_split=0.1,
    callbacks=[early_stop, reduce_lr]
)
toc = time.perf_counter()
elapsed = toc - tic
hours, rem = divmod(elapsed, 3600)
minutes, seconds = divmod(rem, 60)
print(f"Tiempo de entrenamiento: {int(hours):02d}:{int(minutes):02d}:{seconds:05.2f} (hh:mm:ss.ss)")




# ---------- TEST DEL MODELO ----------
# R2 global en los datos de training.
# Proyección de la densidad en los datos de train y test.
y_train_pred = model.predict(X_train).squeeze()
y_test_pred = model.predict(X_test).squeeze()
# R2 global en los datos de training.
R2_train = r2_score(y_train_obj, y_train_pred)
# R2 global en los datos de test.
R2_test  = r2_score(y_test_obj, y_test_pred)
# Evaluación por descarga del modelo en los datos de training,
EV_model_train = R2(y_train_obj, y_train_pred, nshots_train, idx_Enc)
# Evaluación por descarga del modelo en los datos de test,
EV_model_test = R2(y_test_obj, y_test_pred, nshots_test, idx_Tnc)
# Otras métrica de evaluación global del modelo en los datos de training y test.
mae_train = mean_absolute_error(y_train_obj, y_train_pred)
rmse_train = np.sqrt(mean_squared_error(y_train_obj, y_train_pred))
mae_test  = mean_absolute_error(y_test_obj, y_test_pred)
rmse_test = np.sqrt(mean_squared_error(y_test_obj, y_test_pred))
# Imprimir resultados
R2_matrix_train = EV_model_train['R2_matrix']
R2_mediana_train = np.median(R2_matrix_train[:,1].astype(float))
R2_matrix_test = EV_model_test['R2_matrix']
R2_mediana_test = np.median(R2_matrix_test[:,1].astype(float))
print('----- R2s globales de training y test: -----')
print('R2_train =', R2_train)
print('R2_test =', R2_test)
print('----- Evaluación por descarga del modelo en los datos de train: -----')
print('R2_mean =', EV_model_train['R2_mean'])
print('R2_std =', EV_model_train['R2_std'])
print(f'R2_mediana_train = {R2_mediana_train}')
print('max_R2 =', EV_model_train['max_R2'])
print('min_R2 =', EV_model_train['min_R2'])
print('----- Evaluación por descarga del modelo en los datos de test: -----')
print('R2_mean =', EV_model_test['R2_mean'])
print('R2_std =', EV_model_test['R2_std'])
print(f'R2_mediana_test = {R2_mediana_test}')
print('max_R2 =', EV_model_test['max_R2'])
print('min_R2 =', EV_model_test['min_R2'])
for grupo, R2_matrix in [('train', EV_model_train['R2_matrix']), ('test', EV_model_test['R2_matrix'])]:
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




# ---------- GUARDAR MODELO ----------
EV_model = {}
EV_model["R2_train"]        = R2_train
EV_model['R2_matrix_train'] = EV_model_train['R2_matrix']
EV_model['R2_mean_train']   = EV_model_train['R2_mean']
EV_model['R2_std_train']    = EV_model_train['R2_std']
EV_model['max_R2_train']    = EV_model_train['max_R2']
EV_model['min_R2_train']    = EV_model_train['min_R2']
EV_model["mae_train"]       = mae_train
EV_model["rmse_train"]      = rmse_train
EV_model["R2_med_train"] = R2_mediana_train
EV_model["R2_test"]         = R2_test
EV_model['R2_matrix_test']  = EV_model_test['R2_matrix']
EV_model['R2_mean_test']    = EV_model_test['R2_mean']
EV_model['R2_std_test']     = EV_model_test['R2_std']
EV_model['max_R2_test']     = EV_model_test['max_R2']
EV_model['min_R2_test']     = EV_model_test['min_R2']
EV_model["mae_test"]        = mae_test
EV_model["rmse_test"]       = rmse_test
EV_model["R2_med_test"] = R2_mediana_test
EV_model["training_time"]   = elapsed
densities = {
    'y_train_glob':  y_train_glob,
    'y_train_obj':   y_train_obj,
    'y_train_obj_N': y_train_obj_N,
    'y_train_pred':  y_train_pred,
    'y_test_glob':   y_test_glob,
    'y_test_obj':    y_test_obj,
    'y_test_pred':   y_test_pred
}
heating_signals = {
    "ECH1":     Tn[:, 10], "ECH2":     Tn[:, 11],
    "IACCEL1_": Tn[:, 6],  "UACCEL1_": Tn[:, 8],
    "IACCEL2_": Tn[:, 7],  "UACCEL2_": Tn[:, 9]
}
references = {
    'nshots_test':  nshots_test,  'nshots_train': nshots_train,
    'idx_Enc':      idx_Enc,      'idx_Enc_N':    idx_Enc_N,
    'idx_Tnc':      idx_Tnc
}
save_model(models_LSTM, model, EV_model, heating_signals, densities, references, N, model_type='LSTM', d=None, W=W)