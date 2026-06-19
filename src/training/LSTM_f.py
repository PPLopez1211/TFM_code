def LSTM_f(W,N):
    """
    Función para entrenar un modelo LSTM con ventanas de tamaño W y N muestras.
    """

    import numpy as np
    import time
    import tensorflow as tf
    from src.config.paths import dataset_SVR
    from src.config.paths import dataset_windowed
    from src.config.paths import models_LSTM
    from src.evaluation.R2 import R2
    from src.save.save_model import save_model
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    


    # ---------- CARGA DEL DATASET ----------
    # Máscaras de calentamiento y/o sampleo.
    mask_Enc_N = np.load(dataset_SVR / f'mask_Enc_N{N}.npy')            # Calentamiento y sampleo.
    mask_Enc = np.load(dataset_SVR / f'mask_Enc_Nfull.npy')       # Calentamiento.
    mask_Tnc = np.load(dataset_SVR / f'mask_Tnc_Nfull.npy')             # Calentamiento.
    N = np.sum(mask_Enc_N)
    # Vectores con los nshots de las descargas de train y test.
    nshots_test = np.load(dataset_SVR / f'nshots_test.npy', allow_pickle=True)
    nshots_train = np.load(dataset_SVR / f'nshots_train.npy', allow_pickle=True)
    # Matrices de entrenamiento y test.
    En = np.load(dataset_SVR / 'En.npy')
    Tn = np.load( dataset_SVR / "Tn.npy")
    # Cargamos los tensores de entrenamiento y test con ventanas de tamaño W.
    X_train_glob = np.load(dataset_windowed / f'W{W}/X_train_W{W}.npy')
    y_train_glob = np.load(dataset_windowed / f'W{W}/y_train_W{W}.npy')
    X_test_glob = np.load(dataset_windowed / f'W{W}/X_test_W{W}.npy')
    y_test_glob = np.load(dataset_windowed / f'W{W}/y_test_W{W}.npy')
    # Aplicamos las máscaras.
    X_train_N = X_train_glob[mask_Enc_N == 1]
    y_train_obj_N = y_train_glob[mask_Enc_N == 1]
    X_train = X_train_glob[mask_Enc == 1]
    y_train_obj = y_train_glob[mask_Enc == 1]
    X_test = X_test_glob[mask_Tnc == 1]
    y_test_obj = y_test_glob[mask_Tnc == 1]
    # Indices de las muestras escogidas respecto a En y Tn.
    idx_Enc_N = np.where(mask_Enc_N == 1)[0]
    idx_Enc = np.where(mask_Enc == 1)[0]
    idx_Tnc = np.where(mask_Tnc == 1)[0]
    print('Datos cargados y máscara aplicada.')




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
    model.compile(optimizer='adam', loss=tf.keras.losses.Huber(delta=1.0), metrics=['mae'])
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





    # ---------- GUARDAR MODELO ----------
    # Guardamos otros parámetros de evaluación en el diccionario.
    EV_model = {}
    EV_model["R2_train"] = R2_train
    EV_model['R2_matrix_train'] = EV_model_train['R2_matrix']
    EV_model['R2_mean_train'] = EV_model_train['R2_mean']
    EV_model['R2_std_train'] = EV_model_train['R2_std']
    EV_model['max_R2_train'] = EV_model_train['max_R2']
    EV_model['min_R2_train'] = EV_model_train['min_R2']
    EV_model["mae_test"] = mae_train
    EV_model["rmse_test"] = rmse_train
    EV_model["R2_med_train"] = R2_mediana_train
    EV_model["R2_test"] = R2_test
    EV_model['R2_matrix_test'] = EV_model_test['R2_matrix']
    EV_model['R2_mean_test'] = EV_model_test['R2_mean']
    EV_model['R2_std_test'] = EV_model_test['R2_std']
    EV_model['max_R2_test'] = EV_model_test['max_R2']
    EV_model['min_R2_test'] = EV_model_test['min_R2']
    EV_model["mae_test"] = mae_test
    EV_model["rmse_test"] = rmse_test
    EV_model["R2_med_test"] = R2_mediana_test
    EV_model["training_time"] = elapsed
    # Guardamos las densidades en otro diccionario.
    densities = {
        'y_train_glob': y_train_glob,       # Densidad global de train (En).
        'y_train_obj': y_train_obj,         # Densidad objetivo de train (Calentamiento).
        'y_train_obj_N': y_train_obj_N,     # Densidad objetivo de train (Calentamiento y sampleo).
        'y_train_pred': y_train_pred,       # Densidad proyectada de train (Calentamiento).
        'y_test_glob': y_test_glob,         # Densidad global de test (Tn).
        'y_test_obj': y_test_obj,           # Densidad objetivo de test (Calentamiento).
        'y_test_pred': y_test_pred          # Densidad proyectada de test (Calentamiento).
    }
    # Guardamos las señales de calentamiento en otro diccionario.
    heating_signals = {
        "ECH1": Tn[:,10],
        "ECH2": Tn[:,11],
        "IACCEL1_": Tn[:,6],
        "UACCEL1_": Tn[:,8],
        "IACCEL2_": Tn[:,7],
        "UACCEL2_": Tn[:,9]
    }
    # Guardamos los nombres de las descargas y los indices en otro diccionario.
    references = {
        'nshots_test': nshots_test,
        'nshots_train': nshots_train,
        'idx_Enc': idx_Enc,
        'idx_Enc_N': idx_Enc_N,
        'idx_Tnc': idx_Tnc
    }

    # Guardamos el modelo y los datos de evaluación.
    save_model(models_LSTM, model, EV_model, heating_signals, densities, references, N, model_type='LSTM', d=None, W = W)

    return EV_model