
def SVR_f(Enc_N, Enc, Tnc, dt, N):
    import numpy as np
    import time
    from src.config.paths import dataset_SVR
    from src.config.paths import models_SVR
    from sklearn.svm import SVR
    from sklearn.model_selection import RandomizedSearchCV
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    from joblib import parallel_backend
    from src.evaluation.R2 import R2
    from src.save.save_model import save_model




    # ---------- CARGA DEL DATASET ----------
    # Máscaras de calentamiento y/o sampleo.
    mask_Enc_N = np.load(dataset_SVR / f'mask_Enc_N{N}.npy')    # Calentamiento y sampleo.
    mask_Enc = np.load(dataset_SVR / f'mask_Enc_Nfull.npy')     # Calentamiento.
    mask_Tnc = np.load(dataset_SVR / f'mask_Tnc_Nfull.npy')     # Calentamiento.
    N = np.sum(mask_Enc_N)
    # Vectores con los nshots de las descargas de train y test.
    nshots_test = np.load(dataset_SVR / f'nshots_test.npy', allow_pickle=True)
    nshots_train = np.load(dataset_SVR / f'nshots_train.npy', allow_pickle=True)
    # Matrices de entrenamiento y test.
    En = np.load(dataset_SVR / 'En.npy')
    Tn = np.load( dataset_SVR / "Tn.npy")
    # Separamos las matrices en vectores de características (X) y vectores objetivo (y).
    y_train_glob = En[:, -1]
    y_test_glob = Tn[:, -1]
    # Aplicamos las máscaras.
    X_train_N = Enc_N[:,:-1]                # Calentamiento y sampleo.
    y_train_obj_N = Enc_N[:,-1]             # Calentamiento y sampleo.
    X_train = Enc[:,:-1]                    # Calentamiento.
    y_train_obj = Enc[:,-1]                 # Calentamiento.
    X_test = Tnc[:,:-1]                     # Calentamiento.
    y_test_obj = Tnc[:, -1]                 # Calentamiento.
    # Indices de las muestras escogidas respecto a En y Tn.
    idx_Enc_N = np.where(mask_Enc_N == 1)[0]
    idx_Enc = np.where(mask_Enc == 1)[0]
    idx_Tnc = np.where(mask_Tnc == 1)[0]
    print('Datos cargados y máscara aplicada.')




    # ---------- ENTRENAMIENTO DEL MODELO: SVR || SUPPORT VECTOR REFRESSION ----------
    # Con las filas seleccionadas de En se entrena el modelo. Para empezar se ha elegido
    # el modelo SVR, aunque se probarán otros modelos posteriormente. Se entrena el modelo
    # con En_samples.
    model = SVR(kernel='rbf')
    param_dist = {
        # C: 0.01 → 1000. Parámetro de regularización, controla el equilibrio entre el ajuste a los datos de
        # entrenamiento y la complejidad del modelo. Un valor alto de C intenta ajustar lo mejor posible
        # a los datos de entrenamiento, mientras que un valor bajo permite un margen más amplio para errores en el entrenamiento.
        'C': np.logspace(-2, 3, 50),
        # Ancho del Kernel.    
        'gamma': np.logspace(-3, 2, 50),
        # define un margen de tolerancia dentro del cual no se penalizan los errores. Un valor más pequeño de epsilon hace que el
        # modelo sea más sensible a los errores, mientras que un valor más grande permite una mayor tolerancia a los errores.
        'epsilon': np.logspace(-4, -1, 30)
    }
    with parallel_backend('threading'):
        optimizador = RandomizedSearchCV(
            estimator=model,
            param_distributions=param_dist,
            n_iter=40,          # nº combinaciones probadas.
            cv=3,               # n-fold cross validation.
            scoring='r2',       # Métrica (como MATLAB).
            verbose=2,
            n_jobs=4,          # Usa todos los cores (-1), o el número que tu quieras (2,3,4,...).
            random_state=42
        )
    tic = time.perf_counter()
    # Optimizamos los hiperparámetros del modelo con los datos de entrenamiento (En_samples). 
    optimizador.fit(X_train_N, y_train_obj_N)
    toc = time.perf_counter()
    elapsed = toc - tic
    hours, rem = divmod(elapsed, 3600)
    minutes, seconds = divmod(rem, 60)
    print(f"Tiempo de entrenamiento: {int(hours):02d}:{int(minutes):02d}:{seconds:05.2f} (hh:mm:ss.ss)")
    model = optimizador.best_estimator_




    # ---------- TEST DEL MODELO ----------
    # R2 global en los datos de training.
    # Proyección de la densidad en los datos de train y test.
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    # R2 global en los datos de training.
    R2_train = model.score(X_train, y_train_obj)
    # R2 global en los datos de test.
    R2_test  = model.score(X_test, y_test_obj)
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
    save_model(models_SVR, model, EV_model, heating_signals, densities, references, N, model_type='SVR', d=dt, W=None)

    return EV_model