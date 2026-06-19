from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Rutas de los datasets.
data = ROOT / 'data'
dataset_SVR = data / 'dataset_SVR'
dataset_windowed = data / 'dataset_windowed'
data_ACTON275 = data / 'ACTON275'
# Rutas de los modelos entrenados y resultados.
models = ROOT / 'models'
models_SVR = models / 'models_SVR'
models_GRU = models / 'models_GRU'
models_LSTM = models / 'models_LSTM'
# Ruta densidades guardadas.
matlab = ROOT / 'matlab'