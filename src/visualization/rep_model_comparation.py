import pickle
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from src.config.paths import models_SVR
from src.config.paths import models_GRU
from src.config.paths import models_LSTM




# ---------- CONFIGURACIÓN ----------
# Rutas a los 3 archivos .pkl de EV_model a comparar.
model_paths = [
    models_SVR / 'Estudio_Delay' / '11_EVmodel_SVR_D80_N20000_R2-189.pkl',
    models_GRU / '1_EVmodel_GRU_W70_N232322_R2-007.pkl',
    models_LSTM  / '1_EVmodel_LSTM_W80_N232322_R20215.pkl'
]
# Etiquetas para la leyenda (una por modelo).
model_labels = [
    'SVR',
    'GRU',
    'LSTM'
]
# Colores para cada modelo proyectado.
pred_colors = ['tab:red', 'tab:orange', 'tab:green']
# Descarga a representar.
nshot = 56225




# ---------- CARGA DE DATOS ----------
data_filename = model_paths[0]
with open(data_filename, 'rb') as f:
    data = pickle.load(f)
EV_model_SVR = data['EV_model']
heating_signals_SVR   = data['heating_signals']
densities_SVR         = data['densities']
references_SVR        = data['references']
print(f"Datos cargados correctamente desde '{data_filename}'")

data_filename = model_paths[1]
with open(data_filename, 'rb') as f:
    data = pickle.load(f)
EV_model_GRU = data['EV_model']
heating_signals_GRU   = data['heating_signals']
densities_GRU         = data['densities']
references_GRU        = data['references']
print(f"Datos cargados correctamente desde '{data_filename}'")

data_filename = model_paths[2]
with open(data_filename, 'rb') as f:
    data = pickle.load(f)
EV_model_LSTM = data['EV_model']
heating_signals_LSTM   = data['heating_signals']
densities_LSTM         = data['densities']
references_LSTM        = data['references']
print(f"Datos cargados correctamente desde '{data_filename}'")

nshots_test = references_SVR['nshots_test']
nshots_test = np.array(nshots_test, dtype=int)
nshot = int(nshot)
y_test_glob = densities_SVR['y_test_glob']
idx_Tnc = references_SVR['idx_Tnc']

y_test_pred_SVR = densities_SVR['y_test_pred']
y_test_pred_GRU = densities_GRU['y_test_pred']
y_test_pred_LSTM = densities_LSTM['y_test_pred']




# ---------- REPRESENTACIÓN DE LA DESCARGA ----------
pts_por_descarga = 501
t = np.arange(900, 1401)

coincidencia = np.where(nshots_test == nshot)[0]
if len(coincidencia) == 0:
    print(f"Advertencia: No se encontró la descarga {nshot} en nshots_test.")
pos   = coincidencia[0]
start = pos * pts_por_descarga
end   = start + pts_por_descarga



plt.rcParams.update({
    'font.family': 'serif',
    'mathtext.fontset': 'cm'
})

fig, ax = plt.subplots(figsize=(4,6))
ax.plot(t, y_test_glob[start:end], label='Objetivo',    color='blue', linewidth=3)
indices_desc   = np.where((idx_Tnc >= start) & (idx_Tnc < end))[0]
indices_tiempo = idx_Tnc[indices_desc] % 501
ax.plot(t[indices_tiempo], y_test_pred_SVR[indices_desc], label='SVR', color="#fdf900", linewidth=3)
ax.plot(t[indices_tiempo], y_test_pred_GRU[indices_desc], label='GRU', color="#24E454", linewidth=3)
ax.plot(t[indices_tiempo], y_test_pred_LSTM[indices_desc], label='LSTM', color="#ff1b1b", linewidth=3)
if len(indices_tiempo) > 0:
    ax.axvline(x=t[indices_tiempo[0]],  color='gray', linestyle='--', linewidth=1.5)
    ax.axvline(x=t[indices_tiempo[-1]], color='gray', linestyle='--', linewidth=1.5)


ax.set_yticklabels([])
ax.set_xlabel('Tiempo (ms)', fontsize=40)
ax.set_ylabel(r'$n_{e}$ (u.a.)', fontsize=50)
ax.tick_params(axis='both', labelsize=30)
ax.set_xlim(900, 1400)
ax.legend(fontsize=26, loc='upper left')
#ax.grid(True, linestyle='--', alpha=0.7)
plt.title(f'Descarga {nshot}', fontweight='bold', fontsize=26)

plt.tight_layout()
plt.show()