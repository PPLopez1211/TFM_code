"""
Script para representar los resultados de un estudio de hiperparámetro
(tamaño de ventana W o delay Δt) para modelos SVR, GRU o LSTM.
"""

import numpy as np
import matplotlib.pyplot as plt
import pickle
from pathlib import Path
from src.config.paths import models_SVR, models_GRU, models_LSTM


# =====================================================================
# ---------- CONFIGURACIÓN — EDITAR AQUÍ ----------
# =====================================================================

# Tipo de modelo: 'SVR', 'GRU' o 'LSTM'
MODEL_TYPE = 'SVR'
# Hiperparámetro estudiado: 'W' (tamaño de ventana) o 'delay'
PARAM = 'delay'
# Archivos de evaluación: {valor_hiperparámetro: nombre_archivo.pkl}
# SVR
EV_names = {
    0:  '1_EVmodel_SVR_D0_N20000_R2-4042.pkl',
    1:  '2_EVmodel_SVR_D1_N20000_R2-8258.pkl',
    5:  '3_EVmodel_SVR_D5_N20000_R2-6717.pkl',
    10: '4_EVmodel_SVR_D10_N20000_R2-7219.pkl',
    20: '5_EVmodel_SVR_D20_N20000_R2-6916.pkl',
    30: '6_EVmodel_SVR_D30_N20000_R2-6026.pkl',
    40: '7_EVmodel_SVR_D40_N20000_R2-5976.pkl',
    50: '8_EVmodel_SVR_D50_N20000_R2-5533.pkl',
    60: '9_EVmodel_SVR_D60_N20000_R2-5538.pkl',
    70: '10_EVmodel_SVR_D70_N20000_R2-6070.pkl',
    80: '11_EVmodel_SVR_D80_N20000_R2-189.pkl',
    90: '12_EVmodel_SVR_D90_N20000_R2-303.pkl'
}
# GRU
# EV_names = {
#     1:  '1_EVmodel_GRU_W1_N232322_R2-5066.pkl',
#     5: '2_EVmodel_GRU_W5_N232322_R2-3496.pkl',
#     10: '3_EVmodel_GRU_W10_N232322_R2-7302.pkl',
#     20: '4_EVmodel_GRU_W20_N232322_R2-6083.pkl',
#     30: '5_EVmodel_GRU_W30_N232322_R2-3925.pkl',
#     40: '6_EVmodel_GRU_W40_N232322_R2-3350.pkl',
#     50: '7_EVmodel_GRU_W50_N232322_R2-819.pkl',
#     60: '8_EVmodel_GRU_W60_N232322_R2-1127.pkl',
#     70: '9_EVmodel_GRU_W70_N232322_R2-662.pkl',
#     80: '10_EVmodel_GRU_W80_N232322_R2-868.pkl',
#     90: '11_EVmodel_GRU_W90_N232322_R2-952.pkl'
# }
# LSTM
# EV_names = {
#     1:  '1_EVmodel_LSTM_W1_N232322_R2-5850.pkl',
#     5: '2_EVmodel_LSTM_W5_N232322_R2-3185.pkl',
#     10: '3_EVmodel_LSTM_W10_N232322_R2-2957.pkl',
#     20: '4_EVmodel_LSTM_W20_N232322_R2-5099.pkl',
#     30: '5_EVmodel_LSTM_W30_N232322_R2-3201.pkl',
#     40: '6_EVmodel_LSTM_W40_N232322_R2-3092.pkl',
#     50: '7_EVmodel_LSTM_W50_N232322_R2-2416.pkl',
#     60: '8_EVmodel_LSTM_W60_N232322_R2-2712.pkl',
#     70: '9_EVmodel_LSTM_W70_N232322_R2-1150.pkl',
#     80: '10_EVmodel_LSTM_W80_N232322_R2-861.pkl',
#     90: '11_EVmodel_LSTM_W90_N232322_R2-1035.pkl'
# }


# =====================================================================

# ---------- TICKS (MARCAS) DE LOS EJES ----------
# Usa None para que Matplotlib elija automáticamente.
xticks     = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90]   # eje X, ej: [1, 10, 20, 30, 40, 50, 60, 70, 80, 90]
yticks_izq = None   # eje rojo (R2 mean test), ej: [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
yticks_der = None   # eje azul (R2 med test),  ej: [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]


# ---------- RUTAS ----------
carpeta_modelos = {
    'SVR':  models_SVR / 'Estudio_Delay',
    'GRU':  models_GRU / 'Estudio_W',
    'LSTM': models_LSTM / 'Estudio_W',
}[MODEL_TYPE]

# ---------- ETIQUETAS ----------
xlabel = {
    'W':     'Tamaño de ventana $W$ (ms)',
    'delay': 'Delay $\\Delta t$ (ms)',
}[PARAM]

titulo = f'Estudio {MODEL_TYPE} — {PARAM}'

# ---------- CARGA DE DATOS ----------
evaluaciones = {}
for param_val, nombre in EV_names.items():
    data_filename = Path(carpeta_modelos) / nombre
    with open(data_filename, 'rb') as f:
        data = pickle.load(f)
    # Compatibilidad con ambos formatos de guardado
    EV = data.get('Evaluacion_Modelo', data.get('EV_model', data))
    evaluaciones[param_val] = EV
    print(f'{PARAM}={param_val} cargado desde {nombre}')


# ---------- EXTRACCIÓN DE MÉTRICAS ----------
param_values       = sorted(evaluaciones.keys())
r2_mean_test_values  = [evaluaciones[p]['R2_mean_test']   for p in param_values]
r2_med_test_values = [evaluaciones[p]['R2_med_test']  for p in param_values]
r2_max_test_values   = [evaluaciones[p]['max_R2_test'][0] for p in param_values]
r2_min_test_values   = [evaluaciones[p]['min_R2_test'][0] for p in param_values]


# ---------- REPRESENTACIÓN ----------
plt.rcParams.update({
    'font.family': 'serif',
    'mathtext.fontset': 'cm'
})

# ---------- Gráfica 1: R2 medio test (izq) y R2 medio train (der) ----------
fig1, ax1 = plt.subplots(figsize=(12, 6))
ax1.plot(param_values, r2_mean_test_values, marker='o', color='red', linestyle='-',
         linewidth=4, markersize=18, label=r'$\overline{R^2_{test}}$')
ax1.set_xlabel(xlabel, fontsize=40)
ax1.set_ylabel(r'$\overline{R^2}_{test}$', fontsize=56, color='red')
ax1.tick_params(axis='y', labelsize=36)
ax1.tick_params(axis='x', labelsize=36)
ax1.set_xlim(left=-5)
ax1.set_title(titulo, fontsize=16, fontweight='bold')
ax1.grid(True, alpha=0.3)

ax1b = ax1.twinx()
ax1b.plot(param_values, r2_med_test_values, marker='^', color='blue', linestyle='-',
          linewidth=4, markersize=18, label=r'$\widetilde{R^2_{test}}$')
ax1b.set_ylabel(r'$\widetilde{R^2_{test}}$', fontsize=56, color='blue')
ax1b.tick_params(axis='y', labelsize=36)

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax1b.get_legend_handles_labels()
ax1b.legend(lines1 + lines2, labels1 + labels2, fontsize=36, loc='upper left')

if xticks is not None:
    ax1.set_xticks(xticks)
if yticks_izq is not None:
    ax1.set_yticks(yticks_izq)
if yticks_der is not None:
    ax1b.set_yticks(yticks_der)

plt.tight_layout()
plt.show()