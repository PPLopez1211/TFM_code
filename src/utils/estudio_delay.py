"""
En este script realizaremos un estudio para ver que valor de delay en la dinámica ofrece una mayor mejora en el 
coeficiente de determinación R2 medio sobre el conjunto de test.

- Entrenamos un modelo con Enc_15000 y lo evaluamos.
- Entrenamos distintos modelos con distintas Enc_d{delay}_15000 y evaluamos. Nos interesa saber que valor de delay hace aumentar
  más el coeficiente de determinación R2 respecto al modelo original sin dinámica.
- Los valores de delay usados son Delta_t = [1,5,15,50,70,100,150,200] (ms)
"""

import numpy as np
import time
import matplotlib.pyplot as plt
from src.gen_dataset.SVR.Dinamica import Dinamica
from src.training.SVR_f import SVR_f
from src.config.paths import dataset_SVR


# ---------- CARGA DE DATOS ----------
# Escogemos el numero de samples:
# N = [50, 100, 500, 1000, 2000, 5000, 10000, 15000, 20000, 50000, 100000, 200000, 300000, full]
N = 20000
# Máscaras de calentamiento y/o sampleo.
mask_Enc_N = np.load(dataset_SVR / f'mask_Enc_N{N}.npy')    # Calentamiento y sampleo.
mask_Enc = np.load(dataset_SVR / f'mask_Enc_Nfull.npy')     # Calentamiento.
mask_Tnc = np.load(dataset_SVR / f'mask_Tnc_Nfull.npy')     # Calentamiento.
# Matrices de entrenamiento y test.
En = np.load(dataset_SVR / 'En.npy')
Tn = np.load( dataset_SVR / "Tn.npy")
# Separamos las matrices en vectores de características (X) y vectores objetivo (y).
X_train_glob = En[:,:-1]
y_train_glob = En[:, -1]
X_test_glob = Tn[:,:-1]
y_test_glob = Tn[:, -1]
# Aplicamos las máscaras.
X_train_N = X_train_glob[mask_Enc_N == 1]               # Calentamiento y sampleo.
y_train_obj_N = y_train_glob[mask_Enc_N == 1]           # Calentamiento y sampleo.
X_train = X_train_glob[mask_Enc == 1]                   # Calentamiento.
y_train_obj = y_train_glob[mask_Enc == 1]               # Calentamiento.
X_test = X_test_glob[mask_Tnc == 1]                     # Calentamiento.
y_test_obj = y_test_glob[mask_Tnc == 1]                 # Calentamiento.
# Indices de las muestras escogidas respecto a En y Tn.
idx_Enc_N = np.where(mask_Enc_N == 1)[0]
idx_Enc = np.where(mask_Enc == 1)[0]
idx_Tnc = np.where(mask_Tnc == 1)[0]
print('Datos cargados y máscara aplicada.')
Enc_N = En[mask_Enc_N == 1]
Enc = En[mask_Enc == 1]
Tnc = Tn[mask_Tnc == 1]



# ---------- GENERACION DE MATRICES CON DINÁMICA ----------
delays = np.array([0, 1, 5, 10, 20, 30, 40, 50 ,60, 70, 80, 90])
print('Generando matrices con dinámica para distintos delays...')
Enc_N_d_dic, Enc_d_dic, Tnc_d_dic = Dinamica(En, mask_Enc, mask_Enc_N, Tn, mask_Tnc, delays)
print('Matrizes con dinámica generadas.')
Enc_N_d_dic[0] = Enc_N
Enc_d_dic[0] = Enc
Tnc_d_dic[0] = Tnc



# ---------- ESTUDIO DE DELAY ----------
# Inicializamos un diccionario para guardar todas las evaluaciones.
EVs = {}
# Iniciamos el cronómetro...
tic = time.perf_counter()
for dt in delays:
    print(f"Entrenando modelo con delay = {dt} ms...")
    Enc_N_d = Enc_N_d_dic[dt]
    Enc_d = Enc_d_dic[dt]
    Tnc_d = Tnc_d_dic[dt]
    # Entrenamos el modelo con el tamaño de ventana W y N muestras.
    EVs[dt] = SVR_f(Enc_N_d, Enc_d, Tnc_d, dt, N)
# ...y paramos el cronómetro.
toc = time.perf_counter()
elapsed = toc - tic
hours, rem = divmod(elapsed, 3600)
minutes, seconds = divmod(rem, 60)
print(f"Tiempo total de entrenamiento: {int(hours):02d}:{int(minutes):02d}:{seconds:05.2f} (hh:mm:ss.ss)")




# ---------- REPRESENTACION ----------
delays = sorted(EVs.keys())

R2_mean_train_values  = [EVs[dt]['R2_mean_train']    for dt in delays]
R2_mean_test_values  = [EVs[dt]['R2_mean_test']    for dt in delays]
max_R2_test_values   = [EVs[dt]['max_R2_test'][0]  for dt in delays]
min_R2_test_values   = [EVs[dt]['min_R2_test'][0]  for dt in delays]

plt.rcParams.update({
    'font.family': 'serif',
    'mathtext.fontset': 'cm',
    'font.size': 14,
})


# ---------- Gráfica 1: R2 medio test (izq) y R2 medio train (der) ----------
fig1, ax1 = plt.subplots(figsize=(6, 6))
ax1.plot(delays, R2_mean_test_values, marker='o', color='red', linestyle='-',
         linewidth=2, markersize=12, label=r'$\overline{R^2}_{test}$')
ax1.set_xlabel('Delay $\Delta t$ (ms)', fontsize=20)
ax1.set_ylabel(r'$\overline{R^2}_{test}$', fontsize=30, color='red')
ax1.tick_params(axis='y', labelsize=18)
ax1.tick_params(axis='x', labelsize=18)
ax1.set_xlim(left=-5)
ax1.set_title('Estudio Delay', fontsize=16, fontweight='bold')
ax1.grid(True, alpha=0.3)

ax1b = ax1.twinx()
ax1b.plot(delays, R2_mean_train_values, marker='^', color='blue', linestyle='-',
          linewidth=2, markersize=12, label=r'$\overline{R^2}_{train}$')
ax1b.set_ylabel(r'$\overline{R^2}_{train}$', fontsize=30, color='blue')
ax1b.tick_params(axis='y', labelsize=18)

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax1b.get_legend_handles_labels()
ax1b.legend(lines1 + lines2, labels1 + labels2, fontsize=12)
plt.tight_layout()
plt.show()


# ---------- Gráfica 2: R2 máximo (izq) y R2 mínimo (der) ----------
fig2, ax2 = plt.subplots(figsize=(6, 6))
ax2.plot(delays, max_R2_test_values, marker='o', color='red', linestyle='-',
         linewidth=2, markersize=12, label=r'Máx. $R^2_{test}$')
ax2.set_xlabel('Delay $\Delta t$ (ms)', fontsize=20)
ax2.set_ylabel(r'Máx. $R^2_{test}$', fontsize=25, color='red')
ax2.tick_params(axis='y', labelsize=18)
ax2.tick_params(axis='x', labelsize=18)
ax2.set_xlim(left=-5)
ax2.set_title('Estudio Delay', fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3)

ax2b = ax2.twinx()
ax2b.plot(delays, min_R2_test_values, marker='^', color='blue', linestyle='-',
          linewidth=2, markersize=12, label=r'Mín. $R^2_{test}$')
ax2b.set_ylabel(r'Mín. $R^2_{test}$', fontsize=25, color='blue')
ax2b.tick_params(axis='y', labelsize=18)

lines1, labels1 = ax2.get_legend_handles_labels()
lines2, labels2 = ax2b.get_legend_handles_labels()
ax2b.legend(lines1 + lines2, labels1 + labels2, fontsize=12)
plt.tight_layout()
plt.show()