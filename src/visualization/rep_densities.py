import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from pathlib import Path
from src.config.paths import data

plt.rcParams.update({
    'font.family': 'serif',
    'mathtext.fontset': 'cm'
})


# ── Parámetros ────────────────────────────────────────────────────────────────
# Lista de descargas a representar
# nshots     = [54769, 55981, 55969, 56399, 55978]
# nshots     = [56050, 56143, 57422, 57158, 54902]
# nshots     = [56225, 56904, 57344, 57030, 54472]
# nshots     = [56841, 54923, 56628, 57044, 55604]
nshots     = [56407, 55322, 56523, 54472, 54923]
# nshots   = [57165, 57080, 57079, 55694, 54981]
mat_folder = str(data / 'TJ_II_dataset_original')
xlim       = (900, 1400)
ylim       = (0, 1.6)
show_ticklabels_x = True
show_ticklabels_y = False
# ─────────────────────────────────────────────────────────────────────────────

t = np.arange(900, 1401)

fig, ax = plt.subplots(figsize=(4, 6))

for nshot in nshots:
    mat_path = Path(mat_folder) / f'res_1ms_{nshot}.mat'
    if not mat_path.exists():
        print(f"[AVISO] No se encontró '{mat_path}'. Se omite.")
        continue

    mat    = loadmat(mat_path)
    struct = mat['res_struct_1ms']

    Densidad2_ = np.asarray(struct['Densidad2_'][0, 0]).squeeze()
    col = Densidad2_[:, 1].copy()
    col[np.isnan(col)] = 0

    ax.plot(t, col, linewidth=4, label=str(nshot))

ax.set_xlabel('Tiempo (ms)', fontsize=40)
ax.set_ylabel(r'$n_{e}$ (u.a.)', fontsize=56)
ax.tick_params(axis='both', labelsize=30)
if not show_ticklabels_x:
    ax.set_xticklabels([])
if not show_ticklabels_y:
    ax.set_yticklabels([])
if xlim is not None: ax.set_xlim(xlim)
if ylim is not None: ax.set_ylim(ylim)
ax.legend(fontsize=36, loc='upper left')
# ax.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()