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
nshot      = 57135
mat_folder = str(data / 'TJ_II_dataset_original')
xlim       = (900, 1400)   # e.g. (950, 1300)
ylim1      = None   # e.g. (0, 5e19)   — eje izquierdo (densidad)
ylim2      = None   # e.g. (-0.5, 4.0) — eje derecho (calentamiento)
show_ticklabels_x  = True   # False para ocultar números del eje X
show_ticklabels_y  = False   # False para ocultar números de ambos ejes Y
# ─────────────────────────────────────────────────────────────────────────────


mat_path = Path(mat_folder) / f'res_1ms_{nshot}.mat'
if not mat_path.exists():
    raise FileNotFoundError(f"No se encontró el archivo '{mat_path}'.")

mat    = loadmat(mat_path)
struct = mat['res_struct_1ms']

Densidad2_ = np.asarray(struct['Densidad2_'][0, 0]).squeeze()
ECH1       = np.asarray(struct['ECH1'][0, 0]).squeeze()
ECH2       = np.asarray(struct['ECH2'][0, 0]).squeeze()
GR         = np.asarray(struct['GR'][0, 0]).squeeze()
GR2        = np.asarray(struct['GR2'][0, 0]).squeeze()
IACCEL1_   = np.asarray(struct['IACCEL1_'][0, 0]).squeeze()
IACCEL2_   = np.asarray(struct['IACCEL2_'][0, 0]).squeeze()
UACCEL1_   = np.asarray(struct['UACCEL1_'][0, 0]).squeeze()
UACCEL2_   = np.asarray(struct['UACCEL2_'][0, 0]).squeeze()

def _col(arr):
    a = arr[:, 1].copy()
    a[np.isnan(a)] = 0
    return a

Densidad2_ = _col(Densidad2_)
ECH1       = _col(ECH1)
ECH2       = _col(ECH2)
IACCEL1_   = _col(IACCEL1_)
IACCEL2_   = _col(IACCEL2_)
UACCEL1_   = _col(UACCEL1_)
UACCEL2_   = _col(UACCEL2_)
GR         = _col(GR)  * 3.0366
GR2        = _col(GR2) * 1.2059

t = np.arange(900, 1401)

fig, ax1 = plt.subplots(figsize=(5, 6))

ax1.plot(t, Densidad2_, label= r'$n_{e}$ objetivo', color="#0b07c4", linewidth=5)
ax1.set_xlabel('Tiempo (ms)', fontsize=40)
ax1.set_ylabel(r'$n_{e}$ (u.a.)', fontsize=50)
ax1.tick_params(axis='both', labelsize=36)

ax2 = ax1.twinx()
ax2.set_zorder(ax1.get_zorder() - 1)
ax1.patch.set_visible(False)
ax2.plot(t, ECH1,     label='ECH1',    color="#e79212", linewidth=5)
ax2.plot(t, ECH2,     label='ECH2',    color='#f527C8', linewidth=5)
ax2.plot(t, GR,       label='GR',      color='#F5F527', linewidth=5)
ax2.plot(t, GR2,      label='GR2',     color='#3CF527', linewidth=5)
ax2.plot(t, IACCEL1_, label='IACCEL1', color='#17becf', linewidth=5)
ax2.plot(t, UACCEL1_, label='UACCEL1', color='#C527F5', linewidth=5)
#ax2.plot(t, IACCEL2_, label='IACCEL2', color='#17becf', linewidth=5)
#ax2.plot(t, UACCEL2_, label='UACCEL2', color='#C527F5', linewidth=5)
ax2.set_ylabel('ECRH y NBI (u.a.)', fontsize=40)
ax2.tick_params(axis='y', labelsize=18)

# ── Visibilidad de etiquetas de ejes ─────────────────────────────────────────
if not show_ticklabels_x:
    ax1.set_xticklabels([])
if not show_ticklabels_y:
    ax1.set_yticklabels([])
    ax2.set_yticklabels([])
# ─────────────────────────────────────────────────────────────────────────────

if xlim  is not None: ax1.set_xlim(xlim)
if ylim1 is not None: ax1.set_ylim(ylim1)
if ylim2 is not None: ax2.set_ylim(ylim2)

plt.title(f'Descarga {nshot}', fontweight='bold', fontsize=34)

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=26)
ax1.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()