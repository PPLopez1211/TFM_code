import numpy as np
from pathlib import Path
from scipy.io import loadmat
from src.config.paths import data

ruta = Path(data) / 'TJ_II_dataset_modified'

ratios_ECH1_GR  = []
ratios_ECH2_GR2 = []

archivos = sorted(ruta.glob('*.mat'))
print(f'Archivos a procesar: {len(archivos)}')

for f in archivos:
    try:
        struct = loadmat(f)['res_struct_1ms']

        ECH1 = np.asarray(struct['ECH1'][0, 0]).squeeze()[:, 1]
        ECH1[np.isnan(ECH1)] = 0
        ECH2 = np.asarray(struct['ECH2'][0, 0]).squeeze()[:, 1]
        ECH2[np.isnan(ECH2)] = 0
        GR   = np.asarray(struct['GR'][0,   0]).squeeze()[:, 1]
        GR[np.isnan(GR)] = 0
        GR2  = np.asarray(struct['GR2'][0,  0]).squeeze()[:, 1]
        GR2[np.isnan(GR2)] = 0

        # Si GR o GR2 son nulos, saltamos la descarga
        ECh1_vals = ECH1[~np.isnan(ECH1)]
        ECh2_vals = ECH2[~np.isnan(ECH2)]
        GR_vals  = GR[~np.isnan(GR)]
        GR2_vals = GR2[~np.isnan(GR2)]
        if len(GR_vals) == 0 or len(GR2_vals) == 0 or np.all(GR_vals == 0) or np.all(GR2_vals == 0):
            continue

        max_ECH1 = np.max(ECH1)
        max_ECH2 = np.max(ECH2)
        max_GR   = np.max(GR_vals)
        max_GR2  = np.max(GR2_vals)

        # Si ECH1 o ECH2 son nulos, saltamos la descarga
        if max_ECH1 == 0 or max_ECH2 == 0:
            continue

        # Evitar división por cero
        if max_GR == 0 or max_GR2 == 0:
            continue

        ratios_ECH1_GR.append(max_ECH1 / max_GR)
        ratios_ECH2_GR2.append(max_ECH2 / max_GR2)

    except Exception as e:
        print(f'Error en {f.name}: {e}')

ratios_ECH1_GR  = np.array(ratios_ECH1_GR)
ratios_ECH2_GR2 = np.array(ratios_ECH2_GR2)

print(f'\nDescargas con ambos ratios válidos: {len(ratios_ECH1_GR)}')
print(f'\nRatio ECH1/GR:')
print(f'  Media:             {np.mean(ratios_ECH1_GR):.4f}')
print(f'  Desviación estándar: {np.std(ratios_ECH1_GR):.4f}')
print(f'\nRatio ECH2/GR2:')
print(f'  Media:             {np.mean(ratios_ECH2_GR2):.4f}')
print(f'  Desviación estándar: {np.std(ratios_ECH2_GR2):.4f}')