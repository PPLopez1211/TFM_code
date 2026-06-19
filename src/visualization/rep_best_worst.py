import numpy as np
import matplotlib.pyplot as plt

def rep_best_worst(heating_signals, y_test_glob, y_test_pred, ids, nshots_test, EV_model, N_best, N_worst):

    # Conversión de nshots_test a array de enteros para facilitar la búsqueda
    nshots_test = np.array(nshots_test, dtype=int)

    plt.rcParams.update({
        'font.family': 'serif',
        'mathtext.fontset': 'cm',
        'font.size': 14,
    })

    ECH1     = heating_signals['ECH1']
    ECH2     = heating_signals['ECH2']
    IACCEL1_ = heating_signals['IACCEL1_']
    UACCEL1_ = heating_signals['UACCEL1_']
    IACCEL2_ = heating_signals['IACCEL2_']
    UACCEL2_ = heating_signals['UACCEL2_']

    pts_por_descarga = 501
    t = np.arange(900, 1401)

    R2_matrix = EV_model['R2_matrix_test']
    R2_nshots = R2_matrix[:, 0].astype(int)
    R2_values = R2_matrix[:, 1].astype(float)

    orden         = np.argsort(R2_values)[::-1]
    indices_best  = orden[:N_best]
    indices_worst = orden[-N_worst:][::-1]

    ordinal = {1:'1ª', 2:'2ª', 3:'3ª', 4:'4ª', 5:'5ª',
               6:'6ª', 7:'7ª', 8:'8ª', 9:'9ª', 10:'10ª'}

    def plot_descarga(nshot, r2_val, etiqueta):
        coincidencia = np.where(nshots_test == nshot)[0]
        if len(coincidencia) == 0:
            print(f"Advertencia: No se encontró la descarga {nshot} en nshots_test.")
            return
        pos   = coincidencia[0]
        start = pos * pts_por_descarga
        end   = start + pts_por_descarga

        fig, ax1 = plt.subplots(figsize=(5, 6))
        ax1.plot(t, y_test_glob[start:end], label='Densidad Obj.',    color='blue', linewidth=2)
        indices_desc   = np.where((ids >= start) & (ids < end))[0]
        indices_tiempo = ids[indices_desc] % 501
        ax1.plot(t[indices_tiempo], y_test_pred[indices_desc], label='Densidad Proy.', color='red', linewidth=2)
        ax1.set_xlabel('Tiempo (ms)', fontsize=20)
        ax1.set_ylabel(r'Densidad Electrónica $n_{e}$ (u.a.)', fontsize=20)
        ax1.tick_params(axis='both', labelsize=18)
        ax1.set_xlim(900, 1400)

        if len(indices_tiempo) > 0:
            ax1.axvline(x=t[indices_tiempo[0]],  color='gray', linestyle='--', linewidth=1.5, label='Inicio/fin Calent.')
            ax1.axvline(x=t[indices_tiempo[-1]], color='gray', linestyle='--', linewidth=1.5)

        ax2 = ax1.twinx()
        ax2.set_zorder(ax1.get_zorder() - 1)
        ax1.patch.set_visible(False)

        ax2.plot(t, ECH1[start:end],     label='ECRH', color='yellow')
        ax2.plot(t, ECH2[start:end],               color='yellow')
        ax2.plot(t, IACCEL1_[start:end], label='NBI',  color='green')
        ax2.plot(t, UACCEL1_[start:end],              color='green')
        ax2.plot(t, IACCEL2_[start:end],              color='green')
        ax2.plot(t, UACCEL2_[start:end],              color='green')
        ax2.set_ylabel('Calentamiento ECRH y NBI (u.a.)', fontsize=20)
        ax2.tick_params(axis='y', labelsize=18)

        plt.title(f'Descarga {nshot}: {etiqueta} ($=$ {r2_val:.4f})', fontweight='bold')

        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=12)
        ax1.grid(True, linestyle='--', alpha=0.7)
        plt.tight_layout()
        plt.show()

    for rank, idx_r2 in enumerate(indices_best, start=1):
        plot_descarga(R2_nshots[idx_r2], R2_values[idx_r2], f'{ordinal.get(rank, f"{rank}ª")} mejor $R^2$')

    for rank, idx_r2 in enumerate(indices_worst, start=1):
        plot_descarga(R2_nshots[idx_r2], R2_values[idx_r2], f'{ordinal.get(rank, f"{rank}ª")} peor $R^2$')