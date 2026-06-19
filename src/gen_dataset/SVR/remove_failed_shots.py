from pathlib import Path
import re

def remove_failed_shots(ruta, failed_shots):
    # Convertir a objeto Path para facilitar la manipulación de rutas.
    ruta = Path(ruta)
    # Convertir la lista de nshots fallidos a un conjunto para una búsqueda más rápida.
    failed_shots = set(failed_shots)
    # Listar todos los archivos .mat en la carpeta y extraer los nshots de todos.
    all_mats = sorted(ruta.glob('*.mat'))
    # Inicializar una lista para almacenar los nshots que no están en la lista de fallidos.
    nshots = []
    for f in all_mats:
        # Extrae el último bloque de dígitos del nombre: res_1ms_55056 → 55056
        match = re.search(r'(\d+)$', f.stem)
        if match:
            nshot = int(match.group(1))
            if nshot not in failed_shots:
                nshots.append(nshot)

    print(f'Archivos totales:   {len(all_mats)}')
    print(f'Archivos retirados: {len(all_mats) - len(nshots)}')
    print(f'Archivos restantes: {len(nshots)}')

    return nshots