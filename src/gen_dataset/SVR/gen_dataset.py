"""
Este script hace lo siguiente:
1. Aplica un flitro de calentamiento.
2. Separa las descargas en entrenamiento y test.
3. Genera las matrices de entrenamiento y test a partir de los archivos seleccionados.
4. Normaliza las matrices.
5. Guarda las matrices normalizadas en archivos .npy para su uso posterior en el entrenamiento del modelo.
6. Guarda los nombres de las descargas usadas para entrenamiento y test para poder hacer un análisis en el test al respecto de que
    tipo de descargas proyecta peor el modelo.
"""

import numpy as np
from src.config.paths import data
from src.config.paths import dataset_SVR
from src.gen_dataset.SVR.remove_failed_shots import remove_failed_shots
from src.gen_dataset.SVR.Filtro_Calentamiento import Filtro_Calentamiento
from src.gen_dataset.SVR.Separador_Ent_Test import Separador_Ent_Test   
from src.gen_dataset.SVR.Generador_Matrices import Generador_Matrices
from src.gen_dataset.SVR.Normalizar_Matrices import Normalizar_Matrices
from src.gen_dataset.SVR.Sampler_SVR import Sampler_SVR
from src.gen_dataset.SVR.Intervalo_Calentamiento import Intervalo_Calentamiento




# ---------- ELIMINAR DESCARGAS FALLIDAS ----------
# Antes de nada, es importante eliminar las descargas que han sido consideradas fallidas.
# Ruta de la carpeta que contiene los archivos .mat de las descargas. Es importante usar r"..." para evitar problemas
# con las barras invertidas en Windows
ruta = str(data / 'TJ_II_dataset_modified')

failed = [
    52749, 52750, 52756, 52757, 52758, 52759,
    52853, 52854, 52855, 52856, 52857, 52858, 52859, 52860,
    52869, 52870, 52871,
    52883, 52884, 52885, 52886, 52887, 52888, 
    53222, 53224, 53239, 53466, 53570, 53622, 53646, 53700, 53694, 53944,
    54494, 54625, 54627, 54707, 54750, 54751, 54755, 54761, 54772, 54881, 54877, 54925, 54994,
    55205, 55323, 55425, 55502, 55503, 55606, 55729, 55970,
    56344, 56715, 56767, 56894, 
    57003, 57014, 57125, 57135, 57252, 57337, 57381, 57383, 57384, 57387, 57388, 57392, 57448, 57449, 57450, 57451, 57491, 57493, 57494, 57495,
    57020, 57021, 57022, 57023, 57024, 57046
]
use_GR = [
    55056, 57496, 57497, 57498, 57499, 57500, 57501, 57504, 57505,
    57506, 57507, 57508, 57509, 57510, 57511, 57512, 57513, 57514,
    57515, 57516, 57517, 57518, 57519, 57521, 57522, 57523, 57524,
    57525, 57526, 57527, 57528, 57529, 57530, 57531, 57532, 57533,
    57534, 57535, 57536, 57537, 57538, 57539, 57540, 57541, 57542,
    57543, 57544, 57545, 57546, 57547, 57548, 54920, 54988, 54932
]
failed_shots = failed + use_GR
nshots = remove_failed_shots(ruta, failed_shots)

    


# ---------- FILTRO CALENTAMIENTO ----------
# Tenemos un total de 4741 archivos de descargas disponibles. Por homogenenidad usaremos solo aquellas donde se haya practicado
# calentamiento por ECR o NBI. Se ha creado una función que analiza las señales propias de esos actuadores para detectar si ha
# habido calentamiento y devuelve los nombres de los archivos.

# Umbral es el tantos por 1 de la media que tienen que superar las señales de calentamiento para que la descarga supere el filtro.
# Obtenemos los nombres en IDs de los archivos que superan el filtro de calentamiento.
nshots_filtrados = Filtro_Calentamiento(ruta, nshots, umbral = 2, umbral_densidad = 0.5)
print(f" {len(nshots_filtrados)} archivos han pasado el filtro de calentamiento.")




# --------- DESCARGAS PARA ENTRENAMIENTO Y TEST ----------
# Del número de descargas que pasen el filtro, hay que hacer un separación. El 70% del total se utilizarán para entrenar el
# modelo y el 30% restante para ensayo (test). La separación se hace aleatoriamente.
nshots_train, nshots_test = Separador_Ent_Test(nshots_filtrados, porcentaje_train=0.7)
print(f" {len(nshots_train)} archivos se usarán para entrenamiento y {len(nshots_test)} para test.")




# ---------- GENERACIÓN DE MATRICES ----------
# Conociendo ya la lista de archivos que usaremos para entrenamiento y test, pasamos ahora a generar las matrices.
# Se toman todos los parámetros y señales de entrada que vamos a usar para el modelo y se ponen en forma de
# vectores columna. Estos 20 vectores (incluye densidad objetivo) se concatenan horizontalmente formando una 
# matriz de 501x20. Se concatenan verticalmente todas las matrices de las descargas deseadas.
    # Descargas para las cuales se carga GR y GR2 en vez de ECH1 y ECH2.

E, T = Generador_Matrices(nshots_train, nshots_test, ruta)
print(f"Las matrices de entrenamiento y test tienen las siguientes formas: E: {E.shape}, T: {T.shape}")

    


# ---------- NORMALIZACION MATRICES ----------
# Una vez tenemos nuestras matrices de entrenamiento (E) y test (T) toca normalizarlas. Es importante entender que 
# debemos normalizar por columnas E entre [0,1], obteniendo En. De cada columna debemos sacar el valor máximo y mínimo y con esos
# valores debemos normalizar la matriz T. De esta forma no introducimos ningún efecto de los datos de test en los de
# entrenamiento, y sí, es posible que en T haya valores negativos o mayores que 1.
En, Tn = Normalizar_Matrices(E,T)
print("Las matrices E y T han sido normalizas. Las nuevas matrices se denominan En y Tn.")




# ---------- INTERVALOS DE CALENTAMIENTO ----------
# Con la matriz de entrenamiento E ya normalizada debemos escoger solo aquellos instantes donde la densidad sea no nula.
mask_Enc, mask_Tnc = Intervalo_Calentamiento(En, Tn)
print(f"Se han seleccionado solo los instantes con calentamiento. Han pasado {np.sum(mask_Enc)} filas de {En.shape[0]} para entrenamiento y {np.sum(mask_Tnc)} filas de {Tn.shape[0]} para test.")




# ---------- SAMPLEADO Y GUARDADO DE LAS MÁSCARAS ----------
N_samples = np.array([50,100,500,1000,2000,5000,10000,15000,20000,50000,100000,200000])
for n in N_samples:
    # Generamos y guardamos las Enc_samples y sus indices
    mask_Enc_N = Sampler_SVR(mask_Enc, N_samples=int(n), random_state=None)
    np.save( dataset_SVR / f'mask_Enc_N{n}.npy', mask_Enc_N)

# Guardamos las matrices normalizadas y máscaras en archivos .npy para su uso posterior en el entrenamiento del modelo.
np.save(dataset_SVR / 'nshots_train.npy', nshots_train)
np.save(dataset_SVR / 'En.npy', En)
np.save(dataset_SVR / f'mask_Enc_Nfull.npy', mask_Enc)
np.save(dataset_SVR / 'nshots_test.npy', nshots_test)
np.save(dataset_SVR / 'Tn.npy', Tn)
np.save(dataset_SVR / 'mask_Tnc_Nfull.npy', mask_Tnc)
print('Todas las matrices y máscaras han sido guardadas en la carpeta dataset_SVR')



# Delta_t = np.array([1,2,5,10,15,30,50,60,70,80,90,100,120,130,150,200])
# print(f'Generando matrices con dinámica: delays {Delta_t} ms')
# Enc_d_dic, Tnc_d_dic = Dinamica(En, ids_Enc, Tn, ids_Tnc, Delta_t)
# Como cada Enc_d ha sido creada tomando las filas de En_d que se corresponden a las tomadas en Enc de En,
# podemos ahora tomar los indices que se tomaron para cada Enc_samples, para formar Enc_d_samples. Hacicendo todo
# este seguimiento de los indices nos aseguramos una comparación justa luego en la evaluación del modelo.