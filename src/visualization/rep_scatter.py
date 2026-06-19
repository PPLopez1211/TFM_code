import numpy as np
import matplotlib.pyplot as plt

def rep_random(Tn, y_test_glob, y_test_obj, y_test_pred, ids, names_test, Evaluacion_Modelo, N):
  """
  Esta función toma como entrada dos vectores: densidad_real y densidad_pred, que representan respectivamente los
  valores reales de la densidad objetivo y los valores proyectados por el modelo. La función genera N gráficas donde representa
  la señal de densidad real y la proyectada para N descargas del grupo de test distintas. También grafica la descarga donde 
  se ha obtenido un mayor y un menor coeficiente de determinación R^2. Además genera un gráfico de dispersión (scatter plot)
  donde cada punto representa una muestra, con la densidad real en el eje x y la densidad
  predicha en el eje y. Además, se añade una línea diagonal que representa la situación ideal donde la densidad predicha
  es igual a la densidad real. Esto permite visualizar de manera clara cómo de bien se ajustan las predicciones del modelo
  a los valores reales. 

  Parámetros de entrada:
  - y_test_glob: Vector con las densidades reales de todas las muestras del grupo de test.
  - y_test_obj: Vector con las densidades reales de las muestras del grupo de test.
  - y_test_pred: Vector con las densidades proyectadas por el modelo para las muestras del grupo de test.
  - idx: Vector con los índices de las muestras del grupo de test.
  - names_test: Vector con los nombres de las descargas del grupo de test.
  - Evaluacion_Modelo: Diccionario con las métricas de evaluación del modelo, incluyendo R^2 global y por descarga.
  - N: Número de descargas aleatorias del grupo de test a representar.

  Devuelve:
  - N gráficas correspondiente a N descargas del grupo de test donde se representa la densidad electrónica real y la proyectada
    por el modelo.
  - Realiza lo anterior también para la descarga con mayor y menor R^2.
  - Un gráfico de dispersión que muestra la relación entre los valores reales y predichos
    de la densidad electronica.
  """
  # Configuración de fuente estilo LaTeX
  plt.rcParams.update({
    'font.family': 'serif',
    'mathtext.fontset': 'cm',
    'font.size': 14, # Reducido ligeramente para que quepan títulos largos
  })

  # Extraemos las señales de calentamiento para las descargas a representar.
  ECH1 = Tn[:,10]
  ECH2 = Tn[:,11]
  IACCEL1_ = Tn[:,6]
  UACCEL1_ = Tn[:,8]
  IACCEL2_ = Tn[:,7]
  UACCEL2_ = Tn[:,9]

  pts_por_descarga = 501
  t = np.arange(900, 1401)  

  n_total = len(y_test_glob)
  n_descargas = n_total // pts_por_descarga




  # ---------- PARTE 3: COMPARACIÓN GLOBAL (SCATTER) ----------
  plt.figure(figsize=(7, 7))
  plt.scatter(y_test_obj, y_test_pred, alpha=0.3, s=1, color='teal')
  mn = min(y_test_obj.min(), y_test_pred.min())
  mx = max(y_test_obj.max(), y_test_pred.max())
  plt.plot([mn, mx], [mn, mx], 'r--', label='Ideal (Obj = Pred)')
  plt.xlabel('Densidad Objetivo')
  plt.ylabel('Densidad Proyectada')
  plt.title('Comparación Global: Test Set')
  plt.legend()
  plt.grid(True)
  plt.tight_layout()
  plt.show()