1.- La carpeta data, donde se encuentra la base de datos original y el dataset creado para el entrenamiento,
así como la carpeta models con los modelos entrenados se han subido a:
https://drive.google.com/drive/folders/1cOfPqIUIxtgTkYQ5PPv24EPWTLMHXRKJ?usp=sharing

1.- data
	-Se ha subido con la carpeta dataset_windowed vacía debido a su peso 27 Gb. Si se quiere utilizar hay
	que generarla a partir de dataset_SVR con el script src/gen_dataset/windowed/gen_dataset_windowed.py
	-TJ_II_dataset_modified contiene los mismo archivos .mat que TJ_dataset_original solo que se ha hecho
	la separación del parámetro mag_conf en sus tres componentes para hacer su utilización más sencilla.
	Para ello se ha utilizado el script matlab/ADD_mag_conf_str.m