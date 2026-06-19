clc; clear;

% Carpeta con los archivos originales
ruta_entrada = 'C:\Users\porfa\Desktop\TFM\TFM_code\data\TJ_II_dataset_original';
% Carpeta donde se guardarán los archivos modificados
ruta_salida  = 'C:\Users\porfa\Desktop\TFM\TFM_code\data\TJ_II_dataset_modified';

% Crear carpeta de salida si no existe
if ~exist(ruta_salida, 'dir')
    mkdir(ruta_salida);
end

archivos = dir(fullfile(ruta_entrada, 'res_1ms_*.mat'));

for k = 1:length(archivos)
    nombre       = archivos(k).name;
    ruta_archivo = fullfile(ruta_entrada, nombre);

    try
        % Cargamos la estructura
        S = load(ruta_archivo);
        res_struct_1ms = S.res_struct_1ms;

        % Convertimos el categorical a string
        mag_conf_str = string(res_struct_1ms.mag_conf);

        % Dividir el string en partes usando '_' como separador
        partes = split(mag_conf_str, "_");

        % Convertir cada parte a double
        res_struct_1ms.mag_conf_C = str2double(partes(1));
        res_struct_1ms.mag_conf_H = str2double(partes(2));
        res_struct_1ms.mag_conf_V = str2double(partes(3));

        % Guardar en la carpeta de salida con el mismo nombre
        ruta_guardado = fullfile(ruta_salida, nombre);
        save(ruta_guardado, 'res_struct_1ms', '-v7');

        fprintf('Archivo %s actualizado correctamente.\n', nombre);

    catch ME
        fprintf('Error en %s: %s\n', nombre, ME.message);
    end
end