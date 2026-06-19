clc; close all;

ruta = 'C:\Users\pp\Desktop\TFM_code\data\TJ_II_dataset_original\res_1ms_57382.mat';
% Extraer nshot del nombre del archivo
[~, nombre_sin_ext, ~] = fileparts(ruta);
nshot = regexp(nombre_sin_ext, '\d+', 'match');
nshot = nshot{end};
S = load(ruta);
res_struct_1ms = S.res_struct_1ms;

densidad = res_struct_1ms.Densidad2_;
densidad = densidad(:,2);
densidad(isnan(densidad)) = 0;

ECH1 = res_struct_1ms.ECH1;
ECH1 = ECH1(:,2);
ECH1(isnan(ECH1)) = 0;

ECH2 = res_struct_1ms.ECH2;
ECH2 = ECH2(:,2);
ECH2(isnan(ECH2)) = 0;

GR = res_struct_1ms.GR;
GR = GR(:,2);
GR(isnan(GR)) = 0;

GR2 = res_struct_1ms.GR2;
GR2 = GR2(:,2);
GR2(isnan(GR2)) = 0;

IACCEL1_ = res_struct_1ms.IACCEL1_;
IACCEL1_ = IACCEL1_(:,2);
IACCEL1_(isnan(IACCEL1_)) = 0;

UACCEL1_ = res_struct_1ms.UACCEL1_;
UACCEL1_ = UACCEL1_(:,2);
UACCEL1_(isnan(UACCEL1_)) = 0;

IACCEL2_ = res_struct_1ms.IACCEL2_;
IACCEL2_ = IACCEL2_(:,2);
IACCEL2_(isnan(IACCEL2_)) = 0;

UACCEL2_ = res_struct_1ms.UACCEL2_;
UACCEL2_ = UACCEL2_(:,2);
UACCEL2_(isnan(UACCEL2_)) = 0;



t = 900:1:1400;

plot(t, densidad, 'b-', 'LineWidth', 2);
hold on
plot(t, ECH1, 'r-', 'LineWidth', 2);
plot(t, ECH2, 'm-', 'LineWidth', 2);
plot(t, GR, 'y-', 'LineWidth', 2);
plot(t, GR2, 'g-', 'LineWidth', 2);
plot(t, IACCEL1_, 'Color', '#287B9C', 'LineStyle', '-', 'LineWidth', 2);
plot(t, UACCEL1_, 'Color', '#C527F5', 'LineStyle', '-', 'LineWidth', 2);
plot(t, IACCEL2_, 'Color', '#287B9C', 'LineStyle', '-', 'LineWidth', 2);
plot(t, UACCEL2_, 'Color', '#C527F5', 'LineStyle', '-', 'LineWidth', 2);


grid on
title(['Descarga: ' nshot])
legend('Densidad', 'ECH1', 'ECH2', 'GR1', 'GR2', 'IACCEL1','UACCEL1','IACCEL2','UACCEL2')
shg