clear all force; clc; close all;

% The present implementation of HHT was used in:
% Sarno Filho, E. P., Santos, A. D., Simas Filho, E. F., Fernandes,
% A. C. L., de Seixas, J. M., & de Moura, N. N. (2025).
% Hilbert–Huang Transform With Intelligent Noise Reduction for Passive
% SONAR Signal Processing. IEEE Journal of Oceanic Engineering.

pkg load signal           %carrega o pacote necessário no Octave
pkg load communications   %carrega o pacote necessário no Octave

%===============================================================================
% Geração de um sinal-teste discreto composto por 4 senóides de frequências
% 50Hz, 120Hz, 200Hz e 1000Hz, com taxa de amostragem Fs=3000Hz.
% Plotagem deste sinal no domínio do tempo e frequência (FFT: magnitude e fase)
%===============================================================================

Fs = 3000;
[x,t]=gera_senoides([50 120 200 1000], [1 0.5 0.8 1.2], Fs, 1);

%===============================================================================
% Decomposição do sinal pela EMD ou uma de suas variantes e plotagem das IMFs
% resultantes.
%===============================================================================

met_EMD = 5;               % EMD(1), EEMD(2), CEEMDAN(3), ICEEMDAN(4), VMD(5))

[modes,imf_met] = Decomp_IMF(x,met_EMD);

NF = 5;                    % número de IMFs por figura
ER = 1;                    % fator de unidade dos gráficos: RPM(ER=60), Hz(ER=1)
fmax=2000;                 % frequência max. de apresentação gráfica

imf_plot(modes,NF,Fs,fmax,ER);

%===============================================================================
% Construção e apresentação do Espectro de Hilbert (HS) e do Espectro Marginal
% de Hilbert (MHS)
%===============================================================================

B=512;                     % número de bins

hilbert_spectrum(modes',Fs,ER,B,fmax);
