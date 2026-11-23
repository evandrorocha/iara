function [modes,imf_met] = Decomp_IMF(x,met_EMD)

% The present implementation of HHT was used in:
% Sarno Filho, E. P., Santos, A. D., Simas Filho, E. F., Fernandes,
% A. C. L., de Seixas, J. M., & de Moura, N. N. (2025).
% Hilbert–Huang Transform With Intelligent Noise Reduction for Passive
% SONAR Signal Processing. IEEE Journal of Oceanic Engineering.

% Entradas:
% (1) x:       sinal a ser decomposto (vetor-coluna com amostras)
% (2) met_EMD: método de decomposição selecionado

% Saídas:
% (1) modes:   matriz IMFmax x num_AM com amostras das IMFs
% (2) imf_met: método usado na decomposição de x em IMFs

% Subrotinas:  emd, eemd, ceemdan, ceemdan_v2014, VMD

%==========================================================================================
% Decomposição em IMFs
%==========================================================================================

%tam=length(x);             % número de amostras do sinal
x=x/max(abs(x));

% Parâmetros de operação (EMD,EEMD,CEEMDAN,ICEEMDAN,VMD):
Nstd =0.7;
NR = 100;
MaxIter = 5000;
SNRFlag = 2;

switch met_EMD
    case 1
         imf = emdf(x);                                         % EMD
         imf_met='EMD';
         imfsize=size(imf);
         IMFmax=imfsize(1);
    case 2
         [imf its] = eemd(x,Nstd,NR,MaxIter);                  % EEMD
         imf_met='EEMD';
         imfsize=size(imf);
         IMFmax=imfsize(1);
    case 3
         [imf its] = ceemdan(x,Nstd,NR,MaxIter);               % CEEMDAM
         imf_met='CEEMDAN';
         imfsize=size(imf);
         IMFmax=imfsize(1);
    case 4
         [imf its] = ceemdan_v2014(x,Nstd,NR,MaxIter,SNRFlag); % ICEEMDAM
         imf_met='ICEEMDAN';
         imfsize=size(imf);
         IMFmax=imfsize(1);
    case 5
          K     = 6;        % ajuste conforme nº de tonais
          alpha = 5000;     % SONAR-friendly
          tau   = 0;        % noise-slack (correto em passivo)
          DC    = 0;
          init  = 1;
          tol   = 1e-7;
         [imf, imf_hat, omega] = VMD(x, alpha, tau, K, DC, init, tol);
         imf_met='VMD';
         imfsize=size(imf);
         IMFmax=imfsize(2);

end
modes = imf;
end
