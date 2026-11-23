function [MHS,fp] = hilbert_spectrum(imf,Fs,ER,B,fmax)

% The present implementation of HHT was used in:
% Sarno Filho, E. P., Santos, A. D., Simas Filho, E. F., Fernandes,
% A. C. L., de Seixas, J. M., & de Moura, N. N. (2025).
% Hilbert–Huang Transform With Intelligent Noise Reduction for Passive
% SONAR Signal Processing. IEEE Journal of Oceanic Engineering.

% imf: matriz com imfNUM colunas de N amostras
% Fs: frequência de amostragem
% ER: Hz(1) , rpm(60)
% B: número de bins (512, 1024,...)
% fmax: freq. max. de apresentação
%=================

size_imf = size(imf);
N = size_imf(1);
imfNUM = size_imf(2);
Fonte=12;
tmax=N/Fs;                          %valor max.(seg) da escala de tempo no HS
t=1:N;                              %da variável tempo

%************************************************************************
% Demodulação AM/FM das IMFs (Método HT)
%************************************************************************
anf = hilbert(imf);        %Cálculo da HT
am = abs(anf);                   %Determina Amplitude Instântanea (IA)
th = unwrap(angle(anf));         %Determina Fase Instântanea
f = (Fs/(2*pi))*diff(th);        %Determina Frequência Instantânea (IF)
f = vertcat(f,zeros(1,imfNUM));
f = ER*f;

%**************************************************************************
%Filtragem suavizadora da derivação no cálculo das IFs
%************************************************************************
Method = 'moving';                            %Moving Average
span = round(0.01*Fs);   % ~1% da Fs
fsmooth=f;
for i=1:imfNUM
%fsmooth(:,i)=smooth(f(:,i),span,Method);     %para rodar no Matlab
fsmooth(:,i) = movmean(f(:,i), span);         %para rodar no Octave
end
f=fsmooth;

%**********************************************************
% Construção do Espectro de Hilbert (HS)
%**********************************************************
partition=0:0.5/B:0.5;
mi=.5/(max(max(abs(f)))-min(min(abs(f))));
fp=partition(1:end-1)/mi;

for im=1:imfNUM
index(:,im) = quantiz(mi*abs(f(:,im)),partition);   %Mapeamento dos valores
end;                                                %das IFs no conjunto das B freqs do HS
HS=zeros(B,N-1);
for im=1:N-1                           %Varredura de todas N-1 amostras (tempo)
    for jm=1:imfNUM                    %Varredura de todas IMFs, para cada instante
        k=index(im,jm);                %Localização do k-ésimo bin
        if(k>B)                        %Caso ultrapasse o valor máximo de bin
            k=B;                       %grampeia nesse valor máximo
        end
        if (k<=0)
            k=1;
        end
        HS(k,im) = HS(k,im)+am(im,jm); %soma a amplitude da amostra da j-ésima IMF
    end                                %no instante im à amplitude total acumulada
end                                    %no k-ésimo bin localizado

%**********************************************************
% Plota o HS
%**********************************************************
figure
ax1 = subplot(2,1,1);
HS = HS / max(HS(:));
HSdB = 20*log10(HS + eps);
HSdB(HSdB < -80) = -80;
fp_full = linspace(0, fmax, B*2);                       % eixo até fmax
HSdB_full = -60 * ones(length(fp_full), size(HSdB,2));  % piso azul (-60 dB)
HSdB_full(1:size(HSdB,1), :) = HSdB;                    % cópia HS real
imagesc(fp_full, t/Fs, HSdB_full.');
axis([0 fmax 0 tmax]);
set(gca,'YDir','normal');
colormap(jet);                                           % diagnóstico
colorbar;
caxis([-60 0]);
cb = colorbar;
set(cb, 'Position', [0.83 0.55 0.03 0.35]);
ylabel('Time (s)','FontSize',Fonte);
xlabel('Frequency (Hz)','FontSize',Fonte);
title('Hilbert Spectrum (HS)','FontSize',Fonte);

%********************************************************************
% Espectro Marginal de Hilbert (MHS)
%********************************************************************

MHS = zeros(1,B);
dt = 1/Fs;
for im = 1:B
    for jm = 1:N-1
        MHS(im) = MHS(im) + HS(im,jm)*dt;
    end
end
MHS = MHS / max(MHS);
ax2 = subplot(2,1,2);
plot(fp, 20*log10(MHS + eps),'LineWidth',0.5);
grid on
axis([0 fmax -80 0]);
xlabel('Frequency (Hz)','FontSize',Fonte);
ylabel('Normalized amplitude (dB)','FontSize',Fonte);
title('Marginal Hilbert Spectrum (MHS)','FontSize',Fonte);

% Alinhamento fino
set(ax1, 'Position', [0.10 0.55 0.70 0.35]);
set(ax2, 'Position', [0.10 0.10 0.70 0.30]);

end
