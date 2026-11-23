function x_rec=imf_plot(imf,NF,Fs,fmax,ER)

% The present implementation of HHT was used in:
% Sarno Filho, E. P., Santos, A. D., Simas Filho, E. F., Fernandes,
% A. C. L., de Seixas, J. M., & de Moura, N. N. (2025).
% Hilbert–Huang Transform With Intelligent Noise Reduction for Passive
% SONAR Signal Processing. IEEE Journal of Oceanic Engineering.

%*************************************************************************
%Plotar IMFs (em grupos de NF)
%*************************************************************************
imfsize=size(imf);
IMF_num=imfsize(1);
N=imfsize(2);
x_rec=[zeros(1,N)];
n = 0:1/Fs:(N-1)/Fs;
k1=ceil(IMF_num/NF);
%*************************************************************************
% Espectro de amplitude (FFT) das IMF
%*************************************************************************
freq=(0:N-1)*Fs/N;
freq=freq(1:floor(length(freq)/2));
sx=1;
for im=1:k1
   figure
   for jm=1:NF
       if sx<=IMF_num
          subplot(NF,1,jm);
          xf=fft(imf(sx,:));
          xf=xf(1:floor(length(imf(sx,:))/2));
%        plot(ER*freq,abs(xf)/max(abs(xf)));           % Normalizada
         plot(ER*freq,abs(xf));                        % Desnormalizada
          axis tight;
          ylabel(['IMF',num2str(sx)],'FontSize',10);
          sx=sx+1;
       end
   end
   if ER==60
      xlabel('Frequency (rpm)');
   else
      xlabel('Frequency (Hz)');
   end
end
