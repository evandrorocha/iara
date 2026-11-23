function [u, u_hat, omega] = VMD(f, alpha, tau, K, DC, init, tol)
% -------------------------------------------------------------------------
% Variational Mode Decomposition (VMD)
% Dragomiretskiy & Zosso (2014)
%
% Implementação estável e compatível com MATLAB e Octave
% (seguindo o código original dos autores)
%
% f     : sinal de entrada (vetor linha)
% alpha : penalização (escalar ou vetor Kx1)
% tau   : passo do dual ascent (0 = noise-slack)
% K     : número de modos
% DC    : 1 = inclui modo DC, 0 = não
% init  : 0 = zero, 1 = uniforme, 2 = random
% tol   : tolerância de convergência
%
% u     : modos no domínio do tempo (K x N)
% u_hat : espectro dos modos
% omega : frequências centrais
% -------------------------------------------------------------------------

%% --- preparação do sinal ---
f = double(f(:)');
N = length(f);

% espelhamento para reduzir efeitos de borda
f_mirror = [f(N:-1:1), f, f(N:-1:1)];
T = length(f_mirror);

%% --- domínio da frequência ---
freqs = (0:T-1)/T - 0.5;
freqs = fftshift(freqs);

% FFT do sinal espelhado
f_hat = fftshift(fft(f_mirror));
f_hat_plus = f_hat;
f_hat_plus(freqs < 0) = 0;

%% --- inicializações ---
u_hat_plus = zeros(K, T);
omega = zeros(K,1);

if init == 1
    omega = (0.5/K) * (0:K-1)';
elseif init == 2
    omega = sort(rand(K,1)/2);
end

if DC
    omega(1) = 0;
end

lambda_hat = zeros(1, T);

% alpha como vetor
if length(alpha) == 1
    alpha = alpha * ones(K,1);
end

%% --- parâmetros do loop ---
uDiff = tol + eps;
n = 0;
nMax = 500;

%% =================== LOOP PRINCIPAL ===================
while (uDiff > tol && n < nMax)

    u_hat_plus_prev = u_hat_plus;

    for k = 1:K

        % soma dos outros modos
        sum_uk = sum(u_hat_plus,1) - u_hat_plus(k,:);

        % atualização do espectro do modo k
        u_hat_plus(k,:) = (f_hat_plus - sum_uk - lambda_hat/2) ./ ...
                          (1 + alpha(k)*(freqs - omega(k)).^2);

        % atualização da frequência central
        if ~(DC && k == 1)
            num = freqs * (abs(u_hat_plus(k,:)).^2)';
            den = sum(abs(u_hat_plus(k,:)).^2) + eps;
            omega(k) = num / den;
        end
    end

    % atualização do multiplicador de Lagrange
    lambda_hat = lambda_hat + tau*(sum(u_hat_plus,1) - f_hat_plus);

    % critério de convergência
    uDiff = eps;
    for k = 1:K
        uDiff = uDiff + (1/T) * ...
            sum((abs(u_hat_plus(k,:) - u_hat_plus_prev(k,:))).^2);
    end

    n = n + 1;
end

%% --- reconstrução (forma ORIGINAL dos autores) ---
u_hat = u_hat_plus;

% IFFT
u_temp = real(ifft(ifftshift(u_hat,2),[],2));

% remove espelhamento
u = u_temp(:, N+1:2*N);

end

