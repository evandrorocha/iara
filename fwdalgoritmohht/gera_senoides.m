function [sinal, t] = gera_senoides(freqs, amps, fs, duracao)
    % gera_sinal_N_senoides - Gera um sinal composto por N senoides
    % e mostra domínio do tempo, magnitude e fase
    %
    % Uso:
    %   [sinal, t] = gera_sinal_N_senoides(freqs, amps, fs, duracao)
    %
    % Exemplo:
    %   [x, t] = gera_sinal_N_senoides([50 120 200], [1 0.5 0.8], 1000, 1)

    % --- Checagem ---
    if length(freqs) ~= length(amps)
        error('freqs e amps devem ter o mesmo tamanho');
    end

    % Vetor de tempo
    t = 0:1/fs:duracao;

    % Inicializa sinal
    sinal = zeros(size(t));

    % Soma das senoides
    for k = 1:length(freqs)
        sinal = sinal + amps(k) * sin(2*pi*freqs(k)*t);
    end

    % --- Domínio do tempo ---
    figure;
    plot(t, sinal);
    xlabel('Tempo (s)');
    ylabel('Amplitude');
    title('Sinal composto por várias senoides');
    grid on;

    % --- FFT ---
    N = length(sinal);
    Y = fft(sinal);
    f = (0:N-1)*(fs/N);
    amp = abs(Y)/N;
    fase = angle(Y);

    % --- Espectro de Magnitude ---
    figure;
    stem(f(1:N/2), 2*amp(1:N/2));
    xlabel('Frequência (Hz)');
    ylabel('Magnitude');
    title('Espectro de Magnitude');
    grid on;

    % --- Espectro de Fase ---
    figure;
    stem(f(1:N/2), fase(1:N/2));
    xlabel('Frequência (Hz)');
    ylabel('Fase (rad)');
    title('Espectro de Fase');
    grid on;

end



