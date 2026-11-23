"""
HHT modificada: porte em Python do código MATLAB/Octave em fwdalgoritmohht/ (HHT.m, Decomp_IMF.m, emd.m, eemd.m,
ceemdan.m, ceemdan_v2014.m, VMD.m, hilbert_spectrum.m), usado em

    Sarno Filho, E. P., Santos, A. D., Simas Filho, E. F., Fernandes, A. C. L., de Seixas, J. M., & de Moura, N. N.
    (2025). Hilbert-Huang Transform With Intelligent Noise Reduction for Passive SONAR Signal Processing.
    IEEE Journal of Oceanic Engineering.

Diferenças para a HHT "pura" do repositório (src/iara/processing/hht.py e scratch/extract_all_hht.py):
  - decomposição escolhível: EMD, EEMD, CEEMDAN (2011), ICEEMDAN (2014) ou VMD (padrão do HHT.m: VMD);
  - a EMD é a de Rilling & Flandrin (critério de parada [0.05, 0.5, 0.05], espelhamento de 2 extremos nas bordas,
    spline cúbica), portada de emd.m, e não a do PyEMD;
  - frequência instantânea suavizada por média móvel (~1% de Fs);
  - o espectro soma AMPLITUDE instantânea (não energia);
  - faixas de frequência adaptativas (escala definida pelo máximo |f| instantâneo), como no MATLAB, ou fixas em Hz
    (grade_fixa_hz), necessárias para comparar gravações entre si.

A parte de "redução inteligente de ruído" do artigo NÃO está no código MATLAB recebido e, portanto, não está aqui.

Observações sobre o MATLAB recebido, mantidas no porte (ver docstrings):
  - Decomp_IMF/ceemdan chamam `emdf`, mas emd.m define `emd`; ceemdan_v2014.m declara a função como `ceemdan`.
    Aqui: emd(), ceemdan(), iceemdan().
  - VMD.m mistura ordens de frequência (freqs em ordem FFT, espectro em ordem fftshift): os modos saem corretos
    (o filtro de Wiener fica centrado no pico certo), mas a frequência central devolvida é a espelhada (0,5 - f) e
    a amplitude dos modos fica pela metade (só um lado do espectro). vmd() reproduz o algoritmo e devolve também a
    frequência central corrigida em Hz.
"""

import typing

import numpy as np
import scipy.signal as scipy_sig
from scipy.interpolate import CubicSpline

METODOS = ("emd", "eemd", "ceemdan", "iceemdan", "vmd")


# ======================================================================================================================
# EMD de Rilling & Flandrin (emd.m, caso real)
# ======================================================================================================================
class _PoucosExtremos(Exception):
    pass


def _extr(x: np.ndarray) -> typing.Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Índices de mínimos, máximos e cruzamentos de zero (extr de emd.m, índices base 0)."""
    m = len(x)
    indzer = np.flatnonzero(x[:-1] * x[1:] < 0)
    if np.any(x == 0):
        iz = np.flatnonzero(x == 0)
        if np.any(np.diff(iz) == 1):
            zer = (x == 0).astype(int)
            dz = np.diff(np.r_[0, zer, 0])
            debz = np.flatnonzero(dz == 1)
            finz = np.flatnonzero(dz == -1) - 1
            indz = np.round((debz + finz) / 2).astype(int)
        else:
            indz = iz
        indzer = np.sort(np.r_[indzer, indz])

    d = np.diff(x)
    d1, d2 = d[:-1], d[1:]
    indmin = np.flatnonzero((d1 * d2 < 0) & (d1 < 0)) + 1
    indmax = np.flatnonzero((d1 * d2 < 0) & (d1 > 0)) + 1

    if np.any(d == 0):
        imax, imin = [], []
        bad = (d == 0).astype(int)
        dd = np.diff(np.r_[0, bad, 0])
        debs = list(np.flatnonzero(dd == 1))   # base 0: debs(k) do MATLAB = debs[k] + 1
        fins = list(np.flatnonzero(dd == -1))
        if debs and debs[0] == 0:
            debs, fins = debs[1:], fins[1:]
        if debs and fins[-1] == m - 1:
            debs, fins = debs[:-1], fins[:-1]
        for db, fn in zip(debs, fins):
            # MATLAB (base 1): d(debs-1) e d(fins); aqui d[db-1] e d[fn]
            if d[db - 1] > 0:
                if d[fn] < 0:
                    imax.append(int(round((fn + db) / 2)))
            else:
                if d[fn] > 0:
                    imin.append(int(round((fn + db) / 2)))
        if imax:
            indmax = np.sort(np.r_[indmax, imax])
        if imin:
            indmin = np.sort(np.r_[indmin, imin])
    return indmin, indmax, indzer


def _boundary_conditions(indmin, indmax, t, x, z, nbsym=2):
    """Espelhamento dos extremos nas bordas (boundary_conditions de emd.m), índices base 0."""
    lx = len(x) - 1   # último índice
    if len(indmin) + len(indmax) < 3:
        raise _PoucosExtremos("not enough extrema")
    if len(indmin) == 0 or len(indmax) == 0:
        raise _PoucosExtremos("sem mínimo ou sem máximo")

    def fl(a):
        return np.asarray(a, dtype=int)[::-1]

    if indmax[0] < indmin[0]:
        if x[0] > x[indmin[0]]:
            lmax = fl(indmax[1:min(len(indmax), nbsym + 1)])
            lmin = fl(indmin[:min(len(indmin), nbsym)])
            lsym = indmax[0]
        else:
            lmax = fl(indmax[:min(len(indmax), nbsym)])
            lmin = np.r_[fl(indmin[:min(len(indmin), nbsym - 1)]), 0].astype(int)
            lsym = 0
    else:
        if x[0] < x[indmax[0]]:
            lmax = fl(indmax[:min(len(indmax), nbsym)])
            lmin = fl(indmin[1:min(len(indmin), nbsym + 1)])
            lsym = indmin[0]
        else:
            lmax = np.r_[fl(indmax[:min(len(indmax), nbsym - 1)]), 0].astype(int)
            lmin = fl(indmin[:min(len(indmin), nbsym)])
            lsym = 0

    if indmax[-1] < indmin[-1]:
        if x[-1] < x[indmax[-1]]:
            rmax = fl(indmax[max(len(indmax) - nbsym, 0):])
            rmin = fl(indmin[max(len(indmin) - nbsym - 1, 0):len(indmin) - 1])
            rsym = indmin[-1]
        else:
            rmax = np.r_[lx, fl(indmax[max(len(indmax) - nbsym + 1, 0):])].astype(int)
            rmin = fl(indmin[max(len(indmin) - nbsym, 0):])
            rsym = lx
    else:
        if x[-1] > x[indmin[-1]]:
            rmax = fl(indmax[max(len(indmax) - nbsym - 1, 0):len(indmax) - 1])
            rmin = fl(indmin[max(len(indmin) - nbsym, 0):])
            rsym = indmax[-1]
        else:
            rmax = fl(indmax[max(len(indmax) - nbsym, 0):])
            rmin = np.r_[lx, fl(indmin[max(len(indmin) - nbsym + 1, 0):])].astype(int)
            rsym = lx

    tlmin = 2 * t[lsym] - t[lmin]
    tlmax = 2 * t[lsym] - t[lmax]
    trmin = 2 * t[rsym] - t[rmin]
    trmax = 2 * t[rsym] - t[rmax]

    if (len(tlmin) and tlmin[0] > t[0]) or (len(tlmax) and tlmax[0] > t[0]):
        if lsym == indmax[0]:
            lmax = fl(indmax[:min(len(indmax), nbsym)])
        else:
            lmin = fl(indmin[:min(len(indmin), nbsym)])
        if lsym == 0:
            raise _PoucosExtremos("bug")
        lsym = 0
        tlmin = 2 * t[lsym] - t[lmin]
        tlmax = 2 * t[lsym] - t[lmax]

    if (len(trmin) and trmin[-1] < t[lx]) or (len(trmax) and trmax[-1] < t[lx]):
        if rsym == indmax[-1]:
            rmax = fl(indmax[max(len(indmax) - nbsym, 0):])
        else:
            rmin = fl(indmin[max(len(indmin) - nbsym, 0):])
        if rsym == lx:
            raise _PoucosExtremos("bug")
        rsym = lx
        trmin = 2 * t[rsym] - t[rmin]
        trmax = 2 * t[rsym] - t[rmax]

    tmin = np.r_[tlmin, t[indmin], trmin]
    tmax = np.r_[tlmax, t[indmax], trmax]
    zmin = np.r_[z[lmin], z[indmin], z[rmin]]
    zmax = np.r_[z[lmax], z[indmax], z[rmax]]
    return tmin, tmax, zmin, zmax


def _spline(tn, zn, t):
    # interp1(...,'spline') do MATLAB = spline cúbica not-a-knot; exige nós estritamente crescentes
    o = np.argsort(tn, kind="stable")
    tn, zn = tn[o], zn[o]
    keep = np.r_[True, np.diff(tn) > 0]
    tn, zn = tn[keep], zn[keep]
    if len(tn) < 2:
        raise _PoucosExtremos("nós insuficientes")
    if len(tn) < 4:
        return np.interp(t, tn, zn)
    return CubicSpline(tn, zn, bc_type="not-a-knot")(t)


def _mean_and_amplitude(m, t):
    indmin, indmax, indzer = _extr(m)
    nem, nzm = len(indmin) + len(indmax), len(indzer)
    tmin, tmax, mmin, mmax = _boundary_conditions(indmin, indmax, t, m, m, 2)
    envmin = _spline(tmin, mmin, t)
    envmax = _spline(tmax, mmax, t)
    return (envmin + envmax) / 2, nem, nzm, np.abs(envmax - envmin) / 2


def _stop_sifting(m, t, sd, sd2, tol):
    try:
        envmoy, nem, nzm, amp = _mean_and_amplitude(m, t)
        with np.errstate(divide="ignore", invalid="ignore"):
            sx = np.abs(envmoy) / amp
        stop = not (((np.mean(sx > sd) > tol) or np.any(sx > sd2)) and (nem > 2))
        stop = stop and not (abs(nzm - nem) > 1)
        return stop, envmoy
    except _PoucosExtremos:
        return True, np.zeros_like(m)


def _stop_emd(r):
    indmin, indmax, _ = _extr(r)
    return len(indmin) + len(indmax) < 3


def emd(x: np.ndarray, max_modes: int = 0, max_iterations: int = 2000,
        stop: typing.Sequence[float] = (0.05, 0.5, 0.05)) -> typing.Tuple[np.ndarray, np.ndarray]:
    """EMD de Rilling & Flandrin (emd.m). Devolve (imf, nbits): imf tem um modo por linha; a última linha é o resíduo
    (se não for nulo). max_modes=0 = sem limite (MAXMODES do MATLAB)."""
    x = np.asarray(x, dtype=float).ravel()
    t = np.arange(1, len(x) + 1, dtype=float)
    sd, sd2, tol = stop
    r = x.copy()
    imfs, nbits = [], []
    k = 1
    while (not _stop_emd(r)) and (k < max_modes + 1 or max_modes == 0):
        m = r.copy()
        stop_sift, moyenne = _stop_sifting(m, t, sd, sd2, tol)
        if np.max(np.abs(m)) < 1e-10 * np.max(np.abs(x)):
            break
        nbit = 0
        while (not stop_sift) and nbit < max_iterations:
            m = m - moyenne
            stop_sift, moyenne = _stop_sifting(m, t, sd, sd2, tol)
            nbit += 1
        imfs.append(m)
        nbits.append(nbit)
        k += 1
        r = r - m
    if np.any(r):
        imfs.append(r)
    return np.array(imfs).reshape(-1, len(x)), np.array(nbits)


# ======================================================================================================================
# EEMD, CEEMDAN (2011) e ICEEMDAN (2014)
# ======================================================================================================================
def eemd(x, nstd=0.7, nr=100, max_iter=5000, rng=None) -> np.ndarray:
    """EEMD (eemd.m): média das EMD de x + ruído branco (nr realizações), x normalizado pelo desvio-padrão."""
    rng = np.random.default_rng(rng)
    x = np.asarray(x, dtype=float).ravel()
    dp = np.std(x, ddof=1)
    x = x / dp
    modos = None
    for _ in range(nr):
        temp, _ = emd(x + nstd * rng.standard_normal(len(x)), max_iterations=max_iter)
        temp = temp / nr
        if modos is None:
            modos = temp
            continue
        if temp.shape[0] > modos.shape[0]:
            modos = np.vstack([modos, np.zeros((temp.shape[0] - modos.shape[0], len(x)))])
        if modos.shape[0] > temp.shape[0]:
            temp = np.vstack([temp, np.zeros((modos.shape[0] - temp.shape[0], len(x)))])
        modos = modos + temp
    return modos * dp


def _n_extremos_internos(y):
    # nnz(diff(sign(diff(y)))) do MATLAB
    return np.count_nonzero(np.diff(np.sign(np.diff(y))))


def ceemdan(x, nstd=0.7, nr=100, max_iter=5000, rng=None) -> np.ndarray:
    """CEEMDAN de Torres et al. (ICASSP 2011), porte de ceemdan.m."""
    rng = np.random.default_rng(rng)
    x = np.asarray(x, dtype=float).ravel()
    dp = np.std(x, ddof=1)
    x = x / dp
    ruido = [rng.standard_normal(len(x)) for _ in range(nr)]
    modos_ruido = [emd(w)[0] for w in ruido]

    aux = np.zeros_like(x)
    for i in range(nr):
        temp, _ = emd(x + nstd * ruido[i], max_modes=1, max_iterations=max_iter)
        aux += temp[0] / nr
    modes = [aux]
    k = 1
    acum = np.sum(modes, axis=0)
    while _n_extremos_internos(x - acum) > 2:
        aux = np.zeros_like(x)
        res = x - acum
        for i in range(nr):
            if modos_ruido[i].shape[0] >= k + 1:
                noise = modos_ruido[i][k - 1]
                noise = nstd * noise / np.std(noise, ddof=1)
                try:
                    temp = emd(res + np.std(res, ddof=1) * noise, max_modes=1, max_iterations=max_iter)[0][0]
                except Exception:
                    temp = res
            else:
                temp = emd(res, max_modes=1, max_iterations=max_iter)[0][0]
            aux += temp / nr
        modes.append(aux)
        acum = np.sum(modes, axis=0)
        k += 1
    modes.append(x - acum)
    return np.array(modes) * dp


def iceemdan(x, nstd=0.7, nr=100, max_iter=5000, snr_flag=2, rng=None) -> np.ndarray:
    """ICEEMDAN de Colominas et al. (2014), porte de ceemdan_v2014.m. snr_flag=2: mesma SNR em todos os estágios."""
    rng = np.random.default_rng(rng)
    x = np.asarray(x, dtype=float).ravel()
    dp = np.std(x, ddof=1)
    x = x / dp
    ruido = [rng.standard_normal(len(x)) for _ in range(nr)]
    modos_ruido = [emd(w)[0] for w in ruido]

    aux = np.zeros_like(x)
    for i in range(nr):
        n1 = modos_ruido[i][0]
        xi = x + nstd * n1 / np.std(n1, ddof=1)
        temp = emd(xi, max_modes=1, max_iterations=max_iter)[0][0]
        aux += (xi - temp) / nr
    modes = [x - aux]
    medias = aux
    k = 1
    es_imf = emd(medias, max_modes=1, max_iterations=max_iter)[0].shape[0]
    while es_imf > 1:
        aux = np.zeros_like(x)
        for i in range(nr):
            if modos_ruido[i].shape[0] >= k + 1:
                noise = modos_ruido[i][k]
                if snr_flag == 2:
                    noise = noise / np.std(noise, ddof=1)
                noise = nstd * noise
                temp = emd(medias + np.std(medias, ddof=1) * noise, max_modes=1, max_iterations=max_iter)[0][-1]
            else:
                temp = emd(medias, max_modes=1, max_iterations=max_iter)[0][-1]
            aux += temp / nr
        modes.append(medias - aux)
        medias = aux
        k += 1
        es_imf = emd(medias, max_modes=1, max_iterations=max_iter)[0].shape[0]
    modes.append(medias)
    return np.array(modes) * dp


# ======================================================================================================================
# VMD (VMD.m)
# ======================================================================================================================
def vmd(f, alpha=5000.0, tau=0.0, K=6, DC=0, init=1, tol=1e-7, n_max=500, rng=None):
    """VMD como em VMD.m (espelhamento completo, 3N amostras). Devolve (u, u_hat, omega_matlab, omega_corrigida):
    u (K x N) são os modos; omega_matlab é a frequência central normalizada como o MATLAB devolve (espelhada,
    0,5 - f); omega_corrigida = 0,5 - omega_matlab, em fração de Fs (multiplique por Fs para Hz)."""
    f = np.asarray(f, dtype=float).ravel()
    N = len(f)
    f_mirror = np.r_[f[::-1], f, f[::-1]]
    T = len(f_mirror)
    freqs = np.fft.fftshift(np.arange(T) / T - 0.5)   # ordem FFT, como no MATLAB
    f_hat = np.fft.fftshift(np.fft.fft(f_mirror))     # ordem centrada, como no MATLAB
    f_hat_plus = f_hat.copy()
    f_hat_plus[freqs < 0] = 0

    u_hat_plus = np.zeros((K, T), dtype=complex)
    if init == 1:
        omega = (0.5 / K) * np.arange(K)
    elif init == 2:
        omega = np.sort(np.random.default_rng(rng).random(K) / 2)
    else:
        omega = np.zeros(K)
    if DC:
        omega[0] = 0
    lambda_hat = np.zeros(T, dtype=complex)
    alpha = np.full(K, alpha, dtype=float) if np.isscalar(alpha) else np.asarray(alpha, dtype=float)

    eps = np.finfo(float).eps
    u_diff = tol + eps
    n = 0
    while u_diff > tol and n < n_max:
        prev = u_hat_plus.copy()
        for k in range(K):
            sum_uk = u_hat_plus.sum(0) - u_hat_plus[k]
            u_hat_plus[k] = (f_hat_plus - sum_uk - lambda_hat / 2) / (1 + alpha[k] * (freqs - omega[k]) ** 2)
            if not (DC and k == 0):
                p = np.abs(u_hat_plus[k]) ** 2
                omega[k] = (freqs @ p) / (p.sum() + eps)
        lambda_hat = lambda_hat + tau * (u_hat_plus.sum(0) - f_hat_plus)
        u_diff = eps + np.sum(np.abs(u_hat_plus - prev) ** 2) / T
        n += 1

    u_temp = np.real(np.fft.ifft(np.fft.ifftshift(u_hat_plus, axes=1), axis=1))
    u = u_temp[:, N:2 * N]
    return u, u_hat_plus, omega.copy(), 0.5 - omega


# ======================================================================================================================
# Decomposição (Decomp_IMF.m) e espectro de Hilbert (hilbert_spectrum.m)
# ======================================================================================================================
def decompor(x: np.ndarray, metodo: str = "vmd", nstd: float = 0.7, nr: int = 100, max_iter: int = 5000,
             snr_flag: int = 2, vmd_k: int = 6, vmd_alpha: float = 5000.0, rng=None) -> np.ndarray:
    """Decomp_IMF.m: normaliza x pelo máximo absoluto e decompõe. Devolve os modos (n_modos x N)."""
    x = np.asarray(x, dtype=float).ravel()
    x = x / np.max(np.abs(x))
    metodo = metodo.lower()
    if metodo == "emd":
        return emd(x)[0]
    if metodo == "eemd":
        return eemd(x, nstd, nr, max_iter, rng=rng)
    if metodo == "ceemdan":
        return ceemdan(x, nstd, nr, max_iter, rng=rng)
    if metodo == "iceemdan":
        return iceemdan(x, nstd, nr, max_iter, snr_flag, rng=rng)
    if metodo == "vmd":
        return vmd(x, alpha=vmd_alpha, tau=0.0, K=vmd_k, DC=0, init=1, tol=1e-7)[0]
    raise ValueError(f"método desconhecido: {metodo} (use um de {METODOS})")


def _movmean(a: np.ndarray, k: int) -> np.ndarray:
    """movmean(a, k) do MATLAB/Octave ao longo do eixo 0, bordas encolhidas. k par: k/2 antes e k/2-1 depois."""
    if k <= 1:
        return a.copy()
    kb = k // 2 if k % 2 == 0 else (k - 1) // 2
    kf = k // 2 - 1 if k % 2 == 0 else (k - 1) // 2
    n = a.shape[0]
    c = np.vstack([np.zeros((1,) + a.shape[1:]), np.cumsum(a, axis=0)])
    i = np.arange(n)
    lo = np.clip(i - kb, 0, n)
    hi = np.clip(i + kf + 1, 0, n)
    return (c[hi] - c[lo]) / (hi - lo).reshape((-1,) + (1,) * (a.ndim - 1))


def amplitude_frequencia_instantaneas(modos: np.ndarray, fs: float, suavizar: bool = True):
    """Amplitude e frequência instantâneas como em hilbert_spectrum.m. modos: (n_modos x N).
    Devolve (am, f), ambos (N x n_modos); f em Hz, com a última amostra = 0 (vertcat do MATLAB) e suavizada por
    média móvel de round(0,01*fs) amostras."""
    imf = np.asarray(modos, dtype=float).T                 # N x n_modos
    anf = scipy_sig.hilbert(imf, axis=0)
    am = np.abs(anf)
    th = np.unwrap(np.angle(anf), axis=0)
    f = (fs / (2 * np.pi)) * np.diff(th, axis=0)
    f = np.vstack([f, np.zeros((1, imf.shape[1]))])
    if suavizar:
        f = _movmean(f, int(round(0.01 * fs)))
    return am, f


def espectro_hilbert(modos: np.ndarray, fs: float, n_bins: int = 512,
                     grade_fixa_hz: typing.Optional[typing.Tuple[float, float]] = None, suavizar: bool = True):
    """Espectro de Hilbert (HS, n_bins x N-1) e espectro marginal (MHS, n_bins), como em hilbert_spectrum.m:
    soma a AMPLITUDE instantânea de cada modo na faixa da sua frequência instantânea (|f|).

    grade_fixa_hz=None: faixas adaptativas do MATLAB (largura = (max|f| - min|f|)/n_bins; valores acima do topo vão
    para a última faixa). grade_fixa_hz=(fmin, fmax): faixas fixas em Hz, e amostras fora de [fmin, fmax] são
    descartadas (necessário para comparar gravações entre si).

    Devolve (fp, HS, MHS): fp = borda esquerda de cada faixa (Hz); HS normalizado pelo máximo; MHS = soma no tempo
    (vezes dt) normalizada pelo máximo (linear; em dB: 20*log10(MHS + eps), como no gráfico do MATLAB)."""
    am, f = amplitude_frequencia_instantaneas(modos, fs, suavizar)
    N = am.shape[0]
    af = np.abs(f[:N - 1])
    a = am[:N - 1]
    if grade_fixa_hz is None:
        mi = 0.5 / (np.max(np.abs(f)) - np.min(np.abs(f)))
        partition = np.linspace(0, 0.5, n_bins + 1)
        fp = partition[:-1] / mi
        k = np.searchsorted(partition, mi * af, side="left")   # quantiz: nº de pontos da partição < valor
        k = np.clip(k, 1, n_bins) - 1
        valido = np.ones_like(k, dtype=bool)
    else:
        fmin, fmax = grade_fixa_hz
        edges = np.linspace(fmin, fmax, n_bins + 1)
        fp = edges[:-1]
        k = np.clip(np.searchsorted(edges, af, side="left"), 1, n_bins) - 1
        valido = (af >= fmin) & (af <= fmax)
    HS = np.zeros((n_bins, N - 1))
    tt = np.broadcast_to(np.arange(N - 1)[:, None], k.shape)
    np.add.at(HS, (k[valido], tt[valido]), a[valido])
    if HS.max() > 0:
        HS = HS / HS.max()
    MHS = HS.sum(1) / fs
    if MHS.max() > 0:
        MHS = MHS / MHS.max()
    return fp, HS, MHS


def hht_modificada(x: np.ndarray, fs: float, metodo: str = "vmd", n_bins: int = 512,
                   grade_fixa_hz: typing.Optional[typing.Tuple[float, float]] = None, **kw):
    """Cadeia completa (HHT.m): decompõe e devolve (fp, MHS, modos)."""
    modos = decompor(x, metodo, **kw)
    fp, _, mhs = espectro_hilbert(modos, fs, n_bins=n_bins, grade_fixa_hz=grade_fixa_hz)
    return fp, mhs, modos
