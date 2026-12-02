"""Validação das QUATRO extrações da UniqueShip (LOFAR, MEL, DEMON, HHT modificada EMD) contra as do IARA.

A mesma gravação do IARA (A-0001, 48 kHz) passa pelos dois caminhos:
  IARA       : arquivo salvo em data/iara_processed (e também recalculado, para conferir que o salvo é reproduzível);
  UniqueShip : o áudio reamostrado para 32 kHz (resample_poly 2/3) e processado pelo MESMO código que extraiu a
               UniqueShip (scratch/uniqueship/extrair_{lofar,mel,demon,hht_us}.py), com o fator de decimação de 32 kHz.
Para a HHT há duas comparações: (a) a gravação inteira, só a taxa muda; (b) o recorte usado na UniqueShip
(21 trechos de 5 s = 105 s, z-normalização nesse bloco, 20 janelas centrais), alinhado às janelas do IARA.

Medidas por extração (sobre as células janela × frequência comuns): correlação ponto a ponto, correlação do espectro
médio, diferença absoluta média dividida pelo desvio-padrão do próprio IARA (adimensional, comparável entre extrações).
Saídas: reports/uniqueship/validacao_extracoes.csv e validacao_extracoes_espectros.npz (espectros médios).
Rodar no container iara-dev, na raiz:
    PYTHONPATH=src:scratch/uniqueship python scratch/apres_uniqueship_resumo/validar_extracoes.py
"""
import numpy as np
import pandas as pd
import scipy.signal as ss
from scipy.io import wavfile

import extrair_lofar as EL
import extrair_mel as EM
from extrair_demon import PARAM as P_DEMON, DemonBlocos
from iara.processing import hht_modificada as H
from iara.processing.analysis import Normalization, SpectralAnalysis
from iara.processing.demon import compute_demon

WAV = "data/iara/A/A-0001.wav"
IP = "data/iara_processed"
R = "reports/uniqueship"

fs, a = wavfile.read(WAV)
a = (a if a.ndim == 1 else a[:, 0]).astype(np.float64)
a32 = ss.resample_poly(a, 2, 3)
print(f"A-0001: {fs} Hz, {len(a) / fs / 60:.1f} min", flush=True)


def medidas(nome, ref, us, recalc_dif, **extra):
    n = min(len(ref), len(us))
    A_, B_ = ref[:n], us[:n]
    r = {"extracao": nome, "janelas_iara": len(ref), "janelas_us": len(us), "janelas_comparadas": n,
         "recalc_dif_max": recalc_dif,
         "corr_pp": np.corrcoef(A_.ravel(), B_.ravel())[0, 1],
         "corr_medio": np.corrcoef(A_.mean(0), B_.mean(0))[0, 1],
         "dif_rel": np.abs(A_ - B_).mean() / A_.std(), **extra}
    print({k: (round(float(v), 5) if not isinstance(v, str) else v) for k, v in r.items()}, flush=True)
    MAT[nome] = (A_.astype(np.float32), B_.astype(np.float32))
    return r, A_.mean(0), B_.mean(0)


MAT = {}  # matrizes completas (janela x frequência) dos dois caminhos, para as figuras da apresentação de extração


L, ESP = [], {}

# LOFAR: 48 kHz decimação 3 x 32 kHz decimação 2 -> 16 kHz
ref = pd.read_pickle(f"{IP}/lofar_bc1559516c522e2b993895bf5cb2ac94/1.pkl")["df"].values
re, _, _ = SpectralAnalysis.LOFAR.apply(data=a, fs=fs, n_pts=1024, n_overlap=0, decimation_rate=3, integration_interval=0.512)
r, ma, mb = medidas("LOFAR", ref, EL.lofar(a32), np.abs(re.T - ref).max(), caminho_iara="48 kHz, decimação 3",
                    caminho_us="32 kHz, decimação 2")
L.append(r); ESP["LOFAR"] = (ma, mb)

# MEL: idem, NORM_L2 por quadro (o salvo do IARA já é normalizado)
ref = pd.read_pickle(f"{IP}/log_melgram_a68edc75124f6c2ae6f093281fb42a9a/1.pkl")["df"].values
re, _, _ = SpectralAnalysis.LOG_MELGRAM.apply(data=a, fs=fs, n_pts=1024, n_overlap=0, n_mels=256, decimation_rate=3,
                                             integration_interval=0.512, integration_overlap=0)
re = np.nan_to_num(Normalization.NORM_L2.apply(re).T)
us = np.nan_to_num(Normalization.NORM_L2.apply(EM.lofar(a32).T).T)
r, ma, mb = medidas("MEL", ref, us, np.abs(re[:len(ref)] - ref).max(), caminho_iara="48 kHz, decimação 3",
                    caminho_us="32 kHz, decimação 2")
L.append(r); ESP["MEL"] = (ma, mb)

# DEMON: banda-base de 50 Hz por 80 x 12 (48 kHz) x 80 x 8 (32 kHz)
ref = pd.read_pickle(f"{IP}/demon_features/1.pkl")["df"].values
re = compute_demon(a, fs, **P_DEMON)["waterfall"].T
d = DemonBlocos(32000, **P_DEMON)
d.add(a32)
us, _ = d.fim()
r, ma, mb = medidas("DEMON", ref, us, np.abs(re - ref).max(), caminho_iara="48 kHz, decimação 80 × 12",
                    caminho_us="32 kHz, decimação 80 × 8")
L.append(r); ESP["DEMON"] = (ma, mb)


# HHT modificada (EMD): decimação até 2 kHz (q = 24 no IARA, 16 na UniqueShip), z-norm, janelas 2,56 s a cada 5,12 s
def hht(x, fs_in, ini_s=None, dur_s=None):
    q = int(round(fs_in / 2000))
    s = ss.decimate(x.astype(np.float32), q, ftype="fir", zero_phase=True)
    fsd = fs_in / q
    if ini_s is not None:  # recorte da UniqueShip: bloco de dur_s a partir de ini_s, z-norm só nele
        s = s[int(ini_s * fsd):int((ini_s + dur_s) * fsd)]
    s = s - s.mean()
    s = s / s.std()
    win, hop = int(2.56 * fsd), int(5.12 * fsd)
    E = []
    for i in range(0, len(s) - win + 1, hop):
        _, _, m = H.espectro_hilbert(H.decompor(s[i:i + win], "emd"), fsd, n_bins=256, grade_fixa_hz=(1.0, 1000.0))
        E.append(m.astype(np.float32))
    return np.array(E)


ref = pd.read_pickle(f"{IP}/hht_modificada_emd/1.pkl")["df"].values
re = hht(a, fs)
r, ma, mb = medidas("HHT mod. (gravação inteira)", ref, hht(a32, 32000), np.abs(re - ref).max(),
                    caminho_iara="48 kHz, decimação 24", caminho_us="32 kHz, decimação 16")
L.append(r); ESP["HHT"] = (ma, mb)
# recorte da UniqueShip: 105 s no meio da gravação, começando numa janela do IARA (múltiplo de 5,12 s)
k0 = (len(ref) - 21) // 2
B = hht(a32, 32000, ini_s=k0 * 5.12, dur_s=105.0)
k = (len(B) - 20) // 2
B = B[k:k + 20]
r, ma, mb = medidas("HHT mod. (recorte de 105 s)", ref[k0 + k:k0 + k + 20], B, np.nan,
                    caminho_iara="gravação inteira, z-norm global", caminho_us="105 s centrais, z-norm no bloco")
L.append(r); ESP["HHT_recorte"] = (ma, mb)

pd.DataFrame(L).to_csv(f"{R}/validacao_extracoes.csv", index=False)
np.savez(f"{R}/validacao_extracoes_espectros.npz", **{f"{k}_iara": v[0] for k, v in ESP.items()},
         **{f"{k}_us": v[1] for k, v in ESP.items()})
CH = {"LOFAR": "LOFAR", "MEL": "MEL", "DEMON": "DEMON", "HHT mod. (gravação inteira)": "HHT",
      "HHT mod. (recorte de 105 s)": "HHT_recorte"}
np.savez_compressed(f"{R}/validacao_extracoes_matrizes.npz", **{f"{CH[k]}_iara": v[0] for k, v in MAT.items()},
                    **{f"{CH[k]}_us": v[1] for k, v in MAT.items()})
print("FIM")
