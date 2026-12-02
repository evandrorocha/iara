"""Detalhe da validação do DEMON (A-0001 pelos caminhos IARA 48 kHz e UniqueShip 32 kHz): a diferença é sistemática
(viés por frequência) ou ruído? Comparada com (1) a variação natural entre janelas vizinhas da mesma gravação e
(2) a diferença entre classes no IARA (espectro médio SMALL x LARGE, médias por gravação).
Rodar no container iara-dev, na raiz:
    PYTHONPATH=src:scratch/uniqueship:scratch python scratch/apres_uniqueship_resumo/validar_demon_detalhe.py
"""
import numpy as np
import pandas as pd
import scipy.signal as ss
from scipy.io import wavfile

from extrair_demon import PARAM, DemonBlocos
from eval_ship_split_5x2cv import metadata

fs, a = wavfile.read("data/iara/A/A-0001.wav")
a = a.astype(np.float64)
ref = pd.read_pickle("data/iara_processed/demon_features/1.pkl")["df"].values
d = DemonBlocos(32000, **PARAM)
d.add(ss.resample_poly(a, 2, 3))
us, _ = d.fim()
n = min(len(ref), len(us))
A, B = ref[:n], us[:n]
D = B - A
sd = A.std()
vies = D.mean(0)                      # parte sistemática (por frequência)
resid = D - vies                      # parte aleatória (janela a janela)
viz = np.abs(np.diff(A, axis=0)).mean() / sd  # variação natural entre janelas vizinhas (IARA)
r = {"dif_total": np.abs(D).mean() / sd, "vies_medio_abs": np.abs(vies).mean() / sd,
     "residuo": np.abs(resid).mean() / sd, "variacao_janelas_vizinhas": viz,
     "razao_nivel_us_iara": B.mean() / A.mean()}
# diferença entre classes no IARA: espectro médio por gravação, média por classe
M = metadata()
med = {}
for fid, alvo in zip(M.ID, M.Target):
    med.setdefault(int(alvo), []).append(pd.read_pickle(f"data/iara_processed/demon_features/{int(fid)}.pkl")["df"].values.mean(0))
S, L = np.mean(med[0], 0), np.mean(med[2], 0)
r["dif_small_large_espectro_medio"] = np.abs(S - L).mean() / sd
r["vies_espectro_medio_A0001"] = np.abs(B.mean(0) - A.mean(0)).mean() / sd
print({k: round(float(v), 4) for k, v in r.items()})
pd.DataFrame([r]).to_csv("reports/uniqueship/validacao_demon_detalhe.csv", index=False)

# a diferença é só um fator de escala? (o DEMON divide a banda-base pelo PICO, que muda com o filtro de decimação)
k = A.mean() / B.mean()
Bk = B * k
r2 = {"fator_escala": k, "dif_apos_escala": np.abs(Bk - A).mean() / sd,
      "vies_apos_escala": np.abs((Bk - A).mean(0)).mean() / sd,
      "corr_pp": np.corrcoef(A.ravel(), B.ravel())[0, 1]}
print({kk: round(float(v), 4) for kk, v in r2.items()})
pd.DataFrame([{**r, **r2}]).to_csv("reports/uniqueship/validacao_demon_detalhe.csv", index=False)
