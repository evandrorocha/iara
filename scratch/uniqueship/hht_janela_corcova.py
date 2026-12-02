"""Corcova de 31–86 Hz janela a janela: a HHT mostra a diferença SMALL × LARGE em cada janela ou só na média?

Para cada entrada (LOFAR até 1 kHz; HHT original e modificada; como as medidas são razões de nível, a
normalização da janela não muda nada), cada uma das 20
janelas centrais de cada passagem SMALL ou LARGE vira dois números de forma: nível médio em 31–86 Hz e em 5–31 Hz,
cada um dividido pelo nível médio em 100–1000 Hz (log10). Medidas:
  AUC LARGE × SMALL janela a janela (peso igual por navio) e na média da passagem;
  estabilidade: correlação entre janelas da mesma passagem (fração da variância entre passagens, ICC(1)).

Saída: reports/uniqueship/hht_janela_corcova.csv
Rodar no container iara-dev, na raiz:  python scratch/uniqueship/hht_janela_corcova.py
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

N_JAN = 20
FL = (np.arange(1024) + 1) * 7.8125
FH = np.linspace(1, 1000, 256)
P = pd.read_csv("data/uniqueship/piloto_passagens.csv", index_col="passagem")
P = P[P.completa & P.classe.isin(["SMALL", "LARGE"])]
NAVIO = P.MMSI.astype(str)


def centrais(W):
    i = max(0, (len(W) - N_JAN) // 2)
    return np.asarray(W[i:i + N_JAN], np.float32)


def l2(W):
    return W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-12)


def medidas(W, f):
    ref = W[:, (f >= 100) & (f <= 1000)].mean(1) + 1e-12
    return {"31–86 Hz": np.log10(W[:, (f >= 31) & (f <= 86)].mean(1) / ref + 1e-12),
            "5–31 Hz": np.log10(W[:, (f >= 5) & (f < 31)].mean(1) / ref + 1e-12)}


def avaliar(nome, D, f):
    linhas = []
    ids = [p for p in P.index if p in D and len(D[p])]
    nav = NAVIO.reindex(ids)
    wpas = 1 / nav.map(nav.value_counts()).values
    y = (P.classe.reindex(ids) == "LARGE").values
    M = [medidas(D[p], f) for p in ids]
    for v in ("31–86 Hz", "5–31 Hz"):
        jan = [m[v] for m in M]
        n = np.array([len(j) for j in jan])
        xj = np.concatenate(jan)
        yj = np.repeat(y, n)
        wj = np.repeat(wpas / n, n)
        media = np.array([j.mean() for j in jan])
        # ICC(1): variância entre passagens ÷ (entre + dentro)
        dentro = np.mean([j.var(ddof=1) for j in jan if len(j) > 1])
        entre = media.var(ddof=1) - dentro / n.mean()
        linhas.append({"entrada": nome, "medida": v, "AUC janela": roc_auc_score(yj, xj, sample_weight=wj),
                       "AUC média da passagem": roc_auc_score(y, media, sample_weight=wpas),
                       "ICC entre janelas": entre / (entre + dentro), "passagens": len(ids),
                       "navios": nav.nunique()})
        print(linhas[-1], flush=True)
    return linhas


res = []
L = pd.read_pickle("data/uniqueship_processed/cache_lofar_5s.pkl")
L = {int(p): l2(centrais(v)[:, FL <= 1000]) for p, v in L.items() if int(p) in P.index and len(v)}
res += avaliar("LOFAR até 1 kHz (L2)", L, FL[FL <= 1000])
del L
for fp, nome in [("hht_pura_us.pkl", "HHT original"), ("hht_mod_emd_us.pkl", "HHT modificada")]:
    D = {int(p): v for p, v in pd.read_pickle(f"data/uniqueship_processed/{fp}").items() if int(p) in P.index}
    res += avaliar(nome, D, FH)  # razões de nível: não dependem da normalização da janela (máximo ou L2)
pd.DataFrame(res).to_csv("reports/uniqueship/hht_janela_corcova.csv", index=False)
print("FIM")
