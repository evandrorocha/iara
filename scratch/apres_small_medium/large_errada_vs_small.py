"""LARGE errada (CNN LOFAR erra em todos os testes) × SMALL verdadeiro: alguma medida das 3 extrações separa os dois?
Se nenhuma separa (AUC ~0,5), um "padrão de SMALL" aprendido nessas medidas não evitaria o erro LARGE -> SMALL.
Medidas: LOFAR 31-86 Hz; MEL grave-agudo e agudo (1-6 kHz); DEMON força e frequência da linha mais forte (1-25 Hz).
Também: para onde a CNN LOFAR manda essas LARGE, e em que subconjunto (A-D) estão.
Rodar na raiz, no container iara-dev:  python scratch/apres_small_medium/large_errada_vs_small.py"""
import sys
import numpy as np, pandas as pd, scipy.ndimage as ndi, librosa
from scipy import stats as st
sys.path.insert(0, "notebooks/src"); sys.path.insert(0, "scratch")
import iara_results as R  # noqa: E402
from eval_ship_split_5x2cv import metadata  # noqa: E402

m = metadata(); m.index = m.index.map(int)
d = pd.concat(R.file_predictions("cnn_lofar").values()); d = d[d.Target == 2]
acc = d.assign(ok=d.Prediction == d.Target).groupby("File").ok.mean(); acc.index = acc.index.astype(int)
A, E = acc.index[acc == 1], acc.index[acc == 0]
SM = m.index[m.Target == 0]

L = pd.read_pickle("data/iara_processed/cache_lofar_espectro_medio.pkl"); L.index = L.index.map(int)
F = (np.arange(1024) + 1) * 16000 / 2048
M = pd.read_pickle("data/iara_processed/cache_mel_espectro_medio.pkl")["sem normalização"]; M.index = M.index.map(int)
FM = librosa.mel_frequencies(n_mels=258, fmin=0, fmax=8000)[1:-1]
FD = (np.arange(253) + 4) * 50 / 512; PK = FD >= 1


def tpsw(x, n=16, g=3, a=2.0):
    k = np.ones(2 * n + 1); k[n - g:n + g + 1] = 0; k /= k.sum()
    b = ndi.convolve1d(x, k, mode="reflect")
    return ndi.convolve1d(np.where(x > a * b, b, x), k, mode="reflect")


dem = pd.read_pickle("data/iara_processed/cache_fusion_mel_demon.pkl")["demon"]
D = pd.DataFrame({int(f): 20 * np.log10(w.mean(0) / (tpsw(w.mean(0)) + 1e-12)) for f, w in dem.items()}).T

med = {
    "LOFAR 31-86 Hz": L.loc[:, (F >= 31) & (F < 86)].mean(1),
    "MEL grave-agudo": M.loc[:, (FM >= 31) & (FM < 86)].mean(1) - M.loc[:, (FM >= 1000) & (FM < 6000)].mean(1),
    "MEL agudo 1-6 kHz": M.loc[:, (FM >= 1000) & (FM < 6000)].mean(1),
    "DEMON força linha": D.loc[:, PK].max(1),
    "DEMON freq linha (Hz)": pd.Series(FD[PK][D.loc[:, PK].values.argmax(1)], index=D.index),
}
print(f"n LARGE acertadas {len(A)}, erradas {len(E)}, SMALL {len(SM)}")
print(f"{'medida':24s} {'acert':>7s} {'errada':>7s} {'SMALL':>7s}  AUC(errada>SMALL)  AUC(acert>errada)")
for k, s in med.items():
    a, e, sm = s.reindex(A).dropna(), s.reindex(E).dropna(), s.reindex(SM).dropna()
    u1 = st.mannwhitneyu(e, sm).statistic / len(e) / len(sm)
    u2 = st.mannwhitneyu(a, e).statistic / len(a) / len(e)
    print(f"{k:24s} {a.median():7.1f} {e.median():7.1f} {sm.median():7.1f}  {u1:17.2f}  {u2:17.2f}")
pred = d[d.File.astype(int).isin(E)].Prediction.map(dict(enumerate(R.CLASSES))).value_counts(normalize=True).mul(100).round(0)
print("\nLARGE erradas: destino na CNN LOFAR (% dos testes):", pred.to_dict())
print("subconjunto: erradas", m.loc[E, "Dataset"].value_counts().to_dict(), "| acertadas", m.loc[A, "Dataset"].value_counts().to_dict())
print("navios distintos: erradas", m.loc[E, "Ship ID"].nunique(), "| acertadas", m.loc[A, "Ship ID"].nunique(),
      "| navios com gravação nos dois grupos:", len(set(m.loc[E, "Ship ID"]) & set(m.loc[A, "Ship ID"])))
