"""A corcova de 31–86 Hz nos SMALL vem do ambiente? Três testes na UniqueShip (só ela tem esses metadados):
1) Hidrofone: % de passagens com corcova por hidrofone (ICLISTENAF2523 × ICLISTENAF2556), para SMALL e LARGE.
2) Água (CTD do metadata_5s.csv: temperatura t1, salinidade sal, velocidade do som sv): correlação com a corcova
   nos SMALL, e % com corcova por estação do ano; idem no fundo (só data).
3) Tráfego simultâneo: outros navios (qualquer MMSI) com trechos no mesmo hidrofone durante a passagem SMALL,
   e a menor distância deles; a corcova é maior quando há um navio grande por perto?
Corcova = energia em 31–86 Hz ÷ média do espectro NORM_L2 médio da passagem (≥ 1,3 = "com corcova").
Saída: reports/uniqueship/small_corcova_ambiente.csv (uma linha por passagem SMALL/LARGE/fundo com as variáveis)
Rodar na raiz:  python scratch/uniqueship/small_corcova_ambiente.py
"""
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

FL = (np.arange(1024) + 1) * 7.8125
M = pd.read_pickle("data/uniqueship_processed/lofar_norml2_medio_passagem.pkl")
corc = M.loc[:, (FL >= 31) & (FL < 86)].mean(1) / M.mean(1)
P = pd.read_csv("data/uniqueship/piloto_passagens.csv", index_col="passagem")
P = P[P.completa & P.classe.isin(["SMALL", "LARGE", "BACKGROUND"])]
P["corcova"] = corc.reindex(P.index)
P = P.dropna(subset=["corcova"])
P["com"] = P.corcova >= 1.3
P["t0"], P["t1_"] = pd.to_datetime(P.t0), pd.to_datetime(P.t1)
P["estacao"] = P.t0.dt.month.map(lambda m: ["inverno", "primavera", "verão", "outono"][(m % 12) // 3])  # hemisfério norte

meta = pd.read_csv("data/uniqueship/ONC_segments_5s/metadata_5s.csv",
                   usecols=["path", "MMSI", "length", "hydrophone", "mean_distance", "t1", "sal", "sv"],
                   low_memory=False, dtype={"hydrophone": str}).drop_duplicates("path")
T = pd.read_parquet("data/uniqueship/piloto_trechos.parquet", columns=["passagem", "path"])
ctd = T.merge(meta[["path", "t1", "sal", "sv"]], on="path", how="left").groupby("passagem")[["t1", "sal", "sv"]].mean().rename(columns={"t1": "temp"})
P = P.join(ctd)

print("1) por hidrofone (% com corcova; passagens; navios)")
for c in ["SMALL", "LARGE"]:
    for h, g in P[P.classe == c].groupby("hydrophone"):
        print(f"  {c:6s} {h}: {100 * g.com.mean():.0f}% | corcova mediana {g.corcova.median():.2f} | {len(g)} passagens, "
              f"{g.MMSI.nunique()} navios")

print("\n2) água: Spearman da corcova (SMALL) com", ", ".join(
    f"{v} {spearmanr(P[P.classe == 'SMALL'].corcova, P[P.classe == 'SMALL'][v], nan_policy='omit')[0]:+.2f}"
    for v in ["temp", "sal", "sv"]), "| CTD presente em", f"{P[P.classe == 'SMALL'].temp.notna().mean():.0%}", "das passagens SMALL")
E = P.groupby(["classe", "estacao"]).agg(passagens=("com", "size"), pct=("com", "mean"), mediana=("corcova", "median"),
                                          temp=("temp", "median"))
E["pct"] *= 100
print(E.round(2).to_string())

print("\n3) tráfego simultâneo no mesmo hidrofone")
V = meta[meta.MMSI > 0].copy()
V["t0"] = pd.to_datetime(V.path.str.extract(r"(\d{8}T\d{6})")[0], format="%Y%m%dT%H%M%S")
L = V.groupby("MMSI").length.median()
V["grande"] = V.MMSI.map(L) >= 100
V = V.sort_values("t0")
idx = {h: g for h, g in V.groupby("hydrophone")}
lin = []
S = P[P.classe == "SMALL"]
for p, r in S.iterrows():
    g = idx.get(r.hydrophone)
    if g is None:
        continue
    i0, i1 = g.t0.searchsorted(r.t0), g.t0.searchsorted(r.t1_)
    w = g.iloc[i0:i1]
    w = w[w.MMSI != r.MMSI]
    gr = w[w.grande]
    lin.append({"passagem": p, "outros_navios": w.MMSI.nunique(), "grandes": gr.MMSI.nunique(),
                "dist_grande_min": gr.mean_distance.min() if len(gr) else np.nan})
C = pd.DataFrame(lin).set_index("passagem")
S = S.join(C)
S["tem_grande"] = S.grandes > 0
print(f"  passagens SMALL com outro navio no mesmo hidrofone: {(S.outros_navios > 0).mean():.0%}; "
      f"com navio grande (≥ 100 m): {S.tem_grande.mean():.0%}")
for k, g in S.groupby("tem_grande"):
    print(f"  navio grande simultâneo = {k}: {len(g)} passagens, {100 * g.com.mean():.0f}% com corcova, "
          f"mediana {g.corcova.median():.2f}")
if S.tem_grande.sum() > 10:
    print("  Mann-Whitney corcova (com × sem grande): p =",
          f"{mannwhitneyu(S[S.tem_grande].corcova, S[~S.tem_grande].corcova).pvalue:.2g}")
    gg = S[S.tem_grande]
    print("  com grande: Spearman corcova × distância do grande",
          f"{spearmanr(gg.corcova, gg.dist_grande_min, nan_policy='omit')[0]:+.2f}")
out = P.join(C, how="left")
out.reset_index()[["passagem", "classe", "hydrophone", "estacao", "corcova", "temp", "sal", "sv", "outros_navios", "grandes",
                   "dist_grande_min"]].to_csv("reports/uniqueship/small_corcova_ambiente.csv", index=False)
print("FIM")
