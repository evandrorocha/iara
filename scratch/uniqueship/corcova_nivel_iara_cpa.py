import numpy as np, pandas as pd
from scipy.stats import spearmanr
pd.set_option("display.width", 220)
SP = "reports/uniqueship/"
m = pd.read_csv(SP + "corcova_nivel_abs_iara.csv", index_col=0)
meta = pd.read_csv("src/iara/dataset_info/iara.csv").set_index("ID")
m = m[m.classe != "BACKGROUND"]; m["CPA time"] = pd.to_numeric(m["CPA time"], errors="coerce")
lin = []
for i, r in m.iterrows():
    d = pd.read_pickle(f"data/iara_processed/psd24k/{i}.pkl")
    F, B = np.asarray(d["freqs"]), d["blocos_db"].astype(float)
    nb = len(B)
    if nb < 8 or pd.isna(r["CPA time"]): continue
    band = lambda lo, hi: 10 * np.log10((10 ** (B[:, (F >= lo) & (F < hi)] / 10)).mean(1))
    lc, la = band(31, 86), band(1000, 8000)
    k = int(np.clip(r["CPA time"] // 10, 0, nb - 1))
    cpa = slice(max(k - 1, 0), min(k + 2, nb))
    e = max(1, nb // 5); bordas = np.r_[0:e, nb - e:nb]
    lin.append({"ID": i, "Dataset": r.Dataset, "classe": r.classe, "com": r.com,
                "subida_31_86": np.median(lc[cpa]) - np.median(lc[bordas]),
                "subida_1k_8k": np.median(la[cpa]) - np.median(la[bordas]),
                "rho_tempo": spearmanr(lc, la).statistic})
T = pd.DataFrame(lin)
T.to_csv(SP + "corcova_nivel_abs_iara_cpa.csv", index=False)
G = T.groupby(["classe", "com"]).agg(n=("ID", "size"), subida_31_86=("subida_31_86", "median"),
                                    subida_1k_8k=("subida_1k_8k", "median"), rho_tempo=("rho_tempo", "median"),
                                    pct_sobe_31_86=("subida_31_86", lambda x: 100 * (x > 3).mean()))
print(G.round(1).to_string())
