"""As representações se complementam nos SMALL com corcova do IARA? (previsões de fusao_iara.py, split por navio)

Por gravação × fold de teste: acerto de cada sistema sozinho (LOFAR, HHT, DEMON), "oráculo" (pelo menos um dos três
acerta: teto de qualquer combinação que escolha entre eles), e as fusões já treinadas. Separado por SMALL com
corcova (≥ 1,3) e sem corcova. Também: para onde vão os erros e quanto cada par de sistemas erra junto.
Saída: reports/uniqueship/corcova_complementaridade_iara.csv
Rodar na raiz:  python scratch/uniqueship/corcova_complementaridade_iara.py
"""
import numpy as np
import pandas as pd

CLS = ["SMALL", "MEDIUM", "LARGE", "BACKGROUND"]
FL = (np.arange(1024) + 1) * 7.8125
pd.set_option("display.width", 220)
X = pd.read_parquet("reports/uniqueship/fusao_iara_pred.parquet")
Ln = pd.read_pickle("data/iara_processed/lofar_norml2_medio_gravacao.pkl")
Ln.index = Ln.index.astype(int)
corc = Ln.loc[:, (FL >= 31) & (FL < 86)].mean(axis=1) / Ln.mean(axis=1)
X = X[X.real == 0].copy()
X["com"] = X.id.map(corc) >= 1.3
W = X.pivot_table(index=["fold", "id", "com"], columns="sistema", values="pred").reset_index()
sis = [c for c in W.columns if c not in ("fold", "id", "com")]
A = W[sis].eq(0)
A["oráculo lofar|hht|demon"] = A[["lofar", "hht", "demon"]].any(axis=1)
A["oráculo lofar|hht"] = A[["lofar", "hht"]].any(axis=1)
A["oráculo lofar|demon"] = A[["lofar", "demon"]].any(axis=1)
A["com"] = W.com.values
R = (100 * A.groupby("com").mean()).T.round(1)
R.columns = ["SMALL sem corcova", "SMALL com corcova"]
R["n (gravação×fold)"] = ""
R.loc["n", :] = list(W.groupby("com").size().values) + [""]
print(R.to_string())
R.to_csv("reports/uniqueship/corcova_complementaridade_iara.csv")
print("\nDestino dos erros (SMALL com corcova), % das gravação×fold:")
for s in ["lofar", "hht", "demon", "tardia lofar+hht+demon (probabilidades)"]:
    d = W[W.com][s].map(dict(enumerate(CLS))).value_counts(normalize=True).mul(100).round(1)
    print(" ", s, d.to_dict())
print("\nQuando o LOFAR erra um SMALL com corcova, quem acerta?")
e = W[W.com & (W.lofar != 0)]
print("  n =", len(e), {s: round(100 * (e[s] == 0).mean(), 1) for s in ["hht", "demon"]},
      "| HHT ou DEMON:", round(100 * ((e.hht == 0) | (e.demon == 0)).mean(), 1))
print("Quando o LOFAR ACERTA um SMALL com corcova, HHT/DEMON também acertam?")
a = W[W.com & (W.lofar == 0)]
print("  n =", len(a), {s: round(100 * (a[s] == 0).mean(), 1) for s in ["hht", "demon"]})

# Complementaridade utilizável: quando o LOFAR diz LARGE, o "SMALL" do HHT/DEMON indica SMALL de verdade?
Y = pd.read_parquet("reports/uniqueship/fusao_iara_pred.parquet")
Z = Y.pivot_table(index=["fold", "id", "real"], columns="sistema", values="pred").reset_index()
Z["com"] = Z.id.map(corc) >= 1.3
L = Z[(Z.lofar == 2) & Z.com]
print("\nLOFAR diz LARGE (gravações com corcova), n =", len(L), "| % que são SMALL de verdade:", round(100 * (L.real == 0).mean(), 1))
lin = []
for s in ["hht", "demon"]:
    for v, nome in [(0, "SMALL"), (2, "LARGE")]:
        g = L[L[s] == v]
        lin.append({"sistema": s, "diz": nome, "n": len(g), "% SMALL real": 100 * (g.real == 0).mean(),
                    "% LARGE real": 100 * (g.real == 2).mean(), "% MEDIUM real": 100 * (g.real == 1).mean()})
g = L[(L.hht == 0) | (L.demon == 0)]
lin.append({"sistema": "hht ou demon", "diz": "SMALL", "n": len(g), "% SMALL real": 100 * (g.real == 0).mean(),
            "% LARGE real": 100 * (g.real == 2).mean(), "% MEDIUM real": 100 * (g.real == 1).mean()})
T = pd.DataFrame(lin).round(1)
print(T.to_string(index=False))
T.to_csv("reports/uniqueship/corcova_complementaridade_iara_lofar_large.csv", index=False)
