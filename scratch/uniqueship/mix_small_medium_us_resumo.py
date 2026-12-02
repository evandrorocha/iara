"""Resumo do experimento mix_small_medium na UniqueShip (saída de mix_small_medium_us.py).

Por extração × modelo e base de teste (média de 10 folds):
  SP4            modelo de 4 classes, SP com 4 classes (o problema original)
  SP3 mix        modelo treinado com MIX_SMALL_MEDIUM, LARGE, BACKGROUND
  SP3 juntando   modelo de 4 classes com SMALL e MEDIUM juntados depois do voto
  dif, p         SP3 mix − SP3 juntando, pareado por fold (Wilcoxon)
Saída: reports/uniqueship/mix_small_medium_us_tabela.csv
Rodar na raiz:  python scratch/uniqueship/mix_small_medium_us_resumo.py
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

R = pd.read_csv("reports/uniqueship/mix_small_medium_us_resumo.csv")
REC = ["R_MIX_SMALL_MEDIUM", "R_LARGE", "R_BACKGROUND"]
linhas = []
for (ent, mod, base), d in R.groupby(["entrada", "modelo", "base"], sort=False):
    a = d[d.classes == 3].set_index("fold")
    b = d[d.classes == 4].set_index("fold")
    li = {"entrada": ent, "modelo": mod, "base": base, "folds 3c": len(a), "folds 4c": len(b),
          "SP4": b.SP4.mean() if len(b) else np.nan, "SP3 mix": a.SP3.mean() if len(a) else np.nan,
          "SP3 mix dp": a.SP3.std() if len(a) else np.nan, "SP3 juntando": b.SP3.mean() if len(b) else np.nan}
    for c in REC + ["MIX acerta SMALL", "MIX acerta MEDIUM"]:
        li[f"{c} mix"] = a[c].mean() if len(a) else np.nan
        li[f"{c} juntando"] = b[c].mean() if len(b) else np.nan
    x = (a.SP3 - b.SP3).dropna() if len(a) and len(b) else pd.Series(dtype=float)
    li["dif"] = x.mean() if len(x) else np.nan
    li["folds mix > juntando"] = int((x > 0).sum())
    li["p"] = wilcoxon(x).pvalue if len(x) >= 5 and np.any(x != 0) else np.nan
    linhas.append(li)
T = pd.DataFrame(linhas)
T.to_csv("reports/uniqueship/mix_small_medium_us_tabela.csv", index=False)
pd.set_option("display.width", 250)
for base in ["UniqueShip (teste)", "IARA (todo)"]:
    print(f"\n### {base}")
    print(T[T.base == base][["entrada", "modelo", "folds 3c", "folds 4c", "SP4", "SP3 mix", "SP3 mix dp",
                            "SP3 juntando", "dif", "folds mix > juntando", "p"] +
                           [f"{c} mix" for c in REC]].round(3).to_string(index=False))
