"""Critérios para escolher o peso do SMALL (w_S) a partir das probabilidades salvas por limiar_small.py.

Todos escolhem w_S na VALIDAÇÃO de cada fold e aplicam no teste:
  A) maior SP (o de limiar_small.py)
  B) maior recall de SMALL com o recall de fundo no máximo 3 pontos abaixo do de w = 1 (validação)
  C) menor w_S com recall de SMALL na validação ≥ o recall de SMALL do modelo SEM fundo novo
     (treinar_fundo_novo.py, mesma entrada e modelo, teste do piloto + fundo novo): "voltar ao SMALL de antes"
  D) w_S que iguala, na validação, SMALL → fundo e fundo → SMALL (erros equilibrados entre as duas classes)
Dois modos: "todas" (w multiplica a probabilidade de SMALL contra as 3 outras classes) e "só fundo" (w só decide entre
SMALL e fundo; passagens previstas MEDIUM ou LARGE não mudam).
Também: a curva no teste (média dos folds) para descrever a troca SMALL × fundo, sem escolher nada por ela.
Saídas: reports/uniqueship/limiar_small_criterios.csv e limiar_small_curva_media.csv
Rodar na raiz:  python scratch/uniqueship/limiar_small_criterios.py
"""
import numpy as np
import pandas as pd

OUT = "reports/uniqueship"
CLS = ["SMALL", "MEDIUM", "LARGE", "BACKGROUND"]
GRADE = np.round(np.exp(np.linspace(np.log(0.5), np.log(8), 25)), 3)


MODO = "todas"


def metricas(df, w):
    P = df[CLS].values
    if MODO == "todas":  # w multiplica a probabilidade de SMALL contra todas as classes
        pr = np.argmax(P * np.array([w, 1, 1, 1]), 1)
    else:  # "só fundo": w só decide entre SMALL e fundo; MEDIUM e LARGE não mudam
        pr = np.argmax(P, 1)
        troca = (pr == 3) & (P[:, 0] * w > P[:, 3])
        volta = (pr == 0) & (P[:, 0] * w <= P[:, 3])
        pr[troca], pr[volta] = 0, 3
    y = df.real.values
    rec = np.array([(pr[y == i] == i).mean() * 100 if (y == i).any() else np.nan for i in range(4)])
    r = np.nan_to_num(rec[~np.isnan(rec)])
    sp = np.sqrt(r.mean() * (np.prod(r / 100) ** (1 / len(r)) * 100))
    return {"SP": sp, **{f"R_{c}": x for c, x in zip(CLS, rec)},
            "SMALL → fundo %": (pr[y == 0] == 3).mean() * 100,
            "fundo → SMALL %": (pr[y == 3] == 0).mean() * 100,
            "fundo novo → SMALL %": (pr[df.fundo_novo.values] == 0).mean() * 100}


Pb = pd.read_parquet(f"{OUT}/limiar_small_prob.parquet")
ANT = pd.read_csv(f"{OUT}/fundo_novo_resumo.csv")
ANT = ANT[(ANT.base == "piloto + fundo novo (teste)") & (ANT.condicao == "sem fundo novo")].groupby(["entrada", "modelo"]).R_SMALL.mean()

lin, cur = [], []
for MODO, (e, m, k) in [(md_, ch) for md_ in ("todas", "só fundo") for ch in Pb.groupby(["entrada", "modelo", "fold"]).groups]:
    g = Pb[(Pb.entrada == e) & (Pb.modelo == m) & (Pb.fold == k)]
    V, T = g[g.conjunto == "validação"], g[g.conjunto == "teste"]
    MV = pd.DataFrame([{"w": w, **metricas(V, w)} for w in GRADE])
    b1 = MV.loc[(MV.w - 1).abs().idxmin()]
    esc = {"A) maior SP": MV.loc[MV.SP.idxmax(), "w"],
           "B) máx. SMALL, fundo ≤ 3 pts abaixo": MV[MV.R_BACKGROUND >= b1.R_BACKGROUND - 3].sort_values("R_SMALL").w.iloc[-1],
           "C) SMALL de volta ao de antes": (MV[MV.R_SMALL >= ANT[(e, m)]].w.min() if (MV.R_SMALL >= ANT[(e, m)]).any()
                                             else MV.w.max()),
           "D) erros SMALL↔fundo iguais": MV.loc[(MV["SMALL → fundo %"] - MV["fundo → SMALL %"]).abs().idxmin(), "w"]}
    for nome, w in [("sem ajuste (w = 1)", 1.0), *esc.items()]:
        lin.append({"modo": MODO, "entrada": e, "modelo": m, "fold": k, "critério": nome, "w": w, **metricas(T, w)})
    for w in GRADE:
        cur.append({"modo": MODO, "entrada": e, "modelo": m, "fold": k, "w": w, **metricas(T, w)})
R = pd.DataFrame(lin)
R.to_csv(f"{OUT}/limiar_small_criterios.csv", index=False)
C = pd.DataFrame(cur).groupby(["modo", "entrada", "modelo", "w"]).mean(numeric_only=True).drop(columns="fold").reset_index()
C.to_csv(f"{OUT}/limiar_small_curva_media.csv", index=False)
pd.set_option("display.width", 250)
cols = ["w", "SP", "R_SMALL", "R_MEDIUM", "R_LARGE", "R_BACKGROUND", "SMALL → fundo %", "fundo novo → SMALL %"]
print("SMALL do modelo sem fundo novo (alvo do critério C):", ANT.round(1).to_dict())
print(R.groupby(["modo", "entrada", "modelo", "critério"], sort=False)[cols].mean().round(1).to_string())
print("\ncurva no teste (média dos folds), alguns pontos:")
print(C[C.w.isin(GRADE[[0, 6, 8, 12, 14, 16, 18, 24]])].set_index(["modo", "entrada", "modelo", "w"])[cols[1:]].round(1).to_string())
print("FIM")
