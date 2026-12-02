"""Treina os modelos LOFAR (MLP, SVM, RF, BiGRU) DENTRO da UniqueShip e testa (1) na metade de teste da UniqueShip e
(2) no IARA inteiro (1.706 gravações, A–E), sem nenhum dado do IARA no treino.

Dois particionamentos (--split), como split_navio x split_id no IARA:
  navio:    grupo = MMSI (nenhum navio no treino e no teste); background = dia
  passagem: grupo = passagem (o mesmo navio pode ter passagens no treino e no teste; controle do quanto o modelo
            "decora navios", equivalente ao split por gravação do IARA)
Folds: 5x2cv agrupado, como o split por navio do IARA (reports/split_navio/folds.csv):
  StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=rep), rep = 0..4; estratificado pela classe da passagem.
  Treino do fold k = teste do fold irmão (k ^ 1). Definição em reports/uniqueship/folds_uniqueship_<split>.csv.

Modelos, hiperparâmetros e entrada: idênticos a scratch/uniqueship/avaliar_lofar_iara.py (que reproduz os experimentos
multirep/split_navio_*_lofar_4c): LOFAR NORM_L2 por quadro, média de 10 quadros (janelas de 5,12 s); voto por
passagem/gravação.

Saídas:
  reports/uniqueship/treino_us_<split>_<modelo>_pred.parquet: fold, base (UniqueShip/IARA), id, real, predição, votos
  reports/uniqueship/treino_us_resumo.csv: SP e recalls por split, fold, modelo e base de teste
  results/trainings/uniqueship/<split>/<modelo>/fold_<k>.joblib: o modelo treinado (scaler, Nyström, classificador ou
      state_dict da rede), para reaplicar sem retreinar

Rodar no container iara-dev, na raiz:
    python scratch/uniqueship/treinar_uniqueship.py --split navio [--models mlp,svm,rf,bigru]
"""
import argparse
import os
import pickle
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from avaliar_lofar_iara import (CLS, CACHES, cache_uniqueship, matrices, prever_lotes, sp_recalls, treinar,  # noqa: E402
                                treinar_bigru, votar)
from eval_ship_split_5x2cv import metadata  # noqa: E402

OUT = "reports/uniqueship"
MODELOS = "results/trainings/uniqueship"


def fazer_folds(P, split):
    y = P.classe.map({c: i for i, c in enumerate(CLS)}).values
    if split == "navio":
        grupo = np.where(P.MMSI > 0, P.MMSI.astype(str), "bg_" + P.t0.str[:10])
    else:
        grupo = P.index.astype(str).values
    linhas = []
    for rep in range(5):
        sgkf = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=rep)
        for meia, (_, te) in enumerate(sgkf.split(P.index, y, grupo)):
            k = 2 * rep + meia
            linhas.append(pd.DataFrame({"fold": k, "passagem": P.index[te], "Subset": "test"}))
            linhas.append(pd.DataFrame({"fold": k ^ 1, "passagem": P.index[te], "Subset": "trn"}))
    F = pd.concat(linhas, ignore_index=True)
    F["classe"] = P.loc[F.passagem, "classe"].values
    F["grupo"] = pd.Series(grupo, index=P.index).loc[F.passagem].values
    for k, d in F.groupby("fold"):  # nenhum navio/dia dos dois lados
        assert not set(d[d.Subset == "trn"].grupo) & set(d[d.Subset == "test"].grupo), k
    return F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="mlp,svm,rf,bigru")
    ap.add_argument("--split", default="navio", choices=["navio", "passagem"])
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    P = pd.read_csv("data/uniqueship/piloto_passagens.csv", index_col="passagem")
    P = P[P.completa & (P.classe != "DESCARTADO")]
    P = P[[os.path.exists(f"data/uniqueship_processed/lofar/{p}.npy") for p in P.index]]
    U = cache_uniqueship(P.index.tolist())
    P = P[[len(U[p]) > 0 for p in P.index]]  # passagem com < 10 quadros (arquivo cortado) não tem janela de 5,12 s
    yU = P.classe.map({c: i for i, c in enumerate(CLS)})
    FOLDS = f"{OUT}/folds_uniqueship_{args.split}.csv"
    if os.path.exists(FOLDS):
        F = pd.read_csv(FOLDS)
    else:
        F = fazer_folds(P, args.split)
        F.to_csv(FOLDS, index=False)
    comp = [len(set(P.loc[F[(F.fold == k) & (F.Subset == "trn")].passagem, "MMSI"]) &
                set(P.loc[F[(F.fold == k) & (F.Subset == "test")].passagem, "MMSI"]) - {0}) for k in range(10)]
    print(f"split {args.split}: navios no treino e no teste ao mesmo tempo, por fold: {comp}", flush=True)
    print(F[F.Subset == "test"].groupby(["fold", "classe"]).size().unstack().to_string(), flush=True)

    with open(CACHES["lofar"][0], "rb") as fh:
        I = pickle.load(fh)  # IARA: {ID: janelas de 5,12 s}
    m = metadata()
    yI = {int(i): int(t) for i, t in m.Target.items()}
    Xi, _, fi = matrices(I, yI)

    fp_res = f"{OUT}/treino_us_resumo.csv"
    resumo = pd.read_csv(fp_res) if os.path.exists(fp_res) else pd.DataFrame(columns=["split", "modelo", "fold", "base"])
    for modelo in args.models.split(","):
        saidas = []
        for k in range(10):
            t1 = time.time()
            tr = {int(p): int(yU[p]) for p in F[(F.fold == k) & (F.Subset == "trn")].passagem}
            te = {int(p): int(yU[p]) for p in F[(F.fold == k) & (F.Subset == "test")].passagem}
            if modelo == "bigru":
                g = treinar_bigru(U, tr, k)
                vu, vi = votar(*g(U, te)), votar(*g(I, yI))
            else:
                Xtr, ytr, _ = matrices(U, tr)
                Xte, _, fte = matrices(U, te)
                g = treinar(modelo, Xtr, ytr, k)
                vu, vi = votar(fte, prever_lotes(g, Xte)), votar(fi, prever_lotes(g, Xi))
            dm = f"{MODELOS}/{args.split}/{modelo}"
            os.makedirs(dm, exist_ok=True)
            joblib.dump({**g.objetos, "fold": k, "split": args.split, "folds_csv": FOLDS,
                         "entrada": "LOFAR NORM_L2 por quadro, média de 10 quadros (5,12 s), 1024 faixas"},
                        f"{dm}/fold_{k}.joblib", compress=3)
            for base, v, real in [("UniqueShip (teste)", vu, te), ("IARA (todo)", vi, yI)]:
                v["real"] = v.id.map(real).values
                sp, rec = sp_recalls(v.real.values, v.pred.values)
                saidas.append(v.assign(fold=k, base=base))
                resumo = resumo[~((resumo.split == args.split) & (resumo.modelo == modelo) & (resumo.fold == k) &
                                  (resumo.base == base))]
                resumo = pd.concat([resumo, pd.DataFrame([{"split": args.split, "modelo": modelo, "fold": k,
                                                           "base": base, "SP": sp,
                                                           **{f"R_{c}": r for c, r in zip(CLS, rec)}}])],
                                   ignore_index=True)
            r = resumo[(resumo.split == args.split) & (resumo.modelo == modelo) & (resumo.fold == k)].set_index("base")
            ru, ri = r.loc["UniqueShip (teste)"], r.loc["IARA (todo)"]
            rec_i = " / ".join(f"{ri['R_' + c]:.0f}" for c in CLS)
            print(f"{modelo} fold {k}: SP UniqueShip {ru.SP:.1f} | IARA {ri.SP:.1f} (recalls IARA {rec_i}) "
                  f"em {time.time() - t1:.0f}s", flush=True)
            resumo.to_csv(fp_res, index=False)
        pd.concat(saidas).to_parquet(f"{OUT}/treino_us_{args.split}_{modelo}_pred.parquet", index=False)
    print("FIM")


if __name__ == "__main__":
    main()
