"""Previsões por gravação do LOFAR (MLP, NORM_L2) no IARA -> IARA, split por navio, mesmos 10 folds e sementes de
avaliar_lofar_iara.py (que só salvava as previsões na UniqueShip). Saída: reports/uniqueship/lofar_iara_iara_mlp_pred.parquet
Rodar no container iara-dev, na raiz:  python scratch/uniqueship/lofar_iara_pred.py
"""
import os, pickle, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from avaliar_lofar_iara import CACHES, FOLDS_CSV, fold_files, matrices, prever_lotes, sp_recalls, treinar, votar  # noqa: E402

folds = pd.read_csv(FOLDS_CSV)
with open(CACHES["lofar"][0], "rb") as fh:
    I = pickle.load(fh)
out = []
for k in range(10):
    tr, te = fold_files(folds, "split_navio", k, "trn"), fold_files(folds, "split_navio", k, "test")
    Xtr, ytr, _ = matrices(I, tr)
    Xte, _, fte = matrices(I, te)
    v = votar(fte, prever_lotes(treinar("mlp", Xtr, ytr, k), Xte))
    v["real"] = v.id.map(te).values
    sp, rec = sp_recalls(v.real.values, v.pred.values)
    print(f"fold {k}: SP {sp:.1f}", flush=True)
    out.append(v.assign(fold=k))
pd.concat(out).to_parquet("reports/uniqueship/lofar_iara_iara_mlp_pred.parquet", index=False)
print("FIM")
