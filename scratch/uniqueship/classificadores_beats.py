"""Que classificador usar em cima dos embeddings do BEATs congelado? (IARA -> IARA, split por navio, mesmos 10 folds)

Entrada: data/iara_processed/beats_emb.pkl (12 trechos de 10 s × 768 por gravação; extrair_beats.py).
Classificadores (StandardScaler antes de todos, exceto RF):
  logistica  regressão logística multinomial, class_weight balanced, C ∈ {0,01; 0,1; 1}
  svm_rbf    SVC kernel RBF, class_weight balanced, C ∈ {1; 10}, gamma 'scale'
  mlp        MLP (sklearn), uma camada oculta ∈ {64; 256}, alpha ∈ {1e-3; 1e-2}, early stopping; treino com
             sobreamostragem até classes iguais (o MLPClassifier não tem class_weight)
  rf         Random Forest 500 árvores, class_weight balanced_subsample, min_samples_leaf ∈ {1; 5}
Hiperparâmetros escolhidos DENTRO da metade de treino de cada fold: GridSearchCV com GroupKFold(3) por navio, nota =
acurácia balanceada por trecho. O teste só é usado depois. Classe da gravação = voto dos trechos (empate -> média
dos escores do classificador).

Saídas: reports/uniqueship/beats_classificadores_resumo.csv, beats_classificadores_pred.parquet
Rodar no host ou no container, na raiz:  python scratch/uniqueship/classificadores_beats.py
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from avaliar_lofar_iara import CLS, FOLDS_CSV, fold_files, sp_recalls  # noqa: E402
from eval_ship_split_5x2cv import metadata  # noqa: E402

OUT = "reports/uniqueship"


class MLPBalanceado(BaseEstimator, ClassifierMixin):
    def __init__(self, hidden=64, alpha=1e-3, seed=0):
        self.hidden, self.alpha, self.seed = hidden, alpha, seed

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        n = np.bincount(y).max()
        idx = np.concatenate([rng.choice(np.flatnonzero(y == c), n, replace=True) for c in np.unique(y)])
        self.m_ = MLPClassifier((self.hidden,), alpha=self.alpha, early_stopping=True, max_iter=300,
                                random_state=self.seed).fit(X[idx], y[idx])
        self.classes_ = self.m_.classes_
        return self

    def predict(self, X):
        return self.m_.predict(X)

    def predict_proba(self, X):
        return self.m_.predict_proba(X)


def modelos(k):
    return {
        "logistica": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")),
                      {"logisticregression__C": [0.01, 0.1, 1]}),
        "svm_rbf": (make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced")),
                    {"svc__C": [1, 10]}),
        "mlp": (make_pipeline(StandardScaler(), MLPBalanceado(seed=k)),
                {"mlpbalanceado__hidden": [64, 256], "mlpbalanceado__alpha": [1e-3, 1e-2]}),
        "rf": (RandomForestClassifier(500, class_weight="balanced_subsample", n_jobs=-1, random_state=k),
               {"min_samples_leaf": [1, 5]}),
    }


def escores(clf, X):
    if hasattr(clf, "predict_proba"):
        try:
            return clf.predict_proba(X)
        except AttributeError:
            pass
    return clf.decision_function(X)


E = {k: v for k, v in pd.read_pickle("data/iara_processed/beats_emb.pkl").items() if len(v)}
m = metadata()
navio = pd.Series(np.where(m["Ship ID"] == "-", "bg_" + m.index.astype(str), m["Ship ID"]), index=m.index)
FI = pd.read_csv(FOLDS_CSV)


def mat(d):
    ids = [i for i in d if i in E]
    X = np.vstack([E[i] for i in ids])
    f = np.concatenate([[i] * len(E[i]) for i in ids])
    return X, np.array([d[i] for i in f]), f


fp_res = f"{OUT}/beats_classificadores_resumo.csv"
res, preds = [], []
for k in range(10):
    tr = fold_files(FI, "split_navio", k, "trn")
    te = fold_files(FI, "split_navio", k, "test")
    X, y, f = mat(tr)
    Xt, yt, ft = mat(te)
    g = navio.reindex(f).values
    for nome, (est, grade) in modelos(k).items():
        t0 = time.time()
        gs = GridSearchCV(est, grade, cv=GroupKFold(3), scoring="balanced_accuracy", n_jobs=-1 if nome != "rf" else 1)
        gs.fit(X, y, groups=g)
        s = escores(gs.best_estimator_, Xt)
        voto = s.argmax(1)
        d = pd.DataFrame(s, columns=[f"s_{c}" for c in CLS]).assign(id=ft, voto=voto)
        linhas = []
        for i, gi in d.groupby("id", sort=False):
            cont = np.bincount(gi.voto, minlength=4) + 1e-3 * gi[[f"s_{c}" for c in CLS]].mean().values
            linhas.append({"id": i, "pred": int(cont.argmax()), "real": te[i]})
        v = pd.DataFrame(linhas)
        sp, rec = sp_recalls(v.real.values, v.pred.values)
        res.append({"classificador": nome, "fold": k, "SP": sp, "hiper": str(gs.best_params_),
                    **{f"R_{c}": r for c, r in zip(CLS, rec)}})
        preds.append(v.assign(fold=k, classificador=nome))
        pd.DataFrame(res).to_csv(fp_res, index=False)
        print(f"{nome} fold {k}: SP {sp:.1f} (recalls {' / '.join(f'{r:.0f}' for r in rec)}) {gs.best_params_} "
              f"em {time.time() - t0:.0f}s", flush=True)
pd.concat(preds).to_parquet(f"{OUT}/beats_classificadores_pred.parquet", index=False)
R = pd.DataFrame(res)
print(R.groupby("classificador")[["SP", "R_SMALL", "R_MEDIUM", "R_LARGE", "R_BACKGROUND"]].mean().round(1).to_string())
print("FIM")
