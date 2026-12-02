"""Testa na UniqueShip os modelos LOFAR treinados no IARA, sem retreino na UniqueShip (MLP, SVM, RF, BiGRU).

Treino: os mesmos 10 folds do split por navio do IARA (reports/split_navio/folds.csv; metade da base por fold), com os
mesmos hiperparâmetros e a mesma entrada dos experimentos results/trainings/multirep/split_navio_{mlp,svm2000,rf}_lofar_4c:
  * entrada: LOFAR com NORM_L2 por quadro (lofar_c5de...), média de 10 quadros = janelas de 5,12 s (cache_lofar.pkl)
  * BiGRU + atenção h128, sequências de 15 janelas com passo 5 (eval_ship_split_nn_5x2cv.run_bigru)
  * MLP h32-16 (eval_ship_split_nn_5x2cv.run_mlp), SVM Nyström 2000 + SGD e RF 100 árvores
    (eval_ship_split_5x2cv.fit_predict)
Cada fold treinado é aplicado (1) à sua metade de teste do IARA, para conferir que reproduz o resultado salvo, e
(2) a todas as passagens da UniqueShip, nenhuma vista no treino. Voto por passagem = classe mais votada entre as janelas
(empate -> a da primeira janela), igual a notebooks/src/iara_results.py.

UniqueShip: data/uniqueship_processed/lofar/<passagem>.npy (LOFAR sem normalização, mesma grade do IARA); aqui recebe a
NORM_L2 por quadro e a média em blocos de 10 quadros (cache em data/uniqueship_processed/cache_lofar_5s.pkl).

Saídas (reports/uniqueship/):
  lofar_iara_<modelo>_passagens.parquet: fold, passagem, classe real, predição, nº de janelas, concordância, votos por classe
  lofar_iara_resumo.csv: SP e recalls por fold e modelo, no teste do IARA e na UniqueShip

Rodar no container iara-dev, na raiz:  python scratch/uniqueship/avaliar_lofar_iara.py [--models mlp,svm,rf]
"""
import argparse
import os
import pickle
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.ensemble import RandomForestClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(RAIZ, "scratch"))
from eval_ship_split_5x2cv import CACHES, FOLDS_CSV, fold_files, matrices  # noqa: E402
from eval_fusion_mel_demon_5x2cv import PyTorchFusionMLP  # noqa: E402
from eval_bigru_lofar_multiclass_5x2cv import BiGRUAttention, SequentialDataset, prepare_sequences  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from iara.processing.analysis import Normalization  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLS = ["SMALL", "MEDIUM", "LARGE", "BACKGROUND"]
OUT = "reports/uniqueship"
LOTE = 50_000  # janelas por lote na predição (o SVM expande para 2000 colunas)


def sp_recalls(y, p):
    rec = np.array([np.mean(p[y == c] == c) if np.any(y == c) else np.nan for c in range(4)])
    r = rec[~np.isnan(rec)]
    sp = np.sqrt(r.mean() * np.prod(r) ** (1 / len(r))) * 100
    return sp, rec * 100


# --- UniqueShip no formato do cache_lofar.pkl ----------------------------------------------------------------------
def cache_uniqueship(passagens):
    fp = "data/uniqueship_processed/cache_lofar_5s.pkl"
    C = pd.read_pickle(fp) if os.path.exists(fp) else {}
    novos = [p for p in passagens if p not in C]
    for p in novos:
        S = np.load(f"data/uniqueship_processed/lofar/{p}.npy").astype(np.float64)
        N = np.nan_to_num(Normalization.NORM_L2.apply(S.T).T)  # por quadro, como lofar_c5de...
        n = len(N) // 10
        C[p] = N[:n * 10].reshape(n, 10, 1024).mean(1).astype(np.float32)
    if novos:
        pd.to_pickle(C, fp)
    return {p: C[p] for p in passagens}


def votar(arquivos, pred):
    """Classe mais votada por arquivo/passagem (empate -> a da primeira janela) e a fração de votos por classe."""
    df = pd.DataFrame({"id": arquivos, "p": pred})
    linhas = []
    for i, g in df.groupby("id", sort=False):
        c = Counter(g.p.tolist())
        v = c.most_common(1)[0][0]
        linhas.append((i, v, len(g), c[v] / len(g), *[c[k] / len(g) for k in range(4)]))
    return pd.DataFrame(linhas, columns=["id", "pred", "n_janelas", "concordancia", *[f"voto_{c}" for c in CLS]])


# --- modelos (mesmo código e hiperparâmetros dos experimentos multirep) ---------------------------------------------
def treinar(modelo, Xtr, ytr, k):
    if modelo == "rf":
        clf = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1).fit(Xtr, ytr)
        f = lambda X: clf.predict(X)  # noqa: E731
        f.objetos = {"rf": clf}
        return f
    sc = StandardScaler().fit(Xtr)
    Xs = sc.transform(Xtr)
    if modelo == "svm":
        ny = Nystroem(kernel="rbf", gamma=1.0 / (Xs.shape[1] * Xs.var()), n_components=2000, random_state=42, n_jobs=4)
        Z = ny.fit_transform(Xs)
        clf = SGDClassifier(loss="hinge", penalty="elasticnet", l1_ratio=0.15, alpha=1.0 / (2.0 * Xs.shape[0]),
                            max_iter=200, tol=1e-3, early_stopping=True, n_iter_no_change=5, class_weight="balanced",
                            random_state=42).fit(Z, ytr)
        f = lambda X: clf.predict(ny.transform(sc.transform(X)))  # noqa: E731
        f.objetos = {"scaler": sc, "nystroem": ny, "sgd": clf}
        return f
    # MLP: igual a eval_ship_split_nn_5x2cv.run_mlp (semente = fold)
    np.random.seed(k); torch.manual_seed(k); torch.cuda.manual_seed_all(k)
    counts = np.bincount(ytr, minlength=4)
    w = len(ytr) / (4 * counts.astype(np.float32) + 1e-6)
    Xt = torch.tensor(Xs, dtype=torch.float32, device=DEVICE)
    yt = torch.tensor(ytr, dtype=torch.long, device=DEVICE)
    model = PyTorchFusionMLP(in_features=Xs.shape[1], num_classes=4, hidden=[32, 16], dropout=0.2).to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-3)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=DEVICE))
    model.train()
    for _ in range(35):
        perm = torch.randperm(len(Xt), device=DEVICE)
        for i in range(0, len(Xt), 64):
            idx = perm[i:i + 64]
            if len(idx) < 2:
                continue
            opt.zero_grad()
            crit(model(Xt[idx]), yt[idx]).backward()
            opt.step()
    model.eval()

    def prever(X):
        with torch.no_grad():
            return model(torch.tensor(sc.transform(X), dtype=torch.float32, device=DEVICE)).argmax(1).cpu().numpy()
    prever.objetos = {"scaler": sc, "state_dict": {k_: v.cpu() for k_, v in model.state_dict().items()},
                      "arquitetura": "PyTorchFusionMLP(in_features=1024, num_classes=4, hidden=[32, 16], dropout=0.2)"}
    return prever


def treinar_bigru(cache, tr, k, seq_len=15, stride=5, epochs=15, batch_size=128, lr=3e-4):
    """Igual a eval_ship_split_nn_5x2cv.run_bigru; devolve uma função que prevê por sequência de 15 janelas."""
    np.random.seed(k); torch.manual_seed(k); torch.cuda.manual_seed_all(k)
    trs, trt, trf, scaler = prepare_sequences(cache, tr, seq_len=seq_len, stride=stride, is_train=True)
    loader = DataLoader(SequentialDataset(trs, trt, trf), batch_size=batch_size, shuffle=True, drop_last=True)
    model = BiGRUAttention(input_dim=trs.shape[2], hidden_size=128, num_layers=2, num_classes=4, dropout=0.3).to(DEVICE)
    counts = np.bincount(trt, minlength=4)
    w = 1.0 / (counts + 1e-6)
    w = w / w.sum() * 4
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=DEVICE))
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    model.train()
    for _ in range(epochs):
        for bx, by, _ in loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            opt.zero_grad()
            crit(model(bx), by).backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
        sch.step()
    model.eval()

    def prever(cache_x, files):
        """files: {id: classe}; processa em blocos de 500 arquivos para limitar a memória."""
        ids, preds = [], []
        chaves = list(files)
        for i in range(0, len(chaves), 500):
            sub = {c: files[c] for c in chaves[i:i + 500]}
            xs, _, fs, _ = prepare_sequences(cache_x, sub, seq_len=seq_len, stride=stride, scaler=scaler, is_train=False)
            with torch.no_grad():
                for j in range(0, len(xs), 1024):
                    preds.append(model(torch.from_numpy(xs[j:j + 1024]).float().to(DEVICE)).argmax(1).cpu().numpy())
            ids += list(fs)
        return np.asarray(ids), np.concatenate(preds)
    prever.objetos = {"scaler": scaler, "state_dict": {k_: v.cpu() for k_, v in model.state_dict().items()},
                      "arquitetura": "BiGRUAttention(input_dim=1024, hidden_size=128, num_layers=2, num_classes=4, "
                                     "dropout=0.3); sequências de 15 janelas, passo 5"}
    return prever


def prever_lotes(f, X):
    return np.concatenate([f(X[i:i + LOTE]) for i in range(0, len(X), LOTE)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="mlp,svm,rf")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    folds = pd.read_csv(FOLDS_CSV)
    with open(CACHES["lofar"][0], "rb") as fh:
        cache = pickle.load(fh)

    P = pd.read_csv("data/uniqueship/piloto_passagens.csv", index_col="passagem")
    P = P[P.completa & (P.classe != "DESCARTADO")]
    P = P[[os.path.exists(f"data/uniqueship_processed/lofar/{p}.npy") for p in P.index]]
    t0 = time.time()
    U = cache_uniqueship(P.index.tolist())
    P = P[[len(U[p]) > 0 for p in P.index]]  # passagem com < 10 quadros (arquivo cortado) não tem janela de 5,12 s
    Xu = np.vstack([U[p] for p in P.index])
    fu = np.concatenate([[p] * len(U[p]) for p in P.index])
    yreal = P.classe.map({c: i for i, c in enumerate(CLS)})
    print(f"UniqueShip: {len(P)} passagens, {len(Xu)} janelas de 5,12 s ({time.time() - t0:.0f}s)", flush=True)

    fp_res = f"{OUT}/lofar_iara_resumo.csv"
    resumo = pd.read_csv(fp_res) if os.path.exists(fp_res) else pd.DataFrame()
    for modelo in args.models.split(","):
        saidas = []
        for k in range(10):
            t1 = time.time()
            tr = fold_files(folds, "split_navio", k, "trn")
            te = fold_files(folds, "split_navio", k, "test")
            if modelo == "bigru":  # sequências de 15 janelas (76,8 s), passo de 5; voto por arquivo/passagem
                g = treinar_bigru(cache, tr, k)
                vi = votar(*g(cache, te))
                vu = votar(*g(U, {p: int(yreal[p]) for p in P.index}))
            else:
                Xtr, ytr, _ = matrices(cache, tr)
                Xte, yte, fte = matrices(cache, te)
                f = treinar(modelo, Xtr, ytr, k)
                # (1) teste do IARA: tem que bater com results/trainings/multirep/split_navio_<modelo>_lofar_4c
                vi = votar(fte, prever_lotes(f, Xte))
                # (2) UniqueShip
                vu = votar(fu, prever_lotes(f, Xu))
            sp_i, rec_i = sp_recalls(vi.id.map(te).values, vi.pred.values)
            vu["real"] = vu.id.map(yreal).values
            sp_u, rec_u = sp_recalls(vu.real.values, vu.pred.values)
            saidas.append(vu.rename(columns={"id": "passagem"}).assign(fold=k))
            for base, sp, rec in [("IARA (teste)", sp_i, rec_i), ("UniqueShip", sp_u, rec_u)]:
                resumo = pd.concat([resumo[~((resumo.get("modelo") == modelo) & (resumo.get("fold") == k) &
                                             (resumo.get("base") == base))] if len(resumo) else resumo,
                                    pd.DataFrame([{"modelo": modelo, "fold": k, "base": base, "SP": sp,
                                                   **{f"R_{c}": r for c, r in zip(CLS, rec)}}])], ignore_index=True)
            print(f"{modelo} fold {k}: SP IARA {sp_i:.1f} | UniqueShip {sp_u:.1f} "
                  f"(recalls {' / '.join(f'{r:.0f}' for r in rec_u)}) em {time.time() - t1:.0f}s", flush=True)
            resumo.to_csv(fp_res, index=False)
        pd.concat(saidas).to_parquet(f"{OUT}/lofar_iara_{modelo}_passagens.parquet", index=False)
    print("FIM")


if __name__ == "__main__":
    main()
