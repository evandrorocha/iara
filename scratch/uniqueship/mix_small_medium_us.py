"""Experimento mix_small_medium na UniqueShip: classes MIX_SMALL_MEDIUM (navios < 100 m), LARGE e BACKGROUND.

Grade: 4 extrações (LOFAR, MEL, HHT modificada, DEMON) × 4 modelos (MLP, SVM, RF, BiGRU) = 16 modelos de 3 classes.
Para comparar com o problema de 4 classes nas MESMAS condições, cada combinação também é treinada com 4 classes
(SMALL, MEDIUM, LARGE, BACKGROUND), e as previsões SMALL/MEDIUM são juntadas depois do voto ("4 classes, juntando").

Rótulos de 3 classes: 0 = MIX_SMALL_MEDIUM (SMALL e MEDIUM do piloto, < 100 m), 1 = LARGE, 2 = BACKGROUND.

Protocolo (o de treinar_uniqueship.py / treinar_hht_us.py):
  * split por navio, 5x2cv, folds de reports/uniqueship/folds_uniqueship_navio.csv (background agrupado por dia);
  * só passagens com as quatro extrações; 20 janelas centrais por passagem em todas as extrações (a HHT da UniqueShip
    só tem essas 20), como no NB50;
  * modelos e hiperparâmetros de avaliar_lofar_iara.py: MLP h32-16 (35 épocas), SVM Nyström 2000 + SGD hinge,
    RF 100 árvores (class_weight balanced), BiGRU + atenção (sequências de 15 janelas, passo 5);
  * voto por passagem (empate -> 1ª janela).
Extrações:
  lofar  cache_lofar_5s.pkl  (NORM_L2 por quadro, média de 10 quadros = 5,12 s, 1024 faixas até 8 kHz)
  mel    cache_mel_5s.pkl    (256 mels até 8 kHz, NORM_L2 por quadro, 5,12 s)
  hht    hht_mod_emd_us.pkl  (HHT modificada, EMD, 256 faixas 1–1000 Hz, janelas de 2,56 s a cada 5,12 s)
  demon  demon/<passagem>.npy (banda 1–2 kHz, 253 frequências 0,4–25 Hz, janelas de 10,24 s a cada 5,12 s)
Teste secundário: o IARA inteiro (transferência; todas as janelas; caches cache_lofar.pkl,
cache_fusion_mel_demon.pkl['mel'|'demon'], cache_hht_modificada_emd.pkl).

Saídas:
  reports/uniqueship/mix_small_medium_us_resumo.csv: entrada, modelo, classes (3/4), fold, base, SP3 (3 classes; no
      modelo de 4 classes depois de juntar), SP4 (só no de 4 classes), recalls de 3 classes, acerto da MIX por classe
      original (SMALL/MEDIUM)
  reports/uniqueship/mix_small_medium_us_<entrada>_<modelo>_<classes>c_pred.parquet: votos por passagem/gravação
  results/trainings/uniqueship_mix_small_medium/<entrada>/<modelo>_<classes>c/fold_<k>.joblib

Rodar no container iara-dev, na raiz:
    python scratch/uniqueship/mix_small_medium_us.py [--entradas lofar,mel,hht,demon] [--models mlp,svm,rf,bigru]
                                                     [--classes 3,4]
"""
import argparse
import os
import pickle
import sys
import time
from collections import Counter

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from avaliar_lofar_iara import (DEVICE, BiGRUAttention, DataLoader, PyTorchFusionMLP, SequentialDataset,  # noqa: E402
                                StandardScaler, matrices, prepare_sequences, prever_lotes, treinar)
from eval_ship_split_5x2cv import metadata  # noqa: E402

OUT = "reports/uniqueship"
MODELOS = "results/trainings/uniqueship_mix_small_medium"
UP = "data/uniqueship_processed"
IP = "data/iara_processed"
CLS3 = ["MIX_SMALL_MEDIUM", "LARGE", "BACKGROUND"]
CLS4 = ["SMALL", "MEDIUM", "LARGE", "BACKGROUND"]
DE4 = {0: 0, 1: 0, 2: 1, 3: 2}
N_JAN = 20


# --- dados ----------------------------------------------------------------------------------------------------------
def centrais(W):
    i = max(0, (len(W) - N_JAN) // 2)
    return np.ascontiguousarray(W[i:i + N_JAN], dtype=np.float32)


def carregar_us(ent, ids):
    if ent == "demon":
        return {p: centrais(np.load(f"{UP}/demon/{p}.npy")) for p in ids if os.path.exists(f"{UP}/demon/{p}.npy")}
    fp = {"lofar": "cache_lofar_5s.pkl", "mel": "cache_mel_5s.pkl", "hht": "hht_mod_emd_us.pkl"}[ent]
    D = pd.read_pickle(f"{UP}/{fp}")
    return {int(p): centrais(v) for p, v in D.items() if int(p) in ids and len(v) > 0}


def carregar_iara(ent, ids):
    if ent in ("mel", "demon"):
        with open(f"{IP}/cache_fusion_mel_demon.pkl", "rb") as fh:
            D = pickle.load(fh)[ent]
    else:
        with open(f"{IP}/{'cache_lofar.pkl' if ent == 'lofar' else 'cache_hht_modificada_emd.pkl'}", "rb") as fh:
            D = pickle.load(fh)
    return {int(k): np.asarray(v, np.float32) for k, v in D.items() if int(k) in ids and len(v) > 0}


# --- modelos --------------------------------------------------------------------------------------------------------
def treinar_mlp(Xtr, ytr, k, nc):
    """Igual a avaliar_lofar_iara.treinar('mlp'), com nc saídas."""
    np.random.seed(k); torch.manual_seed(k); torch.cuda.manual_seed_all(k)  # noqa: E702
    sc = StandardScaler().fit(Xtr)
    Xs = sc.transform(Xtr)
    w = len(ytr) / (nc * np.bincount(ytr, minlength=nc).astype(np.float32) + 1e-6)
    Xt = torch.tensor(Xs, dtype=torch.float32, device=DEVICE)
    yt = torch.tensor(ytr, dtype=torch.long, device=DEVICE)
    model = PyTorchFusionMLP(in_features=Xs.shape[1], num_classes=nc, hidden=[32, 16], dropout=0.2).to(DEVICE)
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
    prever.objetos = {"scaler": sc, "state_dict": {a: b.cpu() for a, b in model.state_dict().items()},
                      "arquitetura": f"PyTorchFusionMLP(in_features={Xs.shape[1]}, num_classes={nc}, hidden=[32, 16], "
                                     "dropout=0.2)"}
    return prever


def treinar_bigru(cache, tr, k, nc, seq_len=15, stride=5, epochs=15, batch_size=128, lr=3e-4):
    """Igual a avaliar_lofar_iara.treinar_bigru, com nc saídas."""
    np.random.seed(k); torch.manual_seed(k); torch.cuda.manual_seed_all(k)  # noqa: E702
    trs, trt, trf, scaler = prepare_sequences(cache, tr, seq_len=seq_len, stride=stride, is_train=True)
    loader = DataLoader(SequentialDataset(trs, trt, trf), batch_size=batch_size, shuffle=True, drop_last=True)
    model = BiGRUAttention(input_dim=trs.shape[2], hidden_size=128, num_layers=2, num_classes=nc, dropout=0.3).to(DEVICE)
    w = 1.0 / (np.bincount(trt, minlength=nc) + 1e-6)
    w = w / w.sum() * nc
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
        ids, preds = [], []
        chaves = list(files)
        for i in range(0, len(chaves), 500):
            sub = {c: files[c] for c in chaves[i:i + 500]}
            xs, _, fs, _ = prepare_sequences(cache_x, sub, seq_len=seq_len, stride=stride, scaler=scaler, is_train=False)
            if len(xs) == 0:
                continue
            with torch.no_grad():
                for j in range(0, len(xs), 1024):
                    preds.append(model(torch.from_numpy(xs[j:j + 1024]).float().to(DEVICE)).argmax(1).cpu().numpy())
            ids += list(fs)
        return np.asarray(ids), np.concatenate(preds)
    prever.objetos = {"scaler": scaler, "state_dict": {a: b.cpu() for a, b in model.state_dict().items()},
                      "arquitetura": f"BiGRUAttention(input_dim={trs.shape[2]}, hidden_size=128, num_layers=2, "
                                     f"num_classes={nc}, dropout=0.3); sequências de 15 janelas, passo 5"}
    return prever


# --- avaliação ------------------------------------------------------------------------------------------------------
def votar(arquivos, pred, nc):
    df = pd.DataFrame({"id": arquivos, "p": pred})
    linhas = []
    for i, g in df.groupby("id", sort=False):
        c = Counter(g.p.tolist())
        v = c.most_common(1)[0][0]
        linhas.append((i, v, len(g), *[c[j] / len(g) for j in range(nc)]))
    return pd.DataFrame(linhas, columns=["id", "pred", "n_janelas", *[f"voto_{c}" for c in (CLS3 if nc == 3 else CLS4)]])


def sp(y, p, nc):
    rec = np.array([np.mean(p[y == c] == c) if np.any(y == c) else np.nan for c in range(nc)])
    r = rec[~np.isnan(rec)]
    return np.sqrt(r.mean() * np.prod(r) ** (1 / len(r))) * 100, rec * 100


def metricas(real4, pred, nc):
    """real4: classe original (4 classes); pred: previsão do modelo (nc classes)."""
    real3 = pd.Series(real4).map(DE4).values
    p3 = pd.Series(pred).map(DE4).values if nc == 4 else pred
    sp3, rec3 = sp(real3, p3, 3)
    d = {"SP3": sp3, **{f"R_{c}": r for c, r in zip(CLS3, rec3)}}
    d["SP4"] = sp(real4, pred, 4)[0] if nc == 4 else np.nan
    for c4, nome in [(0, "SMALL"), (1, "MEDIUM")]:
        m = real4 == c4
        d[f"MIX acerta {nome}"] = np.mean(p3[m] == 0) * 100 if m.any() else np.nan
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entradas", default="lofar,mel,hht,demon")
    ap.add_argument("--models", default="mlp,svm,rf,bigru")
    ap.add_argument("--classes", default="3,4")
    ap.add_argument("--split", default="navio", choices=["navio", "passagem"])
    ap.add_argument("--sem-iara", action="store_true", help="não aplica os modelos ao IARA")
    a = ap.parse_args()
    suf = "" if a.split == "navio" else "_passagem"
    fp_res = f"{OUT}/mix_small_medium_us{suf}_resumo.csv"

    P = pd.read_csv("data/uniqueship/piloto_passagens.csv", index_col="passagem")
    F = pd.read_csv(f"{OUT}/folds_uniqueship_{a.split}.csv")
    y4U = {int(p): CLS4.index(c) for p, c in P.classe.items() if c in CLS4}
    ok = set(F.passagem.astype(int))
    for ent in ["lofar", "mel", "hht", "demon"]:  # passagens com as quatro extrações
        ok &= set(carregar_us(ent, ok))
    print(f"{len(ok)} passagens com as quatro extrações:",
          pd.Series([CLS4[y4U[p]] for p in ok]).value_counts().to_dict(), flush=True)
    m = metadata()
    y4I = {int(i): int(t) for i, t in m.Target.items()}

    resumo = pd.read_csv(fp_res) if os.path.exists(fp_res) else pd.DataFrame(
        columns=["entrada", "modelo", "classes", "fold", "base"])
    for nc in [int(c) for c in a.classes.split(",")]:
        rot = (lambda c4: DE4[c4]) if nc == 3 else (lambda c4: c4)
        for ent in a.entradas.split(","):
            U = carregar_us(ent, ok)
            I = {} if a.sem_iara else carregar_iara(ent, set(y4I))
            yI = {i: rot(t) for i, t in y4I.items() if i in I}
            Xi, _, fii = matrices(I, yI) if I else (np.zeros((0, 1)), None, [])
            print(f"== {nc} classes, {ent}: UniqueShip {len(U)} × {next(iter(U.values())).shape}; "
                  f"IARA {len(I)} gravações, {len(Xi)} janelas", flush=True)
            for modelo in a.models.split(","):
                saidas = []
                for k in range(10):
                    t1 = time.time()
                    tr = {p: rot(y4U[p]) for p in F[(F.fold == k) & (F.Subset == "trn")].passagem.astype(int) if p in U}
                    te = {p: rot(y4U[p]) for p in F[(F.fold == k) & (F.Subset == "test")].passagem.astype(int) if p in U}
                    if modelo == "bigru":
                        g = treinar_bigru(U, tr, k, nc)
                        vu = votar(*g(U, te), nc)
                        vi = None if a.sem_iara else votar(*g(I, yI), nc)
                    else:
                        Xtr, ytr, _ = matrices(U, tr)
                        Xte, _, fte = matrices(U, te)
                        g = treinar_mlp(Xtr, ytr, k, nc) if modelo == "mlp" else treinar(modelo, Xtr, ytr, k)
                        vu = votar(fte, prever_lotes(g, Xte), nc)
                        vi = None if a.sem_iara else votar(fii, prever_lotes(g, Xi), nc)
                    dm = f"{MODELOS}{suf}/{ent}/{modelo}_{nc}c"
                    os.makedirs(dm, exist_ok=True)
                    joblib.dump({**g.objetos, "fold": k, "classes": CLS3 if nc == 3 else CLS4, "entrada": ent,
                                 "janelas": f"{N_JAN} centrais por passagem"}, f"{dm}/fold_{k}.joblib", compress=3)
                    txt = []
                    for base, v, r4 in [("UniqueShip (teste)", vu, y4U), ("IARA (todo)", vi, y4I)]:
                        if v is None:
                            continue
                        v["real_4c"] = v.id.map(r4).values
                        saidas.append(v.assign(fold=k, base=base))
                        d = metricas(v.real_4c.values, v.pred.values, nc)
                        chave = ((resumo.entrada == ent) & (resumo.modelo == modelo) & (resumo.classes == nc) &
                                 (resumo.fold == k) & (resumo.base == base))
                        resumo = pd.concat([resumo[~chave], pd.DataFrame([{"entrada": ent, "modelo": modelo,
                                                                           "classes": nc, "fold": k, "base": base,
                                                                           **d}])], ignore_index=True)
                        recs = " / ".join(f"{d['R_' + c]:.0f}" for c in CLS3)
                        txt.append(f"{base} SP3 {d['SP3']:.1f} ({recs})")
                    resumo.to_csv(fp_res, index=False)
                    print(f"{nc}c {ent} {modelo} fold {k}: {' | '.join(txt)} em {time.time() - t1:.0f}s", flush=True)
                pd.concat(saidas).to_parquet(f"{OUT}/mix_small_medium_us{suf}_{ent}_{modelo}_{nc}c_pred.parquet", index=False)
                r = resumo[(resumo.entrada == ent) & (resumo.modelo == modelo) & (resumo.classes == nc)]
                print(f"== {nc}c {ent} {modelo}: " + " | ".join(f"{b} SP3 {g.SP3.mean():.1f}"
                                                              for b, g in r.groupby("base")), flush=True)
            del U, I, Xi
    print("FIM", flush=True)


if __name__ == "__main__":
    main()
