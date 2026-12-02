"""A UniqueShip ajuda o IARA? Treino com IARA + UniqueShip, teste SÓ no IARA (mesmos 10 folds do split por navio).

Cada fold: treino = metade de treino do IARA (reports/split_navio/folds.csv) + passagens da UniqueShip (nenhuma
gravação do IARA de teste no treino); teste = metade de teste do IARA. Mesmos modelos e hiperparâmetros de
avaliar_lofar_iara.py (MLP h32-16; BiGRU + atenção, sequências de 15 janelas, passo 5).

Configurações:
  iara_sem_grave   só IARA, sem as faixas abaixo de 31 Hz (controle da opção 2a)
  misto            opção 1: IARA + UniqueShip, todas as classes
  misto_sem_grave  opção 2a: IARA + UniqueShip, sem as faixas abaixo de 31 Hz (7,8, 15,6 e 23,4 Hz)
  misto_norm_fundo opção 2b: IARA + UniqueShip, cada janela dividida pelo espectro médio do BACKGROUND de treino da
                   própria base (o "fundo" do local), depois NORM_L2 de novo
  misto_large      opção 3: IARA + só as passagens LARGE da UniqueShip
A linha de base (só IARA, espectro inteiro) já está em reports/uniqueship/lofar_iara_resumo.csv ('IARA (teste)').

UniqueShip: cache_lofar_5s.pkl (NORM_L2, janelas de 5,12 s). Para não afogar o IARA (~1/3 das janelas), cada passagem
entra com no máximo 20 janelas contíguas (102 s) do meio da passagem; a perda é ponderada por classe, como no IARA.
Depois de cortar faixas ou dividir pelo fundo, cada janela recebe NORM_L2 de novo.

Saídas: reports/uniqueship/treino_misto_resumo.csv (config, modelo, fold, SP, recalls)
        reports/uniqueship/treino_misto_<config>_<modelo>_pred.parquet
Rodar no container iara-dev, na raiz:
    python scratch/uniqueship/treino_misto.py [--configs misto,...] [--models mlp,bigru]
"""
import argparse
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from avaliar_lofar_iara import CLS, CACHES, FOLDS_CSV, fold_files, matrices, prever_lotes, sp_recalls, treinar, \
    treinar_bigru, votar  # noqa: E402

OUT = "reports/uniqueship"
FL = (np.arange(1024) + 1) * 7.8125
MAX_JAN = 20
OFFSET = 10_000_000  # chave das passagens da UniqueShip no cache combinado (não colide com os IDs do IARA)
CONFIGS = ["iara_sem_grave", "misto", "misto_sem_grave", "misto_norm_fundo", "misto_large"]


def l2(W):
    return (W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-12)).astype(np.float32)


def transformar(C, modo, fundo=None):
    if modo == "sem_grave":
        return {k: l2(v[:, FL >= 31]) for k, v in C.items()}
    if modo == "norm_fundo":
        return {k: l2(v / fundo) for k, v in C.items()}
    return C


def carregar_us():
    P = pd.read_csv("data/uniqueship/piloto_passagens.csv", index_col="passagem")
    P = P[P.completa & P.classe.isin(CLS)]
    U = pd.read_pickle("data/uniqueship_processed/cache_lofar_5s.pkl")
    C = {}
    for p in P.index:
        W = U.get(p)
        if W is None or len(W) == 0:
            continue
        i = max(0, (len(W) - MAX_JAN) // 2)
        C[OFFSET + int(p)] = np.ascontiguousarray(W[i:i + MAX_JAN], dtype=np.float32)
    del U
    y = {OFFSET + int(p): CLS.index(c) for p, c in P.classe.items() if OFFSET + int(p) in C}
    return C, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--models", default="mlp,bigru")
    args = ap.parse_args()

    folds = pd.read_csv(FOLDS_CSV)
    with open(CACHES["lofar"][0], "rb") as fh:
        I = pickle.load(fh)
    Cu, yu = carregar_us()
    print(f"UniqueShip: {len(Cu)} passagens, {sum(len(v) for v in Cu.values())} janelas; "
          f"IARA: {len(I)} gravações, {sum(len(v) for v in I.values())} janelas", flush=True)

    fp_res = f"{OUT}/treino_misto_resumo.csv"
    resumo = pd.read_csv(fp_res) if os.path.exists(fp_res) else pd.DataFrame(columns=["config", "modelo", "fold"])
    for cfg in args.configs.split(","):
        for modelo in args.models.split(","):
            saidas = []
            for k in range(10):
                t1 = time.time()
                tr = fold_files(folds, "split_navio", k, "trn")
                te = fold_files(folds, "split_navio", k, "test")
                usa_us = cfg.startswith("misto")
                tr_us = {p: c for p, c in yu.items() if cfg != "misto_large" or c == CLS.index("LARGE")} if usa_us else {}
                if cfg.endswith("sem_grave"):
                    Ci, Cu_ = transformar(I, "sem_grave"), transformar(Cu, "sem_grave")
                elif cfg == "misto_norm_fundo":  # fundo de cada base: média das janelas de BACKGROUND do treino
                    bg = CLS.index("BACKGROUND")
                    fi = np.vstack([I[f] for f, c in tr.items() if c == bg]).mean(0)
                    fu = np.vstack([Cu[p] for p, c in yu.items() if c == bg]).mean(0)
                    Ci, Cu_ = transformar(I, "norm_fundo", fi), transformar(Cu, "norm_fundo", fu)
                else:
                    Ci, Cu_ = I, Cu
                C = {**Ci, **{p: Cu_[p] for p in tr_us}}
                trc = {**tr, **tr_us}
                if modelo == "bigru":
                    g = treinar_bigru(C, trc, k)
                    v = votar(*g(Ci, te))
                else:
                    Xtr, ytr, _ = matrices(C, trc)
                    Xte, _, fte = matrices(Ci, te)
                    f = treinar(modelo, Xtr, ytr, k)
                    v = votar(fte, prever_lotes(f, Xte))
                v["real"] = v.id.map(te).values
                sp, rec = sp_recalls(v.real.values, v.pred.values)
                saidas.append(v.assign(fold=k))
                resumo = resumo[~((resumo.config == cfg) & (resumo.modelo == modelo) & (resumo.fold == k))]
                resumo = pd.concat([resumo, pd.DataFrame([{"config": cfg, "modelo": modelo, "fold": k, "SP": sp,
                                                           "n_us_passagens": len(tr_us),
                                                           **{f"R_{c}": r for c, r in zip(CLS, rec)}}])],
                                   ignore_index=True)
                resumo.to_csv(fp_res, index=False)
                print(f"{cfg} {modelo} fold {k}: SP IARA {sp:.1f} (recalls {' / '.join(f'{r:.0f}' for r in rec)}) "
                      f"em {time.time() - t1:.0f}s", flush=True)
                del C
            pd.concat(saidas).to_parquet(f"{OUT}/treino_misto_{cfg}_{modelo}_pred.parquet", index=False)
            r = resumo[(resumo.config == cfg) & (resumo.modelo == modelo)]
            print(f"== {cfg} {modelo}: SP {r.SP.mean():.1f} ± {r.SP.std():.1f}", flush=True)
    print("FIM")


if __name__ == "__main__":
    main()
