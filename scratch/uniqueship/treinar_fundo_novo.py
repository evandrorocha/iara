"""MLP e BiGRU com LOFAR e MEL na UniqueShip, com e sem o fundo novo (2018–2022) no treino.

Mesmo protocolo de treinar_hht_us.py (20 janelas centrais de 5,12 s por passagem; modelos e hiperparâmetros de
avaliar_lofar_iara.py; folds 5x2cv por navio de reports/uniqueship/folds_uniqueship_navio.csv).
Fundo novo (data/uniqueship/fundo_2018_2022): dividido ao meio por DIA em cada repetição r (semente r); no fold 2r uma
metade é treino e a outra teste, no fold 2r+1 trocadas (como as metades do piloto).
Condições: "sem fundo novo" (treino = treino do piloto) e "com fundo novo" (treino do piloto + metade de treino do
fundo novo). As duas são testadas no mesmo conjunto: teste do piloto + metade de teste do fundo novo, e no IARA inteiro.
Janelas do fundo novo: mesma receita dos caches (NORM_L2 por quadro, média de blocos de 10 quadros), gravadas à parte
em data/uniqueship_processed/cache_{lofar,mel}_5s_fundo1822.pkl (os caches do piloto não são alterados).

Saídas: reports/uniqueship/fundo_novo_pred.parquet (voto por passagem/gravação) e fundo_novo_resumo.csv
(--split passagem: folds_uniqueship_passagem.csv, fundo novo dividido por passagem; saídas com sufixo _passagem)
Rodar no container iara-dev, na raiz:  python scratch/uniqueship/treinar_fundo_novo.py [--entradas lofar20,mel20]
"""
import argparse
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from avaliar_lofar_iara import CLS, matrices, prever_lotes, sp_recalls, treinar, treinar_bigru, votar  # noqa: E402
from eval_ship_split_5x2cv import metadata  # noqa: E402
from treinar_hht_us import FONTES, centrais, corte  # noqa: E402

from iara.processing.analysis import Normalization  # noqa: E402

OUT = "reports/uniqueship"
D = "data/uniqueship_processed"
NOVO = {"lofar20": ("lofar", 1024), "mel20": ("mel", 256)}


def cache_novo(ent, passagens):
    pasta, nb = NOVO[ent]
    fp = f"{D}/cache_{pasta}_5s_fundo1822.pkl"
    if os.path.exists(fp):
        return pd.read_pickle(fp)
    C = {}
    for p in passagens:
        S = np.load(f"{D}/{pasta}/{p}.npy").astype(np.float64)
        N = np.nan_to_num(Normalization.NORM_L2.apply(S.T).T)
        n = len(N) // 10
        if n > 0:
            C[int(p)] = N[:n * 10].reshape(n, 10, nb).mean(1).astype(np.float32)
    pd.to_pickle(C, fp)
    return C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entradas", default="lofar20,mel20")
    ap.add_argument("--models", default="mlp,bigru")
    ap.add_argument("--split", default="navio", choices=["navio", "passagem"],
                    help="navio: folds por navio, fundo novo por dia; passagem: folds por passagem, fundo novo por passagem")
    a = ap.parse_args()
    P = pd.read_csv("data/uniqueship/piloto_passagens.csv", index_col="passagem")
    PN = pd.read_csv("data/uniqueship/fundo_2018_2022/piloto_passagens.csv", index_col="passagem")
    PN = PN[PN.completa & PN.index.map(lambda p: os.path.exists(f"{D}/lofar/{p}.npy") and os.path.exists(f"{D}/mel/{p}.npy"))]
    F = pd.read_csv(f"{OUT}/folds_uniqueship_{a.split}.csv")
    yU = {int(p): CLS.index(c) for p, c in P.classe.items() if c in CLS}
    yU.update({int(p): CLS.index("BACKGROUND") for p in PN.index})
    # passagens do piloto com LOFAR e MEL
    ok = set(F.passagem.astype(int))
    for ent in a.entradas.split(","):
        ok &= {int(p) for p, v in pd.read_pickle(FONTES[ent][0]).items() if len(v) > 0}
    # fundo novo: metades por dia, uma divisão por repetição
    dias = pd.to_datetime(PN.t0).dt.date.astype(str) if a.split == "navio" else pd.Series(PN.index.astype(str), index=PN.index)
    dias_u = np.array(sorted(dias.unique()))
    metade = {}
    for r in range(5):
        A = set(np.random.default_rng(r).choice(dias_u, len(dias_u) // 2, replace=False))
        metade[r] = dias.isin(A).values
    m = metadata()
    yI = {int(i): int(t) for i, t in m.Target.items()}
    print(f"piloto: {len(ok)} passagens; fundo novo: {len(PN)} passagens, {len(dias_u)} dias", flush=True)

    suf = "" if a.split == "navio" else "_passagem"
    fp_res, fp_pred = f"{OUT}/fundo_novo_resumo{suf}.csv", f"{OUT}/fundo_novo_pred{suf}.parquet"
    resumo, preds = [], []
    for ent in a.entradas.split(","):
        fu, fi = FONTES[ent]
        U = {int(p): corte(ent, centrais(v)) for p, v in pd.read_pickle(fu).items() if int(p) in ok}
        Nv = {p: corte(ent, centrais(v)) for p, v in cache_novo(ent, PN.index).items() if len(v) > 0}
        U.update(Nv)
        novos = np.array(sorted(Nv))
        chave = None
        if isinstance(fi, tuple):
            fi, chave = fi
        with open(fi, "rb") as fh:
            Dfi = pickle.load(fh)
        Dfi = Dfi[chave] if chave else Dfi
        I = {int(k): corte(ent, np.asarray(v, np.float32)) for k, v in Dfi.items() if int(k) in yI and len(v) > 0}
        del Dfi
        Xi, _, fii = matrices(I, yI)
        print(f"{ent}: {len(U)} passagens ({len(Nv)} do fundo novo); IARA {len(I)} gravações", flush=True)
        for modelo in a.models.split(","):
            for k in range(10):
                r, troca = k // 2, k % 2
                emA = pd.Series(metade[r], index=PN.index.astype(int)).reindex(novos).values
                novo_tr = novos[emA != bool(troca)]
                novo_te = novos[emA == bool(troca)]
                tr0 = {int(p): yU[int(p)] for p in F[(F.fold == k) & (F.Subset == "trn")].passagem if int(p) in U}
                te = {int(p): yU[int(p)] for p in F[(F.fold == k) & (F.Subset == "test")].passagem if int(p) in U}
                te.update({int(p): yU[int(p)] for p in novo_te})
                for cond, tr in [("sem fundo novo", tr0), ("com fundo novo", {**tr0, **{int(p): yU[int(p)] for p in novo_tr}})]:
                    t1 = time.time()
                    if modelo == "bigru":
                        g = treinar_bigru(U, tr, k)
                        vu, vi = votar(*g(U, te)), votar(*g(I, yI))
                    else:
                        Xtr, ytr, _ = matrices(U, tr)
                        Xte, _, fte = matrices(U, te)
                        g = treinar(modelo, Xtr, ytr, k)
                        vu, vi = votar(fte, prever_lotes(g, Xte)), votar(fii, prever_lotes(g, Xi))
                    vu["real"] = vu.id.map(te).values
                    vu["base"] = np.where(vu.id.isin(novo_te), "fundo novo (teste)", "piloto (teste)")
                    vi["real"] = vi.id.map(yI).values
                    vi["base"] = "IARA (todo)"
                    v = pd.concat([vu, vi]).assign(entrada=ent, modelo=modelo, fold=k, condicao=cond)
                    preds.append(v)
                    linha = []
                    for base, sub in [("piloto (teste)", vu[vu.base == "piloto (teste)"]), ("piloto + fundo novo (teste)", vu),
                                      ("IARA (todo)", vi)]:
                        sp, rec = sp_recalls(sub.real.values, sub.pred.values)
                        resumo.append({"entrada": ent, "modelo": modelo, "fold": k, "condicao": cond, "base": base, "SP": sp,
                                       **{f"R_{c}": x for c, x in zip(CLS, rec)}})
                        linha.append(f"{base} SP {sp:.1f} ({' / '.join(f'{x:.0f}' for x in rec)})")
                    nv = vu[vu.base == "fundo novo (teste)"]
                    linha.append(f"fundo novo: BG {100 * (nv.pred == 3).mean():.0f}% / SMALL {100 * (nv.pred == 0).mean():.0f}%")
                    pd.DataFrame(resumo).to_csv(fp_res, index=False)
                    print(f"{ent} {modelo} fold {k} {cond}: {' | '.join(linha)} em {time.time() - t1:.0f}s", flush=True)
            pd.concat(preds).to_parquet(fp_pred, index=False)
        del U, I, Xi
    R = pd.DataFrame(resumo)
    print(R.groupby(["entrada", "modelo", "base", "condicao"])[["SP", *[f"R_{c}" for c in CLS]]].mean().round(1).to_string())
    print("FIM")


if __name__ == "__main__":
    main()
