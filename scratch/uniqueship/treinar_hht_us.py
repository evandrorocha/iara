"""HHT original e HHT modificada (EMD) na UniqueShip, comparadas com o LOFAR nas MESMAS condições.

Entradas (20 janelas centrais por passagem, para todas):
  lofar20   LOFAR NORM_L2 (cache_lofar_5s.pkl), 20 janelas de 5,12 s do meio da passagem (como no treino misto)
  hht_pura  scratch/uniqueship/extrair_hht_us.py (256 faixas de 1 a 1000 Hz, janelas de 2,56 s a cada 5,12 s)
  hht_mod   idem, HHT modificada com EMD
  controles: lofar20_1k (LOFAR só até 1 kHz, L2 de novo); hht_pura_l2 / hht_mod_l2 (janelas da HHT renormalizadas
             pela norma L2 em vez do máximo); lofar20_max (LOFAR normalizado pelo máximo de cada janela);
             hht_mod_sg, hht_mod_l2_sg, lofar20_1k_sg (as mesmas sem as faixas < 31 Hz, renormalizadas igual)
  mel20     MEL (cache_mel_5s.pkl, scratch/uniqueship/cache_mel_us.py), 20 janelas centrais; mel20_7k5 sem > 7,5 kHz
Modelos e hiperparâmetros: os de avaliar_lofar_iara.py (MLP h32-16; BiGRU + atenção, sequências de 15 janelas, passo 5).
Folds: split por navio da UniqueShip (reports/uniqueship/folds_uniqueship_navio.csv); só passagens com as três
entradas. Teste: metade de teste da UniqueShip e o IARA inteiro (transferência; no IARA, todas as janelas de cada
gravação, caches cache_lofar.pkl, cache_hht.pkl e cache_hht_modificada_emd.pkl).

Saídas: reports/uniqueship/hht_us_resumo.csv, reports/uniqueship/hht_us_<entrada>_<modelo>_pred.parquet
Rodar no container iara-dev, na raiz:  python scratch/uniqueship/treinar_hht_us.py [--entradas ...] [--models mlp,bigru]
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

OUT = "reports/uniqueship"
N_JAN = 20
FONTES = {"lofar20": ("data/uniqueship_processed/cache_lofar_5s.pkl", "data/iara_processed/cache_lofar.pkl"),
          "hht_pura": ("data/uniqueship_processed/hht_pura_us.pkl", "data/iara_processed/cache_hht.pkl"),
          "hht_mod": ("data/uniqueship_processed/hht_mod_emd_us.pkl", "data/iara_processed/cache_hht_modificada_emd.pkl"),
          # controle: LOFAR cortado em 1 kHz (a faixa que a HHT vê), NORM_L2 de novo
          "lofar20_1k": ("data/uniqueship_processed/cache_lofar_5s.pkl", "data/iara_processed/cache_lofar.pkl"),
          # teste da normalização: HHT renormalizada pela energia (L2) e, ao contrário, LOFAR normalizado pelo máximo
          "hht_pura_l2": ("data/uniqueship_processed/hht_pura_us.pkl", "data/iara_processed/cache_hht.pkl"),
          "hht_mod_l2": ("data/uniqueship_processed/hht_mod_emd_us.pkl", "data/iara_processed/cache_hht_modificada_emd.pkl"),
          "lofar20_max": ("data/uniqueship_processed/cache_lofar_5s.pkl", "data/iara_processed/cache_lofar.pkl")}
# MEL (256 mels até 8 kHz, NORM_L2 por quadro, média de 10 quadros; IARA: cache_fusion_mel_demon.pkl['mel']).
# mel20_7k5: sem as faixas acima de 7,5 kHz (as que não batem entre as bases na validação), L2 de novo
FONTES["mel20"] = ("data/uniqueship_processed/cache_mel_5s.pkl", ("data/iara_processed/cache_fusion_mel_demon.pkl", "mel"))
FONTES["mel20_7k5"] = FONTES["mel20"]
# teste do grave: as mesmas entradas sem as faixas abaixo de 31 Hz (sufixo _sg), renormalizadas do mesmo jeito
for _e in ("hht_mod", "hht_mod_l2", "lofar20_1k"):
    FONTES[f"{_e}_sg"] = FONTES[_e]
FL = (np.arange(1024) + 1) * 7.8125
FH = np.linspace(1.0, 1000.0, 256)
F_GRAVE = 31.0


def corte(ent, W):
    sg = ent.endswith("_sg")
    ent = ent[:-3] if sg else ent
    if ent == "mel20":
        return W
    if ent == "mel20_7k5":
        import librosa
        fm = librosa.mel_frequencies(n_mels=256, fmin=0.0, fmax=8000.0)  # como em iara.processing.analysis
        W = W[:, fm <= 7500]
        return (W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-12)).astype(np.float32)
    if ent == "lofar20_1k":
        W = W[:, FL <= 1000]
        f = FL[FL <= 1000]
    elif ent.startswith("hht"):
        f = FH
    else:
        f = FL
    if sg:
        W = W[:, f >= F_GRAVE]
    if ent == "lofar20_max" or (sg and ent in ("hht_mod", "hht_pura")):
        return (W / (W.max(axis=1, keepdims=True) + 1e-12)).astype(np.float32)
    if ent in ("hht_mod", "hht_pura", "lofar20"):
        return W
    return (W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-12)).astype(np.float32)


def centrais(W):
    i = max(0, (len(W) - N_JAN) // 2)
    return np.ascontiguousarray(W[i:i + N_JAN], dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entradas", default="lofar20,hht_pura,hht_mod")
    ap.add_argument("--models", default="mlp,bigru")
    a = ap.parse_args()
    P = pd.read_csv("data/uniqueship/piloto_passagens.csv", index_col="passagem")
    F = pd.read_csv(f"{OUT}/folds_uniqueship_navio.csv")
    yU = {int(p): CLS.index(c) for p, c in P.classe.items() if c in CLS}
    # passagens com as três entradas
    ok = set(F.passagem.astype(int))
    for fu, _ in list(FONTES.values())[:3]:
        D = pd.read_pickle(fu)
        ok &= {int(p) for p, v in D.items() if len(v) > 0}
        del D
    print(f"{len(ok)} passagens com as três entradas", flush=True)
    m = metadata()
    yI = {int(i): int(t) for i, t in m.Target.items()}

    fp_res = f"{OUT}/hht_us_resumo.csv"
    resumo = pd.read_csv(fp_res) if os.path.exists(fp_res) else pd.DataFrame(columns=["entrada", "modelo", "fold", "base"])
    for ent in a.entradas.split(","):
        fu, fi = FONTES[ent]
        U = {int(p): corte(ent, centrais(v)) for p, v in pd.read_pickle(fu).items() if int(p) in ok}
        chave = None
        if isinstance(fi, tuple):
            fi, chave = fi
        with open(fi, "rb") as fh:
            Dfi = pickle.load(fh)
        Dfi = Dfi[chave] if chave else Dfi
        I = {int(k): corte(ent, np.asarray(v, np.float32)) for k, v in Dfi.items() if int(k) in yI and len(v) > 0}
        del Dfi
        print(f"{ent}: UniqueShip {len(U)} passagens × {next(iter(U.values())).shape}; IARA {len(I)} gravações", flush=True)
        Xi, _, fii = matrices(I, yI)
        for modelo in a.models.split(","):
            saidas = []
            for k in range(10):
                t1 = time.time()
                tr = {int(p): yU[int(p)] for p in F[(F.fold == k) & (F.Subset == "trn")].passagem if int(p) in U}
                te = {int(p): yU[int(p)] for p in F[(F.fold == k) & (F.Subset == "test")].passagem if int(p) in U}
                if modelo == "bigru":
                    g = treinar_bigru(U, tr, k)
                    vu, vi = votar(*g(U, te)), votar(*g(I, yI))
                else:
                    Xtr, ytr, _ = matrices(U, tr)
                    Xte, _, fte = matrices(U, te)
                    g = treinar(modelo, Xtr, ytr, k)
                    vu, vi = votar(fte, prever_lotes(g, Xte)), votar(fii, prever_lotes(g, Xi))
                linha = []
                for base, v, real in [("UniqueShip (teste)", vu, te), ("IARA (todo)", vi, yI)]:
                    v["real"] = v.id.map(real).values
                    sp, rec = sp_recalls(v.real.values, v.pred.values)
                    saidas.append(v.assign(fold=k, base=base))
                    resumo = resumo[~((resumo.entrada == ent) & (resumo.modelo == modelo) & (resumo.fold == k) &
                                      (resumo.base == base))]
                    resumo = pd.concat([resumo, pd.DataFrame([{"entrada": ent, "modelo": modelo, "fold": k, "base": base,
                                                               "SP": sp, **{f"R_{c}": r for c, r in zip(CLS, rec)}}])],
                                       ignore_index=True)
                    linha.append(f"{base} SP {sp:.1f} ({' / '.join(f'{r:.0f}' for r in rec)})")
                resumo.to_csv(fp_res, index=False)
                print(f"{ent} {modelo} fold {k}: {' | '.join(linha)} em {time.time() - t1:.0f}s", flush=True)
            pd.concat(saidas).to_parquet(f"{OUT}/hht_us_{ent}_{modelo}_pred.parquet", index=False)
            r = resumo[(resumo.entrada == ent) & (resumo.modelo == modelo)]
            print(f"== {ent} {modelo}: " + " | ".join(f"{b} SP {g.SP.mean():.1f}" for b, g in r.groupby("base")), flush=True)
        del U, I, Xi
    print("FIM")


if __name__ == "__main__":
    main()
