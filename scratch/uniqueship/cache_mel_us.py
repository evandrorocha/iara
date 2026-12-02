"""Janelas de 5,12 s do MEL da UniqueShip, com a mesma receita do LOFAR (cache_uniqueship em avaliar_lofar_iara.py):
NORM_L2 por quadro (min-max, depois L2) e média de blocos de 10 quadros de 0,512 s. É a mesma normalização do MEL do
IARA (log_melgram_a68e..., alinhado a janelas de 5,12 s em cache_fusion_mel_demon.pkl['mel']).
Entrada: data/uniqueship_processed/mel/<passagem>.npy (scratch/uniqueship/extrair_mel.py)
Saída:   data/uniqueship_processed/cache_mel_5s.pkl
Rodar no container iara-dev, na raiz:  python scratch/uniqueship/cache_mel_us.py
"""
import os
import pickle

import numpy as np
import pandas as pd
from iara.processing.analysis import Normalization

D = "data/uniqueship_processed/mel"
C = {}
for f in sorted(x for x in os.listdir(D) if x.endswith(".npy")):
    S = np.load(f"{D}/{f}").astype(np.float64)
    N = np.nan_to_num(Normalization.NORM_L2.apply(S.T).T)
    n = len(N) // 10
    C[int(f[:-4])] = N[:n * 10].reshape(n, 10, 256).mean(1).astype(np.float32)
pd.to_pickle(C, "data/uniqueship_processed/cache_mel_5s.pkl")
print(f"{len(C)} passagens; vazias: {sum(len(v) == 0 for v in C.values())}")
# conferência: a normalização do IARA é a mesma? (norma L2 e mínimo dos quadros do pkl original)
I = pickle.load(open("data/iara_processed/log_melgram_a68edc75124f6c2ae6f093281fb42a9a/1.pkl", "rb"))["df"].values
print("IARA quadro: norma L2", np.linalg.norm(I, axis=1)[:3].round(4), "mínimo", I.min(1)[:3].round(4))
print("US quadro (antes da média):", np.linalg.norm(N, axis=1)[:3].round(4), N.min(1)[:3].round(4))
