"""Embeddings do BEATs (pré-treinado, congelado) para a UniqueShip e o IARA.

Modelo: BEATs_iter3+ (AS2M), auto-supervisionado no AudioSet, sem ajuste fino (código oficial microsoft/unilm/beats
em data/models/beats/unilm/beats; pesos BEATs_iter3_plus_AS2M.pt, cópia do Hugging Face alibabasglab/beats, carregados
com weights_only=True). Entrada do BEATs: áudio a 16 kHz -> 128 bandas mel (até 8 kHz), trechos de 10 s.

Por passagem (UniqueShip) ou gravação (IARA): até 12 trechos de 10 s contíguos, no meio do áudio (2 min; mesma ideia
das 20 janelas centrais do treino misto). Para cada trecho: média no tempo da última camada (768 números).
Áudio: UniqueShip 32 kHz e IARA 48 kHz, reamostrados para 16 kHz (resample_poly); escala de -1 a 1.

Saídas: data/uniqueship_processed/beats_emb.pkl e data/iara_processed/beats_emb.pkl  {id: array (trechos, 768) float32}
Rodar no container (UniqueShip) ou num container temporário com N:/iara montado em /iara (IARA):
    python scratch/uniqueship/extrair_beats.py --base us [--limite 20]
    python scratch/uniqueship/extrair_beats.py --base iara --iara_dir /iara
"""
import argparse
import os
import sys
import time
import zipfile

import numpy as np
import pandas as pd
import scipy.signal as ss
import torch

sys.path.insert(0, "data/models/beats/unilm/beats")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from BEATs import BEATs, BEATsConfig  # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SR = 16000
CLIP = 10 * SR
N_CLIPS = 12
LOTE = 24


def modelo():
    ck = torch.load("data/models/beats/BEATs_iter3_plus_AS2M.pt", map_location="cpu", weights_only=True)
    m = BEATs(BEATsConfig(ck["cfg"]))
    m.load_state_dict(ck["model"])
    return m.eval().to(DEV)


def escala(x):
    if np.issubdtype(x.dtype, np.integer):
        return x.astype(np.float32) / np.iinfo(x.dtype).max
    return x.astype(np.float32)


def recortes(x):
    """Até N_CLIPS trechos de 10 s contíguos, no meio do sinal (16 kHz)."""
    n = min(N_CLIPS, len(x) // CLIP)
    if n == 0:
        return np.zeros((0, CLIP), np.float32)
    i = (len(x) - n * CLIP) // 2
    return x[i:i + n * CLIP].reshape(n, CLIP)


@torch.no_grad()
def embed(m, clips):
    out = []
    for i in range(0, len(clips), LOTE):
        b = torch.from_numpy(clips[i:i + LOTE]).to(DEV)
        h = m.extract_features(b, padding_mask=torch.zeros_like(b, dtype=torch.bool))[0]
        out.append(h.mean(1).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 768), np.float32)


def base_us(m, limite):
    from extrair_demon import ler_wv
    T = pd.read_parquet("data/uniqueship/piloto_trechos.parquet").sort_values(["passagem", "ordem"])
    T = T[T.classe != "DESCARTADO"]
    T = T[T.passagem.map(T.groupby("passagem").zip.nunique()) == 1]
    # só os trechos de 5 s do meio de cada passagem (2 min + folga)
    n = T.groupby("passagem").ordem.transform("size")
    pos = T.groupby("passagem").cumcount()
    k = N_CLIPS * 2 + 2
    T = T[(pos >= (n - k) // 2) & (pos < (n - k) // 2 + k)]
    fp = "data/uniqueship_processed/beats_emb.pkl"
    E = pd.read_pickle(fp) if os.path.exists(fp) else {}
    t0, feitos = time.time(), 0
    for zn, Z in T.groupby("zip"):
        Z = Z[~Z.passagem.isin(E)]
        if limite:
            Z = Z[Z.passagem.isin(Z.passagem.unique()[:limite])]
        if not len(Z):
            continue
        with zipfile.ZipFile(f"/workspace/uniqueship/zips/{zn}") as z:
            for pid, g in Z.groupby("passagem"):
                x = np.concatenate([escala(ler_wv(z.read("ONC_segments_5s/" + p))) for p in g.path])
                x = ss.resample_poly(x, 1, 2).astype(np.float32)
                E[int(pid)] = embed(m, recortes(x))
                feitos += 1
        pd.to_pickle(E, fp)
        print(f"{zn}: {len(E)} passagens ({feitos} novas, {time.time() - t0:.0f}s)", flush=True)
        if limite:
            break


def base_iara(m, d):
    from scipy.io import wavfile
    meta = pd.read_csv("src/iara/dataset_info/iara.csv")
    meta = meta[meta.Dataset.isin(list("ABCDE"))]  # 1.706 gravações do 5x2cv
    fp = "data/iara_processed/beats_emb.pkl"
    E = pd.read_pickle(fp) if os.path.exists(fp) else {}
    t0 = time.time()
    for _, r in meta.iterrows():
        i = int(r.ID)
        if i in E:
            continue
        f = f"{d}/{r.Dataset}/{r.Dataset}-{i:04d}.wav"
        fs, x = wavfile.read(f)
        x = escala(x if x.ndim == 1 else x[:, 0])
        x = ss.resample_poly(x, SR, fs).astype(np.float32)
        E[i] = embed(m, recortes(x))
        if len(E) % 100 == 0:
            pd.to_pickle(E, fp)
            print(f"IARA: {len(E)} gravações ({time.time() - t0:.0f}s)", flush=True)
    pd.to_pickle(E, fp)
    print(f"IARA: {len(E)} gravações", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", choices=["us", "iara"], required=True)
    ap.add_argument("--iara_dir", default="/iara")
    ap.add_argument("--limite", type=int, default=0, help="teste: só N passagens de um zip")
    a = ap.parse_args()
    m = modelo()
    if a.base == "us":
        base_us(m, a.limite)
    else:
        base_iara(m, a.iara_dir)
    print("FIM")
