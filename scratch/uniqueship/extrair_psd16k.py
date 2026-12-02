"""Espectro médio de 0 a 16 kHz de cada passagem da UniqueShip (o LOFAR do pipeline vai só até 8 kHz).

Por passagem: Welch (Hann, 4096 pontos a 32 kHz = faixas de 7,8125 Hz, 50% de sobreposição) em cada trecho de 5 s,
média das potências de todos os trechos da passagem (linear). 2049 frequências de 0 a 16 kHz. Sem calibração: a
análise usa a forma do espectro (nível de cada banda relativo ao espectro inteiro), como o NORM_L2 do LOFAR.

Saída: data/uniqueship_processed/psd16k_medio_passagem.pkl  (DataFrame passagens × 2049, float32; colunas = Hz)
Rodar no container iara-dev, na raiz:  python scratch/uniqueship/extrair_psd16k.py [--workers 10]
"""
import argparse
import os
import sys
import time
import zipfile
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import numpy as np
import pandas as pd
import scipy.signal as ss

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extrair_demon import FS, ler_wv  # noqa: E402

NPS = 4096
F = np.fft.rfftfreq(NPS, 1 / FS)


def processar(tarefa):
    pid, blobs = tarefa
    soma, n = np.zeros(len(F)), 0
    for b in blobs:
        x = ler_wv(b).astype(np.float64)
        if len(x) < NPS:
            continue
        soma += ss.welch(x, FS, window="hann", nperseg=NPS, noverlap=NPS // 2)[1]
        n += 1
    return pid, (soma / n).astype(np.float32) if n else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    fp = "data/uniqueship_processed/psd16k_medio_passagem.pkl"
    D = pd.read_pickle(fp).T.to_dict("list") if os.path.exists(fp) else {}
    D = {k: np.asarray(v, np.float32) for k, v in D.items()}
    T = pd.read_parquet("data/uniqueship/piloto_trechos.parquet").sort_values(["passagem", "ordem"])
    T = T[T.classe != "DESCARTADO"]
    T = T[T.passagem.map(T.groupby("passagem").zip.nunique()) == 1]
    t0 = time.time()
    for zn, Z in T.groupby("zip"):
        Z = Z[~Z.passagem.isin(D)]
        if not len(Z):
            continue
        t1 = time.time()
        with zipfile.ZipFile(f"/workspace/uniqueship/zips/{zn}") as z, ProcessPoolExecutor(args.workers) as ex:
            pos = {i.filename: i.header_offset for i in z.infolist()}
            Z = Z.assign(pos=("ONC_segments_5s/" + Z.path).map(pos))
            pend = set()
            for pid in Z.groupby("passagem").pos.min().sort_values().index:
                g = Z[Z.passagem == pid]
                pend.add(ex.submit(processar, (int(pid), [z.read("ONC_segments_5s/" + p) for p in g.path])))
                if len(pend) >= 3 * args.workers:
                    feitos, pend = wait(pend, return_when=FIRST_COMPLETED)
                    for f in feitos:
                        p, s = f.result()
                        if s is not None:
                            D[p] = s
            for f in pend:
                p, s = f.result()
                if s is not None:
                    D[p] = s
        pd.DataFrame.from_dict(D, orient="index", columns=F).sort_index().to_pickle(fp)
        print(f"{zn}: {len(Z) * 5 / 3600:.1f} h em {(time.time() - t1) / 60:.1f} min; {len(D)} passagens", flush=True)
    print("FIM")
