"""HHT original (PyEMD) e HHT modificada (EMD de Rilling-Flandrin) para a UniqueShip, com a mesma cadeia do IARA.

Cadeia (igual a scratch/extract_all_hht.py e scratch/extract_all_hht_modificada.py --metodo emd):
  decimação para 2 kHz (FIR, fase zero) -> sinal z-normalizado -> janelas de 2,56 s a cada 5,12 s -> espectro
  marginal de Hilbert em 256 faixas de 1 a 1000 Hz, cada janela normalizada pelo seu máximo.
  original:   EMD do PyEMD (MAX_ITERATION 30, até 8 IMFs), soma da ENERGIA (amp²) por faixa, grade linspace(1, 1000, 256)
  modificada: src/iara/processing/hht_modificada.py (decompor 'emd' + espectro_hilbert, IF suavizada, soma da AMPLITUDE)
Diferença em relação ao IARA: em vez da gravação inteira, usa os 21 trechos de 5 s do MEIO de cada passagem (105 s,
z-normalização nesse bloco) e guarda as 20 janelas centrais (as mesmas 20 janelas do meio usadas no treino misto).

Saídas: data/uniqueship_processed/hht_pura_us.pkl e hht_mod_emd_us.pkl  {passagem: array (janelas, 256) float32}
Rodar no container iara-dev, na raiz:
    python scratch/uniqueship/extrair_hht_us.py [--workers 30] [--limite 50]
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")  # noqa: E702
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import zipfile  # noqa: E402
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.signal as ss  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "src")
from extrair_demon import FS, ler_wv  # noqa: E402

N_SEG, N_JAN, N_BINS, FMAX, FS_ALVO = 21, 20, 256, 1000.0, 2000
FP = {"pura": "data/uniqueship_processed/hht_pura_us.pkl", "mod_emd": "data/uniqueship_processed/hht_mod_emd_us.pkl"}


def espectro_pura(x, fsd):
    from PyEMD import EMD
    emd = EMD(); emd.MAX_ITERATION = 30  # noqa: E702
    grade = np.linspace(1.0, FMAX, N_BINS); df = grade[1] - grade[0]  # noqa: E702
    w = np.zeros(N_BINS, np.float32)
    for imf in emd(x, max_imf=8)[:8]:
        a = ss.hilbert(imf)
        amp = np.abs(a)
        fi = np.gradient(np.unwrap(np.angle(a)), 1 / fsd) / (2 * np.pi)
        m = (fi >= 1.0) & (fi <= FMAX)
        np.add.at(w, np.clip(np.floor((fi[m] - 1.0) / df).astype(int), 0, N_BINS - 1), (amp[m] ** 2).astype(np.float32))
    return w / w.max() if w.max() > 0 else w


def espectro_mod(x, fsd):
    from iara.processing import hht_modificada as H
    _, _, mhs = H.espectro_hilbert(H.decompor(x, "emd"), fsd, n_bins=N_BINS, grade_fixa_hz=(1.0, FMAX))
    return mhs.astype(np.float32)


def processar(tarefa):
    pid, blobs = tarefa
    x = np.concatenate([ler_wv(b).astype(np.float32) for b in blobs])
    q = int(round(FS / FS_ALVO))
    s = ss.decimate(x, q, ftype="fir", zero_phase=True)
    fsd = FS / q
    s = s - s.mean()
    if s.std() > 0:
        s = s / s.std()
    win, hop = int(2.56 * fsd), int(5.12 * fsd)
    ini = list(range(0, len(s) - win + 1, hop))
    k = max(0, (len(ini) - N_JAN) // 2)
    ini = ini[k:k + N_JAN]
    out = {"pura": [], "mod_emd": []}
    for a in ini:
        w = s[a:a + win]
        if np.max(np.abs(w)) == 0:
            out["pura"].append(np.zeros(N_BINS, np.float32)); out["mod_emd"].append(np.zeros(N_BINS, np.float32))  # noqa: E702
            continue
        out["pura"].append(espectro_pura(w, fsd))
        out["mod_emd"].append(espectro_mod(w, fsd))
    return pid, {k: np.array(v, np.float32) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--limite", type=int, default=0, help="teste: só N passagens (não salva)")
    a = ap.parse_args()
    D = {k: (pd.read_pickle(f) if os.path.exists(f) and not a.limite else {}) for k, f in FP.items()}
    T = pd.read_parquet("data/uniqueship/piloto_trechos.parquet").sort_values(["passagem", "ordem"])
    T = T[T.classe != "DESCARTADO"]
    T = T[T.passagem.map(T.groupby("passagem").zip.nunique()) == 1]
    n = T.groupby("passagem").ordem.transform("size")
    pos = T.groupby("passagem").cumcount()
    T = T[(pos >= (n - N_SEG) // 2) & (pos < (n - N_SEG) // 2 + N_SEG)]
    t0, feitas = time.time(), 0
    for zn, Z in T.groupby("zip"):
        Z = Z[~Z.passagem.isin(D["pura"])]
        if a.limite:
            Z = Z[Z.passagem.isin(Z.passagem.unique()[:a.limite])]
        if not len(Z):
            continue
        t1 = time.time()
        with zipfile.ZipFile(f"/workspace/uniqueship/zips/{zn}") as z, ProcessPoolExecutor(a.workers) as ex:
            pend = set()

            def coletar(fs):
                nonlocal feitas
                for f in fs:
                    p, r = f.result()
                    for k in FP:
                        D[k][p] = r[k]
                    feitas += 1
            for pid, g in Z.groupby("passagem"):
                pend.add(ex.submit(processar, (int(pid), [z.read("ONC_segments_5s/" + p) for p in g.path])))
                if len(pend) >= 3 * a.workers:
                    fs, pend = wait(pend, return_when=FIRST_COMPLETED)
                    coletar(fs)
            coletar(pend)
        dt = time.time() - t1
        if a.limite:
            print(f"teste: {Z.passagem.nunique()} passagens em {dt:.0f}s -> {dt / Z.passagem.nunique() * a.workers:.1f} s "
                  f"por passagem por processo; janelas {D['pura'][int(Z.passagem.iloc[0])].shape}", flush=True)
            return
        for k, f in FP.items():
            pd.to_pickle(D[k], f)
        print(f"{zn}: {len(D['pura'])} passagens ({feitas} novas, {(time.time() - t0) / 60:.0f} min)", flush=True)
    print("FIM")


if __name__ == "__main__":
    main()
