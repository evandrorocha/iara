"""
Extração da HHT MODIFICADA (porte de fwdalgoritmohht/, src/iara/processing/hht_modificada.py) para as 1.706
gravações UO do IARA (coleções A-E).

Mesma cadeia de sinal e mesmo formato da HHT pura (scratch/extract_all_hht.py), para os scripts de treino lerem
sem mudança: decimação para 2 kHz, sinal z-normalizado, janelas de 2,56 s a cada 5,12 s, 256 faixas FIXAS de
1 a 1000 Hz. Muda só o espectro de cada janela:
  - decomposição: VMD (padrão do autor: K=6, alpha=5000) ou EMD de Rilling-Flandrin (--metodo);
  - frequência instantânea suavizada (média móvel de 1% de Fs = 20 amostras);
  - soma de AMPLITUDE instantânea (não energia); amostras fora de 1-1000 Hz descartadas;
  - espectro marginal de cada janela normalizado pelo seu máximo (como a HHT pura).

Uso (na raiz, no container iara-dev):
  python scratch/extract_all_hht_modificada.py --metodo vmd
  python scratch/extract_all_hht_modificada.py --metodo emd
  python scratch/extract_all_hht_modificada.py --metodo vmd --ids 433 98 30   # teste rápido

Saída: data/iara_processed/hht_modificada_<metodo>/<ID>.pkl com df (janelas x 256, colunas hht_0..hht_255),
times, avg_spectrum, frequencies (borda esquerda de cada faixa), fs_base, n_bins, metodo.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")  # noqa: E702
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys  # noqa: E402
import glob  # noqa: E402
import time  # noqa: E402
import argparse  # noqa: E402
import concurrent.futures  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.signal as scipy_sig  # noqa: E402
import scipy.io.wavfile as wavfile  # noqa: E402

sys.path.insert(0, "src")
from iara.processing import hht_modificada as H  # noqa: E402

N_BINS, FMIN, FMAX, FS_ALVO = 256, 1.0, 1000.0, 2000


def processar(args):
    wav_path, out_dir, file_id, metodo = args
    pkl = os.path.join(out_dir, f"{file_id}.pkl")
    if os.path.exists(pkl) and os.path.getsize(pkl) > 1000:
        return file_id, True, "cached", 0
    try:
        fs, data = wavfile.read(wav_path)
        if data.ndim > 1:
            data = data[:, 0]
        data = data.astype(np.float32)
        q = int(round(fs / FS_ALVO))
        sig = scipy_sig.decimate(data, q, ftype="fir", zero_phase=True)
        fsd = fs / q
        sig = sig - np.mean(sig)
        if np.std(sig) > 0:
            sig = sig / np.std(sig)
        win, hop = int(2.56 * fsd), int(5.12 * fsd)
        n_wins = max(1, (len(sig) - win) // hop + 1)
        espectros, tempos = [], []
        fp = None
        for w in range(n_wins):
            a = w * hop
            if a + win > len(sig):
                break
            x = sig[a:a + win]
            if np.max(np.abs(x)) == 0:
                mhs = np.zeros(N_BINS)
            else:
                modos = H.decompor(x, metodo)
                fp, _, mhs = H.espectro_hilbert(modos, fsd, n_bins=N_BINS, grade_fixa_hz=(FMIN, FMAX))
            espectros.append(mhs.astype(np.float32))
            tempos.append((a + win / 2) / fsd)
        if fp is None:
            fp = np.linspace(FMIN, FMAX, N_BINS + 1)[:-1]
        E = np.array(espectros, dtype=np.float32)
        out = {"df": pd.DataFrame(E, columns=[f"hht_{i}" for i in range(N_BINS)]),
               "times": np.array(tempos, dtype=np.float32),
               "avg_spectrum": E.mean(0) if len(E) else np.zeros(N_BINS, np.float32),
               "frequencies": fp, "fs_base": fsd, "n_bins": N_BINS, "metodo": f"hht_modificada_{metodo}"}
        pd.to_pickle(out, pkl + ".tmp")
        os.replace(pkl + ".tmp", pkl)
        return file_id, True, f"{len(E)} janelas", len(E)
    except Exception as e:  # noqa: BLE001
        return file_id, False, repr(e), 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metodo", choices=["vmd", "emd"], default="vmd")
    ap.add_argument("--workers", type=int, default=min(30, os.cpu_count() or 4))
    ap.add_argument("--ids", type=int, nargs="*")
    a = ap.parse_args()
    out_dir = f"data/iara_processed/hht_modificada_{a.metodo}"
    os.makedirs(out_dir, exist_ok=True)
    wavs = sorted(f for c in "ABCDE" for f in glob.glob(os.path.join("data", "iara", c, "*.wav")))
    tasks = [(p, out_dir, int(os.path.splitext(os.path.basename(p))[0].split("-")[-1]), a.metodo) for p in wavs]
    if a.ids:
        tasks = [t for t in tasks if t[2] in set(a.ids)]
    print(f"HHT modificada ({a.metodo.upper()}): {len(tasks)} gravações -> {out_dir}, {a.workers} processos", flush=True)
    t0, ok, cache, err, jan = time.time(), 0, 0, 0, 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(processar, t): t[2] for t in tasks}
        for i, f in enumerate(concurrent.futures.as_completed(futs), 1):
            fid, sucesso, msg, nj = f.result()
            jan += nj
            if sucesso:
                ok += 1; cache += msg == "cached"  # noqa: E702
            else:
                err += 1
                print(f"  [ERRO] ID {fid}: {msg}", flush=True)
            if i % 50 == 0 or i == len(tasks):
                el = time.time() - t0
                eta = (len(tasks) - i) * el / i
                print(f"  {i}/{len(tasks)} | ok {ok} (cache {cache}) | erros {err} | {jan} janelas novas | "
                      f"{el / 60:.1f} min, ETA {eta / 60:.1f} min", flush=True)
    print(f"FIM: {ok}/{len(tasks)} ok, {err} erros, {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
