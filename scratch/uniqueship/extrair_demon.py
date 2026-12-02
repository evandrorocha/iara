"""Extrai o DEMON das passagens do piloto da UniqueShip com os MESMOS parâmetros do DEMON do IARA.

IARA (data/iara_processed/demon_features, scripts/extrair_demon_mixbg_mar.py): iara.processing.demon.compute_demon com
banda 1–2 kHz (Chebyshev II, SOS), envelope |x|, decimação FIR em 2 estágios até 50 Hz, média retirada e divisão pelo
pico, STFT de 512 pontos (Hann) com 50% de sobreposição, 4 bins DC descartados -> janelas de 10,24 s a cada 5,12 s,
253 frequências de modulação (0,4–25 Hz).

UniqueShip: 32 kHz -> mesmos 50 Hz na banda-base (estágios 80 × 8, contra 80 × 12 no IARA), mesma STFT: a grade de
frequência de modulação e de tempo é idêntica à do IARA.

Passagens chegam a ~6 h; compute_demon com a passagem inteira não cabe na memória. Aqui o caminho até a banda-base
(filtro passa-banda, |x|, decimação) é feito em blocos com o estado dos filtros carregado de um bloco para o outro,
o que dá exatamente o mesmo sinal que o cálculo de uma vez (conferido com --check). A banda-base inteira (50 Hz)
é pequena: a média, o pico e a STFT são calculados sobre ela de uma vez, como em compute_demon.

Saída: data/uniqueship_processed/demon/<passagem>.npy (janelas × 253, float32, sem normalização adicional) e
_concluidos.txt (zips processados).

Rodar no container iara-dev, na raiz:
    python scratch/uniqueship/extrair_demon.py --check          # blocos x compute_demon; IARA 48 kHz x 32 kHz
    python scratch/uniqueship/extrair_demon.py [--zips vessel_001] [--workers 10]
"""
import argparse
import io
import os
import time
import zipfile
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import av
import numpy as np
import pandas as pd
import scipy.signal as ss

from iara.processing.demon import compute_demon, get_demon_decimation_steps

FS = 32000
PARAM = dict(n_fft=512, max_freq=50, overlap_ratio=0.5, passband=(1000.0, 2000.0), method="abs", discard_dc_bins=4)
BLOCO = 640 * 250 * 30  # amostras a 32 kHz (múltiplo de 80 × 8): 150 s


class DemonBlocos:
    """Mesmo cálculo de compute_demon, alimentado aos pedaços."""

    def __init__(self, fs, n_fft=512, max_freq=50, overlap_ratio=0.5, passband=(1000.0, 2000.0), method="abs",
                 discard_dc_bins=4):
        assert method == "abs"
        self.fs, self.n_fft, self.overlap, self.dc = fs, n_fft, overlap_ratio, discard_dc_bins
        nyq = fs / 2.0
        f_low, f_high = passband
        wp = [f_low / nyq, f_high / nyq]
        ws = [(f_low * 0.7) / nyq, min(0.99, (f_high * 1.3) / nyq)]
        N, wc = ss.cheb2ord(wp, ws, gpass=0.5, gstop=40)
        self.sos = ss.cheby2(N, rs=40, Wn=wc, btype="bandpass", output="sos", analog=False)
        self.zi = np.zeros((self.sos.shape[0], 2))
        self.r = get_demon_decimation_steps(fs, max_freq)
        self.final_fs = (fs // self.r[0]) // self.r[1]
        # FIR de scipy.signal.decimate(ftype='fir', zero_phase=False): firwin(20q + 1, 1/q, hamming) via upfirdn
        self.b = [ss.firwin(20 * q + 1, 1.0 / q, window="hamming") for q in self.r]
        self.hist = [np.zeros(self._h(q, len(b))) for q, b in zip(self.r, self.b)]
        self.sobra = np.zeros(0)
        self.base = []

    @staticmethod
    def _h(q, nb):  # histórico: múltiplo de q que cobre o comprimento do FIR
        return q * int(np.ceil((nb - 1) / q))

    def _dec(self, i, x):
        """Saídas de upfirdn(b, x_total, down=q) que caem nas amostras de x (x começa num múltiplo de q)."""
        q, b, h = self.r[i], self.b[i], self.hist[i]
        y = ss.upfirdn(b, np.concatenate([h, x]), up=1, down=q)
        n = len(x) // q + bool(len(x) % q)
        out = y[len(h) // q: len(h) // q + n]
        self.hist[i] = np.concatenate([h, x])[-len(h):]
        return out

    def _bloco(self, x):
        xf, self.zi = ss.sosfilt(self.sos, x, zi=self.zi)
        self.base.append(self._dec(1, self._dec(0, np.abs(xf))))

    def add(self, x):
        x = np.concatenate([self.sobra, np.asarray(x, dtype=np.float64)])
        m = self.r[0] * self.r[1]
        n = (len(x) // BLOCO) * BLOCO
        if n:
            self._bloco(x[:n])
        self.sobra = x[n:]
        if len(self.sobra) >= BLOCO:  # nunca acontece com add de pedaços menores que BLOCO, mas fica correto
            k = (len(self.sobra) // m) * m
            self._bloco(self.sobra[:k])
            self.sobra = self.sobra[k:]

    def fim(self):
        if len(self.sobra):  # último pedaço: pode não ser múltiplo de q (como no fim do sinal em compute_demon)
            self._bloco(self.sobra)
            self.sobra = np.zeros(0)
        x = np.concatenate(self.base)
        x = x - np.mean(x)
        peak = np.max(np.abs(x))
        if peak > 0:
            x = x / peak
        hop = int(self.n_fft * (1.0 - self.overlap))
        f, t, Z = ss.stft(x, fs=self.final_fs, window="hann", nperseg=self.n_fft, noverlap=self.n_fft - hop, boundary=None)
        return np.abs(Z)[self.dc:, :].T.astype(np.float32), f[self.dc:]


def ler_wv(b: bytes) -> np.ndarray:
    with av.open(io.BytesIO(b)) as c:
        return np.concatenate([f.to_ndarray() for f in c.decode(audio=0)], axis=1)[0]


def processar(tarefa):
    pid, blobs, saida = tarefa
    try:
        d = DemonBlocos(FS, **PARAM)
        for b in blobs:  # decodifica e consome trecho a trecho (passagens de horas não cabem inteiras)
            d.add(ler_wv(b))
        W, _ = d.fim()
    except Exception as e:
        with open(os.path.join(saida, "_erros.txt"), "a") as f:
            f.write(f"{pid}\t{len(blobs)} trechos\t{e}\n")
        return pid, 0
    tmp = os.path.join(saida, f"{pid}.tmp.npy")
    np.save(tmp, W)
    os.replace(tmp, os.path.join(saida, f"{pid}.npy"))
    return pid, W.shape[0]


def check(zipdir, trechos):
    from scipy.io import wavfile
    # 1) blocos x compute_demon de uma vez, numa passagem real de ~10 min (vários blocos)
    T = pd.read_parquet(trechos)
    T = T[T.classe == "LARGE"]
    n = T.groupby("passagem").size()
    pid = n[(n >= 110) & (n <= 130)].index[0]
    g = T[T.passagem == pid].sort_values("ordem")
    with zipfile.ZipFile(os.path.join(zipdir, g.zip.iloc[0])) as z:
        partes = [ler_wv(z.read("ONC_segments_5s/" + p)) for p in g.path]
    x = np.concatenate(partes).astype(np.float64)
    ref = compute_demon(x, FS, **PARAM)["waterfall"].T
    d = DemonBlocos(FS, **PARAM)
    for p in partes:
        d.add(p)
    W, f = d.fim()
    print(f"passagem {pid} ({len(x) / FS / 60:.1f} min): blocos {W.shape} x compute_demon {ref.shape}; "
          f"|dif| máx relativo = {np.abs(W - ref).max() / np.abs(ref).max():.2e}")
    # 2) IARA 48 kHz (arquivo salvo) x a mesma gravação a 32 kHz pelo caminho da UniqueShip
    fs, a = wavfile.read("data/iara/A/A-0001.wav")
    salvo = pd.read_pickle("data/iara_processed/demon_features/1.pkl")
    a = a.astype(np.float64)
    r48 = compute_demon(a, fs, **PARAM)["waterfall"].T
    b = ss.resample_poly(a, 2, 3)
    d = DemonBlocos(FS, **PARAM)
    d.add(b)
    W32, f32 = d.fim()
    k = min(len(r48), len(W32))
    print(f"IARA A-0001: recalculado x salvo |dif| máx = {np.abs(r48 - salvo['df'].values).max():.2e}; "
          f"frequências iguais: {np.allclose(f32, salvo['frequencies'])}; janelas 48k {r48.shape} x 32k {W32.shape}; "
          f"correlação ponto a ponto {np.corrcoef(r48[:k].ravel(), W32[:k].ravel())[0, 1]:.4f}; "
          f"correlação do espectro médio {np.corrcoef(r48.mean(0), W32.mean(0))[0, 1]:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trechos", default="data/uniqueship/piloto_trechos.parquet")
    ap.add_argument("--zipdir", default="/workspace/uniqueship/zips")
    ap.add_argument("--saida", default="data/uniqueship_processed/demon")
    ap.add_argument("--zips", default=None)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        check(args.zipdir, args.trechos)
        raise SystemExit

    os.makedirs(args.saida, exist_ok=True)
    fp = os.path.join(args.saida, "_concluidos.txt")
    feitos = set(open(fp).read().split()) if os.path.exists(fp) else set()
    T = pd.read_parquet(args.trechos).sort_values(["passagem", "ordem"])
    T = T[T.classe != "DESCARTADO"]
    nzips = T.groupby("passagem").zip.nunique()
    T = T[T.passagem.map(nzips) == 1]  # como no LOFAR: as 4 passagens de background em 2 zips ficam de fora
    disp = sorted(z for z in T.zip.unique() if os.path.exists(os.path.join(args.zipdir, z)))
    if args.zips:
        quer = {f"ONC_segments_5s_{z}.zip" for z in args.zips.split(",")}
        disp = [z for z in disp if z in quer]

    for zn in disp:
        if zn in feitos:
            continue
        t0 = time.time()
        Z = T[T.zip == zn]
        nq = 0
        # um único leitor percorre o zip em ordem (leitura sequencial no HD), como em extrair_lofar.py
        with zipfile.ZipFile(os.path.join(args.zipdir, zn)) as z, ProcessPoolExecutor(args.workers) as ex:
            pos = {i.filename: i.header_offset for i in z.infolist()}
            Z = Z.assign(pos=("ONC_segments_5s/" + Z.path).map(pos))
            ordem = Z.groupby("passagem").pos.min().sort_values().index
            pend = set()
            for pid in ordem:
                if os.path.exists(os.path.join(args.saida, f"{pid}.npy")):
                    continue
                g = Z[Z.passagem == pid]
                blobs = [z.read("ONC_segments_5s/" + p) for p in g.path]
                pend.add(ex.submit(processar, (pid, blobs, args.saida)))
                if len(pend) >= 3 * args.workers:
                    done, pend = wait(pend, return_when=FIRST_COMPLETED)
                    nq += sum(f.result()[1] for f in done)
            nq += sum(f.result()[1] for f in pend)
        with open(fp, "a") as f:
            f.write(zn + "\n")
        dt = time.time() - t0
        print(f"{zn}: {Z.passagem.nunique()} passagens, {len(Z) * 5 / 3600:.1f} h de áudio, {nq} janelas novas "
              f"em {dt / 60:.1f} min ({len(Z) * 5 / dt:.0f}x tempo real)", flush=True)
    print("FIM")
