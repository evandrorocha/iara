"""DEMON multibanda e DEMON rápido da UniqueShip (para o notebook 46: pista positiva de SMALL no DEMON).

Uma leitura do áudio de cada passagem alimenta várias configurações do DEMON ao mesmo tempo (DemonBlocos de
extrair_demon.py: filtros com estado carregado entre blocos, idêntico a compute_demon do pipeline):

  multibanda (mesmos parâmetros do demon_multibanda do IARA, scripts/extrair_demon_multibanda.py): banda-base 50 Hz,
      STFT de 512 pontos, 50% de sobreposição -> modulação de 0,4 a 25 Hz (faixas de 0,098 Hz), janelas de 10,24 s;
      bandas de cavitação 0,5–1, 1–2, 2–4, 4–8 e 8–14 kHz. No IARA (48 kHz) a última é 8–16 kHz; a UniqueShip
      (32 kHz) só vai até 16 kHz (Nyquist), e o filtro precisa de folga acima da banda, por isso 8–14 kHz.
  rápido (novo): banda-base 500 Hz, mesma STFT -> modulação de 3,9 a 250 Hz (faixas de 0,98 Hz), janelas de 1,024 s
      a cada 0,512 s; bandas 1–2, 2–4 e 4–8 kHz. Alcança rotações de eixo e de pás acima dos 25 Hz do DEMON atual.

Por passagem e configuração/banda guarda, como o demon_multibanda do IARA: 'avg' (espectro médio linear),
'rel_db' (dB acima do fundo TPSW: ±16 faixas sem as ±3 centrais, alpha 2) e 'pers6' (fração das janelas, após
mediana de 5 janelas, com a faixa > 6 dB acima do TPSW).

Saídas: data/uniqueship_processed/demon_multibanda/<passagem>.pkl  {'multibanda': {banda: {...}}, 'rapido': {...},
        'freqs': {'multibanda': f, 'rapido': f}, 'n_janelas': {...}}
        reports/uniqueship/demon_multibanda_check.csv (com --check)
Rodar no container iara-dev, na raiz:
    python scratch/uniqueship/extrair_demon_multibanda.py --check
    python scratch/uniqueship/extrair_demon_multibanda.py [--workers 10]
"""
import argparse
import os
import sys
import time
import zipfile
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import numpy as np
import pandas as pd
import scipy.ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extrair_demon import FS, DemonBlocos, ler_wv  # noqa: E402
from iara.processing.demon import compute_demon  # noqa: E402

BASE = dict(n_fft=512, overlap_ratio=0.5, method="abs", discard_dc_bins=4)
CONFIGS = {
    "multibanda": (50, {"0,5–1 kHz": (500, 1000), "1–2 kHz": (1000, 2000), "2–4 kHz": (2000, 4000),
                        "4–8 kHz": (4000, 8000), "8–14 kHz": (8000, 14000)}),
    "rapido": (500, {"1–2 kHz": (1000, 2000), "2–4 kHz": (2000, 4000), "4–8 kHz": (4000, 8000)}),
}


def fundo_tpsw(x, n=16, g=3, alpha=2.0):  # igual a scripts/extrair_demon_multibanda.py
    k = np.ones(2 * n + 1); k[n - g:n + g + 1] = 0; k /= k.sum()
    b1 = ndi.convolve1d(x, k, axis=-1, mode="reflect")
    return ndi.convolve1d(np.where(x > alpha * b1, b1, x), k, axis=-1, mode="reflect")


def resumo(W):
    avg = W.mean(0)
    Wm = ndi.median_filter(W, size=(5, 1), mode="nearest") if len(W) >= 1 else W
    return {"avg": avg.astype(np.float32),
            "rel_db": (20 * np.log10(avg / (fundo_tpsw(avg) + 1e-12))).astype(np.float32),
            "pers6": (20 * np.log10(Wm / (fundo_tpsw(Wm) + 1e-12)) > 6).mean(0).astype(np.float32)}


def novos():
    return {c: {b: DemonBlocos(FS, max_freq=mf, passband=pb, **BASE) for b, pb in bandas.items()}
            for c, (mf, bandas) in CONFIGS.items()}


def processar(tarefa):
    pid, blobs, saida = tarefa
    try:
        D = novos()
        for blob in blobs:
            x = ler_wv(blob)
            for c in D:
                for b in D[c]:
                    D[c][b].add(x)
        out = {"freqs": {}, "n_janelas": {}}
        for c in D:
            out[c] = {}
            for b, d in D[c].items():
                W, f = d.fim()
                out[c][b] = resumo(W.astype(np.float64))
                out["freqs"][c], out["n_janelas"][c] = f.astype(np.float32), len(W)
    except Exception as e:
        with open(os.path.join(saida, "_erros.txt"), "a") as fh:
            fh.write(f"{pid}\t{len(blobs)} trechos\t{e}\n")
        return pid, 0
    tmp = os.path.join(saida, f"{pid}.tmp.pkl")
    pd.to_pickle(out, tmp)
    os.replace(tmp, os.path.join(saida, f"{pid}.pkl"))
    return pid, 1


def check(zipdir, trechos):
    T = pd.read_parquet(trechos)
    T = T[T.classe == "LARGE"]
    n = T.groupby("passagem").size()
    pid = n[(n >= 110) & (n <= 130)].index[0]
    g = T[T.passagem == pid].sort_values("ordem")
    with zipfile.ZipFile(os.path.join(zipdir, g.zip.iloc[0])) as z:
        partes = [ler_wv(z.read("ONC_segments_5s/" + p)) for p in g.path]
    x = np.concatenate(partes).astype(np.float64)
    lin = []
    for c, (mf, bandas) in CONFIGS.items():
        for b, pb in bandas.items():
            ref = compute_demon(x, FS, max_freq=mf, passband=pb, **BASE)
            d = DemonBlocos(FS, max_freq=mf, passband=pb, **BASE)
            for p in partes:
                d.add(p)
            W, f = d.fim()
            R = ref["waterfall"].T
            lin.append({"config": c, "banda": b, "passagem": pid, "janelas": len(W), "janelas_ref": len(R),
                        "f_min_Hz": f[0], "f_max_Hz": f[-1], "passo_Hz": f[1] - f[0],
                        "dif_rel_max": np.abs(W - R).max() / np.abs(R).max()})
            print(lin[-1], flush=True)
    W0 = np.load(f"data/uniqueship_processed/demon/{pid}.npy")
    d = DemonBlocos(FS, max_freq=50, passband=(1000, 2000), **BASE)
    for p in partes:
        d.add(p)
    W, _ = d.fim()
    lin.append({"config": "multibanda 1–2 kHz x demon/ já extraído", "banda": "1–2 kHz", "passagem": pid,
                "janelas": len(W), "janelas_ref": len(W0), "dif_rel_max": np.abs(W - W0).max() / np.abs(W0).max()})
    print(lin[-1])
    pd.DataFrame(lin).to_csv("reports/uniqueship/demon_multibanda_check.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trechos", default="data/uniqueship/piloto_trechos.parquet")
    ap.add_argument("--zipdir", default="/workspace/uniqueship/zips")
    ap.add_argument("--saida", default="data/uniqueship_processed/demon_multibanda")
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
    T = T[T.passagem.map(nzips) == 1]
    disp = sorted(z for z in T.zip.unique() if os.path.exists(os.path.join(args.zipdir, z)))
    for zn in disp:
        if zn in feitos:
            continue
        t0 = time.time()
        Z = T[T.zip == zn]
        nq = 0
        with zipfile.ZipFile(os.path.join(args.zipdir, zn)) as z, ProcessPoolExecutor(args.workers) as ex:
            pos = {i.filename: i.header_offset for i in z.infolist()}
            Z = Z.assign(pos=("ONC_segments_5s/" + Z.path).map(pos))
            ordem = Z.groupby("passagem").pos.min().sort_values().index
            pend = set()
            for pid in ordem:
                if os.path.exists(os.path.join(args.saida, f"{pid}.pkl")):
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
        print(f"{zn}: {Z.passagem.nunique()} passagens, {len(Z) * 5 / 3600:.1f} h de áudio, {nq} novas "
              f"em {dt / 60:.1f} min ({len(Z) * 5 / dt:.0f}x tempo real)", flush=True)
    print("FIM")
