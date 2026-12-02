"""Extrai o MEL (log-melgrama) das passagens do piloto da UniqueShip com os MESMOS parâmetros do MEL do IARA.

IARA (src/iara/default.py: default_iara_mel_audio_processor; data/iara_processed/log_melgram_a68edc...): áudio a
48 kHz, decimação 3 -> 16 kHz, sinal ÷ máximo absoluto, melspectrograma do librosa (FFT de 2048 pontos, Hanning, sem
sobreposição, 256 bandas mel de 0 a 8 kHz, potência), power_to_db (ref = máximo), média de 4 quadros (0,512 s).
A NORM_L2 do IARA é por quadro e começa por um min-max do quadro; por isso o ref do power_to_db e a escala do sinal
(que só somam uma constante em dB) não mudam o resultado normalizado, e processar a passagem em blocos é seguro.

UniqueShip: 32 kHz -> decimação 2 -> os mesmos 16 kHz; a conta é feita pela própria função do IARA
(SpectralAnalysis.LOG_MELGRAM.apply). Salva SEM normalização (dB), float16.
Saída: data/uniqueship_processed/mel/<passagem>.npy (quadros × 256) e _concluidos.txt.
Validação: --validar compara com o MEL do IARA de A-0001 (áudio reamostrado para 32 kHz).

Rodar no container iara-dev, na raiz:
    python scratch/uniqueship/extrair_mel.py [--zips vessel_001,vessel_002] [--workers 12]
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

from iara.processing.analysis import SpectralAnalysis

FS = 32000
DEC = 2
BLOCO = 16384 * 293  # amostras a 32 kHz: 8192 a 16 kHz = 4 quadros = 0,512 s; ~150 s por bloco (memória)
PARAM = dict(fs=FS, n_pts=1024, n_overlap=0, n_mels=256, decimation_rate=DEC, integration_interval=0.512, integration_overlap=0)


def ler_wv(b: bytes) -> np.ndarray:
    with av.open(io.BytesIO(b)) as c:
        return np.concatenate([f.to_ndarray() for f in c.decode(audio=0)], axis=1)[0]


def lofar(x: np.ndarray) -> np.ndarray:
    """MEL do IARA (quadros × 256), sem normalização (nome mantido do extrair_lofar.py)."""
    partes = []
    cortes = list(range(0, len(x), BLOCO)) + [len(x)]
    if len(cortes) > 2 and cortes[-1] - cortes[-2] < BLOCO // 2:  # sobra curta (pode ser menor que a FFT): junta à anterior
        del cortes[-2]
    for i, j in zip(cortes[:-1], cortes[1:]):
        p, _, _ = SpectralAnalysis.LOG_MELGRAM.apply(data=x[i:j].astype(np.float64), **PARAM)
        partes.append(p.T)
    return np.concatenate(partes)


def processar(tarefa):
    pid, blobs, saida = tarefa
    partes = [ler_wv(b) for b in blobs]
    x = np.concatenate(partes)
    try:
        S = lofar(x).astype(np.float16)
    except Exception as e:  # registra e segue: não derruba o zip inteiro por uma passagem
        with open(os.path.join(saida, "_erros.txt"), "a") as f:
            f.write(f"{pid}\t{len(blobs)} trechos\t{len(x)} amostras\tmenor trecho {min(map(len, partes))}\t{e}\n")
        return pid, 0
    tmp = os.path.join(saida, f"{pid}.tmp.npy")
    np.save(tmp, S)
    os.replace(tmp, os.path.join(saida, f"{pid}.npy"))  # nunca deixa .npy pela metade
    return pid, S.shape[0]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trechos", default="data/uniqueship/piloto_trechos.parquet")
    ap.add_argument("--zipdir", default="/workspace/uniqueship/zips")
    ap.add_argument("--saida", default="data/uniqueship_processed/mel")
    ap.add_argument("--zips", default=None, help="lista separada por vírgula (ex.: vessel_001); padrão: todos os baixados")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--validar", default=None, help="wav do IARA (ex.: /iara/A/A-0001.wav): compara e sai")
    args = ap.parse_args()
    if args.validar:
        import pickle
        import scipy.signal as ss
        from scipy.io import wavfile
        from iara.processing.analysis import Normalization
        fs0, x = wavfile.read(args.validar)
        x = (x if x.ndim == 1 else x[:, 0]).astype(np.float64)
        x32 = ss.resample_poly(x, 2, 3)  # 48 kHz -> 32 kHz
        M = np.nan_to_num(Normalization.NORM_L2.apply(lofar(x32).T).T)
        ref = pickle.load(open("data/iara_processed/log_melgram_a68edc75124f6c2ae6f093281fb42a9a/1.pkl", "rb"))["df"].values
        n = min(len(M), len(ref))
        r = np.mean([np.corrcoef(M[i], ref[i])[0, 1] for i in range(n)])
        print(f"quadros {len(M)} x {len(ref)}; correlação média por quadro {r:.4f}; dif. absoluta média "
              f"{np.abs(M[:n] - ref[:n]).mean():.5f} (escala dos valores {ref.mean():.5f})")
        raise SystemExit

    os.makedirs(args.saida, exist_ok=True)
    fp = os.path.join(args.saida, "_concluidos.txt")
    feitos = set(open(fp).read().split()) if os.path.exists(fp) else set()
    T = pd.read_parquet(args.trechos).sort_values(["passagem", "ordem"])
    T = T[T.classe != "DESCARTADO"]
    nzips = T.groupby("passagem").zip.nunique()
    T = T[T.passagem.map(nzips) == 1]  # as 4 passagens de background que atravessam 2 zips ficam para depois
    disp = sorted(z for z in T.zip.unique() if os.path.exists(os.path.join(args.zipdir, z)))
    if args.zips:
        quer = {f"ONC_segments_5s_{z}.zip" for z in args.zips.split(",")}
        disp = [z for z in disp if z in quer]

    for zn in disp:
        if zn in feitos:
            continue
        t0 = time.time()
        Z = T[T.zip == zn]
        # Um único leitor percorre o zip na ordem em que os arquivos estão gravados (leitura sequencial no HD) e
        # entrega os bytes de cada passagem aos processos, que só decodificam e calculam. Com cada processo abrindo
        # o zip por conta própria, o HD ficava pulando entre 24 posições e a CPU ficava ociosa.
        nq = 0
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
        print(f"{zn}: {Z.passagem.nunique()} passagens, {len(Z) * 5 / 3600:.1f} h de áudio, {nq} quadros novos "
              f"em {dt / 60:.1f} min ({len(Z) * 5 / dt:.0f}x tempo real)", flush=True)
    print("FIM")
