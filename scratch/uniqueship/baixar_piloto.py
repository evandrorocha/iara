"""Baixa os 22 zips do piloto da UniqueShip (data/uniqueship/piloto_zips.csv: todos os zips com navios MEDIUM + 2 de
background) do Google Drive, extrai cada um em N:/uniqueship_piloto/ONC_segments_5s e apaga o zip.

Um zip por vez: pico de uso ~ áudio já extraído + 1 zip (~10 GB). Retoma de onde parou (marca cada zip concluído em
_concluidos.txt). Confere o tamanho do download com o tamanho informado pelo Drive.

Rodar no host (Windows), na raiz:  python scratch/uniqueship/baixar_piloto.py [--destino N:/uniqueship_piloto]
"""
import argparse
import os
import time
import zipfile

import gdown
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--destino", default="N:/uniqueship_piloto")
ap.add_argument("--lista", default="data/uniqueship/piloto_zips.csv")
args = ap.parse_args()

zdir = os.path.join(args.destino, "zips")
adir = os.path.join(args.destino, "ONC_segments_5s")
os.makedirs(zdir, exist_ok=True); os.makedirs(adir, exist_ok=True)
feito_path = os.path.join(args.destino, "_concluidos.txt")
feitos = set(open(feito_path).read().split()) if os.path.exists(feito_path) else set()

T = pd.read_csv(args.lista)
for i, r in enumerate(T.itertuples(), 1):
    if r.archive in feitos:
        continue
    zp = os.path.join(zdir, r.archive)
    t0 = time.time()
    for tentativa in range(5):
        if os.path.exists(zp) and os.path.getsize(zp) == r.bytes:
            break
        try:
            gdown.download(id=r.drive_id, output=zp, quiet=True, resume=True)
        except Exception as e:  # cota do Drive, queda de rede: espera e tenta de novo (resume continua o arquivo)
            print(f"  {r.archive}: tentativa {tentativa + 1} falhou ({e}); esperando 5 min", flush=True)
            time.sleep(300)
    tam = os.path.getsize(zp) if os.path.exists(zp) else 0
    if tam != r.bytes:
        print(f"[{i}/{len(T)}] {r.archive}: tamanho {tam} != {r.bytes}; pulando", flush=True)
        continue
    dt = time.time() - t0
    with zipfile.ZipFile(zp) as z:
        z.extractall(adir)
    os.remove(zp)
    with open(feito_path, "a") as f:
        f.write(r.archive + "\n")
    print(f"[{i}/{len(T)}] {r.archive}: {r.bytes / 1e9:.1f} GB em {dt / 60:.1f} min "
          f"({r.bytes * 8 / dt / 1e6:.0f} Mbit/s), extraído e zip apagado", flush=True)
print("FIM")
