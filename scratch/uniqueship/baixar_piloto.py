"""Baixa os 22 zips do piloto da UniqueShip (data/uniqueship/piloto_zips.csv: todos os zips com navios MEDIUM + 2 de
background) do Google Drive para N:/uniqueship_piloto/zips e MANTÉM os zips, sem extrair.

Por quê: o piloto tem ~550 mil .wv de 5 s. Lidos soltos do HD, saem a 5-7 MB/s; lidos de dentro do zip (leitura
sequencial), a ~80 MB/s. O zip ocupa o mesmo espaço que os arquivos extraídos (o .wv já é comprimido).
Com --extrair, extrai em ONC_segments_5s e apaga o zip (comportamento antigo).
Retoma de onde parou (marca cada zip concluído em _concluidos.txt) e confere o tamanho com o informado pelo Drive.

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
ap.add_argument("--extrair", action="store_true")
args = ap.parse_args()

zdir = os.path.join(args.destino, "zips")
adir = os.path.join(args.destino, "ONC_segments_5s")
os.makedirs(zdir, exist_ok=True)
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
        assert z.testzip() is None, f"{r.archive} corrompido"
        if args.extrair:
            z.extractall(adir)
    if args.extrair:
        os.remove(zp)
    with open(feito_path, "a") as f:
        f.write(r.archive + "\n")
    print(f"[{i}/{len(T)}] {r.archive}: {r.bytes / 1e9:.1f} GB em {dt / 60:.1f} min "
          f"({r.bytes * 8 / dt / 1e6:.0f} Mbit/s), CRC ok" + (", extraído e zip apagado" if args.extrair else ""), flush=True)
print("FIM")
