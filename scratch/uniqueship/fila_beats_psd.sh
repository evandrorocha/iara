#!/bin/sh
# Fila: espera o treino misto terminar; depois BEATs (UniqueShip e IARA), avaliação do BEATs e espectro 0–16 kHz.
# Roda num container temporário com /workspace/IARA, /workspace/uniqueship (zips) e /iara (áudio do IARA) montados:
#   docker run -d --rm --gpus all --name iara-fila -e PYTHONPATH=/workspace/IARA/src:/workspace/IARA -v C:/Users/ev_ro/git/IARA:/workspace/IARA \
#     -v N:/uniqueship_piloto:/workspace/uniqueship -v N:/iara:/iara -w /workspace/IARA --entrypoint "" iara-iara \
#     sh scratch/uniqueship/fila_beats_psd.sh
set -e
LOG=logs/fila_beats_psd.log
echo "$(date) esperando o treino misto" >> $LOG
until grep -q "^FIM" logs/treino_misto.log; do sleep 60; done
echo "$(date) BEATs UniqueShip" >> $LOG
python -u -W ignore scratch/uniqueship/extrair_beats.py --base us >> $LOG 2>&1
echo "$(date) BEATs IARA" >> $LOG
python -u -W ignore scratch/uniqueship/extrair_beats.py --base iara --iara_dir /iara >> $LOG 2>&1
echo "$(date) avaliação BEATs" >> $LOG
python -u -W ignore scratch/uniqueship/avaliar_beats.py >> $LOG 2>&1
echo "$(date) espectro 0-16 kHz" >> $LOG
python -u -W ignore scratch/uniqueship/extrair_psd16k.py --workers 10 >> $LOG 2>&1
echo "$(date) FILA FIM" >> $LOG
