#!/bin/bash
# Baixa os zips de fundo 2018-2022 (data/uniqueship/fundo_2018_2022_zips.csv) para L:/uniqueship_fundo, insistindo:
# o Drive bloqueia por cota ("Too many users..."); a cada rodada sem terminar, espera 30 min e tenta de novo (até ~48 h).
# Rodar no host, na raiz:  bash scratch/uniqueship/baixar_fundo_loop.sh > logs/baixar_fundo_2018_2022.log 2>&1 &
LISTA=data/uniqueship/fundo_2018_2022_zips.csv
DEST=L:/uniqueship_fundo
N=$(($(wc -l < $LISTA) - 1))
for rodada in $(seq 1 96); do
  echo "== rodada $rodada $(date '+%F %T')"
  python scratch/uniqueship/baixar_piloto.py --destino $DEST --lista $LISTA
  feitos=$(sort -u $DEST/_concluidos.txt 2>/dev/null | wc -l)
  echo "== $feitos de $N zips concluídos"
  [ "$feitos" -ge "$N" ] && { echo "TUDO BAIXADO"; exit 0; }
  sleep 1800
done
