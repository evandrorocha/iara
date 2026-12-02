"""Monta as passagens do piloto da UniqueShip: junta os trechos de 5 s consecutivos de um mesmo navio, no mesmo
hidrofone, numa passagem contínua (equivalente a uma gravação do IARA).

Regras
- Trechos consecutivos: início de um == fim do anterior (tolerância de 0,5 s), mesmo MMSI e mesmo hidrofone.
  Background (MMSI = 0) segue a mesma regra, só pelo tempo.
- Tamanho do navio (limpeza do AIS, a mesma usada para escolher os zips do piloto): length mediano por MMSI;
  descarta navio sem length, com length < 5 m (erro de AIS) ou com length variando > 10% entre trechos.
  SMALL < 50 m, MEDIUM 50-100 m, LARGE >= 100 m (limiares do IARA).
- Uma passagem pode atravessar zips: a coluna 'zips' lista todos; 'completa' = todos os zips estão no piloto;
  'disponivel' = todos os zips já foram baixados (_concluidos.txt).
- CPA: 'cpa_dentro' = a menor distância não está no primeiro nem no último trecho (o navio passou pelo ponto mais
  próximo durante a passagem).

Saídas (data/uniqueship/, fora do git)
- piloto_passagens.csv: uma linha por passagem
- piloto_trechos.parquet: uma linha por trecho (path, zip, passagem, ordem, distância...), na ordem temporal

Rodar na raiz:  python scratch/uniqueship/montar_passagens.py [--destino N:/uniqueship_piloto]
"""
import argparse
import os

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--meta", default="data/uniqueship/ONC_segments_5s")
ap.add_argument("--lista", default="data/uniqueship/piloto_zips.csv")
ap.add_argument("--destino", default="N:/uniqueship_piloto")
ap.add_argument("--saida", default="data/uniqueship")
args = ap.parse_args()

cols = ["label", "path", "MMSI", "length", "hydrophone", "mean_distance", "mean_sog", "shipname"]
d = pd.read_csv(f"{args.meta}/metadata_5s.csv", usecols=cols, low_memory=False,
                dtype={"hydrophone": str, "shipname": str, "label": str}).drop_duplicates("path")
man = pd.read_csv(f"{args.meta}/archive_manifest.csv", usecols=["archive", "path"])
d = d.merge(man, on="path", how="left").rename(columns={"archive": "zip"})
print("trechos na base:", len(d), "| sem zip no manifesto:", d.zip.isna().sum())

piloto = set(pd.read_csv(args.lista).archive)
fp = os.path.join(args.destino, "_concluidos.txt")
baixados = set(open(fp).read().split()) if os.path.exists(fp) else set()

# --- tamanho por navio (limpeza do AIS) -------------------------------------------------------------------------
v = d[d.MMSI > 0]
L = v.groupby("MMSI").length.agg(["median", "min", "max", "count"])
var = (L["max"] - L["min"]) / L["median"]
ok = L["median"].notna() & (L["median"] >= 5) & (var <= 0.10)
classe = pd.Series(np.select([L["median"] < 50, L["median"] < 100], ["SMALL", "MEDIUM"], "LARGE"), index=L.index)
classe[~ok] = "DESCARTADO"
d["classe"] = d.MMSI.map(classe).fillna("BACKGROUND")
d["length_med"] = d.MMSI.map(L["median"])

# --- passagens ---------------------------------------------------------------------------------------------------
t = d.path.str.extract(r"(\d{8}T\d{6}\.\d{3}Z)_(\d{8}T\d{6}\.\d{3}Z)\.wv$")
d["t0"] = pd.to_datetime(t[0], format="%Y%m%dT%H%M%S.%fZ")
d["t1"] = pd.to_datetime(t[1], format="%Y%m%dT%H%M%S.%fZ")
d["hydrophone"] = d.hydrophone.fillna("-")
d = d.sort_values(["MMSI", "hydrophone", "t0"]).reset_index(drop=True)
mesmo = (d.MMSI == d.MMSI.shift()) & (d.hydrophone == d.hydrophone.shift())
cont = (d.t0 - d.t1.shift()).dt.total_seconds().abs() <= 0.5
d["passagem"] = (~(mesmo & cont)).cumsum() - 1
d["ordem"] = d.groupby("passagem").cumcount()

# só passagens que tocam algum zip do piloto
toca = d.groupby("passagem").zip.agg(lambda s: bool(set(s) & piloto))
d = d[d.passagem.map(toca)].copy()


def resumo(g):
    dist = g.mean_distance.to_numpy()
    zs = sorted(set(g.zip.dropna()))
    i = int(np.nanargmin(dist)) if np.isfinite(dist).any() else -1
    return pd.Series({
        "MMSI": int(g.MMSI.iat[0]), "classe": g.classe.iat[0], "length": g.length_med.iat[0],
        "label": g.label.mode().iat[0], "shipname": g.shipname.iat[0], "hydrophone": g.hydrophone.iat[0],
        "t0": g.t0.iat[0], "t1": g.t1.iat[-1], "n_trechos": len(g), "dur_s": 5 * len(g),
        "dist_min": np.nanmin(dist) if i >= 0 else np.nan,
        "dist_ini": dist[0], "dist_fim": dist[-1],
        "cpa_dentro": 0 < i < len(g) - 1, "sog_med": g.mean_sog.median(),
        "zips": ";".join(zs), "completa": set(zs) <= piloto, "disponivel": set(zs) <= baixados,
    })


P = d.groupby("passagem").apply(resumo)
os.makedirs(args.saida, exist_ok=True)
P.to_csv(f"{args.saida}/piloto_passagens.csv")
d[["passagem", "ordem", "path", "zip", "MMSI", "classe", "t0", "mean_distance", "mean_sog"]].to_parquet(
    f"{args.saida}/piloto_trechos.parquet", index=False)

# --- resumo ------------------------------------------------------------------------------------------------------
print(f"\npassagens que tocam o piloto: {len(P)} | incompletas (parte fora do piloto): {(~P.completa).sum()} "
      f"| atravessam >1 zip: {(P.zips.str.count(';') > 0).sum()}")
Q = P[P.completa & (P.classe != "DESCARTADO")]
for nome, X in [("PILOTO (22 zips)", Q), ("JÁ BAIXADO", Q[Q.disponivel])]:
    print(f"\n== {nome} ==")
    print(X.groupby("classe").agg(navios=("MMSI", "nunique"), passagens=("dur_s", "size"),
                                  horas=("dur_s", lambda s: round(s.sum() / 3600, 1)),
                                  dur_mediana_s=("dur_s", "median"),
                                  pct_cpa_dentro=("cpa_dentro", lambda s: round(100 * s.mean())),
                                  dist_min_mediana_m=("dist_min", "median")))
print("\nduração das passagens (s), quantis:", Q.dur_s.quantile([.1, .25, .5, .75, .9]).to_dict())
print("passagens >= 60 s:", (Q.dur_s >= 60).sum(), "| >= 120 s:", (Q.dur_s >= 120).sum())
print("descartadas pela limpeza do AIS:", (P.classe == "DESCARTADO").sum())
