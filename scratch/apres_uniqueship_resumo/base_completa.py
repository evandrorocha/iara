"""Composição da UniqueShip COMPLETA (só metadados), com as mesmas regras do piloto (scratch/uniqueship/montar_passagens.py):
passagem = trechos de 5 s consecutivos (tolerância 0,5 s) do mesmo MMSI no mesmo hidrofone; classe pelo comprimento
mediano do AIS por navio (SMALL < 50 m, MEDIUM 50-100 m, LARGE >= 100 m), descartando navio sem comprimento, < 5 m ou
com comprimento variando > 10%.

Saídas (reports/uniqueship/):
  base_completa_passagens.csv: uma linha por passagem (MMSI, classe, label, hidrofone, t0, n_trechos, dur_s, dist_min,
                               zips, no_piloto = toca algum zip do piloto)
  base_completa_zips.csv:      um zip por linha (arquivos, bytes, tem MEDIUM, tipo vessel/background, no piloto)
Rodar na raiz:  python scratch/apres_uniqueship_resumo/base_completa.py
"""
import numpy as np
import pandas as pd

META = "data/uniqueship/ONC_segments_5s"
OUT = "reports/uniqueship"

cols = ["label", "path", "MMSI", "length", "hydrophone", "mean_distance"]
d = pd.read_csv(f"{META}/metadata_5s.csv", usecols=cols, low_memory=False,
                dtype={"hydrophone": str, "label": str}).drop_duplicates("path")
man = pd.read_csv(f"{META}/archive_manifest.csv")
d = d.merge(man[["archive", "path"]], on="path", how="left").rename(columns={"archive": "zip"})
print("trechos:", len(d), "| sem zip:", d.zip.isna().sum(), flush=True)
piloto = set(pd.read_csv("data/uniqueship/piloto_zips.csv").archive)

# limpeza do AIS e classe (idêntica a montar_passagens.py)
v = d[d.MMSI > 0]
L = v.groupby("MMSI").length.agg(["median", "min", "max"])
ok = L["median"].notna() & (L["median"] >= 5) & ((L["max"] - L["min"]) / L["median"] <= 0.10)
classe = pd.Series(np.select([L["median"] < 50, L["median"] < 100], ["SMALL", "MEDIUM"], "LARGE"), index=L.index)
classe[~ok] = "DESCARTADO"
d["classe"] = d.MMSI.map(classe).fillna("BACKGROUND")

# zips: tamanho e conteúdo
Z = man.groupby("archive").agg(arquivos=("path", "size"), bytes=("size", "sum"))
Z["tem_medium"] = Z.index.isin(d[d.classe == "MEDIUM"].zip.dropna().unique())
Z["tipo"] = np.where(Z.index.str.contains("background"), "background", "vessel")
Z["no_piloto"] = Z.index.isin(piloto)
Z.to_csv(f"{OUT}/base_completa_zips.csv")
print(Z.groupby(["tipo", "no_piloto"]).agg(n=("arquivos", "size"), bytes=("bytes", "sum")), flush=True)

# passagens
t = d.path.str.extract(r"(\d{8}T\d{6}\.\d{3}Z)_(\d{8}T\d{6}\.\d{3}Z)\.wv$")
d["t0"] = pd.to_datetime(t[0], format="%Y%m%dT%H%M%S.%fZ")
d["t1"] = pd.to_datetime(t[1], format="%Y%m%dT%H%M%S.%fZ")
d["hydrophone"] = d.hydrophone.fillna("-")
d = d.sort_values(["MMSI", "hydrophone", "t0"]).reset_index(drop=True)
mesmo = (d.MMSI == d.MMSI.shift()) & (d.hydrophone == d.hydrophone.shift())
cont = (d.t0 - d.t1.shift()).dt.total_seconds().abs() <= 0.5
d["passagem"] = (~(mesmo & cont)).cumsum() - 1
d["piloto"] = d.zip.isin(piloto)
g = d.groupby("passagem")
P = pd.DataFrame({
    "MMSI": g.MMSI.first().astype(int), "classe": g.classe.first(), "label": g.label.agg(lambda s: s.mode().iat[0]),
    "hydrophone": g.hydrophone.first(), "t0": g.t0.first(), "n_trechos": g.size(),
    "dist_min": g.mean_distance.min(), "no_piloto": g.piloto.any(), "n_zips": g.zip.nunique()})
P["dur_s"] = 5 * P.n_trechos
P.to_csv(f"{OUT}/base_completa_passagens.csv")
print(P.groupby("classe").agg(passagens=("MMSI", "size"), navios=("MMSI", "nunique")), flush=True)
print("FIM")
