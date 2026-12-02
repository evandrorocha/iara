"""Figuras, tabelas e números da apresentação presentation/20261201-uniqueship-resumo (resumo do estudo na UniqueShip).
Tudo calculado dos arquivos de dados e de resultado; nenhum número digitado.
Saídas em presentation/20261201-uniqueship-resumo/figuras: *.pdf, tab_*.tex e nums.tex (macros \\nXxx).
Rodar na raiz:  python scratch/apres_uniqueship_resumo/figuras.py
"""
import os
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, "scratch")
from eval_ship_split_5x2cv import metadata  # noqa: E402

OUT = "presentation/20261201-uniqueship-resumo/figuras"
ANT = "presentation/20261126-uniqueship-small/figuras"
R = "reports/uniqueship"
os.makedirs(OUT, exist_ok=True)
CLS4 = ["SMALL", "MEDIUM", "LARGE", "BACKGROUND"]
CLS3 = ["MIX_SMALL_MEDIUM", "LARGE", "BACKGROUND"]
NAV = ["SMALL", "MEDIUM", "LARGE"]
DE4 = {0: 0, 1: 0, 2: 1, 3: 2}
ENT = [("lofar", "LOFAR"), ("mel", "MEL"), ("hht", "HHT mod."), ("demon", "DEMON")]
MOD = [("mlp", "MLP"), ("svm", "SVM"), ("rf", "RF"), ("bigru", "BiGRU")]
COR = {"SMALL": "#2a78d6", "MEDIUM": "#eb6834", "LARGE": "#1baf7a", "BACKGROUND": "#eda100"}
SER = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
TXT2 = "#52514e"
FL = (np.arange(1024) + 1) * 7.8125
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": TXT2,
                     "axes.labelcolor": "#0b0b0b", "xtick.color": TXT2, "ytick.color": TXT2, "axes.grid": True,
                     "grid.color": "#e4e3df", "grid.linewidth": 0.6, "legend.frameon": False})
NUM = {}


def b(v, nd=1):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "--"
    return f"{v:,.{nd}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def num(nome, v, nd=1):
    NUM[nome] = v if isinstance(v, str) else b(v, nd)


def salvar(fig, nome, tight=True):
    if tight:
        fig.tight_layout()
    fig.savefig(f"{OUT}/{nome}.pdf")
    if os.environ.get("PNG"):
        fig.savefig(os.path.join(os.environ["PNG"], f"{nome}.png"), dpi=80)
    plt.close(fig)


def tex(nome, linhas):
    open(f"{OUT}/{nome}.tex", "w", encoding="utf-8").write("\n".join(linhas) + "\n")


def neff(cont):
    p = np.asarray(cont, float) / np.sum(cont)
    return 1 / np.sum(p ** 2)


# =====================================================================================================================
# A. Composição
# =====================================================================================================================
P = pd.read_csv("data/uniqueship/piloto_passagens.csv", index_col="passagem")
F = {s: pd.read_csv(f"{R}/folds_uniqueship_{s}.csv") for s in ["navio", "passagem"]}
ok = sorted(set(F["navio"].passagem.astype(int)))
S = P.loc[ok].copy()
S["data"] = pd.to_datetime(S.t0)
S["ano"] = S.data.dt.year
FN = pd.read_csv("data/uniqueship/fundo_2018_2022/piloto_passagens.csv", index_col="passagem")
LFN = pd.read_pickle("data/uniqueship_processed/fundo1822_medios_lofar.pkl")
FN = FN.loc[LFN.index].copy()
FN["data"] = pd.to_datetime(FN.t0)
FN["ano"] = FN.data.dt.year
M = metadata()
M["classe"] = M.Target.map(dict(enumerate(CLS4)))

num("nPass", len(S), 0)
num("nNavios", S[S.classe != "BACKGROUND"].MMSI.nunique(), 0)
num("nHoras", S.dur_s.sum() / 3600, 0)
num("nFundoNovo", len(FN), 0)
num("nFundoNovoDias", FN.data.dt.date.nunique(), 0)
num("nFundoNovoHoras", FN.dur_s.sum() / 3600, 0)
bg = S[S.classe == "BACKGROUND"]
num("nFundoPilotoDias", bg.data.dt.date.nunique(), 0)
num("nIaraGrav", len(M), 0)
num("nZips", len(pd.read_csv("data/uniqueship/piloto_zips.csv")), 0)
num("nPassMedium", (S.classe == "MEDIUM").sum(), 0)
num("nBgPiloto", (S.classe == "BACKGROUND").sum(), 0)
num("nAnosNavio", S[S.classe != "BACKGROUND"].ano.nunique(), 0)
tl = S[S.classe == "LARGE"].groupby("MMSI").label.agg(["size", "first"]).sort_values("size", ascending=False)
num("largeTopUm", tl["size"].iloc[0], 0)
num("largeTopTres", tl["size"].iloc[:3].sum(), 0)
num("largeTopTresPct", 100 * tl["size"].iloc[:3].sum() / (S.classe == "LARGE").sum(), 0)

linhas = []
for c in CLS4:
    d = S[S.classe == c]
    mi = M[M.classe == c]
    if c == "BACKGROUND":
        linhas.append(f"BACKGROUND & -- & {b(len(d), 0)} & {b(d.dur_s.sum() / 3600, 0)} & -- & -- & -- & -- & -- & "
                      f"{b(len(mi), 0)} & -- \\\\")
        continue
    cn = d.MMSI.value_counts()
    ci = mi["Ship ID"].value_counts()
    linhas.append(f"{c} & {b(len(cn), 0)} & {b(len(d), 0)} & {b(d.dur_s.sum() / 3600, 0)} & "
                  f"\\textbf{{{b(neff(cn), 0)}}} & {b(100 * (cn == 1).mean(), 0)}\\% & {b(100 * cn.iloc[0] / len(d), 1)}\\% & "
                  f"{b(d.length.median(), 0)} m & {b(len(ci), 0)} & {b(len(mi), 0)} & \\textbf{{{b(neff(ci), 1)}}} \\\\")
    num(f"neff{c.title()}", neff(cn), 0)
    num(f"navios{c.title()}", len(cn), 0)
    num(f"naviosIara{c.title()}", len(ci), 0)
    num(f"neffIara{c.title()}", neff(ci), 1)
    num(f"topCinco{c.title()}", 100 * cn.iloc[:5].sum() / len(d), 0)
    num(f"topCincoIara{c.title()}", 100 * ci.iloc[:5].sum() / len(mi), 0)
linhas.append(f"\\midrule\nBG fundo novo (2018--22) & -- & {b(len(FN), 0)} & {b(FN.dur_s.sum() / 3600, 0)} & -- & "
              "-- & -- & -- & -- & -- & -- \\\\")
tex("tab_composicao", linhas)

# mesma tabela no formato da apresentação de 16/11 (EDA do IARA): linhas = medidas, colunas = classe × base
M["horas"] = pd.to_numeric(M["Recording time"], errors="coerce") / 3600
vist_us, vist_ia = {c: [] for c in NAV}, {c: [] for c in NAV}
for k, d in F["passagem"].groupby("fold"):  # UniqueShip, split por gravação (passagem)
    trm = set(P.loc[d[d.Subset == "trn"].passagem.astype(int)].MMSI) - {0}
    te = S.loc[d[d.Subset == "test"].passagem.astype(int)]
    for c in NAV:
        vist_us[c] += list(te[te.classe == c].MMSI.isin(trm))
SPL = "results/trainings/multirep/rf_lofar5s_n100_balanced_4c/eval"  # split do artigo (por gravação), 10 folds
Mid = M.set_index(M.ID.astype(int))
for k in range(10):
    sp = pd.read_csv(f"{SPL}/fold_{k}/rf_lofar5s_n100_balanced_4c_split.csv")
    trs = set(Mid.loc[sp[sp.Subset == "trn"].File.astype(int), "Ship ID"])
    te = Mid.loc[sp[sp.Subset == "test"].File.astype(int)]
    for c in NAV:
        vist_ia[c] += list(te[te.classe == c]["Ship ID"].isin(trs))
cel = {}
for c in NAV:
    d = S[S.classe == c]
    mi = M[M.classe == c]
    for base, n, cont, horas, compr, vis in [
            ("us", len(d), d.MMSI.value_counts(), d.dur_s.sum() / 3600, d.groupby("MMSI").length.first().median(), vist_us[c]),
            ("ia", len(mi), mi["Ship ID"].value_counts(), mi.horas.sum(), pd.to_numeric(mi.groupby("Ship ID").Length.first(), errors="coerce").median(), vist_ia[c])]:
        m10 = cont[cont > 10]
        cel[(c, base)] = {
            "grav": f"{b(n, 0)} ({b(horas, 0)} h)",
            "nav": b(len(cont), 0),
            "neff": b(neff(cont), 0 if base == "us" else 1),
            "shan": b(np.exp(-np.sum((cont / n) * np.log(cont / n))), 0),  # exp(entropia de Shannon)
            "um": b((cont == 1).sum(), 0),
            "dez": f"{b(len(m10), 0)} ({b(100 * m10.sum() / n, 0)}\\%)",
            "top": f"{b(cont.iloc[0], 0)} ({b(100 * cont.iloc[0] / n, 0)}\\%)",
            "compr": f"{b(compr, 0)} m",
            "visto": f"{b(100 * np.mean(vis), 0)}\\%",
            # valores numéricos para o destaque (verde onde a UniqueShip supera o IARA)
            "_num": {"grav": n, "nav": len(cont), "neff": neff(cont),
                     "shan": np.exp(-np.sum((cont / n) * np.log(cont / n)))},
        }
ROT = [("grav", "Passagens / gravações (horas)"), ("nav", "Navios distintos"),
       ("neff", "\\textbf{Diversidade} (Simpson)$^1$"),
       ("shan", "\\textbf{Diversidade} (Shannon)$^2$"), ("um", "Navios com 1 passagem/gravação"),
       ("dez", "Navios com $>$ 10 (\\% das passagens)"), ("top", "Navio mais gravado (\\%)"),
       ("compr", "Comprimento (mediana)"), ("visto", "Navio de teste já visto no treino$^3$")]
linhas = []
for chave, rot in ROT:
    if chave == "visto":
        linhas.append("\\midrule")
    vals = []
    for c in NAV:
        for base in ["us", "ia"]:
            v = cel[(c, base)][chave]
            if chave in ("neff", "shan"):
                v = f"\\textbf{{{v}}}"
            if base == "us" and c != "MEDIUM" and chave in cel[(c, "us")]["_num"] and \
                    cel[(c, "us")]["_num"][chave] > cel[(c, "ia")]["_num"][chave]:
                v = f"\\cahi{{{v}}}"
            vals.append(v)
    linhas.append(f"{rot} & " + " & ".join(vals) + " \\\\")
tex("tab_composicao_classes", linhas)
for c in NAV:  # diversidade de Shannon (exp da entropia) para o texto
    for nome, cont in [("shan", S[S.classe == c].MMSI.value_counts()), ("shanIara", M[M.classe == c]["Ship ID"].value_counts())]:
        q = cont / cont.sum()
        num(f"{nome}{c.title()}", np.exp(-np.sum(q * np.log(q))), 0)
num("vistoIaraSmall", 100 * np.mean(vist_ia["SMALL"]), 0)
num("vistoIaraMedium", 100 * np.mean(vist_ia["MEDIUM"]), 0)
num("bgIara", (M.classe == "BACKGROUND").sum(), 0)
num("gravIaraMedium", (M.classe == "MEDIUM").sum(), 0)
for c in NAV:  # quantas vezes a UniqueShip multiplica o nº efetivo do IARA
    num(f"razaoNeff{c.title()}", neff(S[S.classe == c].MMSI.value_counts()) / neff(M[M.classe == c]["Ship ID"].value_counts()), 1)
num("bgPilotoHoras", S[S.classe == "BACKGROUND"].dur_s.sum() / 3600, 0)

# concentração: % acumulado de passagens × nº de navios
fig, ax = plt.subplots(figsize=(6.6, 3.3))
for c in NAV:
    for base, cont, ls in [("UniqueShip", S[S.classe == c].MMSI.value_counts(), "-"),
                           ("IARA", M[M.classe == c]["Ship ID"].value_counts(), "--")]:
        y = 100 * np.cumsum(cont.values) / cont.sum()
        ax.plot(np.arange(1, len(y) + 1), y, ls=ls, color=COR[c], lw=2 if ls == "-" else 1.6)
ax.set_xscale("log")
ax.set_xlabel("nº de navios (do mais para o menos gravado)")
ax.set_ylabel("% acumulado das passagens")
from matplotlib.lines import Line2D  # noqa: E402
h = [Line2D([], [], color=COR[c], lw=2, label=c) for c in NAV] + \
    [Line2D([], [], color=TXT2, lw=2, label="UniqueShip"), Line2D([], [], color=TXT2, lw=1.6, ls="--", label="IARA")]
ax.legend(handles=h, fontsize=9, loc="lower right", ncol=2)
ax.set_ylim(0, 101)
salvar(fig, "concentracao")

# tipos por classe
TIPO = {"tug": "Rebocador", "fishing": "Pesca", "pleasurecraft": "Recreio", "sailing": "Vela",
        "pilotvessel": "Prático", "passengership": "Passageiros", "cargo": "Carga", "tanker": "Tanque",
        "rescue": "Resgate", "dredger": "Draga", "other": "Outros"}
N = S[S.classe != "BACKGROUND"]
# uma tabela por classe, tipos em ordem decrescente de passagens; só os tipos presentes na classe.
# "other" é rótulo da própria UniqueShip (README do ONC_segments_5s), não criado por nós.
for c in NAV:
    d = N[N.classe == c]
    linhas = []
    for t, n_t in d.label.value_counts().items():
        pc = 100 * n_t / len(d)
        pct = "$<$0,1\\%" if pc < 0.05 else f"{b(pc, 1)}\\%"  # nunca mostrar 0% para um tipo que existe
        linhas.append(f"{TIPO[t]} & {b(n_t, 0)} ({b(d[d.label == t].MMSI.nunique(), 0)}) & {pct} \\\\")
    tex(f"tab_tipos_{c.lower()}", linhas)
for c in NAV:
    d = N[N.classe == c]
    top = d.label.value_counts()
    num(f"tipoTop{c.title()}", TIPO[top.index[0]])
    num(f"tipoTopPct{c.title()}", 100 * top.iloc[0] / len(d), 1)

# visão geral: barra empilhada por classe (fração das passagens por tipo), como o slide 9 da EDA de 16/11.
# Tipos com < 6% da classe e o rótulo "other" vão para "Demais tipos" (cinza); detalhes nas tabelas.
LIM = 6.0
frac = {c: N[N.classe == c].label.value_counts(normalize=True) * 100 for c in NAV}
vis = [t for t in N.label.value_counts().index if t != "other" and any(frac[c].get(t, 0) >= LIM for c in NAV)]
PAL8 = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
assert len(vis) <= len(PAL8), vis
COR_T = dict(zip(vis, PAL8))  # cor segue o tipo, igual nas três barras
CLARO = {"#eda100", "#e87ba4", "#1baf7a"}  # preenchimentos claros recebem texto escuro
fig, ax = plt.subplots(figsize=(11, 3.4))
for i, c in enumerate(NAV[::-1]):
    d = N[N.classe == c]
    cont = d.label.value_counts()
    segs = [(t, cont[t], d[d.label == t].MMSI.nunique()) for t in cont.index if t in vis and frac[c][t] >= LIM]
    resto = d[~d.label.isin([t for t, _, _ in segs])]
    segs.append(("demais", len(resto), resto.MMSI.nunique()))
    x = 0
    for t, n_t, nv in segs:
        w = 100 * n_t / len(d)
        cor = COR_T.get(t, "#b4b2a9")
        ax.barh(i, w, left=x, color=cor, edgecolor="white", linewidth=2, height=0.62)
        nome = "Demais tipos" if t == "demais" else TIPO[t]
        curto = len(nome) * 0.75 <= w  # nome cabe no segmento?
        txt = f"{nome}\n{b(n_t, 0)} pass. / {b(nv, 0)} navios" if w >= 17 else (f"{nome}\n{b(w, 0)}%" if curto else f"{b(w, 0)}%")
        ax.text(x + w / 2, i, txt, ha="center", va="center", fontsize=8,
                color="#0b0b0b" if cor in CLARO or t == "demais" else "white")
        x += w
ax.set_yticks(range(len(NAV)))
ax.set_yticklabels([f"{c}\n{b((N.classe == c).sum(), 0)} pass." for c in NAV[::-1]], fontsize=10)
ax.set_xlim(0, 100)
ax.set_xlabel("% das passagens da classe")
ax.grid(False)
from matplotlib.patches import Patch  # noqa: E402
ax.legend(handles=[Patch(color=COR_T[t], label=TIPO[t]) for t in vis] + [Patch(color="#b4b2a9", label="Demais tipos")],
          ncol=len(vis) + 1, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1.2, columnspacing=1.0)
ax.spines["left"].set_visible(False)
salvar(fig, "composicao_tipos")
num("tipoLimite", LIM, 0)
d = N[N.classe == "SMALL"]
num("navRecreioSmall", d[d.label == "pleasurecraft"].MMSI.nunique(), 0)
num("navRebocadorSmall", d[d.label == "tug"].MMSI.nunique(), 0)
num("passPorNavioRecreio", (d.label == "pleasurecraft").sum() / d[d.label == "pleasurecraft"].MMSI.nunique(), 1)
num("passPorNavioRebocador", (d.label == "tug").sum() / d[d.label == "tug"].MMSI.nunique(), 1)

# paralelo de tipos UniqueShip × IARA: DETAILED TYPE do IARA mapeado (por nós) para as categorias da UniqueShip
MAPA_IARA = {
    "Bulk Carrier": "cargo", "Cargo": "cargo", "Container Ship": "cargo", "General Cargo": "cargo",
    "Livestock Carrier": "cargo", "Ore Carrier": "cargo", "Ro-Ro/Container Carrier": "cargo",
    "Timber Carrier": "cargo", "Vehicles Carrier": "cargo",
    "Crude Oil Tanker": "tanker", "LPG Tanker": "tanker", "Oil Products Tanker": "tanker",
    "Oil/Chemical Tanker": "tanker", "Shuttle Tanker": "tanker",
    "Passenger Ship": "passengership", "Ro-Ro/Passenger Ship": "passengership",
    "Fishing Vessel": "fishing", "Pleasure Craft": "pleasurecraft", "Yacht": "pleasurecraft",
    "Tug": "tug", "Towing Vessel": "tug", "Pilot Vessel": "pilotvessel",
    "Motor Hopper": "dredger", "Suction Dredger": "dredger",
    "Anchor Handling Vessel": "offshore", "Offshore Supply Ship": "offshore", "Supply Vessel": "offshore",
    "Tug/Supply Vessel": "offshore", "Multi Purpose Offshore Vessel": "offshore",
    "High-Speed Craft": "other", "Mooring Vessel": "other"}
NI = M[M.classe.isin(NAV)].copy()
NI["label"] = NI["DETAILED TYPE"].str.strip().map(MAPA_IARA)
assert NI.label.notna().all(), NI.loc[NI.label.isna(), "DETAILED TYPE"].unique()
TIPO_B = {**TIPO, "offshore": "Apoio offshore"}
PCT = {}
for c in NAV:
    PCT[(c, "us")] = N[N.classe == c].label.value_counts(normalize=True) * 100
    PCT[(c, "ia")] = NI[NI.classe == c].label.value_counts(normalize=True) * 100
ORD_B = ["cargo", "tanker", "passengership", "tug", "pilotvessel", "fishing", "pleasurecraft", "dredger",
         "offshore", "sailing", "rescue", "other"]
assert set(ORD_B) >= set(N.label) | set(NI.label)
linhas = []
for t in ORD_B:
    cel = []
    for c in NAV:
        for base in ["us", "ia"]:
            pc = PCT[(c, base)].get(t, 0)
            v = "--" if pc == 0 else ("$<$0,1\\%" if pc < 0.05 else f"{b(pc, 1)}\\%")
            if pc >= 20:
                v = f"\\textbf{{{v}}}"
            cel.append(v)
    linhas.append(f"{TIPO_B[t]} & " + " & ".join(cel) + " \\\\")
tex("tab_tipos_bases", linhas)
num("pratIaraSmall", PCT[("SMALL", "ia")].get("pilotvessel", 0), 1)
num("pratUsSmall", PCT[("SMALL", "us")].get("pilotvessel", 0), 1)
num("rebIaraSmall", PCT[("SMALL", "ia")].get("tug", 0), 1)
num("rebUsSmall", PCT[("SMALL", "us")].get("tug", 0), 1)
num("medIaraDragaOff", PCT[("MEDIUM", "ia")].reindex(["dredger", "offshore"]).fillna(0).sum(), 1)
num("medUsDragaOff", PCT[("MEDIUM", "us")].reindex(["dredger", "offshore"]).fillna(0).sum(), 1)
num("cargaIaraLarge", PCT[("LARGE", "ia")].get("cargo", 0), 1)
num("cargaUsLarge", PCT[("LARGE", "us")].get("cargo", 0), 1)
num("tanqueIaraLarge", PCT[("LARGE", "ia")].get("tanker", 0), 1)
num("tanqueUsLarge", PCT[("LARGE", "us")].get("tanker", 0), 1)

# passagens por ano
anos = list(range(2016, 2024))
linhas = []
for nome, d in [("SMALL", S[S.classe == "SMALL"]), ("MEDIUM", S[S.classe == "MEDIUM"]), ("LARGE", S[S.classe == "LARGE"]),
                ("BACKGROUND (piloto)", bg), ("BACKGROUND (fundo novo)", FN)]:
    v = d.ano.value_counts()
    linhas.append(f"{nome} & " + " & ".join(b(v.get(a, 0), 0) if v.get(a, 0) else "--" for a in anos) +
                  f" & {b(len(d), 0)} \\\\")
tex("tab_anos", linhas)
meses_bg = bg.data.dt.month
num("fundoPilotoMesesA", ", ".join(str(x) for x in sorted(meses_bg[bg.ano <= 2017].unique())))
num("fundoPilotoMesesB", ", ".join(str(x) for x in sorted(meses_bg[bg.ano == 2023].unique())))

# =====================================================================================================================
# A0. Base COMPLETA (só metadados; scratch/apres_uniqueship_resumo/base_completa.py, mesmas regras do piloto)
# =====================================================================================================================
B = pd.read_csv(f"{R}/base_completa_passagens.csv", index_col=0, parse_dates=["t0"])
B["ano"] = B.t0.dt.year
ZB = pd.read_csv(f"{R}/base_completa_zips.csv", index_col=0)
assert not (B.ano == 2020).any()
num("bcTrechos", B.n_trechos.sum(), 0)
num("pilTrechos", len(pd.read_parquet("data/uniqueship/piloto_trechos.parquet")), 0)  # slide "O Áudio das Duas Bases"
# taxa da UniqueShip = constante FS da extração (lida do fonte: importar o módulo exige o pacote av)
import ast  # noqa: E402
_fs = [n.value.value for n in ast.parse(open("scratch/uniqueship/extrair_lofar.py", encoding="utf-8").read()).body
       if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "FS"][0]
num("fsUs", _fs / 1000, 0)
num("bcHoras", B.dur_s.sum() / 3600, 0)
num("bcZips", len(ZB), 0)
num("bcGB", ZB.bytes.sum() / 1e9, 0)
num("bcZipGB", ZB.bytes.mean() / 1e9, 0)
num("bcZipsVessel", (ZB.tipo == "vessel").sum(), 0)
num("bcZipsBg", (ZB.tipo == "background").sum(), 0)
num("bcZipsMedium", ZB.tem_medium.sum(), 0)
num("bcNaviosTodos", B[B.MMSI > 0].MMSI.nunique(), 0)
num("bcNaviosDesc", B[B.classe == "DESCARTADO"].MMSI.nunique(), 0)
num("bcPassDesc", (B.classe == "DESCARTADO").sum(), 0)
num("bcHidA", 100 * (B[B.MMSI > 0].hydrophone == "ICLISTENAF2523").mean(), 0)
num("bcAnosMin", str(B.ano.min()))
num("bcAnosMax", str(B.ano.max()))
num("bcDataIni", B.t0.min().strftime("%d/%m/%Y"))
num("bcDataFim", B.t0.max().strftime("%d/%m/%Y"))
_ult19 = B[B.ano == 2019].t0.max()
_pri21 = B[B.ano == 2021].t0.min()
num("bcDataFimDezenove", _ult19.strftime("%d/%m/%Y"))
num("bcDataIniVinteUm", _pri21.strftime("%d/%m/%Y"))
num("bcMesesLacuna", (_pri21.year - _ult19.year) * 12 + _pri21.month - _ult19.month, 0)
num("pilotoGB", ZB[ZB.no_piloto].bytes.sum() / 1e9, 0)
assert set(ZB[ZB.no_piloto & (ZB.tipo == "vessel")].index) == set(ZB[ZB.tem_medium].index)  # piloto = zips com MEDIUM
linhas = []
for c in CLS4:
    d = B[B.classe == c]
    s = S[S.classe == c]
    cont = d.MMSI.value_counts()
    num(f"bcPass{c.title()}", len(d), 0)
    num(f"bcHoras{c.title()}", d.dur_s.sum() / 3600, 0)
    num(f"cobertura{c.title()}", 100 * len(s) / len(d), 0)
    if c == "BACKGROUND":
        linhas.append(f"BACKGROUND & -- & {b(len(d), 0)} & {b(d.dur_s.sum() / 3600, 0)} & -- & -- & "
                      f"{b(len(s), 0)} ({b(100 * len(s) / len(d), 0)}\\%) & -- & -- & -- & -- \\\\")
        continue
    q = cont / cont.sum()
    mi = M[M.classe == c]["Ship ID"].value_counts()
    qi = mi / mi.sum()
    num(f"bcNavios{c.title()}", len(cont), 0)
    num(f"bcNeff{c.title()}", neff(cont), 0)
    num(f"bcShan{c.title()}", np.exp(-np.sum(q * np.log(q))), 0)
    num(f"bcShanIara{c.title()}", np.exp(-np.sum(qi * np.log(qi))), 0)
    # pares (UniqueShip completa, IARA): navios, passagens, Simpson, Shannon; verde onde a base ganha (exceto MEDIUM)
    pares = [(len(cont), len(mi), 0), (len(d), int(mi.sum()), 0), (neff(cont), neff(mi), 0),
             (np.exp(-np.sum(q * np.log(q))), np.exp(-np.sum(qi * np.log(qi))), 0)]
    us_c, ia_c = [], []
    for u, i, k in pares:
        us_c.append(f"\\cahi{{{b(u, k)}}}" if c != "MEDIUM" and u > i else b(u, k))
        ia_c.append(b(i, k))
    linhas.append(f"{c} & {us_c[0]} & {us_c[1]} & {b(d.dur_s.sum() / 3600, 0)} & {us_c[2]} & {us_c[3]} & "
                  f"{b(len(s), 0)} ({b(100 * len(s) / len(d), 0)}\\%) & " + " & ".join(ia_c) + " \\\\")
tex("tab_base_completa", linhas)
cl = B[B.classe == "LARGE"].MMSI.value_counts()
num("bcLargeTopDoisPct", 100 * cl.iloc[:2].sum() / cl.sum(), 0)
num("bcLargeTopDoisPiloto", 100 * B[B.MMSI.isin(cl.index[:2])].no_piloto.mean(), 0)
linhas = []
for c in CLS4:
    v = B[B.classe == c].ano.value_counts()
    linhas.append(f"{c} & " + " & ".join(b(v.get(a, 0), 0) if v.get(a, 0) else "--" for a in anos) +
                  f" & {b(v.sum(), 0)} \\\\")
tex("tab_anos_base", linhas)
# navios distintos por mês (base completa); mês sem nenhuma gravação fica sem linha (lacuna)
B["mes"] = B.t0.dt.to_period("M")
meses = pd.period_range(B.mes.min(), B.mes.max(), freq="M")
com_grav = set(B.mes)
xm = meses.to_timestamp() + pd.Timedelta(days=14)
fig, (ax, axb) = plt.subplots(2, 1, figsize=(11, 3.3), sharex=True, gridspec_kw={"height_ratios": [2.6, 1]})
for c in NAV:
    v = B[B.classe == c].groupby("mes").MMSI.nunique().reindex(meses)
    v[[m in com_grav for m in meses]] = v.fillna(0)
    ax.plot(xm, v.values, color=COR[c], lw=2, marker="o", ms=3, label=c)
    num(f"bcNavMesMed{c.title()}", v.median(), 0)
    num(f"bcNavMesMax{c.title()}", v.max(), 0)
sem = [m for m in meses if m not in com_grav]
num("bcMesesSemGrav", len(sem), 0)
num("bcMesesTotal", len(meses), 0)
# fundo não tem navio: horas de fundo por mês, em painel próprio (outra medida, mesmo eixo de tempo)
vb = (B[B.classe == "BACKGROUND"].groupby("mes").dur_s.sum() / 3600).reindex(meses)
vb[[m in com_grav for m in meses]] = vb.fillna(0)
axb.plot(xm, vb.values, color=COR["BACKGROUND"], lw=2, marker="o", ms=3, label="BACKGROUND")
axb.set_ylabel("horas de\nfundo", fontsize=9)
num("bcBgHorasMesMed", vb.median(), 0)
num("bcBgMesesZero", int((vb == 0).sum()), 0)
num("bcBgMesesCom", int((vb > 0).sum()), 0)
num("bcMesesComGrav", len(com_grav), 0)
for a in (ax, axb):
    for m in sem:
        a.axvspan(m.to_timestamp(), (m + 1).to_timestamp(), color="#e4e3df", lw=0, zorder=0)
# blocos de meses consecutivos sem gravação
blocos = []
for m in sem:
    if blocos and m == blocos[-1][1] + 1:
        blocos[-1][1] = m
    else:
        blocos.append([m, m])
MES = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]
fm = lambda p: f"{MES[p.month - 1]}/{p.year}"
num("bcLacunas", "; ".join(f"{fm(a)}--{fm(z)} ({(z - a).n + 1} meses)" if a != z else fm(a) for a, z in blocos))
num("bcNumLacunas", len(blocos), 0)
num("bcFimContinuo", fm(blocos[0][0] - 1))
ax.set_ylabel("navios distintos\nno mês", fontsize=9)
fig.align_ylabels([ax, axb])
axb.set_xlabel("mês/ano")
tk = [p for p in meses if p.month in (1, 7)]
axb.set_xticks([p.to_timestamp() for p in tk], [fm(p) for p in tk], fontsize=9)
ax.set_xlim(meses[0].to_timestamp(), (meses[-1] + 1).to_timestamp())
h, l = ax.get_legend_handles_labels()
hb, lb = axb.get_legend_handles_labels()
ax.legend(h + hb + [Patch(color="#e4e3df")], l + lb + ["mês sem gravações"], loc="lower center",
          bbox_to_anchor=(0.5, 1.0), ncol=5)
salvar(fig, "navios_mes_base")
# o único mês com gravação e sem fundo: campanha que começa no fim do mês
_ms = [m for m in meses if m in com_grav and vb[m] == 0]
assert len(_ms) == 1
_dm = B[B.mes == _ms[0]]
num("bcBgMesSemFundo", fm(_ms[0]))
num("bcBgMesSemFundoPass", len(_dm), 0)
num("bcBgMesSemFundoDia", _dm.t0.min().strftime("%d/%m"))
_bgb = B[B.classe == "BACKGROUND"]
num("bcBgPrimeiroApos", _bgb[_bgb.t0 > _dm.t0.max()].t0.min().strftime("%d/%m/%Y"))

# o mesmo gráfico para o PILOTO (mesmo eixo de meses e mesmas lacunas da base completa)
S["mes"] = S.data.dt.to_period("M")
FN["mes"] = FN.data.dt.to_period("M")
fig, (ax, axb) = plt.subplots(2, 1, figsize=(11, 3.3), sharex=True, gridspec_kw={"height_ratios": [2.6, 1]})
com_mask = [m in com_grav for m in meses]
for c in NAV:
    v = S[S.classe == c].groupby("mes").MMSI.nunique().reindex(meses)
    v[com_mask] = v.fillna(0)
    ax.plot(xm, v.values, color=COR[c], lw=2, marker="o", ms=3, label=c)
    num(f"pilNavMesMed{c.title()}", v[v > 0].median(), 0)
    num(f"pilMesesCom{c.title()}", int((v > 0).sum()), 0)
for nome, dd, ls in [("BACKGROUND (piloto)", S[S.classe == "BACKGROUND"], "-"), ("fundo novo", FN, "--")]:
    v = (dd.groupby("mes").dur_s.sum() / 3600).reindex(meses)
    v[com_mask] = v.fillna(0)
    axb.plot(xm, v.values, color=COR["BACKGROUND"], lw=2 if ls == "-" else 1.6, ls=ls, marker="o", ms=3, label=nome)
_nav = S[S.classe != "BACKGROUND"]
num("pilMesesNavio", _nav.mes.nunique(), 0)
num("pilMesesFundo", S[S.classe == "BACKGROUND"].mes.nunique(), 0)
num("pilMesesFundoNovo", FN.mes.nunique(), 0)
for a in (ax, axb):
    for m in sem:
        a.axvspan(m.to_timestamp(), (m + 1).to_timestamp(), color="#e4e3df", lw=0, zorder=0)
ax.set_ylabel("navios distintos\nno mês", fontsize=9)
axb.set_ylabel("horas de\nfundo", fontsize=9)
fig.align_ylabels([ax, axb])
axb.set_xlabel("mês/ano")
axb.set_xticks([p.to_timestamp() for p in tk], [fm(p) for p in tk], fontsize=9)
ax.set_xlim(meses[0].to_timestamp(), (meses[-1] + 1).to_timestamp())
h, l = ax.get_legend_handles_labels()
hb, lb = axb.get_legend_handles_labels()
ax.legend(h + hb + [Patch(color="#e4e3df")], l + lb + ["mês sem gravações na base"], loc="lower center",
          bbox_to_anchor=(0.5, 1.0), ncol=6, fontsize=9)
salvar(fig, "navios_mes_piloto")
# funil do piloto: passagens que tocam os zips do piloto -> usadas nos modelos
num("funilToca", len(P), 0)
num("funilCompleta", int(P.completa.sum()), 0)
num("funilDesc", int((P.completa & (P.classe == "DESCARTADO")).sum()), 0)
num("funilSemJanela", int((P.completa & (P.classe != "DESCARTADO")).sum()) - len(S), 0)
num("durSmallBase", B[B.classe == "SMALL"].dur_s.median() / 60, 0)
num("durBgBase", B[B.classe == "BACKGROUND"].dur_s.median() / 60, 0)

# disposição: distância mínima, duração, velocidade
fig, axs = plt.subplots(1, 3, figsize=(11, 3.1))
for c in CLS4:
    d = S[S.classe == c]
    if c != "BACKGROUND":
        x = np.sort(d.dist_min.dropna().values)
        axs[0].plot(x, 100 * np.arange(1, len(x) + 1) / len(x), color=COR[c], lw=2, label=c)
        x = np.sort(d.sog_med.dropna().values)
        axs[2].plot(x, 100 * np.arange(1, len(x) + 1) / len(x), color=COR[c], lw=2, label=c)
    x = np.sort(d.dur_s.values / 60)
    axs[1].plot(x, 100 * np.arange(1, len(x) + 1) / len(x), color=COR[c], lw=2, label=c)
assert S[S.classe != "BACKGROUND"].dist_min.max() <= 2000  # raio de inclusão da base (2 km)
axs[0].axvline(500, color=TXT2, ls="--", lw=1)
axs[0].text(520, 3, "500 m:\nlimite do IARA", fontsize=8, color=TXT2)
axs[0].axvline(2000, color=TXT2, ls=":", lw=1)
axs[0].text(2030, 3, "2 km:\nraio da\nbase", fontsize=8, color=TXT2)
for a in axs:
    a.axhline(50, color=TXT2, ls=":", lw=0.9, zorder=0)
axs[0].text(30, 52, "50% = mediana", fontsize=8, color=TXT2)
axs[0].set_xlabel("distância mínima gravada ao hidrofone (m)"); axs[0].set_xlim(0, 2500)  # noqa: E702
axs[1].set_xscale("log"); axs[1].set_xlabel("duração da passagem (min, escala log)")  # noqa: E702
_tk = [1, 2, 5, 10, 20, 50, 100, 300]
axs[1].set_xticks(_tk, [str(t) for t in _tk])
axs[1].xaxis.set_minor_locator(plt.NullLocator())
axs[1].set_xlim(1, 400)
axs[2].set_xlabel("velocidade média (nós)"); axs[2].set_xlim(0, 40)  # noqa: E702
axs[0].set_ylabel("% das passagens com\nvalor $\\leq$ x", fontsize=10)
h, l = axs[1].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.9))
salvar(fig, "disposicao", tight=False)
for c in NAV:
    d = S[S.classe == c]
    num(f"distPerto{c.title()}", 100 * (d.dist_min <= 500).mean(), 0)
    num(f"distMed{c.title()}", d.dist_min.median(), 0)
    num(f"cpa{c.title()}", 100 * d.cpa_dentro.mean(), 0)
    num(f"sog{c.title()}", d.sog_med.median(), 1)
    num(f"sogMax{c.title()}", d.sog_med.max(), 1)
    num(f"durAteDez{c.title()}", 100 * (d.dur_s <= 600).mean(), 1)
    num(f"durMax{c.title()}", d.dur_s.max() / 60, 0)
    num(f"sogQa{c.title()}", d.sog_med.quantile(0.25), 1)
    num(f"sogQc{c.title()}", d.sog_med.quantile(0.75), 1)
    num(f"dur{c.title()}", d.dur_s.median() / 60, 0)
num("durBg", bg.dur_s.median() / 60, 0)
num("durBgMin", bg.dur_s.min() / 60, 0)
num("hidA", 100 * (S[S.classe != "BACKGROUND"].hydrophone == "ICLISTENAF2523").mean(), 0)
num("passPorNavioSmall", (S.classe == "SMALL").sum() / S[S.classe == "SMALL"].MMSI.nunique(), 1)

# =====================================================================================================================
# B. Resultados dos modelos (predições por passagem, 10 folds)
# =====================================================================================================================


def ler(ent, mod, nc, split="navio"):
    suf = "" if split == "navio" else "_passagem"
    fp = f"{R}/mix_small_medium_us{suf}_{ent}_{mod}_{nc}c_pred.parquet"
    return pd.read_parquet(fp) if os.path.exists(fp) else None


def sp_rec(y, p, nc):
    rec = np.array([np.mean(p[y == c] == c) if np.any(y == c) else np.nan for c in range(nc)])
    r = rec[~np.isnan(rec)]
    return np.sqrt(r.mean() * np.prod(r) ** (1 / len(r))) * 100, rec * 100


def rotulos(d, nc_modelo, alvo):
    y, p = d.real_4c.values.astype(int), d.pred.values.astype(int)
    if alvo == 3:
        y = np.vectorize(DE4.get)(y)
        if nc_modelo == 4:
            p = np.vectorize(DE4.get)(p)
    return y, p


def por_fold(d, nc_modelo, alvo):
    out = []
    for k, g in d.groupby("fold"):
        s, rec = sp_rec(*rotulos(g, nc_modelo, alvo), alvo)
        out.append([k, s, *rec])
    return pd.DataFrame(out, columns=["fold", "SP", *(CLS4 if alvo == 4 else CLS3)])


def confusao(d, nc_modelo, alvo):
    y, p = rotulos(d, nc_modelo, alvo)
    C = np.zeros((alvo, alvo))
    np.add.at(C, (y, p), 1)
    return 100 * C / C.sum(1, keepdims=True)


US, IA = "UniqueShip (teste)", "IARA (todo)"
T = []
PRED = {}
for split in ["navio", "passagem"]:
    for ent, _ in ENT:
        for mod, _ in MOD:
            for nc in [4, 3]:
                d = ler(ent, mod, nc, split)
                if d is None:
                    continue
                PRED[(split, ent, mod, nc)] = d
                for base in [US, IA]:
                    db = d[d.base == base]
                    if len(db) == 0:
                        continue
                    li = {"split": split, "entrada": ent, "modelo": mod, "nc": nc, "base": base}
                    if nc == 4:
                        f4 = por_fold(db, 4, 4)
                        li.update({"SP4": f4.SP.mean(), **{f"R4_{c}": f4[c].mean() for c in CLS4},
                                   "SP4_zero": int((f4.SP == 0).sum())})
                    f3 = por_fold(db, nc, 3)
                    li.update({"SP3": f3.SP.mean(), "SP3_dp": f3.SP.std(), **{f"R3_{c}": f3[c].mean() for c in CLS3}})
                    T.append(li)
T = pd.DataFrame(T)
T.to_csv(f"{OUT}/resultados_modelos.csv", index=False)
# confere com o resumo do treino
chk = pd.read_csv(f"{R}/mix_small_medium_us_resumo.csv")
c4 = chk[(chk.classes == 4) & (chk.base == US) & (chk.entrada == "lofar") & (chk.modelo == "mlp")].SP4.mean()
assert abs(c4 - T.query("split=='navio' & entrada=='lofar' & modelo=='mlp' & nc==4 & base==@US").SP4.iloc[0]) < 1e-6


def g(split, ent, mod, nc, base, col):
    q = T[(T.split == split) & (T.entrada == ent) & (T.modelo == mod) & (T.nc == nc) & (T.base == base)]
    return q[col].iloc[0] if len(q) else np.nan


tem_pass = any(k[0] == "passagem" for k in PRED)
tem_pass3 = any(k[0] == "passagem" and k[3] == 3 for k in PRED)

# tabela SP4: modelos × (split navio | split passagem) × entradas
linhas = []
mx = {s: max(g(s, e, m, 4, US, "SP4") for e, _ in ENT for m, _ in MOD) for s in ["navio", "passagem"]}
for mod, nm in MOD:
    cel = []
    for s in ["navio", "passagem"]:
        for ent, _ in ENT:
            v = g(s, ent, mod, 4, US, "SP4")
            z = g(s, ent, mod, 4, US, "SP4_zero")
            t = b(v)
            if not np.isnan(v) and v == mx[s]:
                t = f"\\cahi{{{t}}}"
            elif not np.isnan(z) and z > 0:
                t = f"\\calo{{{t}}}$^{{{int(z)}}}$"
            cel.append(t)
    linhas.append(f"{nm} & " + " & ".join(cel) + " \\\\")
tex("tab_sp4", linhas)
mlp_l = ("navio", "lofar", "mlp", 4, US)
num("spNavioMlpLofar", g(*mlp_l, "SP4"))
num("spNavioMlpMel", g("navio", "mel", "mlp", 4, US, "SP4"))
num("spPassMlpLofar", g("passagem", "lofar", "mlp", 4, US, "SP4"))
num("spPassMlpMel", g("passagem", "mel", "mlp", 4, US, "SP4"))
num("spNavioMax", mx["navio"])
num("spPassMax", mx["passagem"])

# tabela navio × passagem por combinação (SP4 e recalls)
linhas = []
for ent, ne in ENT:
    for mod, nm in MOD:
        cel = [f"{b(g('navio', ent, mod, 4, US, 'SP4'))} & {b(g('passagem', ent, mod, 4, US, 'SP4'))}"]
        for c in CLS4:
            a_, p_ = g("navio", ent, mod, 4, US, f"R4_{c}"), g("passagem", ent, mod, 4, US, f"R4_{c}")
            ta = f"\\calo{{{b(a_, 0)}}}" if c == "MEDIUM" else b(a_, 0)
            cel.append(f"{ta} & {b(p_, 0)}")
        linhas.append(f"{ne if mod == 'mlp' else ''} & {nm} & " + " & ".join(cel) + " \\\\")
    if ent != "demon":
        linhas.append("\\midrule")
tex("tab_split", linhas)
dd = T[(T.nc == 4) & (T.base == US)].pivot_table(index=["entrada", "modelo"], columns="split",
                                                    values=["SP4"] + [f"R4_{c}" for c in CLS4])
if tem_pass:
    for col, nome in [("SP4", "dSP"), ("R4_SMALL", "dSmall"), ("R4_MEDIUM", "dMedium"), ("R4_LARGE", "dLarge"),
                      ("R4_BACKGROUND", "dBg")]:
        num(nome, (dd[(col, "passagem")] - dd[(col, "navio")]).mean())
    num("medNavioMin", dd[("R4_MEDIUM", "navio")].min(), 0)
    num("medNavioMax", dd[("R4_MEDIUM", "navio")].max(), 0)
    num("medPassMin", dd[("R4_MEDIUM", "passagem")].min(), 0)
    num("medPassMax", dd[("R4_MEDIUM", "passagem")].max(), 0)
rr = T[(T.nc == 4) & (T.base == US) & (T.split == "navio")][[f"R4_{c}" for c in CLS4]]
num("medMenorN", int((rr.idxmin(axis=1) == "R4_MEDIUM").sum()), 0)
for c in CLS4:
    v = dd[(f"R4_{c}", "navio")]
    num(f"rNavioMin{c.title()}", v.min(), 0)
    num(f"rNavioMax{c.title()}", v.max(), 0)

# para onde vão os erros (split navio, 4 classes)
PARES = [("MEDIUM", "SMALL"), ("LARGE", "SMALL"), ("SMALL", "LARGE"), ("SMALL", "BACKGROUND"), ("BACKGROUND", "SMALL")]
linhas, ERR = [], []
for ent, ne in ENT:
    for mod, nm in MOD:
        C = confusao(PRED[("navio", ent, mod, 4)].query("base==@US"), 4, 4)
        v = [C[CLS4.index(a), CLS4.index(p)] for a, p in PARES]
        ERR.append(v)
        linhas.append(f"{ne if mod == 'mlp' else ''} & {nm} & " + " & ".join(b(x, 0) for x in v) + " \\\\")
    if ent != "demon":
        linhas.append("\\midrule")
tex("tab_erros", linhas)
ERR = np.array(ERR)
for i, nome in enumerate(["MedSmall", "LargeSmall", "SmallLarge", "SmallBg", "BgSmall"]):
    num(f"err{nome}Min", ERR[:, i].min(), 0)
    num(f"err{nome}Max", ERR[:, i].max(), 0)
num("errMedSmallN", int((ERR[:, 0] >= 50).sum()), 0)

C = confusao(PRED[("navio", "hht", "mlp", 4)].query("base==@US"), 4, 4)
num("hhtMedSmall", C[1, 0], 0)
num("hhtMedMed", C[1, 1], 0)

# matrizes de confusão
CURTO4 = ["SMALL", "MEDIUM", "LARGE", "BG"]
CURTO3 = ["MIX", "LARGE", "BG"]


def painel_conf(itens, nome, rot, larg=11.5):
    fig, axs = plt.subplots(1, len(itens), figsize=(larg, 3.05))
    for ax, (tit, C) in zip(np.atleast_1d(axs), itens):
        ax.imshow(C, cmap="Blues", vmin=0, vmax=100)
        ax.grid(False)
        n = len(rot)
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{C[i, j]:.0f}", ha="center", va="center", fontsize=10 if n == 4 else 11,
                        color="white" if C[i, j] > 55 else "#0b0b0b", fontweight="bold" if i == j else "normal")
        ax.set_xticks(range(n)); ax.set_xticklabels(rot, fontsize=8)  # noqa: E702
        ax.set_yticks(range(n)); ax.set_yticklabels(rot, fontsize=8)  # noqa: E702
        ax.set_title(tit, fontsize=10)
        ax.set_xlabel("previsto", fontsize=9)
        for s in ax.spines.values():
            s.set_visible(False)
    np.atleast_1d(axs)[0].set_ylabel("real", fontsize=9)
    salvar(fig, nome)


for mod, nm in MOD:
    itens = []
    for ent, ne in ENT:
        d = PRED[("navio", ent, mod, 4)].query("base==@US")
        itens.append((f"{nm} {ne} (SP {b(g('navio', ent, mod, 4, US, 'SP4'))})", confusao(d, 4, 4)))
    painel_conf(itens, f"confusao_{mod}", CURTO4)
if tem_pass:
    itens = []
    for ent, ne in ENT:
        d = PRED.get(("passagem", ent, "mlp", 4))
        if d is not None:
            itens.append((f"MLP {ne} (SP {b(g('passagem', ent, 'mlp', 4, US, 'SP4'))})", confusao(d, 4, 4)))
    painel_conf(itens, "confusao_passagem_mlp", CURTO4)
for base, nome in [(US, "confusao_mix_mlp"), (IA, "confusao_mix_mlp_iara")]:
    itens = []
    for ent, ne in ENT:
        d = PRED[("navio", ent, "mlp", 3)].query("base==@base")
        itens.append((f"MLP {ne} (SP {b(g('navio', ent, 'mlp', 3, base, 'SP3'))})", confusao(d, 3, 3)))
    painel_conf(itens, nome, CURTO3, larg=10.5)

# =====================================================================================================================
# C. Navio visto no treino (split por passagem) e acerto por navio (split por navio)
# =====================================================================================================================
if tem_pass:
    Fp = F["passagem"]
    vis = []
    for k, d in Fp.groupby("fold"):
        trm = set(P.loc[d[d.Subset == "trn"].passagem.astype(int)].MMSI) - {0}
        te = d[d.Subset == "test"].passagem.astype(int)
        vis.append(pd.DataFrame({"fold": k, "id": te.values, "visto": P.loc[te].MMSI.isin(trm).values}))
    VIS = pd.concat(vis)
    linhas = []
    pct = {}
    for c in NAV:
        q = VIS.merge(S[["classe"]], left_on="id", right_index=True)
        pct[c] = 100 * q[q.classe == c].visto.mean()
    num("vistoSmall", pct["SMALL"], 0)
    num("vistoMedium", pct["MEDIUM"], 0)
    num("vistoLarge", pct["LARGE"], 0)
    REC = []
    for ent, ne in ENT:
        for mod, nm in MOD:
            d = PRED.get(("passagem", ent, mod, 4))
            if d is None:
                continue
            d = d[d.base == US].merge(VIS, on=["fold", "id"])
            cel = []
            for c in NAV:
                ci = CLS4.index(c)
                for v in [True, False]:
                    q = d[(d.real_4c == ci) & (d.visto == v)]
                    r = 100 * (q.pred == ci).mean()
                    cel.append(r)
                    REC.append({"entrada": ent, "modelo": mod, "classe": c, "visto": v, "recall": r, "n": len(q)})
            nav = [g("navio", ent, mod, 4, US, f"R4_{c}") for c in NAV]
            if mod in ("mlp", "bigru"):
                linhas.append(f"{ne if mod == 'mlp' else ''} & {nm} & " + " & ".join(
                    f"\\cahi{{{b(cel[2 * i], 0)}}} & {b(cel[2 * i + 1], 0)} & {b(nav[i], 0)}" for i in range(3)) + " \\\\")
        if ent != "demon":
            linhas.append("\\midrule")
    tex("tab_visto", linhas)
    REC = pd.DataFrame(REC)
    for c in NAV:
        q = REC[REC.classe == c].pivot_table(index=["entrada", "modelo"], columns="visto", values="recall")
        num(f"gapVisto{c.title()}", (q[True] - q[False]).mean(), 0)
        num(f"novoMaior{c.title()}", int((q[False] > q[True]).sum()), 0)
    num("nCombVisto", len(q), 0)
    # LARGE: as passagens de navio novo são de navios diferentes (mais perto? menos frequentes?)
    q = VIS.drop_duplicates("id").merge(S[["classe", "dist_min"]], left_on="id", right_index=True)
    q = q[q.classe == "LARGE"]
    num("distLargeVisto", q[q.visto].dist_min.median(), 0)
    num("distLargeNovo", q[~q.visto].dist_min.median(), 0)

# acerto por navio: MLP LOFAR, split por navio, 4 classes. Cada passagem é testada 5 vezes (5 repetições).
rng = np.random.default_rng(0)
ACN, RESN = {}, {}
for ent in ["lofar", "mel"]:
    d = PRED[("navio", ent, "mlp", 4)].query("base==@US").copy()
    d["ok"] = (d.pred == d.real_4c).astype(float)
    pp = d.groupby("id").ok.mean().to_frame().join(S[["MMSI", "classe"]])
    ACN[ent] = pp
fig, axs = plt.subplots(1, 3, figsize=(11, 2.8), sharey=False)
bins = np.linspace(0, 1, 11)
linhas = []
for ax, c in zip(axs, NAV):
    pp = ACN["lofar"][ACN["lofar"].classe == c]
    nav = pp.groupby("MMSI").ok.agg(["mean", "size"])
    nav = nav[nav["size"] >= 3]
    sel = pp[pp.MMSI.isin(nav.index)]
    obs = nav["mean"].values
    nulos = []
    for _ in range(300):
        emb = sel.assign(ok=rng.permutation(sel.ok.values)).groupby("MMSI").ok.mean().values
        nulos.append(np.histogram(emb, bins)[0])
    hn = np.mean(nulos, 0)
    ho = np.histogram(obs, bins)[0]
    ax.bar(bins[:-1] + 0.05, 100 * ho / len(obs), width=0.09, color=COR[c], label="observado")
    ax.step(bins, 100 * np.r_[hn, hn[-1]] / len(obs), where="post", color="#0b0b0b", lw=1.4,
            label="se o acerto não\ndependesse do navio")
    ax.set_title(f"{c}: {len(obs)} navios com ≥ 3 passagens", fontsize=10)
    ax.set_xlabel("fração de acerto do navio")
    sd_o = obs.std()
    sd_n = np.mean([sel.assign(ok=rng.permutation(sel.ok.values)).groupby("MMSI").ok.mean().std() for _ in range(100)])
    tudo = 100 * (obs >= 0.9).mean()
    nada = 100 * (obs <= 0.1).mean()
    tudo_n = 100 * hn[-1] / len(obs)
    nada_n = 100 * hn[0] / len(obs)
    # voto por navio: o navio é "acertado" se a maioria das passagens acerta
    voto_nav = 100 * (nav["mean"] > 0.5).mean()
    linhas.append(f"{c} & {b(len(obs), 0)} & {b(100 * sel.ok.mean(), 0)} & {b(voto_nav, 0)} & {b(tudo, 0)} ({b(tudo_n, 0)}) & "
                  f"{b(nada, 0)} ({b(nada_n, 0)}) & {b(sd_o * 100, 0)} ({b(sd_n * 100, 0)}) \\\\")
    num(f"navTudo{c.title()}", tudo, 0)
    num(f"navNada{c.title()}", nada, 0)
    num(f"navNadaNulo{c.title()}", nada_n, 0)
    num(f"navTudoNulo{c.title()}", tudo_n, 0)
    num(f"navN{c.title()}", len(obs), 0)
    num(f"navAcerto{c.title()}", 100 * sel.ok.mean(), 0)
    RESN[c] = (tudo, tudo_n, nada, nada_n)
axs[0].set_ylabel("% dos navios")
axs[0].legend(fontsize=8, loc="upper left")
salvar(fig, "acerto_navio")

# versão simplificada do slide: % dos navios quase sempre acertados (>= 90%) e quase sempre errados (<= 10%),
# observado x esperado se o erro fosse ao acaso (embaralhamento)
fig, axs = plt.subplots(1, 2, figsize=(10, 2.7), sharey=True)
xx = np.arange(len(NAV))
for ax, (k_o, k_n), tit in zip(axs, [(0, 1), (2, 3)],
                               ["navios quase sempre ACERTADOS (≥ 90% das passagens)",
                                "navios quase sempre ERRADOS (≤ 10% das passagens)"]):
    o = [RESN[c][k_o] for c in NAV]
    n_ = [RESN[c][k_n] for c in NAV]
    ax.bar(xx - 0.19, o, 0.36, color=[COR[c] for c in NAV], label="observado")
    ax.bar(xx + 0.19, n_, 0.36, color="#c9c7c1", label="se o erro caísse ao acaso")
    for i in range(len(NAV)):
        ax.text(xx[i] - 0.19, o[i] + 1.5, f"{o[i]:.0f}%", ha="center", fontsize=9, color=TXT2)
        ax.text(xx[i] + 0.19, n_[i] + 1.5, f"{n_[i]:.0f}%", ha="center", fontsize=9, color=TXT2)
    ax.set_xticks(xx, NAV)
    ax.set_title(tit, fontsize=10, loc="left")
    ax.set_ylim(0, 85)
    ax.grid(axis="x", visible=False)
axs[0].set_ylabel("% dos navios")
from matplotlib.patches import Patch  # noqa: E402,F811
axs[0].legend(handles=[Patch(color=TXT2, label="observado (cor da classe)"),
                       Patch(color="#c9c7c1", label="se o erro caísse ao acaso")], fontsize=8, loc="upper left")
salvar(fig, "acerto_navio_simples")
tex("tab_acerto_navio", linhas)

# LARGE acertadas × oscilam × erradas: espectro LOFAR médio 0–500 Hz (mesma análise do slide 23 da apresentação
# 20261116-eda-iara-dados, lá com a CNN LOFAR no IARA; aqui MLP LOFAR, split por navio, 5 testes por passagem).
# Espectro de cada passagem = média do LOFAR sem normalização (dB acima do fundo TPSW) sobre a passagem inteira
# (cache de notebooks/src/generate_uniqueship_lofar_notebook.py), como o cache do IARA.
MEDL = pd.read_pickle("data/uniqueship_processed/lofar_espectro_medio.pkl")
FQ = (np.arange(1024) + 1) * 16000 / 2048
d = PRED[("navio", "lofar", "mlp", 4)].query("base==@US")
lab = d.groupby("id").real_4c.first()
COR_G = {"acertadas": "#1a9850", "oscilam": "#d9a400", "erradas": "#d73027"}
# referências tracejadas; LARGE em cinza-escuro para não confundir com o verde das acertadas
COR_REF = {"SMALL": COR["SMALL"], "MEDIUM": COR["MEDIUM"], "LARGE": "#3a3a3a", "BACKGROUND": "#a8a6a0"}
BAND = (FQ >= 31) & (FQ <= 86)  # banda da corcova grave (memória do projeto: LARGE acertadas no IARA, 31–86 Hz)
k5 = FQ <= 500


def espectro_grupos(classe, pre):
    ci = CLS4.index(classe)
    tx = d[d.real_4c == ci].groupby("id").apply(lambda s: (s.pred == ci).mean())
    GR = {"acertadas": tx.index[tx == 1], "oscilam": tx.index[(tx > 0) & (tx < 1)], "erradas": tx.index[tx == 0]}
    fig, ax = plt.subplots(figsize=(9, 3.4))
    for gname, ids in GR.items():
        X = MEDL.loc[ids].values
        m, se = X.mean(0), X.std(0) / np.sqrt(len(X))
        ax.plot(FQ[k5], m[k5], color=COR_G[gname], lw=1.8, label=f"{classe} {gname} ({b(len(ids), 0)})")
        ax.fill_between(FQ[k5], (m - 1.96 * se)[k5], (m + 1.96 * se)[k5], color=COR_G[gname], alpha=0.2, lw=0)
        ip = np.argmax(np.where(BAND, m, -np.inf))
        num(f"{pre}Pico{gname.title()}", m[ip], 1)
        num(f"{pre}PicoHz{gname.title()}", FQ[ip], 0)
        num(f"{pre}Banda{gname.title()}", m[BAND].mean(), 1)  # nível médio na banda 31–86 Hz
        num(f"{pre}N{gname.title()}", len(ids), 0)
    for c in CLS4:  # todas as classes como referência (a própria classe também: "todas" = os três grupos juntos)
        X = MEDL.loc[lab.index[lab == CLS4.index(c)]].values
        ax.plot(FQ[k5], X.mean(0)[k5], color=COR_REF[c], lw=1.1, ls="--", label=f"{c} (todas)")
        num(f"{pre}BandaRef{c.title()}", X.mean(0)[BAND].mean(), 1)
        if c == "LARGE":  # referência fixa: topo da curva média do LARGE (todas), banda 31–86 Hz (o mesmo do slide 38)
            ipL = np.argmax(np.where(BAND, X.mean(0), -np.inf))
            ax.axvline(FQ[ipL], color=COR_REF[c], ls=":", lw=1.2)
            ax.text(FQ[ipL] + 4, 0.4, f"topo médio\nLARGE (todas): {b(FQ[ipL], 0)} Hz", fontsize=7, color=TXT2)
            num(f"{pre}TopoLargeHz", FQ[ipL], 0)
    ax.axvspan(31, 86, color="#e4e3df", alpha=0.5, lw=0)
    ax.text(58, 11.3, "31–86 Hz", ha="center", fontsize=8, color=TXT2)
    ax.set_xlim(0, 500)
    ax.set_ylim(0, 12)  # as primeiras faixas (< 20 Hz) passam de 12 dB e ficam cortadas
    ax.set_xlabel("frequência (Hz)")
    ax.set_ylabel("LOFAR médio\n(dB acima do fundo TPSW)")
    ax.legend(fontsize=8, ncol=2, loc="upper right")
    salvar(fig, f"{classe.lower()}_espectro_us")
    # acertada × errada na banda 31–86 Hz: % dos pares (acertada, errada) em que a acertada tem mais energia
    ba = MEDL.loc[GR["acertadas"]].values[:, BAND].mean(1)
    be = MEDL.loc[GR["erradas"]].values[:, BAND].mean(1)
    num(f"{pre}AucBanda", 100 * (ba[:, None] > be[None, :]).mean(), 0)
    num(f"{pre}PctAcert", 100 * len(GR["acertadas"]) / len(tx), 0)
    num(f"{pre}NTot", len(tx), 0)
    # destino das passagens sempre erradas: classe mais votada nos 5 testes
    q = d[d.id.isin(GR["erradas"])]
    dest = q.groupby("id").pred.agg(lambda s: s.value_counts().idxmax()).map(dict(enumerate(CLS4))).value_counts(normalize=True)
    for c in CLS4:
        num(f"{pre}Dest{c.title()}", 100 * dest.get(c, 0), 0)


espectro_grupos("LARGE", "lg")
espectro_grupos("SMALL", "sm")

# as 4 classes (todas as gravações/passagens) no IARA e na UniqueShip, mesma escala. IARA: cache do
# notebooks/src/generate_eda_lofar_notebook.py (LOFAR médio por gravação, sem normalização, 48 kHz ÷ 3 -> mesma grade).
# UniqueShip: as passagens do teste (as mesmas dos slides anteriores).
MEDI = pd.read_pickle("data/iara_processed/cache_lofar_espectro_medio.pkl")
MEDI.index = MEDI.index.astype(int)
labI = M.set_index(M.ID.astype(int)).Target.astype(int)
labI = labI[labI.index.isin(MEDI.index)]
COR_C = {**COR, "BACKGROUND": "#8a8984"}
# cada base: painel 0–500 Hz (eixo até 14 dB) + painel 0–30 Hz (eixo até 40 dB, mostra o topo abaixo de 20 Hz)
fig, AX = plt.subplots(1, 4, figsize=(13, 3.4), gridspec_kw={"width_ratios": [3, 1, 3, 1]})
axs = [AX[0], AX[2]]
kb = FQ <= 32  # faixas de 7,8, 15,6, 23,4 e 31,2 Hz
for ax, axb, (nb, MD, LB) in zip(axs, [AX[1], AX[3]], [("IARA", MEDI, labI), ("UniqueShip", MEDL, lab)]):
    for c in CLS4:
        ids = LB.index[LB == CLS4.index(c)]
        X = MD.loc[ids].values
        m, se = X.mean(0), X.std(0) / np.sqrt(len(X))
        ax.plot(FQ[k5], m[k5], color=COR_C[c], lw=1.7, label=f"{c} ({b(len(ids), 0)})")
        ax.fill_between(FQ[k5], (m - 1.96 * se)[k5], (m + 1.96 * se)[k5], color=COR_C[c], alpha=0.2, lw=0)
        axb.plot(FQ[kb], m[kb], "-o", color=COR_C[c], lw=1.5, ms=4)
        num(f"cl{'Ia' if nb == 'IARA' else 'Us'}Prim{c.title()}", m[0], 1)  # 1ª faixa (7,8 Hz)
        ip = np.argmax(np.where(BAND, m, -np.inf))
        tag = "Ia" if nb == "IARA" else "Us"
        num(f"cl{tag}Banda{c.title()}", m[BAND].mean(), 1)
        num(f"cl{tag}Pico{c.title()}", m[ip], 1)
        num(f"cl{tag}PicoHz{c.title()}", FQ[ip], 0)
        num(f"cl{tag}N{c.title()}", len(ids), 0)
        num(f"cl{tag}Alto{c.title()}", m[(FQ >= 200) & (FQ <= 500)].mean(), 1)  # nível médio 200–500 Hz
        if c == "LARGE":  # linha tracejada no topo da curva média do LARGE (banda 31–86 Hz)
            ax.axvline(FQ[ip], color=COR_C[c], ls="--", lw=1)
            ax.text(FQ[ip] + 4, 0.4, f"topo médio\nLARGE: {b(FQ[ip], 0)} Hz", fontsize=7, color=TXT2)
    ax.axvspan(31, 86, color="#e4e3df", alpha=0.5, lw=0)
    ax.text(58, 13.2, "31–86 Hz", ha="center", fontsize=8, color=TXT2)
    ax.set_xlim(0, 500)
    ax.set_ylim(0, 14)  # as primeiras faixas (< 20 Hz) passam do limite: ver o painel de 0–30 Hz
    ax.set_title(f"{nb}: 0–500 Hz", fontsize=10, loc="left")
    ax.set_xlabel("frequência (Hz)")
    ax.legend(fontsize=8, loc="upper right")
    axb.set_xlim(0, 33)
    axb.set_ylim(0, 40)
    axb.set_xticks([0, 10, 20, 30])
    axb.set_title(f"{nb}: 0–30 Hz", fontsize=10, loc="left")
    axb.set_xlabel("frequência (Hz)")
    axb.axhline(14, color=TXT2, ls=":", lw=1)
    axb.text(32, 14.8, "limite do\npainel ao lado", fontsize=7, color=TXT2, ha="right")
num("clPrimHz", FQ[0], 1)
axs[0].set_ylabel("LOFAR médio\n(dB acima do fundo TPSW)")
salvar(fig, "classes_espectro_iara_us")
# contraste LARGE − SMALL na banda 31–86 Hz, em cada base (diferença entre as médias das classes)
for nb, MD, LB, tag in [("IARA", MEDI, labI, "Ia"), ("UniqueShip", MEDL, lab, "Us")]:
    mb = {c: MD.loc[LB.index[LB == CLS4.index(c)]].values[:, BAND].mean() for c in ["SMALL", "LARGE"]}
    num(f"cl{tag}ContrasteLS", mb["LARGE"] - mb["SMALL"], 1)
# topo médio do LARGE com resolução abaixo da faixa (7,8 Hz): parábola pelas 3 faixas do topo; IC 95% por bootstrap
# de navios (1.000 sorteios com reposição; navio = Ship ID no IARA, MMSI na UniqueShip)
DF = FQ[1] - FQ[0]
num("clLargura", DF, 1)


def topo_interp(m):
    j = int(np.argmax(np.where(BAND, m, -np.inf)))
    a, b_, c = m[j - 1], m[j], m[j + 1]
    return FQ[j] + 0.5 * (a - c) / (a - 2 * b_ + c) * DF


rng_t = np.random.default_rng(0)
navI = M.set_index(M.ID.astype(int))["Ship ID"]
for tag, MD, LB, nav in [("Ia", MEDI, labI, navI), ("Us", MEDL, lab, S["MMSI"])]:
    ids = LB.index[LB == CLS4.index("LARGE")]
    X = MD.loc[ids].values
    sh = nav.reindex(ids).values
    grupos = {k: np.where(sh == k)[0] for k in pd.unique(sh)}
    chaves = list(grupos)
    tops = [topo_interp(X[np.concatenate([grupos[chaves[i]] for i in rng_t.integers(0, len(chaves), len(chaves))])].mean(0))
            for _ in range(1000)]
    num(f"cl{tag}TopoInterp", topo_interp(X.mean(0)), 1)
    num(f"cl{tag}TopoIcA", np.percentile(tops, 2.5), 1)
    num(f"cl{tag}TopoIcB", np.percentile(tops, 97.5), 1)
    num(f"cl{tag}TopoNav", len(chaves), 0)

# mesmo gráfico com a UniqueShip restrita às passagens a até 500 m do hidrofone (limite do IARA); o fundo não tem
# distância (sem navio) e entra inteiro nas duas bases
perto = S.dist_min.reindex(lab.index) <= 500
labP = lab[perto | (lab == CLS4.index("BACKGROUND"))]
fig, axs = plt.subplots(1, 2, figsize=(11, 3.3), sharey=True)
for ax, (nb, MD, LB, tag) in zip(axs, [("IARA (todas, até 500 m)", MEDI, labI, "Ia"),
                                       ("UniqueShip (só passagens até 500 m)", MEDL, labP, "Up")]):
    for c in CLS4:
        ids = LB.index[LB == CLS4.index(c)]
        X = MD.loc[ids].values
        m, se = X.mean(0), X.std(0) / np.sqrt(len(X))
        ax.plot(FQ[k5], m[k5], color=COR_C[c], lw=1.7, label=f"{c} ({b(len(ids), 0)})")
        ax.fill_between(FQ[k5], (m - 1.96 * se)[k5], (m + 1.96 * se)[k5], color=COR_C[c], alpha=0.2, lw=0)
        if tag == "Up":
            num(f"clUpBanda{c.title()}", m[BAND].mean(), 1)
            num(f"clUpN{c.title()}", len(ids), 0)
        if c == "LARGE":
            ip = np.argmax(np.where(BAND, m, -np.inf))
            ax.axvline(FQ[ip], color=COR_C[c], ls="--", lw=1)
            ax.text(FQ[ip] + 4, 0.4, f"topo médio\nLARGE: {b(FQ[ip], 0)} Hz", fontsize=7, color=TXT2)
    ax.axvspan(31, 86, color="#e4e3df", alpha=0.5, lw=0)
    ax.text(58, 13.2, "31–86 Hz", ha="center", fontsize=8, color=TXT2)
    ax.set_xlim(0, 500)
    ax.set_ylim(0, 14)
    ax.set_title(nb, fontsize=10, loc="left")
    ax.set_xlabel("frequência (Hz)")
    ax.legend(fontsize=8, loc="upper right")
axs[0].set_ylabel("LOFAR médio\n(dB acima do fundo TPSW)")
salvar(fig, "classes_espectro_iara_us500")
mb = {c: MEDL.loc[labP.index[labP == CLS4.index(c)]].values[:, BAND].mean() for c in ["SMALL", "LARGE"]}
num("clUpContrasteLS", mb["LARGE"] - mb["SMALL"], 1)
for c in NAV:
    num(f"clUpPct{c.title()}", 100 * labP.eq(CLS4.index(c)).sum() / lab.eq(CLS4.index(c)).sum(), 0)

# pico do fundo do IARA acima da banda da corcova (90–200 Hz)
_m = MEDI.loc[labI.index[labI == 3]].values.mean(0)
_k = (FQ >= 90) & (FQ <= 200)
num("clIaBgPicoHz", FQ[_k][np.argmax(_m[_k])], 0)

# acerto por passagem × distância, velocidade, CPA, hidrofone (MLP LOFAR e MEL, split por navio)
FX = [0, 500, 1000, 1500, np.inf]
RFX = ["< 0,5", "0,5–1", "1–1,5", "≥ 1,5"]
fig, axs = plt.subplots(1, 2, figsize=(10, 3.0), sharey=True)
for ax, ent, ne in zip(axs, ["lofar", "mel"], ["LOFAR", "MEL"]):
    d = PRED[("navio", ent, "mlp", 4)].query("base==@US").merge(S[["dist_min"]], left_on="id", right_index=True)
    d["fx"] = pd.cut(d.dist_min, FX, labels=RFX, right=False)
    for c in ["SMALL", "LARGE"]:
        ci = CLS4.index(c)
        q = d[d.real_4c == ci]
        r = q.groupby("fx", observed=False).pred.apply(lambda s: 100 * (s == ci).mean())
        ax.plot(range(len(RFX)), r.values, "-o", color=COR[c], lw=2, ms=6, label=f"{c}: acerto")
        if c == "SMALL":
            r2 = q.groupby("fx", observed=False).pred.apply(lambda s: 100 * (s == 3).mean())
            ax.plot(range(len(RFX)), r2.values, "--o", color=COR["BACKGROUND"], lw=1.6, ms=5, label="SMALL → BACKGROUND")
        if c == "LARGE":
            r3 = q.groupby("fx", observed=False).pred.apply(lambda s: 100 * (s == 0).mean())
            ax.plot(range(len(RFX)), r3.values, "--o", color=COR["SMALL"], lw=1.6, ms=5, label="LARGE → SMALL")
    ax.set_xticks(range(len(RFX))); ax.set_xticklabels(RFX)  # noqa: E702
    ax.set_xlabel("distância mínima ao hidrofone (km)")
    ax.set_title(f"MLP {ne}, split por navio", fontsize=10)
axs[0].set_ylabel("% das passagens")
h_, l_ = axs[0].get_legend_handles_labels()
fig.legend(h_, l_, fontsize=9, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(rect=(0, 0, 1, 0.9))
salvar(fig, "acerto_distancia", tight=False)

# um slide por classe (LARGE, SMALL): acerto e erro principal × distância mínima gravada, as 4 extrações (MLP, split
# por navio). Cores das extrações distintas das cores das classes.
COR_E = {"lofar": "#3d3d9e", "mel": "#c2185b", "hht": "#00897b", "demon": "#8d6e63"}
for c, ci_err, nome_err in [("LARGE", 0, "SMALL"), ("SMALL", 3, "BACKGROUND")]:
    ci = CLS4.index(c)
    fig, axs = plt.subplots(1, 2, figsize=(10, 2.9), sharex=True)
    ns = None
    for ent, ne in ENT:
        d = PRED[("navio", ent, "mlp", 4)].query("base==@US").merge(S[["dist_min"]], left_on="id", right_index=True)
        q = d[d.real_4c == ci].copy()
        q["fx"] = pd.cut(q.dist_min, FX, labels=RFX, right=False)
        gq = q.groupby("fx", observed=False)
        ac = gq.pred.apply(lambda s: 100 * (s == ci).mean()).values
        er = gq.pred.apply(lambda s: 100 * (s == ci_err).mean()).values
        axs[0].plot(range(len(RFX)), ac, "-o", color=COR_E[ent], lw=2, ms=5, label=ne)
        axs[1].plot(range(len(RFX)), er, "-o", color=COR_E[ent], lw=2, ms=5, label=ne)
        n_pass = gq.id.nunique().values
        ns = n_pass if ns is None else ns
        for k, rot in [(0, "Perto"), (len(RFX) - 1, "Longe")]:
            num(f"dist{c.title()}{rot}{ent.title()}", ac[k], 0)
            num(f"dist{c.title()}Err{rot}{ent.title()}", er[k], 0)
    for k, rot in enumerate(["Perto", "Meio", "MeioLonge", "Longe"]):  # macros LaTeX não aceitam dígitos
        num(f"dist{c.title()}N{rot}", ns[k], 0)
    axs[0].set_title(f"{c} classificado como {c} (acerto)", fontsize=10, loc="left")
    axs[1].set_title(f"{c} classificado como {nome_err} (erro)", fontsize=10, loc="left")
    for ax in axs:
        ax.set_xticks(range(len(RFX)), [f"{r}\n({b(n, 0)} pass.)" for r, n in zip(RFX, ns)], fontsize=9)
        ax.set_xlabel("distância mínima gravada ao hidrofone (km)")
        ax.set_ylim(0, 100)
    axs[0].set_ylabel("% das passagens")
    h_, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h_, l_, fontsize=9, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    salvar(fig, f"acerto_distancia_{c.lower()}", tight=False)

d = PRED[("navio", "lofar", "mlp", 4)].query("base==@US").merge(S, left_on="id", right_index=True)
FAT = [("CPA dentro da passagem", "cpa_dentro", [(True, "sim"), (False, "não")]),
       ("Hidrofone", "hydrophone", [("ICLISTENAF2523", "2523"), ("ICLISTENAF2556", "2556")])]
d["vel"] = pd.cut(d.sog_med, [0, 6, 10, np.inf], labels=["< 6 nós", "6–10 nós", "> 10 nós"], right=False)
FAT.append(("Velocidade", "vel", [("< 6 nós", "$<$ 6 nós"), ("6–10 nós", "6--10"), ("> 10 nós", "$>$ 10")]))
assert not (d.ano == 2020).any()  # a UniqueShip inteira não tem 2020
d["periodo"] = np.where(d.ano <= 2019, "2016–19", "2021–23")
FAT.append(("Ano", "periodo", [("2016–19", "2016--19"), ("2021–23", "2021--23")]))
linhas = []
for tit, col, niveis in FAT:
    for i, (v, rot) in enumerate(niveis):
        cel = []
        for c in NAV:
            ci = CLS4.index(c)
            q = d[(d.real_4c == ci) & (d[col] == v)]
            cel.append(f"{b(100 * (q.pred == ci).mean(), 0)} ({b(q.id.nunique(), 0)})" if len(q) else "--")
        linhas.append(f"{tit if i == 0 else ''} & {rot} & " + " & ".join(cel) + " \\\\")
    if col != "periodo":
        linhas.append("\\midrule")
tex("tab_fatores", linhas)
for ent in ["lofar", "mel"]:
    dd_ = PRED[("navio", ent, "mlp", 4)].query("base==@US").merge(S[["dist_min"]], left_on="id", right_index=True)
    q = dd_[dd_.real_4c == 0]
    num(f"smallBgPerto{ent.title()}", 100 * (q[q.dist_min < 500].pred == 3).mean(), 0)
    num(f"smallBgLonge{ent.title()}", 100 * (q[q.dist_min >= 1500].pred == 3).mean(), 0)
    q = dd_[dd_.real_4c == 2]
    num(f"largePerto{ent.title()}", 100 * (q[q.dist_min < 500].pred == 2).mean(), 0)
    num(f"largeLonge{ent.title()}", 100 * (q[q.dist_min >= 1500].pred == 2).mean(), 0)

# =====================================================================================================================
# D. Três classes (mix_small_medium)
# =====================================================================================================================
linhas = []
for ent, ne in ENT:
    for mod, nm in MOD:
        sp3p = g("passagem", ent, mod, 3, US, "SP3") if tem_pass3 else np.nan
        if np.isnan(sp3p):
            sp3p_t = b(g("passagem", ent, mod, 4, US, "SP3")) + "$^*$" if tem_pass else "--"
        else:
            sp3p_t = b(sp3p)
        linhas.append(f"{ne if mod == 'mlp' else ''} & {nm} & {b(g('navio', ent, mod, 4, US, 'SP4'))} & "
                      f"\\textbf{{{b(g('navio', ent, mod, 3, US, 'SP3'))}}} & {b(g('navio', ent, mod, 4, US, 'SP3'))} & "
                      f"{sp3p_t} & " + " & ".join(b(g('navio', ent, mod, 3, US, f'R3_{c}'), 0) for c in CLS3) +
                      f" & {b(g('navio', ent, mod, 3, IA, 'SP3'))} \\\\")
    if ent != "demon":
        linhas.append("\\midrule")
tex("tab_sp3", linhas)
q = T[(T.split == "navio") & (T.base == US)]
a3 = q[q.nc == 3].set_index(["entrada", "modelo"])
a4 = q[q.nc == 4].set_index(["entrada", "modelo"])
dif = (a3.SP3 - a4.SP3)
num("mixJuntandoN", int((dif.abs() < 3).sum()), 0)
if tem_pass3:  # ganho do split por passagem com MIX (comparar com nDSP, 4 classes)
    p3 = T[(T.split == "passagem") & (T.base == US) & (T.nc == 3)].set_index(["entrada", "modelo"])
    num("dSPThree", (p3.SP3 - a3.SP3).mean())
num("spThreeMax", a3.SP3.max())
num("spThreeMlpMel", a3.loc[("mel", "mlp"), "SP3"])
num("spThreeMlpLofar", a3.loc[("lofar", "mlp"), "SP3"])
num("ganhoThreeMin", (a3.SP3 - a4.SP4)[a4.SP4 > 0].min())
num("ganhoThreeMax", (a3.SP3 - a4.SP4)[a4.SP4 > 0].max())
qi = T[(T.split == "navio") & (T.base == IA) & (T.nc == 3)]
num("spThreeIaraMax", qi.SP3.max())
num("iaraLargeMin", qi.R3_LARGE.min(), 0)
num("iaraLargeMax", qi.R3_LARGE.max(), 0)
num("iaraBgMax", qi.R3_BACKGROUND.max(), 0)
qm = qi[qi.modelo == "mlp"]
num("iaraMixMin", qm.R3_MIX_SMALL_MEDIUM.min(), 0)
num("iaraMixMax", qm.R3_MIX_SMALL_MEDIUM.max(), 0)
for ent in ["lofar", "mel"]:
    d = PRED[("navio", ent, "mlp", 3)].query("base==@US")
    for c4, nome in [(0, "Small"), (1, "Medium")]:
        num(f"mixAcerta{nome}{ent.title()}", 100 * (d[d.real_4c == c4].pred == 0).mean(), 0)
    C = confusao(PRED[("navio", ent, "mlp", 3)].query("base==@IA"), 3, 3)
    num(f"iaraBgMix{ent.title()}", C[2, 0], 0)
    num(f"iaraBgLarge{ent.title()}", C[2, 1], 0)

# =====================================================================================================================
# E. Fundos e espectros (LOFAR NORM_L2 médio por passagem/gravação, relativo à média do espectro)
# =====================================================================================================================
LU = pd.read_pickle("data/uniqueship_processed/lofar_norml2_medio_passagem.pkl")
LI = pd.read_pickle("data/iara_processed/lofar_norml2_medio_gravacao.pkl")
LU.index = LU.index.astype(int)
LI.index = LI.index.astype(int)
rel = lambda X: X.div(X.mean(axis=1), axis=0)  # noqa: E731
cor_ = lambda X: X.loc[:, (FL >= 31) & (FL < 86)].mean(axis=1) / X.mean(axis=1)  # noqa: E731
gra_ = lambda X: X.loc[:, FL < 31].mean(axis=1) / X.mean(axis=1)  # noqa: E731
Su = S[S.index.isin(LU.index)].copy()
Su["grupo"] = np.where(Su.classe == "BACKGROUND", "dia_" + Su.data.dt.date.astype(str), Su.MMSI.astype(str))
Mi = M[M.index.isin(LI.index)].copy()
Mi["grupo"] = np.where(Mi.classe == "BACKGROUND", "g" + Mi.index.astype(str), Mi["Ship ID"].astype(str))


def media_grupo(X, idx, grupos):
    return rel(X.loc[idx]).groupby(np.asarray(grupos)).mean().mean().values


fig, axs = plt.subplots(1, 2, figsize=(11, 3.2), sharey=True)
for ax, (tit, X, D) in zip(axs, [("UniqueShip (piloto)", LU, Su), ("IARA", LI, Mi)]):
    ax.axvspan(31, 86, color="#e4e3df", lw=0)
    for c in CLS4:
        q = D[D.classe == c]
        ax.plot(FL, media_grupo(X, q.index, q.grupo), color=COR[c], lw=2, label=c)
    ax.set_xscale("log"); ax.set_xlim(8, 4000); ax.set_title(tit, fontsize=10)  # noqa: E702
    ax.set_xlabel("frequência (Hz)")
axs[0].set_ylabel("LOFAR relativo\n(1 = média do espectro)")
axs[0].legend(fontsize=8, ncol=2)
salvar(fig, "espectros_bases")

FN["grupo"] = "dia_" + FN.data.dt.date.astype(str)
bgp = Su[Su.classe == "BACKGROUND"]
FUNDOS = [("UniqueShip, piloto 2016--17 (inverno)", LU, bgp[bgp.ano <= 2017]),
          ("UniqueShip, piloto 2023 (jun--out)", LU, bgp[bgp.ano == 2023]),
          ("UniqueShip, fundo novo 2018--22", LFN, FN),
          ("IARA, campanha E", LI, Mi[Mi.classe == "BACKGROUND"])]
fig, ax = plt.subplots(figsize=(7.6, 3.2))
ax.axvspan(31, 86, color="#e4e3df", lw=0)
for (nome, X, D), cor in zip(FUNDOS, SER):
    ax.plot(FL, media_grupo(X, D.index, D.grupo), color=cor, lw=2, label=nome.replace("--", "–"))
ax.set_xscale("log"); ax.set_xlim(8, 4000); ax.set_yscale("log")  # noqa: E702
ax.set_xlabel("frequência (Hz)"); ax.set_ylabel("LOFAR relativo\n(1 = média do espectro)")  # noqa: E702
# números por extenso em vez de potências de 10 (vírgula decimal)
fmt_num = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([10, 30, 100, 300, 1000, 3000]))
ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1, 3)))
for eixo in (ax.xaxis, ax.yaxis):
    eixo.set_major_formatter(fmt_num)
    eixo.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.legend(fontsize=8)
salvar(fig, "fundos_espectro")

# recall do fundo: modelo MLP LOFAR (split por navio, sem fundo novo no treino) e transferência para o IARA
FNP = pd.read_parquet(f"{R}/fundo_novo_pred.parquet")
rbg_novo = {c: 100 * (FNP[(FNP.entrada == "lofar20") & (FNP.modelo == "mlp") & (FNP.condicao == c) &
                          (FNP.base == "fundo novo (teste)")].pred == 3).mean() for c in ["sem fundo novo", "com fundo novo"]}
dn = PRED[("navio", "lofar", "mlp", 4)]
du = dn[(dn.base == US) & (dn.real_4c == 3)].merge(S[["ano"]], left_on="id", right_index=True)
di = dn[(dn.base == IA) & (dn.real_4c == 3)]
rbg = [100 * (du[du.ano <= 2017].pred == 3).mean(), 100 * (du[du.ano == 2023].pred == 3).mean(), rbg_novo["sem fundo novo"],
       100 * (di.pred == 3).mean()]
linhas = []
for (nome, X, D), r in zip(FUNDOS, rbg):
    co, gr = cor_(X.loc[D.index]), gra_(X.loc[D.index])
    dias = D.data.dt.date.nunique() if "data" in D else np.nan
    linhas.append(f"{nome} & {b(len(D), 0)} & {b(dias, 0) if not np.isnan(dias) else '--'} & {b(gr.median(), 2)} & "
                  f"{b(co.median(), 2)} & {b(100 * (co >= 1.3).mean(), 0)}\\% & {b(r, 0)}\\% \\\\")
tex("tab_fundos", linhas)
num("bgNovoSem", rbg_novo["sem fundo novo"], 0)
num("bgNovoCom", rbg_novo["com fundo novo"], 0)
num("bgIaraTransf", rbg[3], 0)
num("graveFundoUs", gra_(LU.loc[bgp.index]).median(), 2)
num("graveFundoIara", gra_(LI.loc[Mi[Mi.classe == "BACKGROUND"].index]).median(), 2)

# corcova por classe nas duas bases e por estação no fundo
linhas = []
for c in CLS4:
    cu_ = cor_(LU.loc[Su[Su.classe == c].index])
    ci_ = cor_(LI.loc[Mi[Mi.classe == c].index])
    linhas.append(f"{c} & {b(cu_.median(), 2)} & {b(100 * (cu_ >= 1.3).mean(), 0)}\\% & {b(ci_.median(), 2)} & "
                  f"{b(100 * (ci_ >= 1.3).mean(), 0)}\\% \\\\")
    num(f"corcUs{c.title()}", 100 * (cu_ >= 1.3).mean(), 0)
    num(f"corcIara{c.title()}", 100 * (ci_ >= 1.3).mean(), 0)
tex("tab_corcova_classes", linhas)
mu = {c: media_grupo(LU, Su[Su.classe == c].index, Su[Su.classe == c].grupo) for c in CLS4}
mi_ = {c: media_grupo(LI, Mi[Mi.classe == c].index, Mi[Mi.classe == c].grupo) for c in CLS4}
for c in CLS4:
    num(f"rEsp{c.title()}", np.corrcoef(np.log(mu[c]), np.log(mi_[c]))[0, 1], 2)
fx = (FL >= 31) & (FL < 86)
for nome, mm in [("Us", mu), ("Iara", mi_)]:
    outros = np.mean([10 * np.log10(mm[c][fx].mean()) for c in ["SMALL", "MEDIUM"]])
    num(f"corcDb{nome}", 10 * np.log10(mm["LARGE"][fx].mean()) - outros, 1)
# fundo por estação (piloto + fundo novo)
todos = pd.concat([pd.DataFrame({"c": cor_(LU.loc[bgp.index]).values, "m": bgp.data.dt.month.values}),
                   pd.DataFrame({"c": cor_(LFN.loc[FN.index]).values, "m": FN.data.dt.month.values})])
EST = {12: "inverno", 1: "inverno", 2: "inverno", 6: "verão", 7: "verão", 8: "verão"}
todos["est"] = todos.m.map(EST)
cl = cor_(LU.loc[Su[Su.classe == "LARGE"].index])
an = Su.loc[cl.index, "ano"]
num("corcLargeAntes", 100 * (cl[an <= 2019] >= 1.3).mean(), 0)
num("corcLargeDepois", 100 * (cl[an >= 2020] >= 1.3).mean(), 0)
num("bgCorcVerao", 100 * (todos[todos.est == "verão"].c >= 1.3).mean(), 0)
num("bgCorcInverno", 100 * (todos[todos.est == "inverno"].c >= 1.3).mean(), 0)

# retreino com fundo novo (reports/uniqueship/fundo_novo_resumo.csv)
FR = pd.read_csv(f"{R}/fundo_novo_resumo.csv")
FR = FR[FR.base == "piloto + fundo novo (teste)"].groupby(["entrada", "modelo", "condicao"]).mean(numeric_only=True)
linhas = []
NE = {"lofar20": "LOFAR", "mel20": "MEL"}
for (ent, mod), _ in FR.groupby(level=[0, 1]):
    s, c = FR.loc[(ent, mod, "sem fundo novo")], FR.loc[(ent, mod, "com fundo novo")]
    linhas.append(f"{NE.get(ent, ent)} & {dict(MOD)[mod]} & {b(s.SP)} $\\to$ \\textbf{{{b(c.SP)}}} & "
                  f"{b(s.R_BACKGROUND, 0)} $\\to$ {b(c.R_BACKGROUND, 0)} & {b(s.R_SMALL, 0)} $\\to$ {b(c.R_SMALL, 0)} \\\\")
tex("tab_fundo_novo", linhas)
dsp = [FR.loc[(e, m, "com fundo novo")].SP - FR.loc[(e, m, "sem fundo novo")].SP for (e, m), _ in FR.groupby(level=[0, 1])]
num("fnGanhoMin", min(dsp))
num("fnGanhoMax", max(dsp))
# tabela completa (SP e recall das 4 classes, média dos 10 folds) e matrizes de confusão (folds somados);
# teste = piloto + fundo novo, como no slide do retreino
linhas = []
for (ent, mod), _ in FR.groupby(level=[0, 1]):
    for i, cond in enumerate(["sem fundo novo", "com fundo novo"]):
        r = FR.loc[(ent, mod, cond)]
        rot = f"{NE.get(ent, ent)} & {dict(MOD)[mod]}" if i == 0 else " & "
        sp = b(r.SP) if i == 0 else f"\\textbf{{{b(r.SP)}}}"
        linhas.append(f"{rot} & {cond} & {sp} & " + " & ".join(b(r[f'R_{c}'], 0) for c in CLS4) + " \\\\")
    linhas.append("\\addlinespace[2pt]")
tex("tab_fundo_novo_completo", linhas[:-1])
for cond, sufixo in [("sem fundo novo", "Sem"), ("com fundo novo", "Com")]:
    rb = FR.xs(cond, level=2).R_BACKGROUND
    num(f"fnRecBg{sufixo}Min", rb.min(), 0)
    num(f"fnRecBg{sufixo}Max", rb.max(), 0)
FNT = FNP[FNP.base.isin(["piloto (teste)", "fundo novo (teste)"])]
CFN = {}  # (entrada, modelo, condição) -> matriz de confusão (%)
for ent in ["lofar20", "mel20"]:
    itens = []
    for mod in ["mlp", "bigru"]:
        for cond in ["sem fundo novo", "com fundo novo"]:
            d = FNT[(FNT.entrada == ent) & (FNT.modelo == mod) & (FNT.condicao == cond)]
            C = np.zeros((4, 4))
            np.add.at(C, (d.real.values.astype(int), d.pred.values.astype(int)), 1)
            CFN[(ent, mod, cond)] = 100 * C / C.sum(1, keepdims=True)
            itens.append((f"{dict(MOD)[mod]}, {cond}\n(SP {b(FR.loc[(ent, mod, cond)].SP)})", CFN[(ent, mod, cond)]))
    painel_conf(itens, f"confusao_fundo_novo_{NE[ent].lower()}", CURTO4)
# faixas entre os 4 modelos (LOFAR/MEL × MLP/BiGRU) para a leitura das matrizes
for cond, sufixo in [("sem fundo novo", "Sem"), ("com fundo novo", "Com")]:
    cs = [C for k, C in CFN.items() if k[2] == cond]
    for nome, (i, j) in [("BgSmall", (3, 0)), ("SmallBg", (0, 3)), ("MedSmall", (1, 0)), ("MedMed", (1, 1))]:
        num(f"fn{nome}{sufixo}Min", min(C[i, j] for C in cs), 0)
        num(f"fn{nome}{sufixo}Max", max(C[i, j] for C in cs), 0)

# SMALL × fundo fora do período / ano (AUC)
PE = pd.read_csv(f"{R}/small_fundo_periodos.csv")
pe = PE[PE.par == "SMALL × BACKGROUND"].groupby("dentro").AUC.mean()
num("aucDentro", pe[True], 2)
num("aucFora", pe[False], 2)
AC = pd.read_csv(f"{R}/small_fundo_ano_casado.csv").groupby(["entrada", "treino"]).AUC.mean()
for e in ["lofar", "mel"]:
    num(f"aucCasadoPiloto{e.title()}", AC.loc[(e, "fundo do piloto")], 2)
    num(f"aucCasadoTodos{e.title()}", AC.loc[(e, "fundo de todos os anos")], 2)

# =====================================================================================================================
# F. Transferência entre bases (MLP)
# =====================================================================================================================
LIR = pd.read_csv(f"{R}/lofar_iara_resumo.csv")
# modelos treinados só no IARA (LOFAR, 10 folds) aplicados a todas as passagens da UniqueShip (nunca vistas):
# matrizes de confusão, precisão de LARGE e recall de LARGE com/sem corcova
LIM_CORC = 1.3
cor_us = cor_(LU)
LIRm = LIR.groupby(["modelo", "base"]).mean(numeric_only=True)
itens = []
for mod, nm in [("mlp", "MLP"), ("svm", "SVM"), ("rf", "RF"), ("bigru", "BiGRU")]:
    d = pd.read_parquet(f"{R}/lofar_iara_{mod}_passagens.parquet")
    d["passagem"] = d.passagem.astype(int)
    y, p = d.real.values.astype(int), d.pred.values.astype(int)
    C = np.zeros((4, 4))
    np.add.at(C, (y, p), 1)
    C = 100 * C / C.sum(1, keepdims=True)
    itens.append((f"{nm} (SP {b(LIRm.loc[(mod, 'UniqueShip')].SP)})", C))
    lg = d[d.real == 2]
    com = lg.passagem.map(cor_us) >= LIM_CORC
    pre = f"iaUs{nm.title().replace('Bigru', 'Bigru')}"
    num(f"{pre}RecLarge", C[2, 2], 0)
    num(f"{pre}RecLargeIara", LIRm.loc[(mod, "IARA (teste)")].R_LARGE, 0)
    num(f"{pre}PrecLarge", 100 * (d[d.pred == 2].real == 2).mean(), 0)
    num(f"{pre}LargeCom", 100 * (lg[com].pred == 2).mean(), 0)
    num(f"{pre}LargeSem", 100 * (lg[~com].pred == 2).mean(), 0)
    num(f"{pre}LargeSmall", C[2, 0], 0)
    num(f"{pre}SmallLarge", C[0, 2], 0)
    num(f"{pre}BgSmall", C[3, 0], 0)
painel_conf(itens, "confusao_iara_us", CURTO4)
num("iaUsPctLargeCom", 100 * (cor_us.reindex(d[(d.real == 2) & (d.fold == 0)].passagem) >= LIM_CORC).mean(), 0)
num("iaUsNPass", (d.fold == 0).sum(), 0)
num("iaUsNLarge", ((d.fold == 0) & (d.real == 2)).sum(), 0)
linhas = []


def lin(rot, sp4, recs, sp3="--"):
    return f"{rot} & {b(sp4)} & " + " & ".join(b(r, 0) for r in recs) + f" & {sp3} \\\\"


q = LIR[(LIR.modelo == "mlp")].groupby("base").mean(numeric_only=True)
linhas.append(lin("IARA $\\to$ IARA (referência) & LOFAR", q.loc["IARA (teste)"].SP, [q.loc["IARA (teste)"][f"R_{c}"] for c in CLS4]))
linhas.append(lin("UniqueShip $\\to$ UniqueShip & LOFAR", g(*mlp_l, "SP4"), [g(*mlp_l, f"R4_{c}") for c in CLS4],
                  b(g("navio", "lofar", "mlp", 3, US, "SP3"))))
linhas.append("\\midrule")
linhas.append(lin("IARA $\\to$ UniqueShip & LOFAR", q.loc["UniqueShip"].SP, [q.loc["UniqueShip"][f"R_{c}"] for c in CLS4]))
linhas.append("\\midrule")
for i, (ent, ne) in enumerate(ENT):
    linhas.append(lin(f"{'UniqueShip $\\to$ IARA' if i == 0 else ''} & {ne}", g("navio", ent, "mlp", 4, IA, "SP4"),
                      [g("navio", ent, "mlp", 4, IA, f"R4_{c}") for c in CLS4], b(g("navio", ent, "mlp", 3, IA, "SP3"))))
tex("tab_transfer", linhas)
TM = pd.read_csv(f"{R}/treino_misto_resumo.csv").groupby(["config", "modelo"]).mean(numeric_only=True)
num("mistoSp", TM.loc[("misto", "mlp")].SP)
num("mistoSmall", TM.loc[("misto", "mlp")].R_SMALL, 0)
num("iaraSp", q.loc["IARA (teste)"].SP)
num("iaraSmall", q.loc["IARA (teste)"].R_SMALL, 0)
num("smallUsMlpLofar", g("navio", "lofar", "mlp", 4, US, "R4_SMALL"), 0)  # comparar com iaraSmall
C = confusao(PRED[("navio", "lofar", "mlp", 4)].query("base==@IA"), 4, 4)
num("iaraSmallLarge", C[0, 2], 0)
num("usIaraLargeLofar", g("navio", "lofar", "mlp", 4, IA, "R4_LARGE"), 0)  # recall LARGE, modelo da UniqueShip testado no IARA

# figuras reaproveitadas da apresentação de 26/11 (calculadas dos dados naquela ocasião)
for f in ["small_fundo_ano_casado.pdf", "fundo_novo_recall.pdf", "corcova_ano.pdf"]:
    shutil.copy(f"{ANT}/{f}", f"{OUT}/{f}")

# slide "Visão Geral" reaproveitado da apresentação de extração (gerado por scratch/apres_uniqueship_extracao/figuras.py,
# a partir das constantes dos scripts de extração): tabela de parâmetros e fatores de decimação
EXT = "presentation/20261201-uniqueship-extracao/figuras"
shutil.copy(f"{EXT}/tab_parametros.tex", f"{OUT}/tab_parametros.tex")
for _l in open(f"{EXT}/nums.tex", encoding="utf-8"):
    for _m in ["DemonDecIara", "DemonDecUs", "HhtDecIara", "HhtDecUs"]:
        if _l.startswith(f"\\newcommand{{\\n{_m}}}{{"):
            num(_m[0].lower() + _m[1:], _l.strip()[len(f"\\newcommand{{\\n{_m}}}{{"):-1])

# validação das 4 extrações (scratch/apres_uniqueship_resumo/validar_extracoes.py, gravação A-0001 pelos dois caminhos)
V = pd.read_csv(f"{R}/validacao_extracoes.csv")
EV = np.load(f"{R}/validacao_extracoes_espectros.npz")
assert (V.recalc_dif_max.dropna() < 1e-12).all()  # o arquivo salvo do IARA é reproduzido (só arredondamento)
linhas = []
for _, v in V.iterrows():
    cam = [s.replace("×", "$\\times$").replace("decimação", "dec.") for s in (v.caminho_iara, v.caminho_us)]
    linhas.append(f"{v.extracao} & {cam[0]} & {cam[1]} & {b(v.janelas_comparadas, 0)} & "
                  f"{b(v.corr_pp, 4)} & {b(v.corr_medio, 4)} & {b(100 * v.dif_rel, 1)}\\% \\\\")
tex("tab_valid_extracoes", linhas)
num("validCorrMin", V.corr_pp.min(), 4)
num("validCorrMedioMin", V.corr_medio.min(), 4)
num("validDifMax", 100 * V.dif_rel.max(), 0)
num("validDurA", V.set_index("extracao").loc["LOFAR", "janelas_iara"] * 0.512 / 60, 1)  # quadros de 0,512 s
fig, axs = plt.subplots(1, 4, figsize=(11, 2.1))
EIXO = {"LOFAR": ((np.arange(1024) + 1) * 7.8125, "frequência (Hz)", True),
        "MEL": (np.arange(256), "banda mel", False),
        "DEMON": (np.linspace(0, 25, 257)[4:], "modulação (Hz)", False),
        "HHT": (np.linspace(1, 1000, 257)[:-1], "frequência (Hz)", False)}
for ax, (k, (x, xl, lg)) in zip(axs, EIXO.items()):
    ax.plot(x, EV[f"{k}_iara"], color="#2a78d6", lw=2.4, label="IARA (48 kHz)")
    ax.plot(x, EV[f"{k}_us"], color="#eb6834", lw=1.1, ls="--", label="caminho UniqueShip (32 kHz)")
    if lg:
        ax.set_xscale("log")
    ax.set_title(k if k != "HHT" else "HHT mod.", fontsize=10)
    ax.set_xlabel(xl, fontsize=9)
    ax.tick_params(labelsize=8)
axs[0].set_ylabel("espectro médio", fontsize=9)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, fontsize=9, bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(rect=(0, 0, 1, 0.86))
salvar(fig, "valid_extracoes", tight=False)

num("temPassagem", "sim" if tem_pass else "não")
open(f"{OUT}/nums.tex", "w", encoding="utf-8").write(
    "".join(f"\\newcommand{{\\n{k[0].upper() + k[1:]}}}{{{v}}}\n" for k, v in NUM.items()))
print(len(NUM), "números;", "split passagem:", tem_pass, "3c:", tem_pass3)
