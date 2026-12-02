"""Figuras, tabelas e números da apresentação presentation/20261201-uniqueship-extracao (extração da UniqueShip).

Entradas: piloto (data/uniqueship/piloto_*.{csv,parquet}), extrações (data/uniqueship_processed/{lofar,mel,demon}/,
hht_mod_emd_us.pkl, caches de 5,12 s), validação (reports/uniqueship/validacao_extracoes*.{csv,npz},
validacao_demon_detalhe.csv; scratch/apres_uniqueship_resumo/validar_extracoes.py e validar_demon_detalhe.py).
Os parâmetros das tabelas vêm das constantes dos próprios scripts de extração (importados aqui).
Rodar no container iara-dev, na raiz:
    PYTHONPATH=src:scratch/uniqueship python scratch/apres_uniqueship_extracao/figuras.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import extrair_demon as ED  # noqa: E402
import extrair_hht_us as EH  # noqa: E402
import extrair_lofar as EL  # noqa: E402
import extrair_mel as EM  # noqa: E402
from iara.processing.demon import get_demon_decimation_steps  # noqa: E402

OUT = "presentation/20261201-uniqueship-extracao/figuras"
R = "reports/uniqueship"
UP = "data/uniqueship_processed"
os.makedirs(OUT, exist_ok=True)
TXT2 = "#52514e"
AZUL, LAR = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": TXT2,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.grid": True, "grid.color": "#e4e3df",
                     "grid.linewidth": 0.6, "legend.frameon": False})
NUM = {}


def b(v, nd=1):
    return f"{v:,.{nd}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def num(nome, v, nd=1):
    NUM[nome] = v if isinstance(v, str) else b(v, nd)


def tex(nome, linhas):
    open(f"{OUT}/{nome}.tex", "w", encoding="utf-8").write("\n".join(linhas) + "\n")


def salvar(fig, nome, tight=True):
    if tight:
        fig.tight_layout()
    fig.savefig(f"{OUT}/{nome}.pdf")
    if os.environ.get("PNG"):
        fig.savefig(os.path.join(os.environ["PNG"], f"{nome}.png"), dpi=80)
    plt.close(fig)


# =====================================================================================================================
# 1. Do áudio às passagens
# =====================================================================================================================
T = pd.read_parquet("data/uniqueship/piloto_trechos.parquet")
P = pd.read_csv("data/uniqueship/piloto_passagens.csv", index_col="passagem")
B = pd.read_csv(f"{R}/base_completa_passagens.csv", index_col=0)
num("bcTrechos", B.n_trechos.sum(), 0)
num("pilTrechos", len(T), 0)
num("pilPassTodas", T.passagem.nunique(), 0)
num("pilZips", len(pd.read_csv("data/uniqueship/piloto_zips.csv")), 0)
num("pilPassMultiZip", int((T.groupby("passagem").zip.nunique() > 1).sum()), 0)
num("pilTrechosMed", T.groupby("passagem").size().median(), 0)
num("pilTrechosMax", T.groupby("passagem").size().max(), 0)
num("pilDurMaxH", P.dur_s.max() / 3600, 1)
num("fsUs", EL.FS / 1000, 0)
num("blocoLofarS", EL.BLOCO / EL.FS, 0)
num("blocoDemonS", ED.BLOCO / ED.FS, 0)
FOLDS = pd.read_csv(f"{R}/folds_uniqueship_navio.csv")
usadas = set(FOLDS.passagem.astype(int))
num("nUsadas", len(usadas), 0)


PIL = set(P.index[P.classe != "DESCARTADO"])  # passagens do piloto candidatas à extração
num("pilPassNd", len(PIL), 0)
num("pilPassDesc", int((P.classe == "DESCARTADO").sum()), 0)


def contar(pasta):
    ids, by = set(), 0
    with os.scandir(f"{UP}/{pasta}") as it:
        for e in it:
            if e.name.endswith(".npy") and ".tmp" not in e.name and int(e.name[:-4]) in PIL:
                ids.add(int(e.name[:-4]))
                by += e.stat().st_size
    erros = sum(1 for _ in open(f"{UP}/{pasta}/_erros.txt")) if os.path.exists(f"{UP}/{pasta}/_erros.txt") else 0
    return ids, by, erros


HHT = pd.read_pickle(f"{UP}/hht_mod_emd_us.pkl")
linhas, todas = [], set(PIL)
for nome, pasta in [("LOFAR", "lofar"), ("MEL", "mel"), ("DEMON", "demon")]:
    ids, by, er = contar(pasta)
    todas &= ids
    num(f"ext{nome.title()}N", len(ids), 0)
    linhas.append(f"{nome} & {b(len(ids), 0)} & {b(er, 0)} & {b(by / 1e9, 1)} GB \\\\")
hh = {int(p) for p in HHT} & PIL
todas &= hh
linhas.append(f"HHT mod. & {b(len(hh), 0)} & -- & {b(os.path.getsize(f'{UP}/hht_mod_emd_us.pkl') / 1e9, 1)} GB "
              f"(só 20 janelas) \\\\")
num("extHhtN", len(hh), 0)
tex("tab_extraidas", linhas)
num("extTodas", len(todas), 0)
assert usadas <= todas

# =====================================================================================================================
# 2. Parâmetros (das constantes dos scripts de extração)
# =====================================================================================================================
d48, d32 = get_demon_decimation_steps(48000, 50), get_demon_decimation_steps(32000, 50)
q48, q32 = int(round(48000 / EH.FS_ALVO)), int(round(32000 / EH.FS_ALVO))
fs_l = EL.FS / EL.DEC
assert fs_l == 48000 / 3 and EM.FS / EM.DEC == fs_l
num("fsLofar", fs_l / 1000, 0)
num("nFft", 2 * EL.PARAM["n_pts"], 0)
num("dfLofar", fs_l / (2 * EL.PARAM["n_pts"]), 4)
num("quadroS", 2 * EL.PARAM["n_pts"] / fs_l, 3)
num("integS", EL.PARAM["integration_interval"], 3)
num("nMels", EM.PARAM["n_mels"], 0)
num("demonBanda", f"{b(ED.PARAM['passband'][0] / 1000, 0)}--{b(ED.PARAM['passband'][1] / 1000, 0)}")
num("demonFsFinal", ED.PARAM["max_freq"], 0)
num("demonNfft", ED.PARAM["n_fft"], 0)
num("demonJanS", ED.PARAM["n_fft"] / ED.PARAM["max_freq"], 2)
num("demonPassoS", ED.PARAM["n_fft"] * (1 - ED.PARAM["overlap_ratio"]) / ED.PARAM["max_freq"], 2)
num("demonDc", ED.PARAM["discard_dc_bins"], 0)
num("demonNf", ED.PARAM["n_fft"] // 2 + 1 - ED.PARAM["discard_dc_bins"], 0)
num("demonFmin", ED.PARAM["discard_dc_bins"] * ED.PARAM["max_freq"] / ED.PARAM["n_fft"], 2)
num("demonDecIara", f"{d48[0]} $\\times$ {d48[1]}")
num("demonDecUs", f"{d32[0]} $\\times$ {d32[1]}")
num("hhtFs", EH.FS_ALVO / 1000, 0)
num("hhtDecIara", q48, 0)
num("hhtDecUs", q32, 0)
num("hhtBins", EH.N_BINS, 0)
num("hhtFmax", EH.FMAX, 0)
num("hhtSeg", EH.N_SEG, 0)
num("hhtSegS", 5 * EH.N_SEG, 0)
num("nJan", EH.N_JAN, 0)
num("nJanTotS", EH.N_JAN * 5.12, 1)  # 20 janelas a cada 5,12 s (passo das janelas dos modelos e da HHT)
linhas = [
    f"LOFAR & 48 kHz $\\div$ 3 & 32 kHz $\\div$ 2 & {b(fs_l / 1000, 0)} kHz & {b(2 * EL.PARAM['n_pts'], 0)} pts, "
    f"{b(EL.PARAM['integration_interval'], 3)} s & {b(EL.PARAM['n_pts'], 0)} faixas de {b(fs_l / (2 * EL.PARAM['n_pts']), 2)} Hz"
    f" (até {b(fs_l / 2000, 0)} kHz) & NORM\\_L2 por quadro \\\\",
    f"MEL & 48 kHz $\\div$ 3 & 32 kHz $\\div$ 2 & {b(fs_l / 1000, 0)} kHz & {b(2 * EM.PARAM['n_pts'], 0)} pts, "
    f"{b(EM.PARAM['integration_interval'], 3)} s & {EM.PARAM['n_mels']} bandas mel (até {b(fs_l / 2000, 0)} kHz) & NORM\\_L2 por quadro \\\\",
    f"DEMON & 48 kHz $\\div$ {d48[0]}$\\times${d48[1]} & 32 kHz $\\div$ {d32[0]}$\\times${d32[1]} & "
    f"{ED.PARAM['max_freq']} Hz & {ED.PARAM['n_fft']} pts, {b(ED.PARAM['n_fft'] / ED.PARAM['max_freq'], 2)} s & "
    f"{ED.PARAM['n_fft'] // 2 + 1 - ED.PARAM['discard_dc_bins']} freq. de modulação (até {b(ED.PARAM['max_freq'] / 2, 0)} Hz) & "
    "$\\div$ pico do envelope \\\\",
    f"HHT mod. & 48 kHz $\\div$ {q48} & 32 kHz $\\div$ {q32} & {b(EH.FS_ALVO / 1000, 0)} kHz & 2,56 s & "
    f"{EH.N_BINS} faixas de 1 a {b(EH.FMAX, 0)} Hz & $\\div$ máximo da janela \\\\",
]
tex("tab_parametros", linhas)

# ---------------------------------------------------------------------------------------------------------------------
# 2b. Como funciona a decimação (exemplo didático: 32 kHz -> 16 kHz, com a própria função decimate do IARA)
# sinal = tom de 2 kHz (fica) + tom de 12 kHz (acima dos 8 kHz que 16 kHz consegue representar)
# ---------------------------------------------------------------------------------------------------------------------
from iara.processing.analysis import decimate as decimate_iara  # noqa: E402

FS_EX, Q_EX, F_BAIXO, F_ALTO, A_ALTO = 32000, 2, 2000, 12000, 0.6
F_FALSO = FS_EX / Q_EX - F_ALTO  # 12 kHz amostrado a 16 kHz aparece como 16 - 12 = 4 kHz
CORTE = 0.8 / Q_EX * FS_EX / 2  # filtro Chebyshev I de analysis.decimate: corte em 0,8 da nova frequência máxima
num("decFs", FS_EX / 1000, 0); num("decFsNova", FS_EX / Q_EX / 1000, 0); num("decNyq", FS_EX / Q_EX / 2000, 0)  # noqa: E702
num("decBaixo", F_BAIXO / 1000, 0); num("decAlto", F_ALTO / 1000, 0); num("decFalso", F_FALSO / 1000, 0)  # noqa: E702
num("decCorte", CORTE / 1000, 1)
num("decCorteIara", 0.8 / 3 * 48000 / 2 / 1000, 1)
assert abs(0.8 / 3 * 48000 / 2 - CORTE) < 1e-6  # mesmo corte no IARA (48 kHz ÷ 3) e na UniqueShip (32 kHz ÷ 2)


def sinal(t):
    return np.sin(2 * np.pi * F_BAIXO * t) + A_ALTO * np.sin(2 * np.pi * F_ALTO * t)


n = 640  # 20 ms; mostrados 1 ms no meio (longe das bordas do filtro)
t = np.arange(n) / FS_EX
x = sinal(t)
y = decimate_iara(x, Q_EX)  # filtro + reamostragem para 16 kHz
ty = np.arange(len(y)) * Q_EX / FS_EX
i0 = 320
tf = np.linspace(t[i0], t[i0 + 32], 2000)
sel = slice(i0, i0 + 33)
selq = slice(i0 // Q_EX, (i0 + 32) // Q_EX + 1)
ms = lambda v: (v - t[i0]) * 1000  # noqa: E731
CINZA = "#a8a6a0"
fig, axs = plt.subplots(1, 3, figsize=(14, 3.1), sharey=True)
ax = axs[0]
ax.plot(ms(tf), sinal(tf), color=CINZA, lw=1)
par = np.arange(n)[sel] % Q_EX == 0
ax.plot(ms(t[sel][par]), x[sel][par], "o", color=AZUL, ms=6, label="fica (0, 2, 4, …)")
ax.plot(ms(t[sel][~par]), x[sel][~par], "o", mfc="white", mec=TXT2, ms=6, label="sai (1, 3, 5, …)")
ax.set_title(f"1. Original: {b(FS_EX / 1000, 0)} kHz ({b(F_BAIXO / 1000, 0)} kHz + {b(F_ALTO / 1000, 0)} kHz)",
             fontsize=11, loc="left")
ax.legend(fontsize=9, loc="lower left", ncol=2)
ax = axs[1]
ax.plot(ms(tf), sinal(tf), color=CINZA, lw=1, label="sinal verdadeiro")
ff = np.sin(2 * np.pi * F_BAIXO * tf) - A_ALTO * np.sin(2 * np.pi * F_FALSO * tf)
ax.plot(ms(tf), ff, "--", color=LAR, lw=1.6, label=f"o que as amostras descrevem ({b(F_FALSO / 1000, 0)} kHz falso)")
ax.plot(ms(t[sel][par]), x[sel][par], "o", color=AZUL, ms=6)
ax.set_title("2. Sem filtro: uma a cada duas", fontsize=11, loc="left")
ax.legend(fontsize=9, loc="lower left")
ax = axs[2]
ax.plot(ms(tf), np.sin(2 * np.pi * F_BAIXO * tf), color=CINZA, lw=1, label=f"só o tom de {b(F_BAIXO / 1000, 0)} kHz")
ax.plot(ms(ty[selq]), y[selq], "o", color=AZUL, ms=6, label=f"saída do decimate do IARA ({b(FS_EX / Q_EX / 1000, 0)} kHz)")
ax.set_title(f"3. Com filtro passa-baixa (corte em {b(CORTE / 1000, 1)} kHz)", fontsize=11, loc="left")
ax.legend(fontsize=9, loc="lower left")
for ax in axs:
    ax.set_xlabel("tempo (ms)")
    ax.set_ylim(-2.6, 1.9)
axs[0].set_ylabel("amplitude")
salvar(fig, "decimacao")

# =====================================================================================================================
# 3. As quatro extrações da mesma passagem (exemplo)
# =====================================================================================================================
EX = 21176
assert EX in usadas and EX in HHT
px = P.loc[EX]
num("exNavio", str(px.shipname).title())
num("exComp", px.length, 0)
num("exDurMin", px.dur_s / 60, 0)
num("exDist", px.dist_min, 0)
num("exClasse", px.classe)
Lx = np.load(f"{UP}/lofar/{EX}.npy").astype(np.float32)
Mx = np.load(f"{UP}/mel/{EX}.npy").astype(np.float32)
Dx = np.load(f"{UP}/demon/{EX}.npy").astype(np.float32)
Hx = HHT[EX]
fig, axs = plt.subplots(1, 4, figsize=(12, 3.0))
tl = np.arange(len(Lx)) * 0.512
axs[0].imshow(Lx[:, :256].T, aspect="auto", origin="lower", cmap="viridis",
              extent=[0, tl[-1], 0, 256 * 7.8125], vmin=0, vmax=np.percentile(Lx, 99.5))
axs[0].set_title("LOFAR (até 2 kHz)", fontsize=10)
axs[0].set_ylabel("frequência (Hz)", fontsize=9)
axs[1].imshow(Mx.T, aspect="auto", origin="lower", cmap="viridis", extent=[0, len(Mx) * 0.512, 0, 256],
              vmin=np.percentile(Mx, 1), vmax=np.percentile(Mx, 99.5))
axs[1].set_title("MEL (256 bandas)", fontsize=10)
axs[1].set_ylabel("banda mel", fontsize=9)
fd = np.arange(ED.PARAM["discard_dc_bins"], ED.PARAM["n_fft"] // 2 + 1) * ED.PARAM["max_freq"] / ED.PARAM["n_fft"]
axs[2].imshow(Dx.T, aspect="auto", origin="lower", cmap="viridis", extent=[0, len(Dx) * 5.12, fd[0], fd[-1]],
              vmin=0, vmax=np.percentile(Dx, 99.5))
axs[2].set_title("DEMON (modulação)", fontsize=10)
axs[2].set_ylabel("frequência de modulação (Hz)", fontsize=9)
axs[3].imshow(Hx.T, aspect="auto", origin="lower", cmap="viridis", extent=[0, len(Hx) * 5.12, 1, EH.FMAX],
              vmin=0, vmax=np.percentile(Hx, 99.5))
axs[3].set_title("HHT mod. (20 janelas centrais)", fontsize=10)
axs[3].set_ylabel("frequência (Hz)", fontsize=9)
for a in axs:
    a.set_xlabel("tempo (s)", fontsize=9)
    a.grid(False)
    a.tick_params(labelsize=8)
salvar(fig, "passagem_4extracoes")
num("exJanLofar", len(Lx), 0)
num("exJanDemon", len(Dx), 0)

# =====================================================================================================================
# 4. Validação: tabela, uma figura por extração, DEMON (escala) e HHT (recorte)
# =====================================================================================================================
V = pd.read_csv(f"{R}/validacao_extracoes.csv")
assert (V.recalc_dif_max.dropna() < 1e-12).all()
MZ = np.load(f"{R}/validacao_extracoes_matrizes.npz")
linhas = []
for _, v in V.iterrows():
    cam = [s.replace("×", "$\\times$").replace("decimação", "dec.") for s in (v.caminho_iara, v.caminho_us)]
    linhas.append(f"{v.extracao} & {cam[0]} & {cam[1]} & {b(v.janelas_comparadas, 0)} & "
                  f"{b(v.corr_pp, 4)} & {b(v.corr_medio, 4)} & {b(100 * v.dif_rel, 1)}\\% \\\\")
tex("tab_validacao", linhas)
VI = V.set_index("extracao")
num("validDurA", VI.loc["LOFAR", "janelas_iara"] * 0.512 / 60, 1)
num("validCorrMin", V.corr_pp.min(), 4)
num("validCorrMedioMin", V.corr_medio.min(), 4)
for k, nome in [("LOFAR", "Lofar"), ("MEL", "Mel"), ("DEMON", "Demon"), ("HHT mod. (gravação inteira)", "Hht"),
                ("HHT mod. (recorte de 105 s)", "HhtRec")]:
    num(f"corr{nome}", VI.loc[k, "corr_pp"], 4)
    num(f"corrMed{nome}", VI.loc[k, "corr_medio"], 4)
    num(f"dif{nome}", 100 * VI.loc[k, "dif_rel"], 1)

EIXO = {"LOFAR": ((np.arange(1024) + 1) * 7.8125, "frequência (Hz)", True, (0, 2000)),
        "MEL": (np.arange(256), "banda mel", False, None),
        "DEMON": (fd, "modulação (Hz)", False, None),
        "HHT": (np.linspace(1, EH.FMAX, EH.N_BINS + 1)[:-1], "frequência (Hz)", False, None)}
for k, (x, xl, lg, ylim_img) in EIXO.items():
    A_, B_ = MZ[f"{k}_iara"], MZ[f"{k}_us"]
    fig, axs = plt.subplots(1, 3, figsize=(11, 2.6), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    vmin, vmax = np.percentile(A_, 1), np.percentile(A_, 99.5)
    passo = {"LOFAR": 0.512, "MEL": 0.512, "DEMON": 5.12, "HHT": 5.12}[k]
    for ax, M_, t in [(axs[0], A_, "caminho IARA (48 kHz)"), (axs[1], B_, "caminho UniqueShip (32 kHz)")]:
        sel = slice(None) if ylim_img is None else (x <= ylim_img[1])
        ax.imshow(M_[:, sel].T, aspect="auto", origin="lower", cmap="viridis", vmin=vmin, vmax=vmax,
                  extent=[0, len(M_) * passo, x[sel][0], x[sel][-1]])
        ax.set_title(t, fontsize=10)
        ax.set_xlabel("tempo (s)", fontsize=9)
        ax.set_ylabel(xl + (" (até 2 kHz)" if ylim_img else ""), fontsize=8)
        ax.grid(False)
        ax.tick_params(labelsize=8)
    axs[2].plot(x, A_.mean(0), color=AZUL, lw=2.4, label="IARA")
    axs[2].plot(x, B_.mean(0), color=LAR, lw=1.1, ls="--", label="UniqueShip")
    if lg:
        axs[2].set_xscale("log")
    axs[2].set_title("espectro médio", fontsize=10)
    axs[2].set_xlabel(xl, fontsize=9)
    axs[2].tick_params(labelsize=8)
    axs[2].legend(fontsize=8)
    salvar(fig, f"valid_{k.lower()}")

# DEMON: fator de escala
DD = pd.read_csv(f"{R}/validacao_demon_detalhe.csv").iloc[0]
num("demonFator", 100 * (DD.razao_nivel_us_iara - 1), 1)
num("demonDifTotal", 100 * DD.dif_total, 1)
num("demonDifEscala", 100 * DD.dif_apos_escala, 1)
num("demonViesEscala", 100 * DD.vies_apos_escala, 1)
num("demonSmallLarge", 100 * DD.dif_small_large_espectro_medio, 1)
num("demonVies", 100 * DD.vies_espectro_medio_A0001, 1)
A_, B_ = MZ["DEMON_iara"], MZ["DEMON_us"]
k = A_.mean() / B_.mean()
fig, axs = plt.subplots(1, 2, figsize=(10, 2.6))
axs[0].plot(fd, A_.mean(0), color=AZUL, lw=2.4, label="IARA")
axs[0].plot(fd, B_.mean(0), color=LAR, lw=1.1, ls="--", label="UniqueShip")
axs[0].set_title("antes: UniqueShip mais alto", fontsize=10)
axs[1].plot(fd, A_.mean(0), color=AZUL, lw=2.4, label="IARA")
axs[1].plot(fd, k * B_.mean(0), color=LAR, lw=1.1, ls="--", label=f"UniqueShip × {b(k, 2)}")
axs[1].set_title("depois de um único fator de escala", fontsize=10)
for a in axs:
    a.set_xlabel("frequência de modulação (Hz)", fontsize=9)
    a.legend(fontsize=8)
    a.tick_params(labelsize=8)
axs[0].set_ylabel("DEMON médio", fontsize=9)
salvar(fig, "demon_escala")
# variação natural do nível do DEMON entre gravações/passagens
import sys  # noqa: E402
sys.path.insert(0, "scratch")
from eval_ship_split_5x2cv import metadata  # noqa: E402
M = metadata()
lv = np.array([pd.read_pickle(f"data/iara_processed/demon_features/{int(i)}.pkl")["df"].values.mean() for i in M.ID])
lu = np.array([np.load(f"{UP}/demon/{p}.npy").mean() for p in sorted(usadas) if os.path.exists(f"{UP}/demon/{p}.npy")])
num("demonCvIara", 100 * lv.std() / lv.mean(), 0)
num("demonCvUs", 100 * lu.std() / lu.mean(), 0)
num("demonPnoveIara", np.percentile(lv, 90) / np.percentile(lv, 10), 1)

# HHT: recorte
A_, B_ = MZ["HHT_recorte_iara"], MZ["HHT_recorte_us"]
xh = np.linspace(1, EH.FMAX, EH.N_BINS + 1)[:-1]
fig, ax = plt.subplots(figsize=(6, 2.4))
ax.plot(xh, A_.mean(0), color=AZUL, lw=2.4, label="IARA: gravação inteira, normalização global")
ax.plot(xh, B_.mean(0), color=LAR, lw=1.1, ls="--", label="UniqueShip: 105 s, normalização no bloco")
ax.set_xlabel("frequência (Hz)", fontsize=9)
ax.set_ylabel("HHT média (20 janelas)", fontsize=9)
ax.legend(fontsize=8)
ax.tick_params(labelsize=8)
salvar(fig, "hht_recorte")

open(f"{OUT}/nums.tex", "w", encoding="utf-8").write(
    "".join(f"\\newcommand{{\\n{k[0].upper() + k[1:]}}}{{{v}}}\n" for k, v in NUM.items()))
print(len(NUM), "números")
