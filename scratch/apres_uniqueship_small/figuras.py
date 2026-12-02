"""Figuras da apresentação presentation/20261126-uniqueship-small (a classe SMALL na UniqueShip).
Todas calculadas dos arquivos de resultado; nenhum número digitado.
Rodar na raiz:  python scratch/apres_uniqueship_small/figuras.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = "presentation/20261126-uniqueship-small/figuras"
R = "reports/uniqueship"
COR = {"SMALL": "#2a78d6", "MEDIUM": "#eb6834", "LARGE": "#1baf7a", "BACKGROUND": "#eda100"}
SER = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
TXT2 = "#52514e"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": TXT2,
                     "axes.labelcolor": "#0b0b0b", "xtick.color": TXT2, "ytick.color": TXT2, "axes.grid": True,
                     "grid.color": "#e4e3df", "grid.linewidth": 0.6, "legend.frameon": False})


def salvar(fig, nome, tight=True):
    if tight:
        fig.tight_layout()
    fig.savefig(f"{OUT}/{nome}.pdf")
    if os.environ.get("PNG"):
        fig.savefig(os.path.join(os.environ["PNG"], f"{nome}.png"), dpi=80)
    plt.close(fig)


# 1. Espectro médio NORM_L2 por classe (média por navio; background por dia)
P = pd.read_csv("data/uniqueship/piloto_passagens.csv", index_col="passagem")
L = pd.read_pickle("data/uniqueship_processed/lofar_norml2_medio_passagem.pkl")
P = P[P.completa & P.classe.isin(COR)].loc[lambda d: d.index.isin(L.index)]
P["grupo"] = np.where(P.classe == "BACKGROUND", "dia_" + pd.to_datetime(P.t0).dt.date.astype(str), P.MMSI.astype(str))
f = (np.arange(1024) + 1) * 7.8125
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.axvspan(31, 86, color="#e4e3df", lw=0)
for c in COR:
    S = P[P.classe == c]
    m = L.loc[S.index].groupby(S.grupo.values).mean().mean().values
    ax.plot(f, 1000 * m, color=COR[c], lw=2, label=c)
ax.set_xscale("log"); ax.set_xlim(8, 2000)  # noqa: E702
ax.set_xlabel("frequência (Hz)"); ax.set_ylabel("LOFAR NORM_L2 (×1000)")  # noqa: E702
ax.text(52, ax.get_ylim()[1] * 0.97, "31–86 Hz", ha="center", va="top", color=TXT2, fontsize=10)
ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
salvar(fig, "espectro_classes")

# 2. Recall por classe: LOFAR × MEL × HHT modificada (UniqueShip, MLP e BiGRU)
H = pd.read_csv(f"{R}/hht_us_resumo.csv")
H = H[H.base == "UniqueShip (teste)"]
ENT = [("lofar20", "LOFAR"), ("mel20", "MEL"), ("mel20_7k5", "MEL ≤ 7,5 kHz"), ("hht_mod", "HHT modificada")]
fig, axs = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
for ax, mod in zip(axs, ["mlp", "bigru"]):
    cls = ["SMALL", "MEDIUM", "LARGE", "BACKGROUND"]
    x = np.arange(len(cls)); w = 0.2  # noqa: E702
    for i, (e, nome) in enumerate(ENT):
        v = H[(H.entrada == e) & (H.modelo == mod)][[f"R_{c}" for c in cls]].mean().values
        ax.bar(x + (i - 1.5) * w, v, w * 0.92, color=SER[i], label=nome)
    ax.set_xticks(x, cls); ax.set_title("MLP" if mod == "mlp" else "BiGRU"); ax.set_ylim(0, 100)  # noqa: E702
    ax.grid(axis="x", visible=False)
axs[0].set_ylabel("recall (%)")
fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
fig.subplots_adjust(top=0.8)
fig.tight_layout(rect=(0, 0, 1, 0.88))
salvar(fig, "recall_entradas", tight=False)

# 3. SMALL × fundo entre períodos (AUC): LOFAR, MEL, MEL até 6 kHz
fig, ax = plt.subplots(figsize=(8, 3.4))
lab = [("2016-17", "2016-17", "mesmo período\n(2016-17)"), ("2023", "2023", "mesmo período\n(2023)"),
       ("2016-17", "2023", "treino 2016-17\n→ teste 2023"), ("2023", "2016-17", "treino 2023\n→ teste 2016-17")]
x = np.arange(len(lab)); w = 0.26  # noqa: E702
for i, (suf, nome) in enumerate([("", "LOFAR"), ("_mel", "MEL"), ("_mel6k", "MEL até 6 kHz")]):
    D = pd.read_csv(f"{R}/small_fundo_periodos{suf}.csv")
    D = D[D.par.str.contains("BACKGROUND")]
    g = D.groupby(["treino", "teste"]).AUC
    m = [g.mean()[(a, b)] for a, b, _ in lab]
    s = [g.std()[(a, b)] for a, b, _ in lab]
    ax.bar(x + (i - 1) * w, m, w * 0.92, yerr=s, color=SER[i], label=nome, error_kw={"ecolor": TXT2, "lw": 1})
ax.axhline(0.5, color=TXT2, lw=1, ls="--"); ax.text(3.55, 0.51, "acaso", color=TXT2, fontsize=9, ha="right")  # noqa: E702
ax.set_xticks(x, [t for *_, t in lab]); ax.set_ylim(0.3, 1.05); ax.set_ylabel("AUC SMALL × fundo")  # noqa: E702
ax.grid(axis="x", visible=False); ax.legend(loc="upper right", ncol=3, fontsize=9)  # noqa: E702
salvar(fig, "small_fundo_periodos")

# 4. Bandas do MEL: AUC 2016-17 → 2023 usando só a banda
B = pd.read_csv(f"{R}/small_fundo_mel_bandas.csv").groupby("banda", sort=False)["AUC só a banda"].agg(["mean", "std"])
fig, ax = plt.subplots(figsize=(8, 3.2))
cor = [SER[1] if b.startswith("4000") else SER[0] for b in B.index]
ax.bar(range(len(B)), B["mean"], 0.7, yerr=B["std"], color=cor, error_kw={"ecolor": TXT2, "lw": 1})
completo = pd.read_csv(f"{R}/small_fundo_mel_bandas.csv")["AUC completo"].mean()
ax.axhline(completo, color=TXT2, lw=1); ax.text(-0.4, completo + 0.01, f"MEL inteiro {completo:.2f}".replace(".", ","),  # noqa: E702
                                                 color=TXT2, fontsize=9)
ax.axhline(0.5, color=TXT2, lw=1, ls="--")
ax.set_xticks(range(len(B)), [b.replace(" Hz", "").replace("-", "–") + " Hz" for b in B.index], rotation=20)
ax.set_ylim(0.3, 1.0); ax.set_ylabel("AUC 2016-17 → 2023"); ax.grid(axis="x", visible=False)  # noqa: E702
salvar(fig, "mel_bandas")

# 5. SMALL × fundo do mesmo ano, com o ano inteiro fora do treino (navios SMALL de teste nunca vistos)
A = pd.read_csv(f"{R}/small_fundo_ano_casado.csv")
ENTS = [("lofar", "LOFAR"), ("mel", "MEL"), ("mel6k", "MEL até 6 kHz")]
fig, axs = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
for ax, (e, nome) in zip(axs, ENTS):
    g = A[A.entrada == e].groupby(["ano_teste", "treino"]).AUC
    anos = sorted(A.ano_teste.unique())
    x = np.arange(len(anos)); w = 0.4  # noqa: E702
    for i, (t, rot) in enumerate([("fundo do piloto", "fundo de treino: só do piloto (2016, 2017, 2023)"),
                                  ("fundo de todos os anos", "fundo de treino: todos os anos")]):
        ax.bar(x + (i - 0.5) * w, [g.mean()[(a, t)] for a in anos], w * 0.92, color=SER[i], label=rot,
               yerr=[g.std()[(a, t)] for a in anos], error_kw={"ecolor": TXT2, "lw": 1})
    ax.axhline(0.5, color=TXT2, lw=1, ls="--")
    ax.set_xticks(x, [f"'{str(a)[2:]}" for a in anos]); ax.set_title(nome, fontsize=11)  # noqa: E702
    ax.grid(axis="x", visible=False); ax.set_xlabel("ano de teste (fora do treino)", fontsize=9)  # noqa: E702
axs[0].set_ylim(0.3, 1.02); axs[0].set_ylabel("AUC SMALL × fundo")  # noqa: E702
fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0), fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.9))
salvar(fig, "small_fundo_ano_casado", tight=False)


def br(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


# 6. Retreino com o fundo novo: recall por classe (split por navio) e tabela de SP (navio e passagem)
CL4 = ["SMALL", "MEDIUM", "LARGE", "BACKGROUND"]
MODS = [("mel20", "mlp", "MEL + MLP"), ("mel20", "bigru", "MEL + BiGRU"), ("lofar20", "mlp", "LOFAR + MLP"),
        ("lofar20", "bigru", "LOFAR + BiGRU")]
RN = {s: pd.read_csv(f"{R}/fundo_novo_resumo{s}.csv") for s in ("", "_passagem")}
RN = {s: d[d.base == "piloto + fundo novo (teste)"] for s, d in RN.items()}
fig, axs = plt.subplots(1, 4, figsize=(11, 3.0), sharey=True)
for ax, (e, mo, nome) in zip(axs, MODS):
    g = RN[""][(RN[""].entrada == e) & (RN[""].modelo == mo)].groupby("condicao")[[f"R_{c}" for c in CL4]].mean()
    x = np.arange(4); w = 0.4  # noqa: E702
    for i, (cond, rot) in enumerate([("sem fundo novo", "sem fundo novo"), ("com fundo novo", "com fundo novo")]):
        ax.bar(x + (i - 0.5) * w, g.loc[cond].values, w * 0.92, color=SER[i], label=rot)
    ax.set_xticks(x, ["SMALL", "MED.", "LARGE", "BG"]); ax.set_title(nome, fontsize=11)  # noqa: E702
    ax.set_ylim(0, 100); ax.grid(axis="x", visible=False)  # noqa: E702
axs[0].set_ylabel("recall (%)")
fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.88))
salvar(fig, "fundo_novo_recall", tight=False)
with open(f"{OUT}/tab_fundo_novo.tex", "w", encoding="utf-8") as fh:  # tabela gerada dos resultados
    for e, mo, nome in MODS:
        cel = []
        for s in ("", "_passagem"):
            g = RN[s][(RN[s].entrada == e) & (RN[s].modelo == mo)].groupby("condicao")
            sp, rs = g.SP.mean(), g.R_SMALL.mean()
            cel += [br(sp["sem fundo novo"]), br(sp["com fundo novo"]), br(rs["sem fundo novo"]), br(rs["com fundo novo"])]
        fh.write(f"{nome} & " + " & ".join(cel) + " \\\\\n")

# 7. Recall de SMALL por faixa de corcova: UniqueShip × IARA (MLP LOFAR, split por navio)
K = pd.read_csv(f"{R}/small_corcova_recall.csv")
fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
for i, b in enumerate(["IARA", "UniqueShip"]):
    k = K[K.base == b]
    x = np.arange(len(k)); w = 0.4  # noqa: E702
    axs[0].bar(x + (i - 0.5) * w, k["% dos SMALL"], w * 0.92, color=SER[i], label=b)
    axs[1].bar(x + (i - 0.5) * w, k["→ SMALL"], w * 0.92, color=SER[i], label=b)
for ax, yl in zip(axs, ["% dos SMALL da base", "recall de SMALL (%)"]):
    ax.set_xticks(x, list(k.faixa)); ax.set_xlabel("corcova 31–86 Hz (÷ média do espectro)")  # noqa: E702
    ax.set_ylabel(yl); ax.grid(axis="x", visible=False)  # noqa: E702
axs[0].set_title("Quanta corcova os SMALL têm", fontsize=11); axs[1].set_title("Quanto o modelo acerta", fontsize=11)  # noqa: E702
axs[1].set_ylim(0, 100)
fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.88))
salvar(fig, "small_corcova_recall", tight=False)

# 8. SMALL que viram fundo × distância mínima ao hidrofone (MLP, split por navio, sem/com fundo novo)
B = pd.read_csv(f"{R}/small_distancia_faixas.csv")
B = B[B.modelo == "mlp"]
fig, axs = plt.subplots(1, 2, figsize=(9, 3.0), sharey=True)
for ax, (e, nome) in zip(axs, [("mel20", "MEL + MLP"), ("lofar20", "LOFAR + MLP")]):
    for i, cond in enumerate(["sem fundo novo", "com fundo novo"]):
        b = B[(B.entrada == e) & (B.condicao == cond)]
        x = np.arange(len(b)); w = 0.4  # noqa: E702
        ax.bar(x + (i - 0.5) * w, b["→ fundo %"], w * 0.92, color=SER[i], label=cond)
    ax.set_xticks(x, ["0–0,5", "0,5–1", "1–1,5", "1,5–2"]); ax.set_title(nome, fontsize=11)  # noqa: E702
    ax.grid(axis="x", visible=False); ax.set_xlabel("distância mínima ao hidrofone (km)", fontsize=9)  # noqa: E702
axs[0].set_ylabel("SMALL que viram fundo (%)")
fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.88))
salvar(fig, "small_dist_fundo", tight=False)

# 9. % de passagens com corcova por ano: fundo (piloto + fundo novo), SMALL e LARGE (UniqueShip)
A = pd.read_csv(f"{R}/small_corcova_ambiente.csv")
PP = pd.read_csv("data/uniqueship/piloto_passagens.csv", index_col="passagem")
A["ano"] = A.passagem.map(pd.to_datetime(PP.t0).dt.year)
A["mes"] = A.passagem.map(pd.to_datetime(PP.t0).dt.month)
N = pd.read_pickle("data/uniqueship_processed/fundo1822_medios_lofar.pkl")
N.columns = range(1024)
cN = N.loc[:, (f >= 31) & (f < 86)].mean(1) / N.mean(1)
PN = pd.read_csv("data/uniqueship/fundo_2018_2022/piloto_passagens.csv", index_col="passagem")
tN = pd.to_datetime(PN.t0.reindex(N.index))
A = pd.concat([A[["classe", "ano", "mes", "corcova"]],
               pd.DataFrame({"classe": "BACKGROUND", "ano": tN.dt.year.values, "mes": tN.dt.month.values,
                             "corcova": cN.values})])
Y = A.groupby(["ano", "classe"]).corcova.agg(lambda s: 100 * (s >= 1.3).mean()).unstack()
YM = A.groupby(["mes", "classe"]).corcova.agg(lambda s: 100 * (s >= 1.3).mean()).unstack()
fig, axs = plt.subplots(1, 2, figsize=(11, 3.2), sharey=True, gridspec_kw={"width_ratios": [7, 12]})
for ax, T, rot in [(axs[0], Y, "ano"), (axs[1], YM, "mês")]:
    x = np.arange(len(T)); w = 0.27  # noqa: E702
    for i, c in enumerate(["BACKGROUND", "SMALL", "LARGE"]):
        ax.bar(x + (i - 1) * w, T[c].values, w * 0.92, color=COR[c], label=c)
    ax.set_xticks(x, [str(a) for a in T.index], fontsize=9 if rot == "ano" else 10)
    ax.set_xlabel(rot); ax.grid(axis="x", visible=False)  # noqa: E702
axs[0].set_ylabel("passagens com corcova (%)"); axs[0].set_ylim(0, 100)  # noqa: E702
fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.9))
salvar(fig, "corcova_ano", tight=False)
from scipy.stats import spearmanr  # noqa: E402
print("Spearman por ano SMALL × fundo:", round(spearmanr(Y.SMALL, Y.BACKGROUND)[0], 2), "| LARGE × fundo:",
      round(spearmanr(Y.LARGE, Y.BACKGROUND)[0], 2), "| por mês SMALL × fundo:",
      round(spearmanr(YM.SMALL, YM.BACKGROUND)[0], 2))
VER, INV = A[A.mes.isin([6, 7, 8])], A[A.mes.isin([12, 1, 2])]
print("verão × inverno (% com corcova):", {c: (round(100 * (VER[VER.classe == c].corcova >= 1.3).mean()),
                                              round(100 * (INV[INV.classe == c].corcova >= 1.3).mean()))
                                          for c in ["BACKGROUND", "SMALL", "LARGE"]})
print(Y.round(0).to_string())

# tabela: % de SMALL com corcova por tipo, UniqueShip × IARA (gerada dos resultados)
tU = pd.read_csv(f"{R}/small_corcova_tipo_uniqueship.csv").set_index("label")
tI = pd.read_csv(f"{R}/small_corcova_tipo_iara.csv").set_index("DETAILED TYPE")
with open(f"{OUT}/tab_corcova_tipo.tex", "w", encoding="utf-8") as fh:
    for nome, u, i in [("Rebocador", "tug", "Tug"), ("Pesca", "fishing", "Fishing Vessel"),
                       ("Lazer", "pleasurecraft", "Pleasure Craft"), ("Prático", "pilotvessel", "Pilot Vessel")]:
        fh.write(f"{nome} & {br(tU.loc[u, '% com corcova'], 0)}\\% & {int(tU.loc[u, 'navios'])} & "
                 f"{br(tI.loc[i, '% com corcova'], 0)}\\% & {int(tI.loc[i, 'navios'])} \\\\\n")


def sg(x, d=1):
    return ("+" if x >= 0 else "$-$") + br(abs(x), d)


# tabelas: nível absoluto da corcova (scratch/uniqueship/corcova_nivel_*.py)
BD = ["L_31_86", "L_100_500", "L_1k_8k"]
NI = pd.read_csv(f"{R}/corcova_nivel_abs_iara.csv", index_col=0)
with open(f"{OUT}/tab_corcova_nivel_iara.tex", "w", encoding="utf-8") as fh:  # SMALL com − sem corcova, por campanha
    for d, g in NI[NI.classe == "SMALL"].groupby("Dataset"):
        a, b = g[g.com], g[~g.com]
        fh.write(f"{d} & {len(a)}/{len(b)} & " + " & ".join(sg(a[k].median() - b[k].median()) for k in BD) + " \\\\\n")
CP = pd.read_csv(f"{R}/corcova_nivel_abs_iara_cpa.csv")
with open(f"{OUT}/tab_corcova_cpa.tex", "w", encoding="utf-8") as fh:  # subida no CPA
    for c, com, nome in [("SMALL", True, "SMALL com corcova"), ("SMALL", False, "SMALL sem corcova"),
                         ("LARGE", True, "LARGE com corcova")]:
        g = CP[(CP.classe == c) & (CP.com == com)]
        fh.write(f"{nome} & {len(g)} & {sg(g.subida_31_86.median())} & {br(100 * (g.subida_31_86 > 3).mean(), 0)}\\% & "
                 f"{sg(g.subida_1k_8k.median())} \\\\\n")
NU = pd.read_csv(f"{R}/corcova_nivel_abs_us.csv", index_col=0)
NU["periodo"] = np.where(NU.mes.str[:4].isin(["2016", "2017"]) & NU.mes.str[5:].isin(["12", "01", "02"]), "inv",
                         np.where(NU.mes.isin([f"2023-{m:02d}" for m in range(6, 11)]), "ver", ""))
with open(f"{OUT}/tab_corcova_us_periodo.tex", "w", encoding="utf-8") as fh:  # UniqueShip: fundo × SMALL, 31–86 Hz
    for p, nome in [("inv", "dez--fev 2016-17"), ("ver", "jun--out 2023")]:
        g = NU[NU.periodo == p]
        fb = g[g.classe == "BACKGROUND"].L_31_86.median()
        fh.write(f"{nome} & {br(fb)} & {sg(g[(g.classe == 'SMALL') & g.com].L_31_86.median() - fb)} & "
                 f"{sg(g[(g.classe == 'SMALL') & ~g.com].L_31_86.median() - fb)} & "
                 f"{sg(g[(g.classe == 'LARGE') & g.com].L_31_86.median() - fb)} \\\\\n")
PU = NU[NU.classe == "SMALL"]
print("UniqueShip SMALL: inclinação do nível 31–86 Hz com log10(dist) (dB/década), com × sem corcova:",
      [round(np.polyfit(np.log10(g.dist_min.clip(50)), g.L_31_86, 1)[0], 1) for _, g in PU.groupby("com")])

# tabelas: complementaridade das representações e bandas, nos SMALL com corcova (IARA)
CO = pd.read_csv(f"{R}/corcova_complementaridade_iara.csv", index_col=0)
with open(f"{OUT}/tab_corcova_complementa.tex", "w", encoding="utf-8") as fh:
    for s, nome in [("lofar", "LOFAR"), ("hht", "HHT modificada"), ("demon", "DEMON"),
                    ("tardia lofar+demon (probabilidades)", "tardia LOFAR+DEMON"),
                    ("precoce lofar+hht+demon", "precoce LOFAR+HHT+DEMON"),
                    ("tardia lofar+hht+demon (probabilidades)", "tardia LOFAR+HHT+DEMON"),
                    ("oráculo lofar|hht|demon", "\\textit{oráculo} (algum acerta)")]:
        fh.write(f"{nome} & {br(float(CO.loc[s, 'SMALL com corcova']))} & {br(float(CO.loc[s, 'SMALL sem corcova']))} \\\\\n")
LL = pd.read_csv(f"{R}/corcova_complementaridade_iara_lofar_large.csv")
print("LOFAR diz LARGE e HHT/DEMON dizem SMALL:", LL.to_dict("records"))
BA = pd.read_csv(f"{R}/corcova_bandas_iara.csv").pivot(index="faixa", columns="par", values="AUC")
with open(f"{OUT}/tab_corcova_bandas.tex", "w", encoding="utf-8") as fh:
    for fx in ["LOFAR 31–86 Hz (a corcova)", "LOFAR 100–500 Hz", "LOFAR 1–2 kHz", "LOFAR 4–8 kHz",
               "LOFAR 100 Hz–8 kHz (sem corcova)", "PSD 8–16 kHz", "PSD 16–24 kHz", "PSD 100 Hz–24 kHz"]:
        curto = fx.replace(" (a corcova)", " (corcova)").replace("100 Hz–8 kHz (sem corcova)", "0,1–8 kHz").replace("100 Hz–24 kHz", "0,1–24 kHz")
        fh.write(f"{curto.replace('–', '--')} &{br(BA.loc[fx, 'SMALL × LARGE'], 2)} & {br(BA.loc[fx, 'SMALL × MEDIUM'], 2)} \\\\\n")

# 10. Dinâmica em torno do CPA (scratch/uniqueship/corcova_dinamica_cpa.py): subida por faixa, mediana por grupo
from scipy.stats import wilcoxon  # noqa: E402
DS = pd.read_csv(f"{R}/corcova_dinamica_descritores.csv", index_col=0)
FXN = ["31-86", "86-200", "200-500", "500-1k", "1-2k", "2-4k", "4-8k", "8-16k", "16-24k"]
fig, ax = plt.subplots(figsize=(8, 3.0))
for g, cor, est in [("LARGE com", COR["LARGE"], "-"), ("SMALL com", COR["SMALL"], "-"), ("SMALL sem", COR["SMALL"], "--"),
                    ("MEDIUM com", COR["MEDIUM"], "-")]:
    ax.plot(range(len(FXN)), DS.loc[g, [f"subida {n}" for n in FXN]].values, est, color=cor, lw=2, marker="o", ms=4,
            label=g.replace("com", "com corcova").replace("sem", "sem corcova"))
ax.set_xticks(range(len(FXN)), [n.replace("-", "–") for n in FXN], fontsize=9)
ax.set_xlabel("faixa (Hz)"); ax.set_ylabel("subida no CPA (dB)"); ax.set_ylim(0, None)  # noqa: E702
ax.legend(fontsize=9, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0)); ax.grid(axis="x", visible=False)  # noqa: E702
salvar(fig, "corcova_dinamica_subida")
AD = pd.read_csv(f"{R}/corcova_dinamica_auc.csv")
ad = lambda par, cpa, ent: AD[(AD.par == par) & (AD.CPA == cpa) & (AD.entrada == ent)].AUC.iloc[0]  # noqa: E731
with open(f"{OUT}/tab_corcova_dinamica_auc.tex", "w", encoding="utf-8") as fh:
    for nome, cpa, ent in [("espectro médio (LOFAR)", "estimado", "espectro médio"), ("só a dinâmica", "estimado", "dinâmica"),
                           ("espectro + dinâmica", "estimado", "espectro + dinâmica"),
                           ("espectro + só a forma da dinâmica", "estimado", "espectro + forma"),
                           ("espectro + dinâmica, CPA do metadado", "metadado", "espectro + dinâmica")]:
        fh.write(f"{nome} & {br(ad('SMALL × LARGE', cpa, ent), 2)} & {br(ad('SMALL × MEDIUM', cpa, ent), 2)} \\\\\n")

# 11. Fusão da MLP LOFAR com a dinâmica (scratch/uniqueship/fusao_dinamica_iara.py)
FD = pd.read_csv(f"{R}/fusao_dinamica_iara_resumo.csv")
r3 = FD[["R_SMALL", "R_MEDIUM", "R_LARGE"]].values / 100
FD["SP3"] = 100 * np.sqrt(r3.mean(1) * np.prod(r3, 1) ** (1 / 3))
FDC = ["SP", "R_SMALL", "R_SMALL com corcova", "R_MEDIUM", "R_LARGE", "R_BACKGROUND", "SP3"]
FDM = FD.groupby("sistema")[FDC].mean()
base = FD[FD.sistema == "LOFAR (votos)"].set_index("fold")
with open(f"{OUT}/tab_fusao_dinamica.tex", "w", encoding="utf-8") as fh:
    for s, nome in [("LOFAR (votos)", "\\textbf{LOFAR sozinho}"), ("dinâmica sozinha", "dinâmica sozinha"),
                    ("tardia LOFAR + dinâmica", "tardia LOFAR + dinâmica"),
                    ("empilhamento LOFAR + dinâmica", "empilhamento LOFAR + dinâmica")]:
        fh.write(f"{nome} & " + " & ".join(br(FDM.loc[s, c]) for c in FDC) + " \\\\\n")
    b = FD[FD.sistema == "tardia LOFAR + dinâmica"].set_index("fold")
    cel = []
    for c in FDC:
        d = b[c] - base[c]
        p = wilcoxon(d).pvalue
        cel.append(f"{sg(d.mean())}" + ("$^{*}$" if p < 0.05 else ""))
    fh.write("\\midrule\n$\\Delta$ tardia $-$ LOFAR & " + " & ".join(cel) + " \\\\\n")
DT = {c: (b[c] - base[c]) for c in FDC}
PV = {c: wilcoxon(DT[c]).pvalue for c in FDC}
print("fusão tardia − LOFAR (média, folds melhores, p):", {c: (round(DT[c].mean(), 1), int((DT[c] > 0).sum()), round(PV[c], 3)) for c in FDC})

# 12. Cadeia de evidências: SMALL com corcova × LARGE no IARA (tabela gerada dos resultados)
cpa = CP[(CP.classe == "SMALL") & CP.com]
NIs = NI[NI.classe == "SMALL"]
dn = [g[g.com].L_31_86.median() - g[~g.com].L_31_86.median() for _, g in NIs.groupby("Dataset")]
BAl = BA["SMALL × LARGE"]
LLh = LL.set_index(["sistema", "diz"]).loc[("hht ou demon", "SMALL")]
fus_ = [float(CO.loc[s, "SMALL com corcova"]) for s in CO.index if s.startswith("precoce") or s.endswith("(probabilidades)")]
with open(f"{OUT}/tab_cadeia_corcova.tex", "w", encoding="utf-8") as fh:
    fh.write(f"1 & A corcova do SMALL é do barco? & Nível sem normalização; subida no CPA & "
             f"+{br(min(dn))} a +{br(max(dn))} dB em 31--86 Hz; sobe {br(cpa.subida_31_86.median())} dB no CPA "
             f"({br(100 * (cpa.subida_31_86 > 3).mean(), 0)}\\% $>$ 3 dB) & \\textbf{{Sim}}: o barco emite como navio grande \\\\\n")
    fh.write(f"2 & Alguma faixa do espectro médio separa? & AUC por faixa, só com corcova, até 24 kHz & "
             f"SMALL$\\times$LARGE {br(BAl.min(), 2)}--{br(BAl.max(), 2)} & \\textbf{{Fraco}} em todas as faixas \\\\\n")
    fh.write(f"3 & Outras representações complementam? & LOFAR, HHT, DEMON e fusões & "
             f"fusões {br(min(fus_), 0)}--{br(max(fus_), 0)}\\% (LOFAR {br(float(CO.loc['lofar', 'SMALL com corcova']), 0)}\\%); "
             f"quando HHT/DEMON discordam, só {br(LLh['% SMALL real'], 0)}\\% são SMALL & \\textbf{{Não}}: o acerto a mais é palpite \\\\\n")
    fh.write(f"4 & A evolução na passagem separa? & Subida, largura e forma em 9 faixas em torno do CPA & "
             f"AUC {br(ad('SMALL × LARGE', 'estimado', 'espectro médio'), 2)} $\\to$ "
             f"{br(ad('SMALL × LARGE', 'estimado', 'espectro + dinâmica'), 2)} com modelo simples & \\textbf{{Um pouco}}, isoladamente \\\\\n")
    fh.write(f"5 & Soma ao modelo que usamos? & Fusão com a MLP LOFAR, 10 folds & "
             f"SMALL com corcova {sg(DT['R_SMALL com corcova'].mean())} (p = {br(PV['R_SMALL com corcova'], 2)}); "
             f"ganho de SP vem do fundo ({sg(DT['R_BACKGROUND'].mean())}) & \\textbf{{Não}}: a MLP já captura isso \\\\\n")
print("ok")
