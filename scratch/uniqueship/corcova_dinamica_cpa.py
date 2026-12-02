"""Dinâmica da passagem em torno do CPA como entrada: ajuda a separar o SMALL com corcova do LARGE no IARA?

Fonte: data/iara_processed/psd24k/<ID>.pkl, 'blocos_db' (Welch em blocos de 10 s, 0–24 kHz, dB sem normalização).
Para cada gravação e cada uma de 9 faixas (31–86, 86–200, 200–500, 500–1k, 1–2k, 2–4k, 4–8k, 8–16k, 16–24 kHz),
série de nível no tempo X_b(t). Todos os descritores são DIFERENÇAS dentro da gravação (não dependem de ganho):
  subida   nível no CPA (±1 bloco) − nível nas bordas (20% iniciais e finais)
  chegada  nível nos 3 blocos antes do CPA − bordas iniciais;  saída  idem depois do CPA − bordas finais
  largura  fração dos blocos a até 3 dB do pico (série suavizada)
  dp       desvio-padrão no tempo;  rho  correlação da faixa com a banda larga (100 Hz–8 kHz) no tempo
CPA "estimado" = bloco de maior nível de banda larga (mediana móvel de 3 blocos): não usa metadado, vale também para o
fundo. CPA "do metadado" (iara.csv, 'CPA time') só nos navios, usado apenas na comparação SMALL × LARGE/MEDIUM.

A) Só gravações com corcova (≥ 1,3): AUC SMALL × LARGE e SMALL × MEDIUM, regressão logística, validação agrupada por
   navio (StratifiedGroupKFold 5 × 5 repetições): espectro médio (LOFAR NORM_L2, 32 sub-bandas log) × dinâmica × ambos.
B) 4 classes, por gravação, nos 10 folds oficiais (reports/split_navio/folds.csv, split_navio): espectro × espectro +
   dinâmica, regressão logística e gradient boosting; SP, recall por classe, recall do SMALL com corcova; Wilcoxon pareado.
Saídas: reports/uniqueship/corcova_dinamica_{auc,4classes,descritores}.csv
Rodar na raiz:  python scratch/uniqueship/corcova_dinamica_cpa.py
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "scratch")
from eval_ship_split_5x2cv import metadata  # noqa: E402

OUT = "reports/uniqueship"
CLS = ["SMALL", "MEDIUM", "LARGE", "BACKGROUND"]
FL = (np.arange(1024) + 1) * 7.8125
FX = [(31, 86), (86, 200), (200, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000), (8000, 16000), (16000, 24000)]
NOMES = ["31-86", "86-200", "200-500", "500-1k", "1-2k", "2-4k", "4-8k", "8-16k", "16-24k"]
pd.set_option("display.width", 220)

m = metadata(); m.index = m.index.astype(int)
meta = pd.read_csv("src/iara/dataset_info/iara.csv").set_index("ID")
m["cpa_meta"] = pd.to_numeric(meta["CPA time"].reindex(m.index), errors="coerce")
Ln = pd.read_pickle("data/iara_processed/lofar_norml2_medio_gravacao.pkl"); Ln.index = Ln.index.astype(int)
m = m[m.index.isin(Ln.index)].copy()
m["corcova"] = Ln.loc[m.index, (FL >= 31) & (FL < 86)].mean(axis=1) / Ln.loc[m.index].mean(axis=1)
m["com"] = m.corcova >= 1.3


def mm3(x):
    return pd.Series(x).rolling(3, center=True, min_periods=1).median().values


def descritores(B, F, k):
    nb = len(B)
    lin = lambda lo, hi: 10 * np.log10((10 ** (B[:, (F >= lo) & (F < hi)] / 10)).mean(1))  # noqa: E731
    bl = lin(100, 8000)
    e = max(1, nb // 5)
    d = {}
    for (lo, hi), n in zip(FX, NOMES):
        x = lin(lo, hi)
        ini, fim = np.median(x[:e]), np.median(x[-e:])
        c = np.median(x[max(k - 1, 0):k + 2])
        xs = mm3(x)
        d[f"subida {n}"] = c - (ini + fim) / 2
        d[f"chegada {n}"] = (np.median(x[max(k - 3, 0):k]) if k > 0 else c) - ini
        d[f"saida {n}"] = (np.median(x[k + 1:k + 4]) if k < nb - 1 else c) - fim
        d[f"largura {n}"] = np.mean(xs >= xs.max() - 3)
        d[f"dp {n}"] = x.std()
        d[f"rho {n}"] = np.corrcoef(x, bl)[0, 1] if x.std() > 0 and bl.std() > 0 else 0.0
    return d


lin_e, lin_m, kk = {}, {}, {}
for i in m.index:
    D = pd.read_pickle(f"data/iara_processed/psd24k/{i}.pkl")
    F, B = np.asarray(D["freqs"]), D["blocos_db"].astype(float)
    if len(B) < 6:
        continue
    bl = 10 * np.log10((10 ** (B[:, (F >= 100) & (F < 8000)] / 10)).mean(1))
    ke = int(np.argmax(mm3(bl)))
    lin_e[i] = descritores(B, F, ke)
    kk[i] = ke
    c = m.at[i, "cpa_meta"]
    if pd.notna(c):
        lin_m[i] = descritores(B, F, int(np.clip(c // 10, 0, len(B) - 1)))
DE, DM = pd.DataFrame(lin_e).T, pd.DataFrame(lin_m).T
DE.index.name = "ID"
DE.to_parquet("data/iara_processed/dinamica_cpa.parquet")  # usado por fusao_dinamica_iara.py
m = m.loc[DE.index]
km = (m.cpa_meta // 10).reindex(DE.index)
ok = km.notna()
print(f"{len(DE)} gravações; CPA estimado a até 1 bloco (10 s) do metadado em "
      f"{100 * (np.abs(pd.Series(kk)[ok] - km[ok]) <= 1).mean():.1f}% dos navios (n = {ok.sum()})")


def espectro(ids, n=32):
    cols = np.array_split(np.where((FL >= 31) & (FL < 8000))[0], n)
    M = np.log(Ln.loc[ids].values + 1e-9)
    return pd.DataFrame(np.column_stack([M[:, c].mean(1) for c in cols]), index=ids,
                        columns=[f"esp {k}" for k in range(n)])


ES = espectro(DE.index)

# ---------------- descrição: médias dos descritores principais por grupo ----------------
G = m.assign(grupo=np.where(m.Target == 3, "BACKGROUND", m.Target.map(dict(enumerate(CLS))) + np.where(m.com, " com", " sem")))
desc = DE.join(G.grupo).groupby("grupo")[[f"subida {n}" for n in NOMES] + [f"largura {n}" for n in ["31-86", "1-2k", "4-8k"]]].median()
desc.round(2).to_csv(f"{OUT}/corcova_dinamica_descritores.csv")
print("\nMediana dos descritores (CPA estimado):\n", desc.round(1).to_string())

# ---------------- A) só gravações com corcova ----------------
def auc_cv(X, y, grp):
    aucs = []
    for rep in range(5):
        p = np.zeros(len(y))
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(X, y, grp):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced"))
            p[te] = clf.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, p))
    return np.mean(aucs), np.std(aucs)


lin = []
for a, b in [("SMALL", "LARGE"), ("SMALL", "MEDIUM")]:
    g = m[m.com & m.Target.isin([CLS.index(a), CLS.index(b)])]
    for cpa, D in [("estimado", DE), ("metadado", DM)]:
        g2 = g[g.index.isin(D.index)]
        y = (g2.Target == CLS.index(a)).astype(int).values
        grp = g2["Ship ID"].astype(str).values
        for nome, X in [("espectro médio", ES.loc[g2.index].values), ("dinâmica", D.loc[g2.index].values),
                        ("espectro + dinâmica", np.hstack([ES.loc[g2.index].values, D.loc[g2.index].values]))]:
            if cpa == "metadado" and nome == "espectro médio":
                continue
            au, dp = auc_cv(X, y, grp)
            lin.append({"par": f"{a} × {b}", "CPA": cpa, "entrada": nome, "n": len(y), "AUC": au, "dp": dp})
A = pd.DataFrame(lin)
A.to_csv(f"{OUT}/corcova_dinamica_auc.csv", index=False)
print("\nA) só gravações com corcova, AUC (validação agrupada por navio):\n", A.round(3).to_string(index=False))

# ---------------- B) 4 classes, 10 folds oficiais ----------------
folds = pd.read_csv("reports/split_navio/folds.csv")
folds = folds[folds.condicao == "split_navio"]
ENT = {"espectro": ES, "espectro + dinâmica": ES.join(DE)}
MOD = {"logística": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced")),
       "gradient boosting": lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced",
                                                                   random_state=0)}
res = []
for k in range(10):
    f = folds[folds.fold == k]
    tr = [i for i in f[f.Subset == "trn"].File.astype(int) if i in DE.index]
    te = [i for i in f[f.Subset == "test"].File.astype(int) if i in DE.index]
    ytr, yte = m.loc[tr].Target.values, m.loc[te].Target.values
    for mn, mk in MOD.items():
        for en, E in ENT.items():
            pr = mk().fit(E.loc[tr].values, ytr).predict(E.loc[te].values)
            rec = [100 * np.mean(pr[yte == c] == c) for c in range(4)]
            r = np.array(rec) / 100
            sc = m.loc[te].com.values & (yte == 0)
            res.append({"fold": k, "modelo": mn, "entrada": en, "SP": 100 * np.sqrt(r.mean() * np.prod(r) ** 0.25),
                        **{f"R_{c}": x for c, x in zip(CLS, rec)}, "R_SMALL com corcova": 100 * np.mean(pr[sc] == 0),
                        "SMALL com corcova → LARGE": 100 * np.mean(pr[sc] == 2)})
R = pd.DataFrame(res)
R.to_csv(f"{OUT}/corcova_dinamica_4classes.csv", index=False)
cols = ["SP", "R_SMALL", "R_MEDIUM", "R_LARGE", "R_BACKGROUND", "R_SMALL com corcova", "SMALL com corcova → LARGE"]
print("\nB) 4 classes, por gravação, 10 folds split_navio (média):\n",
      R.groupby(["modelo", "entrada"])[cols].mean().round(1).to_string())
for mn in MOD:
    a = R[(R.modelo == mn) & (R.entrada == "espectro")].set_index("fold")
    b = R[(R.modelo == mn) & (R.entrada == "espectro + dinâmica")].set_index("fold")
    for c in ["SP", "R_SMALL", "R_SMALL com corcova"]:
        d = b[c] - a[c]
        print(f"  {mn} {c}: dif {d.mean():+.1f} (melhor em {int((d > 0).sum())}/10, p = {wilcoxon(d).pvalue:.3f})")


# ---------------- controle: só a FORMA da dinâmica (sem o tamanho da subida) ----------------
# subida/chegada/saída de cada faixa menos a média das 9 faixas; dp ÷ média; largura e rho ficam
def forma(D):
    S = D.copy()
    for p in ["subida", "chegada", "saida"]:
        c = [f"{p} {n}" for n in NOMES]
        S[c] = D[c].values - D[c].mean(axis=1).values[:, None]
    c = [f"dp {n}" for n in NOMES]
    S[c] = D[c].values / D[c].mean(axis=1).values[:, None]
    S["subida média"] = 0.0
    return S


lin = []
for a, b in [("SMALL", "LARGE"), ("SMALL", "MEDIUM")]:
    g = m[m.com & m.Target.isin([CLS.index(a), CLS.index(b)])]
    y = (g.Target == CLS.index(a)).astype(int).values
    grp = g["Ship ID"].astype(str).values
    sub = DE.loc[g.index, [f"subida {n}" for n in NOMES]].mean(axis=1).values[:, None]
    for nome, X in [("só tamanho da subida (média das faixas)", sub),
                    ("só forma da dinâmica", forma(DE.loc[g.index]).values),
                    ("espectro + forma", np.hstack([ES.loc[g.index].values, forma(DE.loc[g.index]).values]))]:
        au, dp = auc_cv(X, y, grp)
        lin.append({"par": f"{a} × {b}", "CPA": "estimado", "entrada": nome, "n": len(y), "AUC": au, "dp": dp})
C = pd.DataFrame(lin)
pd.concat([A, C]).to_csv(f"{OUT}/corcova_dinamica_auc.csv", index=False)
print("\nControle (só gravações com corcova):\n", C.round(3).to_string(index=False))
print("FIM")
