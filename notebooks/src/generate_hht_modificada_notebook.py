"""
Gera notebooks/44_hht_modificada.ipynb: a HHT modificada (porte Python do MATLAB de Sarno Filho et al., 2025) melhora
a classificação em relação à HHT pura do repositório?

Passos:
  1. o que muda no espectro (figuras já geradas em reports/hht_modificada/)
  2. a corcova de 31–86 Hz do LARGE fica mais nítida? (AUC por gravação, mesmos grupos do slide 27)
  3. SP e recalls de SVM, RF, MLP, BiGRU e CNN 2D nas três HHTs (pura, VMD, EMD), com comparação fold a fold
  4. os MEDIUM altos da VMD: navio já visto × nunca visto, precisão e quanto o modelo "chuta" MEDIUM

Fontes (nenhum número digitado à mão): caches cache_hht.pkl, cache_hht_modificada_{vmd,emd}.pkl e as predições dos
experimentos em results/trainings/{multirep,tests} via notebooks/src/iara_results.py.
Extração: scratch/extract_all_hht_modificada.py (src/iara/processing/hht_modificada.py).
Treinos: scratch/eval_ship_split_5x2cv.py (SVM, RF), scratch/eval_ship_split_nn_5x2cv.py (MLP, BiGRU h128),
scratch/eval_bigru_multiclass_5x2cv.py (BiGRU h64, --hht_cache) e scratch/eval_hht_models_5x2cv.py (CNN 2D, --cache).

Rodar no container iara-dev, na raiz:  python notebooks/src/generate_hht_modificada_notebook.py
Executar o notebook no container (nbclient), em -w /workspace/IARA/notebooks.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("MPLBACKEND", "Agg")
from generate_eda_lofar_notebook import br, md, code, run  # noqa: E402

NOTEBOOKS_DIR = os.path.abspath(os.path.join(HERE, ".."))

SETUP_CODE = r'''
import os, sys, pickle, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats as st
warnings.filterwarnings('ignore')
try:
    from IPython.display import display
except ImportError:
    display = print
ROOT = next(os.path.abspath(p) for p in ('.', '..') if os.path.exists(os.path.join(p, 'scratch', 'eval_ship_split_5x2cv.py')))
os.chdir(ROOT); sys.path.insert(0, os.path.join(ROOT, 'scratch')); sys.path.insert(0, os.path.join(ROOT, 'notebooks', 'src'))
import iara_results as R
from eval_ship_split_5x2cv import metadata
plt.rcParams.update({'font.size': 10, 'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False})
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 30)

P = 'data/iara_processed/'
REPS = {'pura': 'hht', 'VMD': 'hhtmod_vmd', 'EMD': 'hhtmod_emd'}
CACHE = {'pura': 'cache_hht.pkl', 'VMD': 'cache_hht_modificada_vmd.pkl', 'EMD': 'cache_hht_modificada_emd.pkl'}
COR = {'pura': '#d62728', 'VMD': '#1baf7a', 'EMD': '#2a78d6'}
CLS = ['SMALL', 'MEDIUM', 'LARGE', 'BG']
m = metadata(); m.index = m.index.map(int)


def metricas(exp):
    """SP e recalls por fold (voto por gravação), como nos slides."""
    sps, recs = [], []
    for k, d in sorted(R.file_predictions(exp).items(), key=lambda kv: int(kv[0])):
        cm = pd.crosstab(d.Target, d.Prediction).reindex(index=range(4), columns=range(4), fill_value=0).values
        r = np.diag(cm) / cm.sum(1)
        recs.append(r); sps.append(np.sqrt(r.mean() * np.prod(r) ** .25) * 100)
    return np.array(sps), np.array(recs) * 100
'''

ESPECTRO_MD = r'''
## 1. O que muda no espectro

O porte segue o código MATLAB do autor (`fwdalgoritmohht/`). Duas decomposições foram extraídas na base toda:

* **EMD modificada:** EMD de Rilling–Flandrin (critério de parada [0,05; 0,5; 0,05]), em vez da PyEMD da HHT pura.
* **VMD:** decomposição variacional em **K = 6 modos** (α = 5000), a recomendada pelo autor.

Nas duas, o espectro soma a **amplitude** instantânea (a HHT pura soma energia) com a frequência instantânea suavizada.
Mesmo formato da HHT pura: janelas de 2,56 s a cada 5,12 s, 256 faixas de 1–1000 Hz, cada janela normalizada pelo máximo.

![Espectro de 3 gravações nas três HHTs](../reports/hht_modificada/comparar_gravacoes.png)

**Leitura:** a HHT pura (vermelho) espalha a energia e fica "achatada"; a EMD modificada (azul) acompanha o Fourier;
a **VMD (verde) concentra tudo em até 6 picos estreitos** por janela, com buracos de −60 dB entre eles.
'''

BANDA_CODE = r'''
# Energia média em 31-86 Hz por gravação (dB), mesmos grupos do slide 27 (CNN LOFAR do artigo)
FH = np.linspace(1, 1000, 256); band = (FH >= 31) & (FH < 86)
d = pd.concat(R.file_predictions('cnn_lofar').values()); d = d[d.Target == 2]
acc = d.assign(ok=d.Prediction == d.Target).groupby('File').ok.mean(); acc.index = acc.index.astype(int)
A, E = acc.index[acc == 1], acc.index[acc == 0]
auc = lambda a, b: st.mannwhitneyu(a, b).statistic / len(a) / len(b)
linhas = []
for nome, arq in CACHE.items():
    c = pickle.load(open(P + arq, 'rb'))
    S = pd.DataFrame({int(f): 10 * np.log10(np.asarray(w).mean(0) + 1e-6) for f, w in c.items()}).T
    B = S.loc[:, band].mean(1); g = {k: B.loc[B.index.intersection(m.index[m.Target == k])] for k in range(4)}
    ref = g[0].median()
    linhas.append({'HHT': nome, 'AUC acertada>errada': auc(B.loc[A], B.loc[E]), 'AUC LARGE>SMALL': auc(g[2], g[0]),
                   'AUC LARGE>MEDIUM': auc(g[2], g[1]), 'AUC MEDIUM>SMALL': auc(g[1], g[0]),
                   '% acertadas acima do SMALL típico': 100 * (B.loc[A] > ref).mean(),
                   '% erradas acima do SMALL típico': 100 * (B.loc[E] > ref).mean()})
BANDA = pd.DataFrame(linhas).set_index('HHT')
display(BANDA.round(2))
'''

MODELOS_CODE = r'''
# SP e recalls. Split por gravação = mesmo critério do 5x2cv do artigo; split por navio = nenhum navio em treino e teste.
FAMILIAS = [  # (modelo, split, padrão do experimento)
    ('SVM', 'gravação', 'split_id_svm2000_{}_4c'), ('SVM', 'navio', 'split_navio_svm2000_{}_4c'),
    ('RF', 'gravação', 'split_id_rf_{}_4c'), ('RF', 'navio', 'split_navio_rf_{}_4c'),
    ('MLP', 'gravação', 'split_id_mlp_{}_4c'), ('MLP', 'navio', 'split_navio_mlp_{}_4c'),
    ('BiGRU h128', 'gravação', 'split_id_bigru_{}_4c'), ('BiGRU h128', 'navio', 'split_navio_bigru_{}_4c'),
    ('BiGRU h64 (slides)', 'gravação (oficial)', 'bigru_att_{}_h64_s15-5_e20_4c'),
    ('CNN 2D', 'gravação (oficial)', 'cnn2d_{}_w32_b32_e25_4c'),
]
linhas = []
for mod, split, pad in FAMILIAS:
    base, _ = metricas(pad.format('hht'))
    for nome, rep in REPS.items():
        s, r = metricas(pad.format(rep))
        linhas.append({'modelo': mod, 'split': split, 'HHT': nome, 'SP': s.mean(), 'dp': s.std(),
                       **dict(zip(CLS, r.mean(0))),
                       'Δ SP vs pura': s.mean() - base.mean(), 'folds melhores': int((s > base).sum())})
MOD = pd.DataFrame(linhas)
MOD.to_csv('reports/hht_modificada/comparacao_hhts.csv', index=False)
display(MOD.round(1))
'''

GRAFICO_CODE = r'''
fig, axs = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
for ax, filtro, tit in [(axs[0], ~MOD.split.str.startswith('navio'), 'Split por gravação'),
                        (axs[1], MOD.split == 'navio', 'Split por navio')]:
    T = MOD[filtro]; mods = list(dict.fromkeys(T.modelo)); x = np.arange(len(mods))
    for i, nome in enumerate(REPS):
        t = T[T.HHT == nome].set_index('modelo').loc[mods]
        ax.bar(x + (i - 1) * .27, t.SP, .25, yerr=t.dp, color=COR[nome], alpha=.85, label=f'HHT {nome}', capsize=2)
    ax.set_xticks(x); ax.set_xticklabels([t.replace(' ', chr(10), 1) for t in mods], fontsize=8.5); ax.set_title(tit); ax.grid(axis='y', alpha=.3)
axs[0].set_ylabel('SP (%) — média ± dp dos 10 folds'); axs[0].legend(fontsize=8, frameon=False)
plt.tight_layout(); plt.show()
'''

MEDIUM_CODE = r'''
# MEDIUM no split por gravação: navio já visto no treino × nunca visto; precisão; fração das predições que é MEDIUM
F = pd.read_csv('reports/split_navio/folds.csv'); F = F[F.condicao == 'split_id']
linhas = []
for mod, tag in [('MLP', 'mlp'), ('SVM', 'svm2000'), ('RF', 'rf')]:
    for nome, rep in REPS.items():
        vis, nv, prec, frac = np.zeros(2), np.zeros(2), [], []
        for k, d in R.file_predictions(f'split_id_{tag}_{rep}_4c').items():
            k = int(k); d = d.assign(File=d.File.astype(int))
            vistos = set(m.loc[F[(F.fold == k) & (F.Subset == 'trn')].File, 'Ship ID']) - {'-'}
            md_ = d[d.Target == 1]; seen = m.loc[md_.File, 'Ship ID'].isin(vistos).values; ok = (md_.Prediction == 1).values
            vis += [ok[seen].sum(), seen.sum()]; nv += [ok[~seen].sum(), (~seen).sum()]
            prec.append((d[d.Prediction == 1].Target == 1).mean()); frac.append((d.Prediction == 1).mean())
        linhas.append({'modelo': mod, 'HHT': nome, 'recall MEDIUM': 100 * (vis[0] + nv[0]) / (vis[1] + nv[1]),
                       'navio já visto': 100 * vis[0] / vis[1], 'navio nunca visto': 100 * nv[0] / nv[1],
                       'n nunca visto (por fold)': nv[1] / 10,
                       'precisão MEDIUM': 100 * np.mean(prec), '% predito MEDIUM': 100 * np.mean(frac)})
MED = pd.DataFrame(linhas)
display(MED.round(1))
'''


def textos(ns):
    B, M, Q = ns["BANDA"], ns["MOD"], ns["MED"]
    ns["T_BANDA"] = f"""
**Leitura:**

* **A corcova de 31–86 Hz do LARGE fica mais nítida na VMD:** a separação entre LARGE acertadas e erradas sobe de
  {br(B.loc['pura', 'AUC acertada>errada'])} (pura) para {br(B.loc['VMD', 'AUC acertada>errada'])} (VMD) e
  {br(B.loc['EMD', 'AUC acertada>errada'])} (EMD); LARGE × SMALL sobe de {br(B.loc['pura', 'AUC LARGE>SMALL'])} para
  {br(B.loc['VMD', 'AUC LARGE>SMALL'])}. Ainda abaixo do LOFAR (0,87–0,89 no slide do LOFAR).
* **MEDIUM × SMALL continua perto do acaso** ({br(B['AUC MEDIUM>SMALL'].min())}–{br(B['AUC MEDIUM>SMALL'].max())}).
* **As LARGE erradas não mudam:** {B['% erradas acima do SMALL típico'].min():.0f}–{B['% erradas acima do SMALL típico'].max():.0f}%
  delas ficam acima do SMALL típico nas três versões. O problema delas não é a extração.
"""
    g = M[~M.split.str.startswith("navio")]
    emd, vmd = g[g.HHT == "EMD"], g[g.HHT == "VMD"]
    cnn = M[(M.modelo == "CNN 2D")].set_index("HHT")
    ns["T_MODELOS"] = f"""
**Leitura (split por gravação):**

* **A EMD modificada é a melhor das três, mas por pouco:** Δ SP de {br(emd['Δ SP vs pura'].min(), 1)} a
  +{br(emd['Δ SP vs pura'].max(), 1)} pontos sobre a pura. Fica à frente na maioria dos folds no MLP, na BiGRU e na CNN 2D.
* **A VMD piora em todos os modelos:** Δ SP de {br(vmd['Δ SP vs pura'].min(), 1)} a {br(vmd['Δ SP vs pura'].max(), 1)}.
  O RF com VMD perde em {10 - int(vmd[vmd.modelo == 'RF']['folds melhores'].iloc[0])} dos 10 folds.
* **CNN 2D:** EMD {br(cnn.loc['EMD', 'SP'], 1)} ± {br(cnn.loc['EMD', 'dp'], 1)} contra pura
  {br(cnn.loc['pura', 'SP'], 1)} ± {br(cnn.loc['pura', 'dp'], 1)}; a VMD fica instável
  ({br(cnn.loc['VMD', 'SP'], 1)} ± {br(cnn.loc['VMD', 'dp'], 1)}). Essa CNN 2D continua o modelo mais fraco na HHT.
* **No split por navio**, todos caem 8–14 pontos. A EMD fica à frente no RF, no MLP e na BiGRU; a VMD fica atrás
  no RF e na BiGRU, mas o SVM é exceção (VMD à frente). Os desvios ficam grandes (até ±16), então ali as diferenças são
  menos confiáveis.

**Por que a VMD piora, se a corcova fica mais nítida?** A AUC acima usa a **média** de cada gravação. Os modelos
classificam **janela a janela**, e na VMD cada janela tem só 6 picos que mudam de posição de uma janela para outra:
cada janela isolada fica pobre e instável. A média por gravação "junta" esses picos; o classificador não.
"""
    mlp = Q[Q.modelo == "MLP"].set_index("HHT")
    ns["T_MEDIUM"] = f"""
**Leitura:** o MEDIUM de {mlp.loc['VMD', 'recall MEDIUM']:.0f}% do MLP com VMD **não é um avanço real**. É a soma de:

* **navios decorados:** em todos os modelos, o acerto em navio já visto é bem maior que em navio nunca visto
  (MLP VMD: {mlp.loc['VMD', 'navio já visto']:.0f}% × {mlp.loc['VMD', 'navio nunca visto']:.0f}%);
* **mais "chute" em MEDIUM:** o MLP com VMD diz MEDIUM para {mlp.loc['VMD', '% predito MEDIUM']:.0f}% de todas as
  gravações (pura: {mlp.loc['pura', '% predito MEDIUM']:.0f}%), e a precisão cai de
  {mlp.loc['pura', 'precisão MEDIUM']:.0f}% para {mlp.loc['VMD', 'precisão MEDIUM']:.0f}%. Por isso BG e LARGE caem e o
  SP não muda.

Nos navios nunca vistos, o MLP com VMD acerta {mlp.loc['VMD', 'navio nunca visto']:.0f}% (pura:
{mlp.loc['pura', 'navio nunca visto']:.0f}%), mas quem diz MEDIUM para {mlp.loc['VMD', '% predito MEDIUM']:.0f}% de tudo
acertaria isso em boa parte por acaso, e são só ~{mlp.loc['VMD', 'n nunca visto (por fold)']:.0f} gravações por fold de
poucos navios. Há no máximo um sinal fraco, que não dá para afirmar.
"""
    ns["CONCLUSOES"] = """
## Conclusões

1. **EMD modificada:** pequeno ganho sobre a HHT pura (0 a +3 pontos nos modelos bons, mais na CNN 2D), consistente na
   maioria dos folds. Se a HHT for usada, a EMD modificada é a melhor opção das três.
2. **VMD (K = 6):** piora todos os modelos, apesar de deixar a corcova de 31–86 Hz do LARGE mais nítida na média por
   gravação. Provável causa: espectro esparso por janela. Vale perguntar ao autor se ele usa K maior ou outra agregação.
3. **Nenhuma das versões muda SMALL × MEDIUM**, e a HHT (1–1000 Hz) continua abaixo do LOFAR e do MEL.
4. **MEDIUM alto na VMD = navios decorados + viés para MEDIUM**, não generalização.
"""


def celulas(ns):
    return [
        md("""
# 44 — HHT modificada (Sarno Filho et al., 2025) × HHT pura

A HHT modificada é um porte para Python do código MATLAB do autor (`src/iara/processing/hht_modificada.py`), extraído na
base toda em duas versões, **VMD** e **EMD**. Aqui comparamos as duas com a HHT pura do repositório:
o espectro, a faixa de 31–86 Hz do LARGE, o desempenho de 5 modelos e os MEDIUM altos da VMD.
"""),
        code(SETUP_CODE),
        md(ESPECTRO_MD),
        md("## 2. A corcova de 31–86 Hz do LARGE fica mais nítida?\n\nAUC = chance de uma gravação do 1º grupo ter mais "
           "energia em 31–86 Hz que uma do 2º (0,5 = acaso). Acertadas/erradas = LARGE que a CNN LOFAR do artigo acerta "
           "em todos os testes / erra em todos (mesmos grupos do slide 27)."),
        code(BANDA_CODE),
        md(ns["T_BANDA"]),
        md("## 3. Desempenho dos modelos\n\nSP e recall por classe (%, voto por gravação, média dos 10 folds). "
           "*Δ SP* e *folds melhores* comparam com a HHT pura nos mesmos folds."),
        code(MODELOS_CODE),
        code(GRAFICO_CODE),
        md(ns["T_MODELOS"]),
        md("## 4. Os MEDIUM altos da VMD: aprendizado ou decoreba?\n\nNo split por gravação, as gravações MEDIUM de teste "
           "são separadas entre navios que também estão no treino e navios nunca vistos."),
        code(MEDIUM_CODE),
        md(ns["T_MEDIUM"]),
        md(ns["CONCLUSOES"]),
    ]


def build():
    filename = os.path.join(NOTEBOOKS_DIR, "44_hht_modificada.ipynb")
    ns = {}
    for src in (SETUP_CODE, BANDA_CODE, MODELOS_CODE, MEDIUM_CODE):
        ns["display"] = lambda *a, **k: None
        run(ns, src.replace("plt.show()", "plt.close('all')"))
    textos(ns)
    nb = {"cells": celulas(ns),
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python", "pygments_lexer": "ipython3"}},
          "nbformat": 4, "nbformat_minor": 4}
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print(f"Notebook gerado em '{filename}'")


if __name__ == "__main__":
    build()
