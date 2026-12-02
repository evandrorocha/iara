"""
Gera notebooks/50_uniqueship_hht.ipynb: HHT original e HHT modificada na UniqueShip, comparadas com o LOFAR nas
mesmas condições, e dois controles para entender por que a HHT acerta menos SMALL.

Passos:
  1. as entradas (LOFAR, HHT original, HHT modificada) e o desempenho no teste da UniqueShip
  2. controle da faixa: LOFAR cortado em 1 kHz (a faixa que a HHT vê)
  3. separação do SMALL independente do limiar: AUC dos votos SMALL, com peso igual por navio
  4. controle da normalização: HHT renormalizada pela energia (L2) e LOFAR normalizado pelo máximo
  5. espectros médios de 0 a 1 kHz (como cada representação mostra a corcova de 31–86 Hz)
  6. transferência para o IARA
  7. conclusões

Fontes (nenhum número digitado à mão):
  reports/uniqueship/hht_us_resumo.csv, hht_us_<entrada>_<modelo>_pred.parquet (scratch/uniqueship/treinar_hht_us.py)
  data/uniqueship_processed/hht_pura_us.pkl, hht_mod_emd_us.pkl (scratch/uniqueship/extrair_hht_us.py)
  data/uniqueship_processed/lofar_norml2_medio_passagem.pkl (scratch/uniqueship/assinatura_small.py)

Rodar no container iara-dev, na raiz:  python notebooks/src/generate_uniqueship_hht_notebook.py
Executar o notebook no container (nbclient), em -w /workspace/IARA/notebooks.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("MPLBACKEND", "Agg")
from generate_eda_lofar_notebook import br, md, code, run, pv  # noqa: E402

NOTEBOOKS_DIR = os.path.abspath(os.path.join(HERE, ".."))

SETUP_CODE = r'''
import os, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score
warnings.filterwarnings('ignore')
try:
    from IPython.display import display
except ImportError:
    display = print
ROOT = next(os.path.abspath(p) for p in ('.', '..') if os.path.exists(os.path.join(p, 'scratch', 'uniqueship')))
os.chdir(ROOT)
plt.rcParams.update({'font.size': 10, 'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False})
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 30)
CLS = ['SMALL', 'MEDIUM', 'LARGE', 'BACKGROUND']
RC = [f'R_{c}' for c in CLS]
OUT = 'reports/uniqueship'
MODELOS = {'mlp': 'MLP', 'bigru': 'BiGRU'}
ENT = {'lofar20': 'LOFAR (0–8 kHz, L2)', 'lofar20_1k': 'LOFAR até 1 kHz (L2)', 'lofar20_max': 'LOFAR (0–8 kHz, ÷ máximo)',
       'hht_pura': 'HHT original (÷ máximo)', 'hht_pura_l2': 'HHT original (L2)',
       'hht_mod': 'HHT modificada (÷ máximo)', 'hht_mod_l2': 'HHT modificada (L2)',
       'lofar20_1k_sg': 'LOFAR 31 Hz–1 kHz (L2)', 'hht_mod_sg': 'HHT modificada sem < 31 Hz (÷ máximo)',
       'hht_mod_l2_sg': 'HHT modificada sem < 31 Hz (L2)'}

def pareado(a, b):
    """a, b: SP (ou recall) por fold. Diferença média a − b, folds em que a > b, Wilcoxon pareado."""
    d = (a - b.reindex(a.index)).dropna()
    return {'Δ': d.mean(), 'folds a > b': f'{int((d > 0).sum())}/{len(d)}', 'p': wilcoxon(d).pvalue if d.abs().sum() else 1.0}
'''

DESEMPENHO_CODE = r'''
R = pd.read_csv(f'{OUT}/hht_us_resumo.csv')
R = R[R.entrada.isin(ENT) & R.modelo.isin(MODELOS)]
US = R[R.base == 'UniqueShip (teste)']
TAB = (US.groupby(['modelo', 'entrada'])[['SP'] + RC].mean()
       .join(US.groupby(['modelo', 'entrada']).SP.std().rename('SP dp'))
       .rename(columns=lambda c: c.replace('R_', 'recall ')))
TAB = TAB.reindex(pd.MultiIndex.from_product([list(MODELOS), list(ENT)])).dropna(how='all')
TAB.index = TAB.index.set_names(['modelo', 'entrada'])
TAB = TAB[['SP', 'SP dp'] + [f'recall {c}' for c in CLS]]
show = TAB.rename(index={**MODELOS, **ENT})
display(show.round(1))
N_PASS = US.groupby(['entrada', 'modelo']).size().max()

def por_fold(ent, mod, col='SP'):
    return US[(US.entrada == ent) & (US.modelo == mod)].set_index('fold')[col].sort_index()

PARES = [('hht_pura', 'lofar20'), ('hht_mod', 'lofar20'), ('hht_mod', 'hht_pura'), ('lofar20_1k', 'lofar20'),
         ('hht_mod', 'lofar20_1k'), ('hht_pura_l2', 'hht_pura'), ('hht_mod_l2', 'hht_mod'), ('lofar20_max', 'lofar20'),
         ('hht_mod_sg', 'hht_mod'), ('hht_mod_l2_sg', 'hht_mod_l2'), ('lofar20_1k_sg', 'lofar20_1k'),
         ('hht_mod_l2_sg', 'lofar20_1k_sg')]
PARES = [p for p in PARES if all(e in set(US.entrada) for e in p)]
linhas = []
for a, b in PARES:
    for mod in MODELOS:
        r = {'comparação': f'{ENT[a]} − {ENT[b]}', 'modelo': MODELOS[mod]}
        for col, nome in [('SP', 'SP'), ('R_SMALL', 'SMALL'), ('R_MEDIUM', 'MEDIUM')]:
            p = pareado(por_fold(a, mod, col), por_fold(b, mod, col))
            r.update({f'Δ {nome}': p['Δ'], f'folds a > b ({nome})': p['folds a > b'], f'p ({nome})': p['p']})
        linhas.append(r)
PAR = pd.DataFrame(linhas).set_index(['comparação', 'modelo'])
display(PAR.round(3))
'''

AUC_CODE = r'''
# Os votos de cada passagem (fração das janelas/sequências votando SMALL), média das 5 vezes em que a passagem caiu
# no teste. AUC com peso igual por navio: cada passagem pesa 1/(nº de passagens do seu navio).
P = pd.read_csv('data/uniqueship/piloto_passagens.csv', index_col='passagem')
NAVIO = pd.Series(np.where(P.MMSI == 0, 'bg_' + P.index.astype(str), P.MMSI.astype(str)), index=P.index)

def votos(ent, mod):
    v = pd.read_parquet(f'{OUT}/hht_us_{ent}_{mod}_pred.parquet')
    v = v[v.base == 'UniqueShip (teste)']
    v = v.assign(voto_sm=v.voto_SMALL + v.voto_MEDIUM)
    return v.groupby('id').agg(voto=('voto_SMALL', 'mean'), voto_sm=('voto_sm', 'mean'), real=('real', 'first'),
                               pred_small=('pred', lambda s: (s == 0).mean()))

def auc_navio(v, a, b, col='voto'):
    s = v[v.real.isin([a, b])]
    w = 1 / s.index.map(NAVIO).map(NAVIO.reindex(s.index).value_counts()).values
    return roc_auc_score(s.real == a, s[col], sample_weight=w)

linhas = []
for ent in ENT:
    for mod in MODELOS:
        if not os.path.exists(f'{OUT}/hht_us_{ent}_{mod}_pred.parquet'):
            continue
        v = votos(ent, mod)
        linhas.append({'entrada': ENT[ent], 'modelo': MODELOS[mod],
                       'AUC SMALL × LARGE': auc_navio(v, 0, 2), 'AUC SMALL × BACKGROUND': auc_navio(v, 0, 3),
                       'AUC SMALL × MEDIUM': auc_navio(v, 0, 1),
                       'AUC SMALL × LARGE (votos SMALL + MEDIUM)': auc_navio(v, 0, 2, 'voto_sm'),
                       'fração prevista SMALL (%)': 100 * v.pred_small.mean()})
AUC = pd.DataFrame(linhas).set_index(['entrada', 'modelo'])
display(AUC.round(2))

fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
ordem = [ENT[e] for e in ENT if ENT[e] in AUC.index.get_level_values(0)]
for ax, (col, xl) in zip(axs, [('recall SMALL', 'recall de SMALL (%)'), ('AUC SMALL × LARGE', 'AUC SMALL × LARGE (peso por navio)')]):
    for k, (mod, cor) in enumerate([('MLP', '#2a78d6'), ('BiGRU', '#d65a2a')]):
        y = np.arange(len(ordem)) + (k - 0.5) * 0.25
        if col.startswith('recall'):
            x = show.loc[mod].reindex(ordem)[col]
        else:
            x = AUC.xs(mod, level='modelo').reindex(ordem)[col]
        ax.scatter(x, y, color=cor, s=40, label=mod, zorder=3)
    ax.set_xlabel(xl); ax.grid(axis='x', color='#ddd', lw=0.6)
axs[0].set_yticks(range(len(ordem))); axs[0].set_yticklabels(ordem); axs[0].invert_yaxis()
axs[0].legend(frameon=False, loc='lower left')
plt.tight_layout(); plt.show()
'''

ESPECTRO_CODE = r'''
# Espectro médio de cada passagem (média das 20 janelas), mediana entre navios da mediana de cada navio, por classe.
# LOFAR: espectro médio NORM_L2 da passagem, cortado em 1 kHz e renormalizado (L2), para comparar só a forma.
FL = (np.arange(1024) + 1) * 7.8125
Lf = pd.read_pickle('data/uniqueship_processed/lofar_norml2_medio_passagem.pkl')
Lk = Lf.values[:, FL <= 1000]
Lk = pd.DataFrame(Lk / np.linalg.norm(Lk, axis=1, keepdims=True), index=Lf.index)
FH = np.linspace(1, 1000, 256)
def medio_hht(fp, l2):
    D = pd.read_pickle(fp)
    M = {}
    for p, W in D.items():
        if len(W):
            W = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-12) if l2 else W
            M[int(p)] = W.mean(0)
    return pd.DataFrame(M).T
REPS = {'LOFAR até 1 kHz (L2)': (Lk, FL[FL <= 1000]),
        'HHT original (÷ máximo)': (medio_hht('data/uniqueship_processed/hht_pura_us.pkl', False), FH),
        'HHT modificada (÷ máximo)': (medio_hht('data/uniqueship_processed/hht_mod_emd_us.pkl', False), FH)}
PP = P[P.completa & P.classe.isin(CLS)]

def curva(S, cl):
    ids = PP.index[PP.classe == cl].intersection(S.index)
    return S.loc[ids].groupby(NAVIO.reindex(ids).values).median().median().values

COR = {'SMALL': '#2a78d6', 'MEDIUM': '#e8a33d', 'LARGE': '#0b5e40', 'BACKGROUND': '#888888'}
fig, axs = plt.subplots(1, 3, figsize=(12, 3.4))
CONTR = {}
for ax, (nome, (S, f)) in zip(axs, REPS.items()):
    for cl in CLS:
        ax.plot(f, curva(S, cl), color=COR[cl], lw=1.4, label=cl)
    ax.axvspan(31, 86, color='#eee', zorder=0)
    ax.set_xscale('log'); ax.set_xlim(5, 1000); ax.set_title(nome, fontsize=10); ax.set_xlabel('Hz')
    # contraste da corcova: nível médio em 31–86 Hz dividido pelo de 100–1000 Hz
    c = {}
    for cl in CLS:
        y = curva(S, cl)
        c[cl] = y[(f >= 31) & (f <= 86)].mean() / y[(f >= 100) & (f <= 1000)].mean()
    CONTR[nome] = c
axs[0].set_ylabel('nível (forma, mediana entre navios)'); axs[0].legend(frameon=False, fontsize=8)
plt.tight_layout(); plt.show()
CONTR = pd.DataFrame(CONTR).T
CONTR['LARGE ÷ SMALL'] = CONTR.LARGE / CONTR.SMALL
print('Contraste da corcova (nível 31–86 Hz ÷ nível 100–1000 Hz), por classe:')
display(CONTR.round(2))

# Separação SMALL × LARGE por faixa (AUC com peso por navio do nível médio da faixa, forma da passagem)
BORDAS = [5, 31, 86, 200, 500, 1000]
def auc_faixas(S, f):
    ids = PP.index[PP.classe.isin(['SMALL', 'LARGE'])].intersection(S.index)
    w = 1 / NAVIO.reindex(ids).map(NAVIO.reindex(ids).value_counts()).values
    y = (PP.classe.reindex(ids) == 'LARGE').values
    return {f'{lo}–{hi} Hz': roc_auc_score(y, S.loc[ids].values[:, (f >= lo) & (f < hi)].mean(1), sample_weight=w)
            for lo, hi in zip(BORDAS[:-1], BORDAS[1:]) if ((f >= lo) & (f < hi)).any()}
AUCF = pd.DataFrame({n: auc_faixas(S, f) for n, (S, f) in REPS.items()}).T
print('AUC LARGE × SMALL do nível médio de cada faixa (> 0,5: LARGE mais alto):')
display(AUCF.round(2))

# Janela a janela (scratch/uniqueship/hht_janela_corcova.py): nível em 31–86 Hz e em 5–31 Hz ÷ nível em 100–1000 Hz,
# nas 20 janelas centrais das passagens SMALL e LARGE; AUC LARGE × SMALL com peso igual por navio; ICC = fração da
# variância que é entre passagens (perto de 1: as janelas de uma passagem concordam).
JAN = pd.read_csv(f'{OUT}/hht_janela_corcova.csv').set_index(['entrada', 'medida'])
display(JAN[['AUC janela', 'AUC média da passagem', 'ICC entre janelas']].round(2))
'''

LIMIAR_CODE = r'''
LIM_ENT = ['lofar20', 'lofar20_1k_sg', 'hht_mod', 'hht_mod_sg', 'hht_mod_l2_sg']
TS = np.linspace(0, 1, 41)

def pred_teste(ent, mod):
    v = pd.read_parquet(f'{OUT}/hht_us_{ent}_{mod}_pred.parquet')
    return v[v.base == 'UniqueShip (teste)'].copy()

def recalls(v, p):
    return np.array([[np.mean(p[(v.fold == k).values & (v.real == c).values] == c) for c in range(4)]
                     for k in sorted(v.fold.unique())]).mean(0) * 100

linhas, destino = [], []
for ent in LIM_ENT:
    for mod in MODELOS:
        v = pred_teste(ent, mod)
        sm = v.pred.isin([0, 1]).values
        r = (v.voto_SMALL / (v.voto_SMALL + v.voto_MEDIUM).replace(0, np.nan)).fillna(0.5).values
        for t in TS:
            p = v.pred.values.copy()
            p[sm] = np.where(r[sm] >= t, 0, 1)
            linhas.append({'entrada': ENT[ent], 'modelo': MODELOS[mod], 't': t,
                           **dict(zip(['SMALL', 'MEDIUM', 'LARGE', 'BACKGROUND'], recalls(v, p)))})
        s = v[v.real == 0]
        d = s.groupby('fold').pred.value_counts(normalize=True).unstack(fill_value=0).reindex(columns=range(4), fill_value=0).mean() * 100
        destino.append({'entrada': ENT[ent], 'modelo': MODELOS[mod], **dict(zip([f'→ {c}' for c in CLS], d.values))})
CUR = pd.DataFrame(linhas)
DEST = pd.DataFrame(destino).set_index(['entrada', 'modelo'])
print('Para onde vão as passagens SMALL (% por fold, média):')
display(DEST.round(1))

def small_em_medium(g, alvo):
    g = g.sort_values('MEDIUM')
    return np.interp(alvo, g.MEDIUM.values, g.SMALL.values)
ALVO_M = 30
LIM = (CUR.groupby(['entrada', 'modelo'])
       .apply(lambda g: pd.Series({'teto de SMALL (t = 0)': g.loc[g.t == 0, 'SMALL'].iloc[0],
                                   f'SMALL com MEDIUM = {ALVO_M}%': small_em_medium(g, ALVO_M)}))
       .reindex(pd.MultiIndex.from_product([[ENT[e] for e in LIM_ENT], list(MODELOS.values())])))
display(LIM.round(1))

COR_E = {ENT['lofar20']: '#0b5e40', ENT['lofar20_1k_sg']: '#1baf7a', ENT['hht_mod']: '#d65a2a',
         ENT['hht_mod_sg']: '#2a78d6', ENT['hht_mod_l2_sg']: '#7a4ad6'}
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, mod in zip(axs, MODELOS.values()):
    for e, g in CUR[CUR.modelo == mod].groupby('entrada', sort=False):
        ax.plot(g.MEDIUM, g.SMALL, color=COR_E[e], lw=1.6, label=e)
        o = g.loc[(g.t - 0.5).abs().idxmin()]
        ax.scatter(o.MEDIUM, o.SMALL, color=COR_E[e], s=18, zorder=3)
    ax.axvline(ALVO_M, color='#bbb', lw=0.8, ls='--')
    ax.set_title(mod, fontsize=10); ax.set_xlabel('recall de MEDIUM (%)'); ax.grid(color='#eee', lw=0.6)
axs[0].set_ylabel('recall de SMALL (%)'); axs[1].legend(frameon=False, fontsize=8)
plt.tight_layout(); plt.show()
'''

IARA_CODE = r'''
IA = R[R.base == 'IARA (todo)']
TI = (IA.groupby(['modelo', 'entrada'])[['SP'] + RC].mean().rename(columns=lambda c: c.replace('R_', 'recall '))
      .reindex(pd.MultiIndex.from_product([list(MODELOS), list(ENT)])).dropna(how='all'))
display(TI.rename(index={**MODELOS, **ENT}).round(1))
'''


def textos(ns):
    T, PAR, AUC, CONTR, AUCF, TI, JAN = ns["TAB"], ns["PAR"], ns["AUC"], ns["CONTR"], ns["AUCF"], ns["TI"], ns["JAN"]
    t = {}
    # tudo escrito depois de ver os números; os números vêm das tabelas
    def sp(m, e):
        return br(T.loc[(m, e), "SP"], 1)

    def rs(m, e):
        return br(T.loc[(m, e), "recall SMALL"], 0)

    def rm(m, e):
        return br(T.loc[(m, e), "recall MEDIUM"], 0)

    def par(a, b, m, col="SP"):
        return PAR.loc[(f"{ENT[a]} − {ENT[b]}", m)]

    ENT = ns["ENT"]

    def rg(v, nd=2):
        lo, hi = min(v), max(v)
        return br(lo, nd) if round(lo, nd) == round(hi, nd) else f"{br(lo, nd)}–{br(hi, nd)}"
    a_ml = AUC.loc[(ENT["lofar20"], slice(None)), "AUC SMALL × LARGE"]
    t["T_DES"] = (
        "**Leitura:**\n\n"
        f"* **A HHT tem SP maior que o LOFAR**, sobretudo a modificada (MLP {sp('mlp', 'hht_mod')} contra "
        f"{sp('mlp', 'lofar20')}; BiGRU {sp('bigru', 'hht_mod')} contra {sp('bigru', 'lofar20')}), mas **acerta muito menos "
        f"SMALL**: {rs('mlp', 'hht_mod')}% e {rs('bigru', 'hht_mod')}% contra {rs('mlp', 'lofar20')}% e "
        f"{rs('bigru', 'lofar20')}% no LOFAR. O SP sobe porque o MEDIUM passa de {rm('mlp', 'lofar20')}% para "
        f"{rm('mlp', 'hht_mod')}% (MLP), e o SP pune muito o recall mais baixo.\n"
        f"* **A HHT modificada é melhor que a original** em SP (Δ {br(par('hht_mod', 'hht_pura', 'MLP')['Δ SP'], 1)} MLP, "
        f"{br(par('hht_mod', 'hht_pura', 'BiGRU')['Δ SP'], 1)} BiGRU) e em SMALL (Δ "
        f"{br(par('hht_mod', 'hht_pura', 'MLP')['Δ SMALL'], 1)} e {br(par('hht_mod', 'hht_pura', 'BiGRU')['Δ SMALL'], 1)}).\n"
        f"* **A faixa não explica a perda de SMALL:** o LOFAR cortado em 1 kHz perde só "
        f"{br(-par('lofar20_1k', 'lofar20', 'MLP')['Δ SMALL'], 1)} (MLP) e {br(-par('lofar20_1k', 'lofar20', 'BiGRU')['Δ SMALL'], 1)} "
        f"(BiGRU) pontos de SMALL. Na mesma faixa, a HHT modificada fica {br(-par('hht_mod', 'lofar20_1k', 'MLP')['Δ SMALL'], 1)} e "
        f"{br(-par('hht_mod', 'lofar20_1k', 'BiGRU')['Δ SMALL'], 1)} pontos abaixo do LOFAR até 1 kHz "
        f"(folds com HHT acima: {par('hht_mod', 'lofar20_1k', 'MLP')['folds a > b (SMALL)']} e "
        f"{par('hht_mod', 'lofar20_1k', 'BiGRU')['folds a > b (SMALL)']}).")
    hm = AUC.loc[(ENT["hht_mod"], slice(None)), "AUC SMALL × LARGE"]
    hp = AUC.loc[(ENT["hht_pura"], slice(None)), "AUC SMALL × LARGE"]
    l1 = AUC.loc[(ENT["lofar20_1k"], slice(None)), "AUC SMALL × LARGE"]
    smm = AUC["AUC SMALL × MEDIUM"]
    fr_l = AUC.loc[(ENT["lofar20"], slice(None)), "fração prevista SMALL (%)"]
    fr_h = AUC.loc[([ENT["hht_pura"], ENT["hht_mod"]], slice(None)), "fração prevista SMALL (%)"]
    t["T_AUC"] = (
        "**Leitura:** a AUC não depende do limiar de decisão. Se a HHT só \"chamasse menos\" de SMALL, a AUC ficaria "
        "igual à do LOFAR e só o recall cairia.\n\n"
        f"* **SMALL × LARGE:** LOFAR {rg(a_ml)}, LOFAR até 1 kHz {rg(l1)}, "
        f"HHT modificada {rg(hm)}, HHT original {rg(hp)}. "
        "A HHT **separa** pior o SMALL do LARGE, não é só um viés de decisão.\n"
        f"* Somar os votos MEDIUM aos votos SMALL (para não punir o modelo que manda um SMALL para MEDIUM) quase não muda "
        f"isso: HHT modificada {br(AUC.loc[(ENT['hht_mod'], slice(None)), 'AUC SMALL × LARGE (votos SMALL + MEDIUM)'].min(), 2)}–"
        f"{br(AUC.loc[(ENT['hht_mod'], slice(None)), 'AUC SMALL × LARGE (votos SMALL + MEDIUM)'].max(), 2)}, LOFAR "
        f"{br(AUC.loc[(ENT['lofar20'], slice(None)), 'AUC SMALL × LARGE (votos SMALL + MEDIUM)'].min(), 2)}–"
        f"{br(AUC.loc[(ENT['lofar20'], slice(None)), 'AUC SMALL × LARGE (votos SMALL + MEDIUM)'].max(), 2)}.\n"
        f"* Ela também **chama menos** de SMALL: {br(fr_h.min(), 0)}–{br(fr_h.max(), 0)}% das passagens de teste previstas "
        f"SMALL, contra {br(fr_l.min(), 0)}–{br(fr_l.max(), 0)}% no LOFAR.\n"
        f"* **SMALL × MEDIUM** fica perto do acaso em todas as entradas (AUC {br(smm.min(), 2)}–{br(smm.max(), 2)}), como nos "
        "notebooks anteriores.")
    t["T_NORM"] = ns["T_NORM"]
    lg, sg = CONTR.loc["LOFAR até 1 kHz (L2)"], CONTR.loc["HHT modificada (÷ máximo)"]
    jw = JAN.xs("31–86 Hz", level="medida")
    jb = JAN.xs("5–31 Hz", level="medida")
    t["T_ESP"] = (
        "**Leitura:**\n\n"
        f"* **A corcova aparece nas três representações.** O nível em 31–86 Hz ÷ o de 100–1000 Hz, LARGE ÷ SMALL, é "
        f"{br(lg['LARGE ÷ SMALL'], 1)} no LOFAR, {br(sg['LARGE ÷ SMALL'], 1)} na HHT modificada e "
        f"{br(CONTR.loc['HHT original (÷ máximo)', 'LARGE ÷ SMALL'], 1)} na original. Os números absolutos não se comparam "
        "entre representações (a HHT soma amplitude ou energia dos modos, o LOFAR é potência), mas em todas o LARGE "
        "fica bem acima do SMALL.\n"
        f"* **Janela a janela, a corcova separa LARGE × SMALL tão bem na HHT quanto no LOFAR:** AUC "
        f"{br(jw.loc['LOFAR até 1 kHz (L2)', 'AUC janela'], 2)} no LOFAR, {br(jw.loc['HHT modificada', 'AUC janela'], 2)} na "
        f"HHT modificada e {br(jw.loc['HHT original', 'AUC janela'], 2)} na original. As janelas de uma passagem concordam "
        f"entre si de modo parecido (ICC {br(jw['ICC entre janelas'].min(), 2)}–{br(jw['ICC entre janelas'].max(), 2)}): a "
        "HHT não é mais ruidosa que o LOFAR nessa medida.\n"
        f"* **Diferença no grave (5–31 Hz):** no LOFAR, o SMALL tem relativamente mais energia ali (AUC LARGE × SMALL "
        f"{br(jb.loc['LOFAR até 1 kHz (L2)', 'AUC janela'], 2)}); na HHT, é o LARGE (AUC "
        f"{br(jb.loc['HHT modificada', 'AUC janela'], 2)} na modificada). A HHT parece espalhar a energia da corcova para "
        "frequências mais baixas (os modos lentos da EMD em janelas de 2,56 s).\n"
        "* **Consequência:** uma única medida simples da HHT modificada separa LARGE × SMALL melhor "
        f"(AUC {br(jw.loc['HHT modificada', 'AUC janela'], 2)} por janela) que os votos dos modelos treinados nela "
        f"(AUC {rg(hm)}, seção 2). A informação está na HHT; o que piora é como os modelos de 4 classes a "
        "usam. Leitura cautelosa: é uma medida, não um modelo, e não diz por que os modelos a usam mal.")
    hi = TI.loc[("mlp", "hht_mod"), "SP"], TI.loc[("mlp", "lofar20"), "SP"]
    t["T_IARA"] = (
        f"**Leitura:** a transferência da UniqueShip para o IARA continua ruim para todas as entradas (SP de "
        f"{br(TI.SP.min(), 1)} a {br(TI.SP.max(), 1)}; HHT modificada com MLP {br(hi[0], 1)}, LOFAR {br(hi[1], 1)}). "
        "A HHT não resolve a diferença entre as bases.")
    ns.update(t)


def norm_e_conclusoes(ns):
    T, PAR, AUC, ENT, JAN = ns["TAB"], ns["PAR"], ns["AUC"], ns["ENT"], ns["JAN"]

    def p(a, b, m):
        return PAR.loc[(f"{ENT[a]} − {ENT[b]}", m)]

    def a(e, m):
        return AUC.loc[(ENT[e], m), "AUC SMALL × LARGE"]

    def rs(m, e):
        return T.loc[(m, e), "recall SMALL"]

    def faixa(vals, nd=1):
        lo, hi = min(vals), max(vals)
        return br(lo, nd) if round(lo, nd) == round(hi, nd) else f"{br(lo, nd)} a {br(hi, nd)}"

    l2 = [p(e, b, m)["Δ SMALL"] for e, b in [("hht_mod_l2", "hht_mod"), ("hht_pura_l2", "hht_pura")] for m in ("MLP", "BiGRU")]
    mx = [p("lofar20_max", "lofar20", m)["Δ SMALL"] for m in ("MLP", "BiGRU")]
    gap = [rs(m, "lofar20_1k") - rs(m, "hht_mod_l2") for m in ("mlp", "bigru")]
    ns["T_NORM"] = (
        "Os números estão nas tabelas da seção 1 (linhas \"L2\" e \"÷ máximo\") e da seção 2.\n\n"
        "**Leitura:**\n\n"
        f"* **A normalização pesa, mas pouco.** Trocar o máximo pela L2 na HHT muda o recall de SMALL em "
        f"{faixa(l2)} pontos (HHT modificada: {br(p('hht_mod_l2', 'hht_mod', 'MLP')['Δ SMALL'], 1)} na MLP, "
        f"{br(p('hht_mod_l2', 'hht_mod', 'BiGRU')['Δ SMALL'], 1)} no BiGRU, folds acima "
        f"{p('hht_mod_l2', 'hht_mod', 'MLP')['folds a > b (SMALL)']} e {p('hht_mod_l2', 'hht_mod', 'BiGRU')['folds a > b (SMALL)']}), "
        f"à custa do MEDIUM, com SP parecido. A AUC SMALL × LARGE sobe pouco (HHT modificada {br(a('hht_mod', 'MLP'), 2)} → "
        f"{br(a('hht_mod_l2', 'MLP'), 2)} na MLP, {br(a('hht_mod', 'BiGRU'), 2)} → {br(a('hht_mod_l2', 'BiGRU'), 2)} no BiGRU).\n"
        f"* **No sentido contrário, o LOFAR ÷ máximo perde SMALL** ({br(-mx[0], 1)} pontos na MLP, {br(-mx[1], 1)} no BiGRU; "
        f"0/10 folds acima) e a AUC SMALL × LARGE cai para {faixa([a('lofar20_max', m) for m in ('MLP', 'BiGRU')], 2)}. "
        "Dividir pelo máximo atrapalha o SMALL nas duas representações.\n"
        f"* **Mas a maior parte da diferença continua:** mesmo com L2, a HHT modificada fica {faixa(gap, 0)} pontos de SMALL "
        f"abaixo do LOFAR até 1 kHz, e a AUC SMALL × LARGE ({faixa([a('hht_mod_l2', m) for m in ('MLP', 'BiGRU')], 2)}) "
        f"segue abaixo da do LOFAR ({faixa([a('lofar20_1k', m) for m in ('MLP', 'BiGRU')], 2)}).")
    M2 = ("MLP", "BiGRU")
    m2 = ("mlp", "bigru")

    def rb(m, e):
        return T.loc[(m, e), "recall BACKGROUND"]

    def fr(e):
        return [AUC.loc[(ENT[e], m), "fração prevista SMALL (%)"] for m in M2]
    sg = [p(e, b, m) for e, b in [("hht_mod_sg", "hht_mod"), ("hht_mod_l2_sg", "hht_mod_l2")] for m in M2]
    ns["T_GRAVE"] = (
        "**Leitura:**\n\n"
        f"* **Sem o grave, a HHT separa SMALL × LARGE quase como o LOFAR:** AUC "
        f"{faixa([a('hht_mod', m) for m in M2] + [a('hht_mod_l2', m) for m in M2], 2)} com o grave, "
        f"{faixa([a('hht_mod_sg', m) for m in M2] + [a('hht_mod_l2_sg', m) for m in M2], 2)} sem ele, contra "
        f"{faixa([a('lofar20_1k_sg', m) for m in M2], 2)} no LOFAR de 31 Hz a 1 kHz. A maior parte da perda de "
        "separação da HHT vinha das faixas abaixo de 31 Hz.\n"
        f"* **No LOFAR, tirar o grave quase não muda o SMALL** ({faixa([-p('lofar20_1k_sg', 'lofar20_1k', m)['Δ SMALL'] for m in M2])} "
        "pontos a menos), como a hipótese previa.\n"
        f"* **O recall de SMALL da HHT sobe menos do que a AUC:** {faixa([s['Δ SMALL'] for s in sg])} pontos (só o BiGRU sobe "
        f"em 10/10 folds), e fica em {faixa([rs(m, e) for m in m2 for e in ('hht_mod_sg', 'hht_mod_l2_sg')], 0)}%, contra "
        f"{faixa([rs(m, 'lofar20_1k_sg') for m in m2], 0)}% no LOFAR sem o grave. A HHT ainda chama "
        f"menos de SMALL ({faixa(fr('hht_mod_sg') + fr('hht_mod_l2_sg'), 0)}% das passagens, contra "
        f"{faixa(fr('lofar20_1k_sg'), 0)}%). A seção 3c testa se isso é só o limiar entre SMALL e MEDIUM.\n"
        f"* **O grave da HHT serve ao BACKGROUND:** sem ele, o recall de BACKGROUND cai de "
        f"{faixa([rb(m, 'hht_mod') for m in m2], 0)}% para {faixa([rb(m, 'hht_mod_sg') for m in m2], 0)}%, e o SP cai "
        f"{faixa([-s['Δ SP'] for s in sg])} pontos (0/10 folds acima). Tirar o grave troca o SMALL pelo BACKGROUND, não "
        "melhora o sistema.")
    LIM, DEST = ns["LIM"], ns["DEST"]
    hs = [ENT["hht_mod_sg"], ENT["hht_mod_l2_sg"]]
    teto = LIM["teto de SMALL (t = 0)"]
    smm = LIM[f"SMALL com MEDIUM = {ns['ALVO_M']}%"]
    ns["TETO_HHT"] = [teto.loc[(e, m)] for e in hs for m in M2]
    ns["TETO_LOF"] = [teto.loc[(ENT["lofar20_1k_sg"], m)] for m in M2]
    ns["BG_HHT"] = [DEST.loc[(e, m), "→ BACKGROUND"] for e in hs for m in M2]
    ns["BG_LOF"] = [DEST.loc[(ENT["lofar20_1k_sg"], m), "→ BACKGROUND"] for m in M2]
    mm_h = [DEST.loc[(e, m), "→ MEDIUM"] for e in hs for m in M2]
    mm_l = [DEST.loc[(ENT["lofar20_1k_sg"], m), "→ MEDIUM"] for m in M2]
    ns["T_LIM"] = (
        "Na figura, o ponto de cada curva é t = 0,5, perto da decisão original do modelo.\n\n"
        "**Leitura:** a resposta é não; a diferença não é só limiar. Isto corrige o que a seção 3b sugeria.\n\n"
        f"* **Teto:** mesmo com t = 0 (tudo o que fica entre SMALL e MEDIUM vira SMALL), a HHT sem o grave chega a "
        f"{faixa(ns['TETO_HHT'], 0)}% de SMALL; o LOFAR sem o grave, a {faixa(ns['TETO_LOF'], 0)}%. O que falta vai para "
        f"BACKGROUND: a HHT sem o grave manda {faixa(ns['BG_HHT'], 0)}% das passagens SMALL para o fundo, o LOFAR "
        f"{faixa(ns['BG_LOF'], 0)}%.\n"
        f"* **Mesmo recall de MEDIUM:** com MEDIUM em {ns['ALVO_M']}%, a HHT sem o grave acerta "
        f"{faixa([smm.loc[(e, m)] for e in hs for m in M2], 0)}% de SMALL, contra "
        f"{faixa([smm.loc[(ENT['lofar20_1k_sg'], m)] for m in M2], 0)}% no LOFAR sem o grave. As curvas da HHT ficam abaixo "
        "das do LOFAR em toda a faixa. Parte disso vem do teto mais baixo (SMALL perdido para o fundo); a AUC "
        "SMALL × MEDIUM, que não depende de limiar, fica perto do acaso em todas as entradas.\n"
        f"* Na decisão original, a HHT sem o grave manda {faixa(mm_h, 0)}% das passagens SMALL para MEDIUM (LOFAR "
        f"{faixa(mm_l, 0)}%).\n"
        "* Ou seja: sem o grave, a HHT separa bem o SMALL do LARGE (seção 3b), mas separa pior o SMALL do BACKGROUND e decide "
        "mais vezes MEDIUM. Lembrete: a AUC SMALL × BACKGROUND já era menor que a do LOFAR inteiro em todas as versões da HHT "
        "(seção 2).")
    jw = JAN.xs("31–86 Hz", level="medida")
    ns["CONCL"] = (
        "## Conclusões\n\n"
        f"* **Na UniqueShip, a HHT tem SP maior que o LOFAR, mas acerta muito menos SMALL.** HHT modificada: SP "
        f"{br(T.loc[('mlp', 'hht_mod'), 'SP'], 1)} (MLP) e {br(T.loc[('bigru', 'hht_mod'), 'SP'], 1)} (BiGRU), SMALL "
        f"{br(rs('mlp', 'hht_mod'), 0)}% e {br(rs('bigru', 'hht_mod'), 0)}%; LOFAR: SMALL {br(rs('mlp', 'lofar20'), 0)}% e "
        f"{br(rs('bigru', 'lofar20'), 0)}%. O ganho de SP vem do MEDIUM e do BACKGROUND, e o SMALL × MEDIUM continua no acaso "
        "em todas as entradas.\n"
        "* **A HHT modificada é melhor que a original** em SP e em SMALL, como no IARA.\n"
        "* **A perda de SMALL não vem da faixa até 1 kHz** (o LOFAR até 1 kHz mantém o SMALL) **e só em pequena parte da "
        "normalização pelo máximo** (L2 recupera alguns pontos; o LOFAR ÷ máximo perde alguns).\n"
        f"* **A informação da corcova está na HHT:** janela a janela, o nível em 31–86 Hz separa LARGE × SMALL com AUC "
        f"{br(jw.loc['HHT modificada', 'AUC janela'], 2)} na HHT modificada, contra {br(jw.loc['LOFAR até 1 kHz (L2)', 'AUC janela'], 2)} "
        "no LOFAR. O que separava pior eram os modelos treinados na HHT inteira.\n"
        f"* **O grave abaixo de 31 Hz explica a maior parte da perda de separação:** sem ele, a AUC SMALL × LARGE da HHT "
        f"modificada sobe para {faixa([a('hht_mod_sg', m) for m in M2] + [a('hht_mod_l2_sg', m) for m in M2], 2)}, perto do "
        "LOFAR. Mas o recall de SMALL continua bem menor, e o BACKGROUND, que usava o grave, piora. Nenhuma das versões "
        "testadas ganha nas duas coisas.\n"
        f"* **Não é só limiar** (seção 3c): mesmo mandando para SMALL tudo o que a HHT sem o grave decide entre SMALL e "
        f"MEDIUM, ela chega a {faixa(ns['TETO_HHT'], 0)}% de SMALL, contra {faixa(ns['TETO_LOF'], 0)}% no LOFAR sem o grave, porque "
        f"manda {faixa(ns['BG_HHT'], 0)}% das passagens SMALL para BACKGROUND (LOFAR: {faixa(ns['BG_LOF'], 0)}%). E, com o "
        f"mesmo recall de MEDIUM, a HHT acerta menos SMALL. O que mais falta à HHT é separar o SMALL do fundo; além disso, ela decide mais vezes MEDIUM.\n"
        "* **Para a pista positiva do SMALL, nada novo:** a HHT também não separa SMALL de MEDIUM, e o que ela mostra "
        "do SMALL nesta análise é, de novo, a falta da corcova do navio grande.\n"
        "* **A transferência UniqueShip → IARA segue ruim** com qualquer entrada.\n"
        "* Limitações: só as 20 janelas do meio de cada passagem; um único conjunto de hiperparâmetros (o do LOFAR no "
        "IARA), sem ajuste para a HHT; a HHT só vê até 1 kHz.")


def celulas(ns):
    return [
        md("# UniqueShip: HHT original e HHT modificada contra o LOFAR\n\n"
           "No IARA, a HHT modificada (porte do código do autor, EMD) chegou perto do LOFAR. Aqui, a mesma comparação na "
           "UniqueShip, com atenção ao SMALL, que o LOFAR acerta bem nessa base.\n\n"
           "**Cadeia da HHT** (igual à do IARA): decimação para 2 kHz, sinal z-normalizado, janelas de 2,56 s a cada "
           "5,12 s, espectro marginal de Hilbert em 256 faixas de 1 a 1000 Hz, cada janela dividida pelo seu máximo. "
           "Original: EMD do PyEMD, soma da energia. Modificada: `src/iara/processing/hht_modificada.py` (EMD, "
           "frequência instantânea suavizada, soma da amplitude).\n\n"
           "**Comparação justa:** as mesmas 20 janelas do meio de cada passagem para todas as entradas, os mesmos "
           "modelos (MLP e BiGRU de `avaliar_lofar_iara.py`) e os mesmos 10 folds com split por navio. Recalls em %; "
           "comparação pareada por fold (Wilcoxon).\n\n"
           "Scripts: `scratch/uniqueship/extrair_hht_us.py`, `scratch/uniqueship/treinar_hht_us.py`. "
           "Gerador: `notebooks/src/generate_uniqueship_hht_notebook.py`."),
        code(SETUP_CODE),
        md("## 1. Desempenho no teste da UniqueShip\n\n"
           "Além do LOFAR inteiro e das duas HHT, três controles:\n\n"
           "* **LOFAR até 1 kHz:** só as faixas que a HHT vê (renormalizado pela energia, L2). Testa se a perda é da faixa.\n"
           "* **HHT com L2:** cada janela da HHT dividida pela energia total em vez do máximo, como o LOFAR. Testa se a "
           "perda é da normalização.\n"
           "* **LOFAR ÷ máximo:** o contrário, o LOFAR com a normalização da HHT.\n\n"
           "A segunda tabela compara pares por fold (Δ = primeira − segunda)."),
        code(DESEMPENHO_CODE),
        md(ns["T_DES"]),
        md("## 2. A HHT separa pior o SMALL ou só decide diferente?\n\n"
           "O recall depende do limiar de decisão do modelo. A AUC dos votos SMALL não depende: mede se as passagens "
           "SMALL recebem mais voto SMALL que as das outras classes. Peso igual por navio, para que navios com muitas "
           "passagens não dominem."),
        code(AUC_CODE),
        md(ns["T_AUC"]),
        md("## 3. A normalização explica?\n\n"
           "A HHT divide cada janela pelo seu máximo; o LOFAR, pela energia total (L2). Com o máximo, uma única linha "
           "forte define a escala da janela. Se for isso, a HHT com L2 deveria recuperar SMALL e o LOFAR ÷ máximo deveria "
           "perder."),
        md(ns["T_NORM"]),
        md("## 3b. O grave (abaixo de 31 Hz) explica?\n\n"
           "Na seção 4, a HHT inverte o padrão do LOFAR em 5–31 Hz: lá, o LARGE tem mais energia relativa que o SMALL. "
           "Hipótese: esse grave da HHT atrapalha os modelos. Teste: as mesmas entradas sem as faixas abaixo de 31 Hz "
           "(HHT: 8 das 256 faixas; LOFAR: 3 das 128), renormalizadas do mesmo jeito. Se a hipótese valer, a HHT sem o "
           "grave deveria recuperar SMALL e o LOFAR sem o grave quase não mudar. Números nas tabelas das seções 1 e 2."),
        md(ns["T_GRAVE"]),
        md("## 3c. É só o limiar entre SMALL e MEDIUM?\n\n"
           "Teste sem novo treino, com os votos já salvos. Nas passagens que o modelo põe em SMALL ou MEDIUM, a classe "
           "passa a ser SMALL quando a fração de votos SMALL ÷ (SMALL + MEDIUM) é pelo menos t; as previsões LARGE e "
           "BACKGROUND ficam como estão. Variando t de 0 (tudo vai para SMALL) a 1, sai a curva de troca entre o recall "
           "de SMALL e o de MEDIUM. Se a diferença entre HHT e LOFAR fosse só limiar, as curvas se sobreporiam. É uma "
           "análise descritiva: t é varrido no próprio teste, então nenhum ponto da curva é um resultado de desempenho. "
           "Também: para onde vão as passagens SMALL (média dos 10 folds)."),
        code(LIMIAR_CODE),
        md(ns["T_LIM"]),
        md("## 4. Como cada representação mostra a corcova de 31–86 Hz\n\n"
           "No notebook 47, o LOFAR separa SMALL de LARGE sobretudo pela corcova de 31–86 Hz (o LARGE tem, o SMALL não). "
           "Espectro médio de cada classe de 5 Hz a 1 kHz (faixa cinza: 31–86 Hz)."),
        code(ESPECTRO_CODE),
        md(ns["T_ESP"]),
        md("## 5. Transferência para o IARA\n\n"
           "Os mesmos modelos treinados na UniqueShip, testados em todas as gravações do IARA (todas as janelas)."),
        code(IARA_CODE),
        md(ns["T_IARA"]),
        md(ns["CONCL"]),
    ]


def build():
    filename = os.path.join(NOTEBOOKS_DIR, "50_uniqueship_hht.ipynb")
    ns = {}
    for src in (SETUP_CODE, DESEMPENHO_CODE, AUC_CODE, LIMIAR_CODE, ESPECTRO_CODE, IARA_CODE):
        ns["display"] = lambda *a, **k: None
        ns["print"] = lambda *a, **k: None
        run(ns, src.replace("plt.show()", "plt.close('all')"))
    norm_e_conclusoes(ns)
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
