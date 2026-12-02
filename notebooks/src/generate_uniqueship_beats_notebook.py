"""
Gera notebooks/49_uniqueship_misto_beats_16k.ipynb: três tentativas de tirar proveito da UniqueShip e de achar uma
pista positiva do SMALL.

Passos:
  1. treino misto (LOFAR, MLP e BiGRU): treino IARA + UniqueShip, teste só no IARA; comparação pareada por fold com o
     treino só no IARA
  2. BEATs congelado + sonda linear: comparação com o LOFAR (MLP) nas cinco combinações treino -> teste
  3. espectro de 0 a 16 kHz da UniqueShip: as bandas acima de 8 kHz separam o SMALL?
  4. conclusões

Fontes (nenhum número digitado à mão):
  reports/uniqueship/treino_misto_resumo.csv          (scratch/uniqueship/treino_misto.py)
  reports/uniqueship/lofar_iara_resumo.csv            (scratch/uniqueship/avaliar_lofar_iara.py)
  reports/uniqueship/treino_us_resumo.csv             (scratch/uniqueship/treinar_uniqueship.py)
  reports/uniqueship/beats_resumo.csv, beats_<exp>_pred.parquet (scratch/uniqueship/extrair_beats.py, avaliar_beats.py)
  data/uniqueship_processed/psd16k_medio_passagem.pkl (scratch/uniqueship/extrair_psd16k.py)
  data/uniqueship_processed/lofar_norml2_medio_passagem.pkl (corcova; scratch/uniqueship/assinatura_small.py)

Rodar no container iara-dev, na raiz:  python notebooks/src/generate_uniqueship_beats_notebook.py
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
import os, sys, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold
warnings.filterwarnings('ignore')
try:
    from IPython.display import display
except ImportError:
    display = print
ROOT = next(os.path.abspath(p) for p in ('.', '..') if os.path.exists(os.path.join(p, 'scratch', 'uniqueship')))
os.chdir(ROOT); sys.path.insert(0, os.path.join(ROOT, 'scratch'))
from eval_ship_split_5x2cv import metadata
plt.rcParams.update({'font.size': 10, 'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False})
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 30)
CLS = ['SMALL', 'MEDIUM', 'LARGE', 'BACKGROUND']
RC = [f'R_{c}' for c in CLS]
br = lambda x, nd=1: f'{x:.{nd}f}'.replace('.', ',')
OUT = 'reports/uniqueship'

def pareado(novo, ref):
    """SP por fold (Series indexada por fold): diferença média, folds em que o novo é melhor, Wilcoxon pareado."""
    d = (novo - ref.reindex(novo.index)).dropna()
    return {'Δ SP': d.mean(), 'folds melhores': int((d > 0).sum()), 'folds': len(d), 'p (Wilcoxon)': wilcoxon(d).pvalue}
'''

MISTO_CODE = r'''
# Referência: só IARA, espectro inteiro (mesmos 10 folds do split por navio)
REF = pd.read_csv(f'{OUT}/lofar_iara_resumo.csv')
REF = REF[REF.base == 'IARA (teste)'].assign(config='só IARA (referência)')
MI = pd.read_csv(f'{OUT}/treino_misto_resumo.csv')
NOMES = {'só IARA (referência)': 'só IARA (referência)', 'iara_sem_grave': 'só IARA, sem < 31 Hz',
         'misto': '1: IARA + UniqueShip', 'misto_sem_grave': '2a: misto, sem < 31 Hz',
         'misto_norm_fundo': '2b: misto, ÷ fundo de cada base', 'misto_large': '3: IARA + só LARGE da UniqueShip'}
ALL = pd.concat([REF[MI.columns.intersection(REF.columns)], MI], ignore_index=True)
ALL['config'] = ALL.config.map(NOMES)
linhas = []
for (m, c), g in ALL.groupby(['modelo', 'config']):
    if m not in ('mlp', 'bigru'):
        continue
    r = {'modelo': m.upper().replace('BIGRU', 'BiGRU'), 'configuração': c, 'SP': g.SP.mean(), 'SP dp': g.SP.std(),
         **g[RC].mean().rename(lambda s: s[2:]).to_dict()}
    if not c.startswith('só IARA (ref'):
        ref = ALL[(ALL.modelo == m) & (ALL.config == NOMES['só IARA (referência)'])].set_index('fold').SP
        r.update(pareado(g.set_index('fold').SP, ref))
    linhas.append(r)
MIX = pd.DataFrame(linhas).set_index(['modelo', 'configuração']).reindex(list(NOMES.values()), level=1)
display(MIX.round(3))
N_US = int(MI[MI.config == 'misto'].n_us_passagens.iloc[0])

fig, ax = plt.subplots(figsize=(7.5, 3.4))
cfgs = [c for c in NOMES.values() if not c.startswith('só IARA (ref')]
for k, (m, cor) in enumerate([('MLP', '#2a78d6'), ('BiGRU', '#d65a2a')]):
    d = MIX.loc[m].reindex(cfgs)
    y = np.arange(len(cfgs)) + (k - 0.5) * 0.25
    ax.scatter(d['Δ SP'], y, color=cor, s=40, label=m, zorder=3)
    for yi, (dv, p) in zip(y, zip(d['Δ SP'], d['p (Wilcoxon)'])):
        ax.text(dv + (0.3 if dv >= 0 else -0.3), yi, f'p={br(p, 3)}', va='center', ha='left' if dv >= 0 else 'right',
                fontsize=7, color='#444')
ax.axvline(0, color='k', lw=0.8)
ax.set_yticks(range(len(cfgs))); ax.set_yticklabels(cfgs); ax.invert_yaxis()
ax.set_xlabel('Δ SP no IARA (configuração − só IARA), média de 10 folds'); ax.legend(frameon=False)
ax.grid(axis='x', color='#ddd', lw=0.6); ax.set_xlim(-14, 6)
plt.tight_layout(); plt.show()
'''

BEATS_CODE = r'''
B = pd.read_csv(f'{OUT}/beats_resumo.csv')
U = pd.read_csv(f'{OUT}/treino_us_resumo.csv'); U = U[(U.split == 'navio') & (U.modelo == 'mlp')]
I = pd.read_csv(f'{OUT}/lofar_iara_resumo.csv'); I = I[I.modelo == 'mlp']
M = MI[(MI.config == 'misto') & (MI.modelo == 'mlp')]
EXPS = {'us_us': ('UniqueShip', 'UniqueShip', U[U.base == 'UniqueShip (teste)']),
        'iara_iara': ('IARA', 'IARA', I[I.base == 'IARA (teste)']),
        'us_iara': ('UniqueShip', 'IARA (todo)', U[U.base == 'IARA (todo)']),
        'iara_us': ('IARA', 'UniqueShip (toda)', I[I.base == 'UniqueShip']),
        'misto': ('IARA + UniqueShip', 'IARA', M)}
linhas = []
for e, (tr, te, lo) in EXPS.items():
    b = B[B.exp == e]
    linhas.append({'treino': tr, 'teste': te, 'SP BEATs': b.SP.mean(), 'SP BEATs dp': b.SP.std(),
                   'SP LOFAR (MLP)': lo.SP.mean(), 'folds BEATs SP = 0': int((b.SP == 0).sum()),
                   **pareado(b.set_index('fold').SP, lo.set_index('fold').SP),
                   **{f'BEATs {c}': b[f'R_{c}'].mean() for c in CLS}, **{f'LOFAR {c}': lo[f'R_{c}'].mean() for c in CLS}})
BT = pd.DataFrame(linhas, index=list(EXPS))
display(BT[['treino', 'teste', 'SP BEATs', 'SP BEATs dp', 'SP LOFAR (MLP)', 'Δ SP', 'folds melhores', 'p (Wilcoxon)',
            'folds BEATs SP = 0']].round(3))
print('Recall por classe (%), média dos 10 folds:')
display(BT[[f'{m} {c}' for c in CLS for m in ('BEATs', 'LOFAR')]].round(1))

fig, ax = plt.subplots(figsize=(7.2, 3.2))
x = np.arange(len(BT)); w = 0.36
for k, (col, cor, nome) in enumerate([('SP LOFAR (MLP)', '#9aa5b1', 'LOFAR (MLP)'), ('SP BEATs', '#2a78d6', 'BEATs (sonda linear)')]):
    ax.bar(x + (k - 0.5) * w, BT[col], w * 0.92, color=cor, label=nome)
    for xi, v in zip(x + (k - 0.5) * w, BT[col]):
        ax.text(xi, v + 1, br(v, 1), ha='center', fontsize=8)
ax.set_xticks(x); ax.set_xticklabels([f'{a}\n→ {b}' for a, b in zip(BT.treino, BT.teste)], fontsize=8)
ax.set_ylabel('SP (média de 10 folds)'); ax.set_ylim(0, 75); ax.legend(frameon=False, loc='upper right')
plt.tight_layout(); plt.show()
'''


CLASSIF_CODE = r'''
# Mesmo BEATs congelado, quatro classificadores (IARA -> IARA, mesmos 10 folds). Hiperparâmetros escolhidos dentro da
# metade de treino de cada fold (GridSearchCV, GroupKFold(3) por navio, acurácia balanceada por trecho).
CL = pd.read_csv(f'{OUT}/beats_classificadores_resumo.csv')
NOMES_CL = {'logistica': 'regressão logística', 'svm_rbf': 'SVM RBF', 'rf': 'Random Forest', 'mlp': 'MLP'}
CL['classificador'] = CL.classificador.map(NOMES_CL)
g = CL.groupby('classificador')
CLT = g[['SP'] + RC].mean().rename(columns=lambda c: c.replace('R_', 'recall ')).join(g.SP.std().rename('SP dp'))
ref_sp = CL[CL.classificador == 'regressão logística'].set_index('fold')
for c in CLT.index.drop('regressão logística'):
    x = CL[CL.classificador == c].set_index('fold')
    for col, nome in (('SP', 'SP'), ('R_SMALL', 'SMALL')):
        r = pareado(x[col], ref_sp[col])
        CLT.loc[c, f'Δ {nome}'] = r['Δ SP']; CLT.loc[c, f'folds melhores ({nome})'] = r['folds melhores']
        CLT.loc[c, f'p ({nome})'] = r['p (Wilcoxon)']
CLT = CLT.reindex(list(NOMES_CL.values()))
HIP = CL.groupby('classificador').hiper.agg(lambda x: '; '.join(f'{k} ({v}×)' for k, v in x.value_counts().items()))
display(CLT.round(3))
print('Hiperparâmetros escolhidos pela validação interna (nº de folds):'); display(HIP.to_frame())
'''

FT_CODE = r'''
# Ajuste fino do BEATs inteiro no IARA (scratch/uniqueship/finetune_beats.py), comparado por fold com o BEATs congelado
# (SVM RBF e regressão logística, seção 2.1) e com o LOFAR (MLP).
FT = pd.read_csv(f'{OUT}/beats_ft_resumo.csv').set_index('fold').sort_index()
SISTEMAS = {'BEATs ajuste fino': FT,
            'BEATs congelado + SVM RBF': CL[CL.classificador == 'SVM RBF'].set_index('fold'),
            'BEATs congelado + regressão logística': CL[CL.classificador == 'regressão logística'].set_index('fold'),
            'LOFAR + MLP': REF[REF.modelo == 'mlp'].set_index('fold')}
linhas = []
for nome, d in SISTEMAS.items():
    r = {'sistema': nome, 'SP': d.SP.mean(), 'SP dp': d.SP.std(), **d[RC].mean().rename(lambda s: s[2:]).to_dict()}
    if nome != 'BEATs ajuste fino':
        p = pareado(FT.SP, d.SP)
        r.update({'Δ SP do ajuste fino': p['Δ SP'], 'folds em que o ajuste fino ganha': p['folds melhores'],
                  'p (Wilcoxon)': p['p (Wilcoxon)']})
    linhas.append(r)
FTT = pd.DataFrame(linhas).set_index('sistema')
display(FTT.round(3))
'''

SMALL_CODE = r'''
# SMALL do IARA: que gravações cada sistema acerta? Cada gravação caiu 5 vezes no teste (uma por repetição do 5x2cv);
# o resultado da gravação é a classe mais prevista nessas 5 vezes.
# LOFAR: previsões por gravação regeradas com as mesmas sementes (scratch/uniqueship/lofar_iara_pred.py).
def maioria(d):
    c = pd.crosstab(d.id, d.pred).reindex(columns=range(4), fill_value=0)
    return pd.Series(c.values.argmax(1), index=c.index).map(dict(enumerate(CLS)))

def sp_fold(v):
    rec = np.array([np.mean(v.pred[v.real == c] == c) for c in range(4)])
    return 100 * np.sqrt(rec.mean() * np.prod(rec) ** (1 / 4))

lo = pd.read_parquet(f'{OUT}/lofar_iara_iara_mlp_pred.parquet')
assert np.allclose(lo.groupby('fold').apply(lambda v: sp_fold(v)).values, REF[REF.modelo == 'mlp'].sort_values('fold').SP.values, atol=0.05)
cp = pd.read_parquet(f'{OUT}/beats_classificadores_pred.parquet')
PREV = {'LOFAR': lo, 'BEATs': cp[cp.classificador == 'svm_rbf'], 'BEATs ajuste fino': pd.read_parquet(f'{OUT}/beats_ft_pred.parquet')}
m = metadata()
SM = m[m.Target == 0].copy()
SM['navio'] = SM['Ship ID']
for nome, d in PREV.items():
    SM[f'prev {nome}'] = maioria(d).reindex(SM.index)
    SM[f'acerto {nome}'] = SM[f'prev {nome}'] == 'SMALL'
print(f'{len(SM)} gravações SMALL de {SM.navio.nunique()} navios; % acertadas:',
      {k: float(round(100 * SM[f'acerto {k}'].mean(), 1)) for k in PREV})
CRUZ = pd.crosstab(SM['acerto LOFAR'].map({True: 'LOFAR acerta', False: 'LOFAR erra'}),
                   SM['acerto BEATs'].map({True: 'BEATs acerta', False: 'BEATs erra'}))
display(CRUZ)
SM['grupo'] = np.select([SM['acerto LOFAR'] & SM['acerto BEATs'], ~SM['acerto LOFAR'] & SM['acerto BEATs'],
                         SM['acerto LOFAR'] & ~SM['acerto BEATs']], ['os dois', 'só BEATs', 'só LOFAR'], 'nenhum')
GR = ['os dois', 'só BEATs', 'só LOFAR', 'nenhum']

# variáveis físicas por gravação
FL = (np.arange(1024) + 1) * 7.8125
L = pd.read_pickle('data/iara_processed/lofar_norml2_medio_gravacao.pkl').reindex(SM.index)
SM['corcova 31–86 Hz'] = (L.loc[:, (FL >= 31) & (FL < 86)].mean(1) / L.mean(1)).values
SM['abaixo de 31 Hz'] = (L.loc[:, FL < 31].mean(1) / L.mean(1)).values
SM['acima de 500 Hz'] = (L.loc[:, FL >= 500].mean(1) / L.mean(1)).values
DM = pd.read_pickle('data/iara_processed/cache_demon_multibanda_resumo.pkl')
SM['linha DEMON 4–8 kHz (dB)'] = DM['rel_db']['4–8 kHz'].max(1).reindex(SM.index).values
PS = pd.read_pickle('data/iara_processed/cache_psd24k_resumo.pkl'); F24 = PS['freqs']
lin = 10 ** (PS['psd_db'].reindex(SM.index).values / 10)
tot = lin[:, (F24 >= 31) & (F24 < 15000)].mean(1)
SM['2–8 kHz relativo (dB)'] = 10 * np.log10(lin[:, (F24 >= 2000) & (F24 < 8000)].mean(1) / tot)
SM['8–15 kHz relativo (dB)'] = 10 * np.log10(lin[:, (F24 >= 8000) & (F24 < 15000)].mean(1) / tot)
SM['estado do mar'] = pd.to_numeric(SM['Sea state'], errors='coerce')
SM['vento'] = pd.to_numeric(SM['Wind'], errors='coerce')
SM['comprimento (m)'] = pd.to_numeric(SM.Length, errors='coerce')
VS = ['corcova 31–86 Hz', 'abaixo de 31 Hz', 'acima de 500 Hz', 'linha DEMON 4–8 kHz (dB)', '2–8 kHz relativo (dB)',
      '8–15 kHz relativo (dB)', 'estado do mar', 'vento', 'comprimento (m)']

# (a) entre navios: mediana por navio, depois mediana entre navios; AUC só BEATs × só LOFAR com peso igual por navio
GT = pd.DataFrame({g: SM[SM.grupo == g].groupby('navio')[VS].median().median() for g in GR}).T
GT.insert(0, 'navios', SM.groupby('grupo').navio.nunique().reindex(GR))
GT.insert(0, 'gravações', SM.grupo.value_counts().reindex(GR))
def auc_g(a, b, v):
    s = SM[SM.grupo.isin([a, b])].dropna(subset=[v])
    return roc_auc_score((s.grupo == a).astype(int), s[v], sample_weight=1 / s.navio.map(s.navio.value_counts()))
GT.loc['AUC só BEATs × só LOFAR'] = [np.nan, np.nan] + [auc_g('só BEATs', 'só LOFAR', v) for v in VS]
display(GT.round(2))

# (b) concentração: de que navios vêm as discordâncias?
DISC = SM[SM.grupo.isin(['só BEATs', 'só LOFAR'])]
TOPN = DISC.navio.value_counts().head(5).index
TOP = SM[SM.navio.isin(TOPN)].groupby('navio').agg(
    gravações=('grupo', 'size'), tipo=('DETAILED TYPE', 'first'), comprimento=('comprimento (m)', 'first'),
    **{g: ('grupo', lambda x, g=g: int((x == g).sum())) for g in GR}).loc[TOPN]
FRAC_TOP = DISC.navio.isin(TOPN).mean()
print(f'{100 * FRAC_TOP:.0f}% das gravações em que os sistemas discordam vêm destes {len(TOPN)} navios:'); display(TOP)

# (c) dentro do navio: navios com gravações nos dois grupos; diferença das medianas (só BEATs − só LOFAR)
med = DISC.groupby(['navio', 'grupo'])[VS[:-1]].median().unstack('grupo')
DENTRO = pd.DataFrame([{'variável': v, 'navios': len(d), 'só BEATs maior em': int((d > 0).sum()),
                        'diferença mediana': d.median(), 'p (Wilcoxon)': wilcoxon(d).pvalue}
                       for v in VS[:-1] for d in [(med[v]['só BEATs'] - med[v]['só LOFAR']).dropna()]]).set_index('variável')
display(DENTRO.round(3))

# (d) quando um erra, para onde vai o SMALL?
ERR = pd.DataFrame({'LOFAR erra (só BEATs acerta)': SM[SM.grupo == 'só BEATs']['prev LOFAR'].value_counts(normalize=True),
                    'BEATs erra (só LOFAR acerta)': SM[SM.grupo == 'só LOFAR']['prev BEATs'].value_counts(normalize=True)}).mul(100)
display(ERR.reindex(['MEDIUM', 'LARGE', 'BACKGROUND']).round(0))
'''

PSD_CODE = r'''
# Espectro médio de 0 a 16 kHz por passagem; nível de cada banda relativo à média de 31 Hz a 15 kHz (dB)
S = pd.read_pickle('data/uniqueship_processed/psd16k_medio_passagem.pkl')
Lf = pd.read_pickle('data/uniqueship_processed/lofar_norml2_medio_passagem.pkl')
F = S.columns.values.astype(float)
P = pd.read_csv('data/uniqueship/piloto_passagens.csv', index_col='passagem')
P = P[P.completa & P.classe.isin(CLS)]
P = P.loc[P.index.intersection(S.index).intersection(Lf.index)]
P['navio'] = np.where(P.MMSI > 0, P.MMSI.astype(str), 'bg_' + P.t0.str[:10])
FL = (np.arange(Lf.shape[1]) + 1) * 7.8125
Lf = Lf.loc[P.index]
P['corcova'] = (Lf.loc[:, (FL >= 31) & (FL < 86)].mean(1) / Lf.mean(1)).values
P['grupo'] = np.where(P.classe != 'LARGE', P.classe, np.where(P.corcova >= 1.3, 'LARGE com corcova', 'LARGE sem corcova'))
Sv = S.loc[P.index].values.astype(float)
tot = Sv[:, (F >= 31) & (F < 15000)].mean(1)
BORDAS = [31, 125, 250, 500, 1000, 2000, 4000, 6000, 8000, 10000, 12000, 14000, 15000]
BANDAS = [f'{lo}–{hi}' for lo, hi in zip(BORDAS[:-1], BORDAS[1:])]
for (lo, hi), b in zip(zip(BORDAS[:-1], BORDAS[1:]), BANDAS):
    P[b] = 10 * np.log10(Sv[:, (F >= lo) & (F < hi)].mean(1) / tot)
GRUPOS = ['SMALL', 'LARGE sem corcova', 'LARGE com corcova', 'MEDIUM', 'BACKGROUND']
NG = P.groupby('grupo').agg(passagens=('navio', 'size'), navios=('navio', 'nunique')).reindex(GRUPOS)
display(NG)

# queda do nível perto de 16 kHz (filtro antialiasing da gravação)
ROLL = {f: 10 * np.log10(np.median(Sv[:, (F >= f - 250) & (F < f + 250)].mean(1) / tot)) for f in (8000, 12000, 14000, 15500)}

def auc_navio(a, b, v):
    s = P[P.grupo.isin([a, b])]; y = (s.grupo == a).astype(int).values
    return roc_auc_score(y, s[v].values, sample_weight=1 / s.navio.map(s.navio.value_counts()).values)

OUTROS = GRUPOS[1:]
AUC = pd.DataFrame({o: [auc_navio('SMALL', o, b) for b in BANDAS] for o in OUTROS}, index=BANDAS)
AUC.index.name = 'banda (Hz)'
print('AUC com peso igual por navio (SMALL × grupo); > 0,5 = SMALL tem mais energia relativa na banda:')
display(AUC.round(2))

# perfil mediano por grupo (mediana por navio, depois mediana entre navios)
fig, ax = plt.subplots(figsize=(7.5, 3.6))
COR = {'SMALL': '#2a78d6', 'LARGE sem corcova': '#1baf7a', 'LARGE com corcova': '#0b5e40', 'MEDIUM': '#e8a33d',
       'BACKGROUND': '#7f7f7f'}
xc = np.arange(len(BANDAS))
for g in GRUPOS:
    perfil = P[P.grupo == g].groupby('navio')[BANDAS].median().median()
    ax.plot(xc, perfil.values, '-o', ms=3, lw=1.6, color=COR[g], label=g)
ax.axvspan(7.5, len(BANDAS) - 0.5, color='#eee', zorder=0)
ax.text(7.6, ax.get_ylim()[1] - 2, 'acima de 8 kHz\n(fora do LOFAR)', fontsize=8, va='top')
ax.set_xticks(xc); ax.set_xticklabels(BANDAS, rotation=45, ha='right', fontsize=8)
ax.set_ylabel('nível relativo (dB)'); ax.set_xlabel('banda (Hz)'); ax.legend(frameon=False, fontsize=8)
plt.tight_layout(); plt.show()
'''

PSD2_CODE = r'''
# As bandas acima de 8 kHz trazem informação nova ou repetem as de baixo?
CORR = P[BANDAS[5:11]].corr()
print('Correlação entre bandas (todas as passagens):'); display(CORR.round(2))
BAIXO, ALTO = BANDAS[:8], BANDAS[8:]

def cv_auc(cols, a, b):
    s = P[P.grupo.isin([a, b])].reset_index(); y = (s.grupo == a).astype(int).values; g = s.navio.values
    pr = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(s, y, g):
        m = make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced', max_iter=2000))
        pr[te] = m.fit(s.loc[tr, cols], y[tr]).predict_proba(s.loc[te, cols])[:, 1]
    return roc_auc_score(y, pr, sample_weight=1 / pd.Series(g).map(pd.Series(g).value_counts()).values)

CV = pd.DataFrame({'31 Hz – 8 kHz': [cv_auc(BAIXO, 'SMALL', o) for o in OUTROS],
                   '8 – 15 kHz': [cv_auc(ALTO, 'SMALL', o) for o in OUTROS],
                   '31 Hz – 15 kHz': [cv_auc(BANDAS, 'SMALL', o) for o in OUTROS]},
                  index=[f'SMALL × {o}' for o in OUTROS])
CV['ganho de somar 8–15 kHz'] = CV['31 Hz – 15 kHz'] - CV['31 Hz – 8 kHz']
print('Regressão logística nas bandas, validação cruzada agrupada por navio (AUC com peso igual por navio):')
display(CV.round(2))
'''


def z(x):
    return 0.0 if abs(x) < 0.005 else x


def textos(ns):
    X, BT, A, CV, C = ns["MIX"], ns["BT"], ns["AUC"], ns["CV"], ns["CORR"]
    t = {}
    mlp = X.loc["MLP"].dropna(subset=["Δ SP"])
    gru = X.loc["BiGRU"].dropna(subset=["Δ SP"])
    ref = X.loc[("MLP", "só IARA (referência)")]
    refg = X.loc[("BiGRU", "só IARA (referência)")]
    mis = mlp.filter(like=":", axis=0)
    gmis = gru.filter(like=":", axis=0)
    s1 = X.loc[("MLP", "1: IARA + UniqueShip")]
    t["T_MIX"] = (
        f"**Leitura:**\n\n"
        f"* **MLP:** todas as opções que misturam as bases pioram o IARA (Δ SP de {br(mis['Δ SP'].min(), 1)} a "
        f"{br(mis['Δ SP'].max(), 1)}; p de {br(mis['p (Wilcoxon)'].min(), 3)} a {br(mis['p (Wilcoxon)'].max(), 3)}). "
        f"O estrago está no SMALL: na opção 1 o recall de SMALL cai de {br(ref.SMALL, 0)}% para {br(s1.SMALL, 0)}% e o de "
        f"MEDIUM sobe de {br(ref.MEDIUM, 0)}% para {br(s1.MEDIUM, 0)}%. O SMALL da UniqueShip, quase sempre sem corcova "
        f"(notebooks 47 e 48), ensina ao modelo uma ideia de SMALL que não vale para o SMALL do IARA.\n"
        f"* **BiGRU:** fica perto da referência ({br(refg.SP, 1)}): Δ SP de {br(gmis['Δ SP'].min(), 1)} a "
        f"{br(gmis['Δ SP'].max(), 1)}, e só a opção 3 tem p < 0,05 (Δ {br(gmis.loc['3: IARA + só LARGE da UniqueShip', 'Δ SP'], 1)}). "
        f"Os dados da UniqueShip não estragam o BiGRU, mas também não ajudam.\n"
        f"* **Cortar o grave (< 31 Hz)** custa pouco ao IARA sozinho (MLP: Δ {br(X.loc[('MLP', 'só IARA, sem < 31 Hz'), 'Δ SP'], 1)}), "
        f"mas não conserta a mistura: a diferença entre as bases não está só no grave.")
    uu, ii, ui, iu, mi = (BT.loc[k] for k in ("us_us", "iara_iara", "us_iara", "iara_us", "misto"))
    t["T_BEATS"] = (
        f"**Leitura:**\n\n"
        f"* **No IARA, o BEATs congelado supera o LOFAR com MLP:** SP {br(ii['SP BEATs'], 1)} contra "
        f"{br(ii['SP LOFAR (MLP)'], 1)}, melhor em {int(ii['folds melhores'])} de 10 folds ({pv(ii['p (Wilcoxon)'])}). "
        f"Na UniqueShip a vantagem ({br(uu['Δ SP'], 1)}) não é significativa ({pv(uu['p (Wilcoxon)'])}). O BEATs vê só "
        f"até 8 kHz, como o LOFAR: o ganho vem da representação, não de frequências novas.\n"
        f"* **A transferência melhora, mas não resolve.** IARA → UniqueShip sobe de {br(iu['SP LOFAR (MLP)'], 1)} para "
        f"{br(iu['SP BEATs'], 1)}. UniqueShip → IARA continua quebrado: SP {br(ui['SP BEATs'], 1)}, com SP = 0 em "
        f"{int(ui['folds BEATs SP = 0'])} folds, recall de MEDIUM {br(ui['BEATs MEDIUM'], 1)}% e de BACKGROUND "
        f"{br(ui['BEATs BACKGROUND'], 1)}%.\n"
        f"* **Misturar as bases continua atrapalhando:** o misto com BEATs ({br(mi['SP BEATs'], 1)}) é melhor que o misto "
        f"com LOFAR ({br(mi['SP LOFAR (MLP)'], 1)}), mas fica abaixo do BEATs só no IARA ({br(ii['SP BEATs'], 1)}); o "
        f"recall de SMALL do IARA cai para {br(mi['BEATs SMALL'], 0)}%, o mesmo padrão do LOFAR.")
    c = ns["CLT"]
    sv, mp = c.loc["SVM RBF"], c.loc["MLP"]
    t["T_CLASSIF"] = (
        f"**Leitura:** trocar a regressão logística por um classificador mais flexível quase não muda o SP (Δ SP): SVM RBF "
        f"+{br(sv['Δ SP'], 1)} ({pv(sv['p (SP)'])}), Random Forest {br(c.loc['Random Forest', 'Δ SP'], 1)} "
        f"({pv(c.loc['Random Forest', 'p (SP)'])}) e MLP {br(mp['Δ SP'], 1)} (pior em {10 - int(mp['folds melhores (SP)'])} de "
        f"10 folds, {pv(mp['p (SP)'])}). A diferença está no SMALL: o SVM RBF acerta {br(sv['Δ SMALL'], 1)} pontos a mais "
        f"(melhor em {int(sv['folds melhores (SMALL)'])} de 10 folds, {pv(sv['p (SMALL)'])}), à custa de BACKGROUND e MEDIUM. "
        f"A validação interna escolheu os modelos mais contidos (C pequeno, folhas maiores), coerente com o pequeno número de "
        f"navios: a representação do BEATs já deixa as classes quase separáveis por uma fronteira simples. "
        f"**Escolha para os próximos passos: SVM RBF**, pelo SMALL. (A regressão logística aqui tem SP "
        f"{br(c.loc['regressão logística', 'SP'], 1)}, e não {br(ns['BT'].loc['iara_iara', 'SP BEATs'], 1)} como na sonda acima, porque o C "
        f"foi escolhido pela validação interna em vez de fixado em 0,1.)")
    ft = ns["FTT"]
    fs, fl = ft.loc["BEATs congelado + SVM RBF"], ft.loc["LOFAR + MLP"]
    t["T_FT"] = (
        f"**Leitura:** o ajuste fino tem SP {br(ft.loc['BEATs ajuste fino', 'SP'], 1)}, empatado com o BEATs congelado + SVM "
        f"RBF (Δ {br(fs['Δ SP do ajuste fino'], 1)}, ganha em {int(fs['folds em que o ajuste fino ganha'])} de 10 folds, "
        f"{pv(fs['p (Wilcoxon)'])}). Contra o LOFAR o ganho é consistente (Δ {br(fl['Δ SP do ajuste fino'], 1)}, "
        f"{int(fl['folds em que o ajuste fino ganha'])} de 10 folds, {pv(fl['p (Wilcoxon)'])}), mas já estava na representação "
        f"congelada. Treinar o BEATs inteiro (~20–30 min por fold na GPU) não compensa: **o BEATs congelado + SVM RBF continua "
        f"sendo a escolha prática.**")
    G, D, E_ = ns["GT"], ns["DENTRO"], ns["ERR"]
    cz = ns["CRUZ"]
    sb, sl = int(cz.loc["LOFAR erra", "BEATs acerta"]), int(cz.loc["LOFAR acerta", "BEATs erra"])
    au = G.loc["AUC só BEATs × só LOFAR"]
    sig = D[D["p (Wilcoxon)"] < 0.05]
    t["T_SMALL"] = (
        f"**Leitura:**\n\n"
        f"* **Os sistemas discordam em {sb + sl} gravações SMALL** ({sb} só o BEATs acerta, {sl} só o LOFAR). Entre navios, "
        f"as gravações que só o BEATs acerta têm menos grave (AUC {br(au['abaixo de 31 Hz'], 2)}) e menos agudos relativos "
        f"(2–8 kHz: {br(au['2–8 kHz relativo (dB)'], 2)}; 8–15 kHz: {br(au['8–15 kHz relativo (dB)'], 2)}) que as que só o "
        f"LOFAR acerta.\n"
        f"* **Mas as discordâncias vêm dos mesmos barcos:** {br(100 * ns['FRAC_TOP'], 0)}% delas saem de {len(ns['TOP'])} "
        f"lanchas de prático de {int(ns['TOP'].comprimento.min())}–{int(ns['TOP'].comprimento.max())} m, e cada uma tem "
        f"gravações nos dois grupos.\n"
        f"* **Dentro do mesmo navio, a diferença some:** nos {int(D.navios.iloc[0])} navios com gravações nos dois grupos, "
        + (f"só {', '.join(sig.index)} tem p < 0,05 ({pv(sig['p (Wilcoxon)'].iloc[0])}), um em {len(D)} testes e no sentido "
           f"{'contrário ao' if (au[sig.index[0]] - 0.5) * sig['diferença mediana'].iloc[0] < 0 else 'igual ao'} da comparação "
           f"entre navios (compatível com acaso). " if len(sig) else "nenhuma variável tem p < 0,05. ")
        + f"Corcova, grave, linha do DEMON, mar e vento não distinguem as gravações que cada sistema acerta.\n"
        f"* **Os erros vão para o mesmo lugar:** quando o LOFAR erra, o SMALL vira MEDIUM em {br(E_.iloc[0, 0], 0)}% e LARGE em "
        f"{br(E_.iloc[1, 0], 0)}% das vezes; quando o BEATs erra, {br(E_.iloc[0, 1], 0)}% e {br(E_.iloc[1, 1], 0)}%.\n\n"
        f"O BEATs não reconhece um tipo de SMALL que o LOFAR não reconheça: os dois acertam e erram gravações diferentes "
        f"do mesmo barco, o que parece depender das condições de cada gravação, e não de uma característica do barco. "
        f"Nenhuma pista positiva do SMALL aparece.")
    r = ns["ROLL"]
    alto = A.loc[ns["ALTO"]]
    t["T_PSD"] = (
        f"**Leitura:** o SMALL tem relativamente mais agudos que o LARGE (AUC contra o LARGE sem corcova de "
        f"{br(A.loc['1000–2000', 'LARGE sem corcova'], 2)} em 1–2 kHz a {br(A.loc['2000–4000', 'LARGE sem corcova'], 2)} em "
        f"2–4 kHz). Acima de 8 kHz essa diferença **continua, mas não cresce** (AUC de {br(alto['LARGE sem corcova'].min(), 2)} a "
        f"{br(alto['LARGE sem corcova'].max(), 2)}). Contra o BACKGROUND, o SMALL tem *menos* agudos relativos (AUC "
        f"{br(alto['BACKGROUND'].min(), 2)}–{br(alto['BACKGROUND'].max(), 2)}). Acima de 12 kHz o nível despenca por causa do "
        f"filtro antialiasing da gravação (mediana relativa: {br(r[12000], 1)} dB em 12 kHz, {br(r[14000], 1)} dB em 14 kHz, "
        f"{br(r[15500], 1)} dB em 15,5 kHz); por isso a análise para em 15 kHz.")
    t["T_PSD2"] = (
        f"**Leitura:** as bandas acima de 8 kHz andam juntas com as de 4–8 kHz (correlação de "
        f"{br(C.loc['6000–8000', '8000–10000'], 2)} entre 6–8 e 8–10 kHz, {br(C.loc['4000–6000', '10000–12000'], 2)} entre "
        f"4–6 e 10–12 kHz). Somar 8–15 kHz às bandas até 8 kHz muda a AUC em {br(z(CV['ganho de somar 8–15 kHz'].min()), 2)} a "
        f"{br(CV['ganho de somar 8–15 kHz'].max(), 2)}. Os agudos repetem a inclinação que já está no LOFAR: não há uma "
        f"pista do SMALL que apareça só acima de 8 kHz.")
    ns.update(t)


def conclusoes(ns):
    X, BT, CV = ns["MIX"], ns["BT"], ns["CV"]
    return (
        "## Conclusões\n\n"
        f"* **Treinar com a UniqueShip junto não melhora o IARA** com LOFAR: a MLP piora em todas as opções, e o BiGRU "
        f"fica empatado. Nem cortar o grave nem dividir pelo fundo de cada base resolve.\n"
        f"* **No IARA, o BEATs congelado supera o LOFAR com MLP no mesmo split por navio** (SP {br(BT.loc['iara_iara', 'SP BEATs'], 1)} "
        f"contra {br(BT.loc['iara_iara', 'SP LOFAR (MLP)'], 1)}, com só um classificador linear por cima). "
        f"Classificadores mais flexíveis não sobem o SP; o SVM RBF acerta mais SMALL ({br(ns['CLT'].loc['SVM RBF', 'Δ SMALL'], 1)} pontos) e "
        f"passa a ser o classificador padrão sobre o BEATs congelado. O BEATs transfere melhor "
        f"do IARA para a UniqueShip, mas não da UniqueShip para o IARA, e misturar as bases ainda atrapalha.\n"
        f"* **Acima de 8 kHz não há pista nova do SMALL** na UniqueShip: os agudos repetem a inclinação de 1–8 kHz "
        f"(ganho máximo de AUC {br(CV['ganho de somar 8–15 kHz'].max(), 2)}). Um MEL até 16 kHz não se justifica para o SMALL.\n"
        f"* **O ajuste fino do BEATs empata com o congelado + SVM RBF** (SP {br(ns['FTT'].loc['BEATs ajuste fino', 'SP'], 1)} "
        f"contra {br(ns['FTT'].loc['BEATs congelado + SVM RBF', 'SP'], 1)}): não compensa o custo.\n"
        "* **No SMALL do IARA, BEATs e LOFAR não acertam barcos diferentes:** discordam em gravações dos mesmos barcos "
        "(sobretudo lanchas de prático), sem variável física que distinga essas gravações dentro do navio. O SMALL continua "
        "sem pista positiva nas duas bases (na UniqueShip, os modelos o reconhecem pela ausência da assinatura de navio "
        "grande, notebook 47).\n"
        "* Limitações: a sonda do BEATs usa só a média no tempo da última camada e no máximo 2 min por item; o espectro "
        "de 0–16 kHz é a média da passagem inteira (perde o que muda no tempo); sem calibração, só forma do espectro.")


def celulas(ns):
    return [
        md("# UniqueShip: treino misto, BEATs e espectro até 16 kHz\n\n"
           "Três tentativas, depois dos notebooks 45–48:\n\n"
           "1. **Treino misto:** a UniqueShip ajuda o IARA se entrar no treino junto com ele?\n"
           "2. **BEATs:** uma representação pré-treinada em áudio geral separa melhor e transfere melhor que o LOFAR? E acerta SMALL que o LOFAR erra?\n"
           "3. **0–16 kHz:** o SMALL tem alguma pista acima de 8 kHz, a faixa que o LOFAR não vê?\n\n"
           "Scripts: `scratch/uniqueship/treino_misto.py`, `extrair_beats.py`, `avaliar_beats.py`, `classificadores_beats.py`, "
           "`finetune_beats.py`, `lofar_iara_pred.py`, `extrair_psd16k.py`. "
           "Gerador: `notebooks/src/generate_uniqueship_beats_notebook.py`."),
        code(SETUP_CODE),
        md("## 1. Treino misto (LOFAR)\n\n"
           f"Cada fold: treino = metade de treino do IARA + passagens da UniqueShip (até {ns['N_US']} passagens, cada uma "
           "com no máximo 20 janelas do meio); teste = metade de teste do IARA. Mesmos modelos e folds do treino só no "
           "IARA, que é a referência. Comparação pareada por fold (Wilcoxon).\n\n"
           "* **Opção 1:** tudo junto.\n"
           "* **Opção 2a:** sem as faixas abaixo de 31 Hz (o grave típico do fundo da UniqueShip, notebook 48).\n"
           "* **Opção 2b:** cada janela dividida pelo espectro médio do BACKGROUND de treino da própria base.\n"
           "* **Opção 3:** só os LARGE da UniqueShip (a classe que é parecida nas duas bases)."),
        code(MISTO_CODE),
        md(ns["T_MIX"]),
        md("## 2. BEATs congelado\n\n"
           "BEATs (Microsoft, 2022) é um transformer treinado sem rótulos em ~2 milhões de trechos do AudioSet (sons "
           "gerais do YouTube), depois ajustado nos rótulos do AudioSet (versão iter3+ AS2M). Entrada: áudio a 16 kHz "
           "transformado em 128 bandas mel até 8 kHz, em trechos de 10 s. Aqui ele fica **congelado**: cada trecho vira "
           "768 números (média no tempo da última camada), e só uma regressão logística é treinada por cima. Até 12 "
           "trechos do meio de cada passagem/gravação; a classe sai do voto dos trechos. Referência: LOFAR com MLP, "
           "mesmos folds."),
        code(BEATS_CODE),
        md(ns["T_BEATS"]),
        md("### 2.1 Outros classificadores sobre o BEATs congelado\n\n"
           "A sonda acima usa regressão logística. Aqui, os mesmos embeddings com SVM RBF (exato, sem aproximação), "
           "Random Forest e MLP. Para cada fold, os hiperparâmetros são escolhidos só na metade de treino (validação "
           "interna agrupada por navio); o teste é usado uma vez. Comparação pareada com a regressão logística."),
        code(CLASSIF_CODE),
        md(ns["T_CLASSIF"]),
        md("### 2.2 Ajuste fino do BEATs\n\n"
           "O BEATs inteiro (~90 milhões de parâmetros) treinado no IARA, com uma camada de saída nova. Por fold: metade de "
           "treino do IARA, 4 épocas fixas (sem validação interna, para não escolher nada olhando o teste), 8 recortes "
           "aleatórios de 10 s por gravação e época, ganho aleatório de ±6 dB, perda com peso por classe, taxa de "
           "aprendizado 1e-5 no BEATs e 1e-3 na saída. Teste nos mesmos 12 recortes centrais da sonda. Script: "
           "`scratch/uniqueship/finetune_beats.py`."),
        code(FT_CODE),
        md(ns["T_FT"]),
        md("### 2.3 SMALL do IARA: o BEATs acerta gravações que o LOFAR erra?\n\n"
           "Se o BEATs reconhecesse um tipo de barco pequeno que o LOFAR não reconhece, as gravações SMALL que só ele "
           "acerta deveriam ter algo em comum (corcova, agudos, linhas do DEMON, mar, tamanho). Comparação de LOFAR + MLP "
           "com BEATs congelado + SVM RBF, primeiro entre navios e depois dentro do mesmo navio."),
        code(SMALL_CODE),
        md(ns["T_SMALL"]),
        md("## 3. Espectro de 0 a 16 kHz (UniqueShip)\n\n"
           "O LOFAR do pipeline vai até 8 kHz; a UniqueShip foi gravada a 32 kHz. Espectro de Welch (faixas de 7,8 Hz) "
           "médio de cada passagem, e o nível de cada banda relativo à média de 31 Hz a 15 kHz (forma do espectro, como "
           "o NORM_L2). O LARGE é dividido pela corcova de 31–86 Hz, como no notebook 46."),
        code(PSD_CODE),
        md(ns["T_PSD"]),
        code(PSD2_CODE),
        md(ns["T_PSD2"]),
        md(conclusoes(ns)),
    ]


def build():
    filename = os.path.join(NOTEBOOKS_DIR, "49_uniqueship_misto_beats_16k.ipynb")
    ns = {}
    for src in (SETUP_CODE, MISTO_CODE, BEATS_CODE, CLASSIF_CODE, FT_CODE, SMALL_CODE, PSD_CODE, PSD2_CODE):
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
