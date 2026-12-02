"""
Gera notebooks/45_uniqueship_lofar.ipynb: passagens do piloto da UniqueShip e o LOFAR extraído com os parâmetros do IARA.

Passos:
  1. como as passagens foram montadas e como elas se comparam às gravações do IARA (duração, distância, CPA)
  2. parâmetros do LOFAR do IARA e o ajuste para 32 kHz
  3. equivalência: uma gravação do IARA reamostrada para 32 kHz dá o mesmo LOFAR?
  4. o LOFAR da UniqueShip: exemplos por classe e espectro médio por classe, lado a lado com o IARA
  5–6. dados do piloto; modelos LOFAR do IARA aplicados à UniqueShip
  7. modelos treinados e testados dentro da UniqueShip (split por navio e por passagem)
  8. o SMALL tem assinatura própria no LOFAR? (d de Cohen por navio; erros da MLP e a corcova de 31–86 Hz)

Fontes (nenhum número digitado à mão): data/uniqueship/piloto_passagens.csv (scratch/uniqueship/montar_passagens.py),
data/uniqueship_processed/lofar/*.npy (scratch/uniqueship/extrair_lofar.py), src/iara/dataset_info/iara.csv e
data/iara_processed/cache_lofar_espectro_medio.pkl (LOFAR médio por gravação do IARA, sem normalização).

Rodar no container iara-dev, na raiz:  python notebooks/src/generate_uniqueship_lofar_notebook.py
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
import os, sys, glob, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
try:
    from IPython.display import display
except ImportError:
    display = print
ROOT = next(os.path.abspath(p) for p in ('.', '..') if os.path.exists(os.path.join(p, 'scratch', 'uniqueship')))
os.chdir(ROOT); sys.path.insert(0, os.path.join(ROOT, 'scratch')); sys.path.insert(0, os.path.join(ROOT, 'scratch', 'uniqueship'))
from eval_ship_split_5x2cv import metadata
plt.rcParams.update({'font.size': 10, 'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False})
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 30)

CLS = ['SMALL', 'MEDIUM', 'LARGE', 'BACKGROUND']
COR = {'SMALL': '#2a78d6', 'MEDIUM': '#e8a33d', 'LARGE': '#1baf7a', 'BACKGROUND': '#7f7f7f'}
F = (np.arange(1024) + 1) * 16000 / 2048          # faixas do LOFAR: 7,8 Hz a 8 kHz, passo 7,8125 Hz
LOFAR_DIR = 'data/uniqueship_processed/lofar'

P = pd.read_csv('data/uniqueship/piloto_passagens.csv', index_col='passagem')
P = P[P.completa & (P.classe != 'DESCARTADO')]
m = metadata(); m.index = m.index.map(int)
m['classe'] = m.Target.map(dict(enumerate(CLS)))
'''

PASSAGENS_CODE = r'''
def resumo_us(X):
    return X.groupby('classe').agg(**{
        'navios': ('MMSI', lambda s: s[s > 0].nunique()), 'passagens': ('dur_s', 'size'),
        'horas': ('dur_s', lambda s: s.sum() / 3600), 'duração mediana (min)': ('dur_s', lambda s: s.median() / 60),
        'CPA dentro (%)': ('cpa_dentro', lambda s: 100 * s.mean()),
        'distância mínima mediana (m)': ('dist_min', 'median')}).reindex(CLS)

US = resumo_us(P)
US_BAIX = resumo_us(P[P.disponivel])
IA = m.groupby('classe').agg(**{
    'navios': ('Ship ID', lambda s: s[s != '-'].nunique()), 'gravações': ('Dataset', 'size'),
    'horas': ('Recording time', lambda s: s.sum() / 3600),
    'duração mediana (min)': ('Recording time', lambda s: s.median() / 60)}).reindex(CLS)
TAB_PASS = pd.concat({'UniqueShip (piloto, 22 zips)': US, 'UniqueShip (já baixado)': US_BAIX[['navios', 'passagens', 'horas']],
                      'IARA (A–E)': IA}, axis=1).round(1)
display(TAB_PASS)
PASS_POR_NAVIO = P[P.MMSI > 0].groupby(['classe', 'MMSI']).size().groupby('classe').median().reindex(CLS[:3])
GRAV_POR_NAVIO = m[m['Ship ID'] != '-'].groupby(['classe', 'Ship ID']).size().groupby('classe').median().reindex(CLS[:3])
PCT_2MIN = 100 * (P[P.MMSI > 0].dur_s >= 120).mean()
SOG = P.groupby('classe').sog_med.median()
'''

FIG_PASS_CODE = r'''
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
bins = np.arange(0, 21, 1)
for c in CLS[:3]:
    ax[0].hist(np.clip(P[P.classe == c].dur_s / 60, 0, 20), bins, histtype='step', lw=2, color=COR[c], density=True, label=c)
    ax[1].hist(np.clip(m[m.classe == c]['Recording time'] / 60, 0, 20), bins, histtype='step', lw=2, color=COR[c], density=True, label=c)
ax[0].set_title('UniqueShip: duração das passagens'); ax[1].set_title('IARA: duração das gravações')
for a in ax[:2]:
    a.set_xlabel('minutos (≥ 20 somados no fim)'); a.set_ylabel('densidade'); a.legend(frameon=False)
dd = [P[P.classe == c].dist_min.dropna() / 1000 for c in CLS[:3]]
b = ax[2].boxplot(dd, labels=CLS[:3], showfliers=False, patch_artist=True)
for patch, c in zip(b['boxes'], CLS[:3]):
    patch.set_facecolor(COR[c]); patch.set_alpha(.5)
ax[2].set_ylabel('km'); ax[2].set_title('UniqueShip: menor distância na passagem')
plt.tight_layout(); plt.show()
'''

EQUIV_CODE = r'''
import scipy.io.wavfile as wavfile, scipy.signal as ss
from iara.processing.analysis import SpectralAnalysis
from extrair_lofar import lofar          # o mesmo código que extraiu a UniqueShip (32 kHz, decimação 2)

fs, x = wavfile.read('data/iara/A/A-0001.wav')
REF = pd.read_pickle('data/iara_processed/lofar_bc1559516c522e2b993895bf5cb2ac94/1.pkl')['df'].values   # LOFAR salvo do IARA
A, _, _ = SpectralAnalysis.LOFAR.apply(data=x, fs=fs, n_pts=1024, n_overlap=0, decimation_rate=3, integration_interval=0.512)
DIF_RECALC = np.abs(A.T - REF).max()     # sanidade: recalcular o IARA dá o arquivo salvo?
B = lofar(ss.resample_poly(x.astype(float), 2, 3))   # a mesma gravação levada a 32 kHz e passada pelo caminho da UniqueShip
n = min(len(B), len(REF)); A_, B_ = REF[:n], B[:n]
EQ = pd.Series({
    'quadros (IARA, via 32 kHz)': f'{len(REF)}, {len(B)}',
    'diferença absoluta média (dB)': np.abs(A_ - B_).mean(),
    'percentil 99 da diferença (dB)': np.percentile(np.abs(A_ - B_), 99),
    'diferença média abaixo de 7,5 kHz (dB)': np.abs(A_ - B_)[:, F < 7500].mean(),
    'diferença média acima de 7,5 kHz (dB)': np.abs(A_ - B_)[:, F >= 7500].mean(),
    'correlação ponto a ponto': np.corrcoef(A_.ravel(), B_.ravel())[0, 1],
    'correlação do espectro médio': np.corrcoef(A_.mean(0), B_.mean(0))[0, 1]})
display(EQ.to_frame('valor'))

k = F <= 2000
fig, ax = plt.subplots(1, 3, figsize=(13, 3.4), sharey=True)
for a, S, t in zip(ax, [A_, B_, A_ - B_], ['IARA (48 kHz, decimação 3)', 'via 32 kHz (decimação 2)', 'diferença']):
    im = a.imshow(S[:, k].T, aspect='auto', origin='lower', extent=[0, n * .512, F[k][0], F[k][-1]],
                  cmap='RdBu_r' if t == 'diferença' else 'magma', vmin=-1 if t == 'diferença' else 0,
                  vmax=1 if t == 'diferença' else np.percentile(A_[:, k], 99))
    a.set_title(t); a.set_xlabel('s'); plt.colorbar(im, ax=a, label='dB')
ax[0].set_ylabel('Hz')
plt.suptitle('Gravação A-0001 do IARA (0–2 kHz)', y=1.02); plt.tight_layout(); plt.show()
'''

LOFAR_CODE = r'''
feitos = {int(os.path.basename(p)[:-4]) for p in glob.glob(f'{LOFAR_DIR}/*.npy')}
P['extraida'] = P.index.isin(feitos)
EXTR = P.groupby('classe').agg(passagens=('extraida', 'sum'), de=('extraida', 'size'),
                               horas=('dur_s', lambda s: s[P.loc[s.index, 'extraida']].sum() / 3600)).reindex(CLS)
display(EXTR.round(1))

# espectro médio de cada passagem (sem normalização, como o cache do IARA); guardado para não reler os .npy
CACHE = 'data/uniqueship_processed/lofar_espectro_medio.pkl'
MED = pd.read_pickle(CACHE) if os.path.exists(CACHE) else pd.DataFrame(columns=range(1024), dtype=float)
novos = sorted(feitos - set(MED.index))
if novos:
    MED = pd.concat([MED, pd.DataFrame([np.load(f'{LOFAR_DIR}/{p}.npy').astype(np.float32).mean(0) for p in novos],
                                       index=novos, columns=range(1024))])
    MED.to_pickle(CACHE)
MED_US = MED.loc[sorted(feitos)]
MED_IA = pd.read_pickle('data/iara_processed/cache_lofar_espectro_medio.pkl')
MED_IA.index = MED_IA.index.map(int); MED_IA.columns = range(1024)
cls_us = P.loc[MED_US.index, 'classe']; cls_ia = m.loc[MED_IA.index, 'classe']
'''

EXEMPLOS_CODE = r'''
# uma passagem por classe: CPA dentro da passagem, distância mínima perto da mediana da classe, 3 a 6 min
ex = {}
for c in CLS:
    X = P[(P.classe == c) & P.extraida]
    if X.empty:
        continue
    Y = X[X.cpa_dentro & X.dur_s.between(180, 360)] if c != 'BACKGROUND' else X
    Y = Y if len(Y) else X
    ex[c] = (Y.dist_min - Y.dist_min.median()).abs().idxmin() if c != 'BACKGROUND' else Y.index[0]
k = F <= 2000
fig, ax = plt.subplots(1, len(ex), figsize=(4.3 * len(ex), 3.4), sharey=True, squeeze=False)
for a, (c, pid) in zip(ax[0], ex.items()):
    S = np.load(f'{LOFAR_DIR}/{pid}.npy').astype(np.float32)[:, k]
    a.imshow(S.T, aspect='auto', origin='lower', extent=[0, len(S) * .512, F[k][0], F[k][-1]], cmap='magma',
             vmin=0, vmax=np.percentile(S, 99))
    r = P.loc[pid]
    a.set_title(f'{c}: {r.label}, {r.length:.0f} m\nmenor distância {r.dist_min:.0f} m', fontsize=9)
    a.set_xlabel('s')
ax[0][0].set_ylabel('Hz'); plt.tight_layout(); plt.show()
'''

MEDIO_CODE = r'''
def media_classe(M, cls):
    return M.groupby(cls.values).mean().reindex([c for c in CLS if c in set(cls)])

MU, MI = media_classe(MED_US, cls_us), media_classe(MED_IA, cls_ia)
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8), sharey=True)
for a, M, t in [(ax[0], MI, 'IARA (gravações)'), (ax[1], MU, 'UniqueShip (passagens)')]:
    for c in M.index:
        a.semilogx(F, M.loc[c], color=COR[c], lw=1.2, label=f'{c}')
    a.axvspan(31, 86, color='0.85', zorder=0); a.set_xlim(8, 8000); a.set_title(t); a.set_xlabel('Hz'); a.legend(frameon=False)
ax[0].set_ylabel('LOFAR médio (dB acima do fundo TPSW)')
plt.suptitle('Espectro LOFAR médio por classe (faixa cinza: 31–86 Hz)', y=1.02); plt.tight_layout(); plt.show()

comuns = [c for c in CLS if c in MU.index and c in MI.index]
lim = F <= 2000
CORR = pd.DataFrame({'correlação IARA × UniqueShip (8 Hz–2 kHz)': [np.corrcoef(MI.loc[c, lim], MU.loc[c, lim])[0, 1] for c in comuns],
                     'nível médio IARA (dB)': [MI.loc[c].mean() for c in comuns],
                     'nível médio UniqueShip (dB)': [MU.loc[c].mean() for c in comuns]}, index=comuns)
banda = (F >= 31) & (F < 86)
BANDA = pd.DataFrame({'IARA': (MED_IA.loc[:, banda].mean(1) - MED_IA.loc[:, (F >= 86) & (F < 250)].mean(1)).groupby(cls_ia.values).median(),
                      'UniqueShip': (MED_US.loc[:, banda].mean(1) - MED_US.loc[:, (F >= 86) & (F < 250)].mean(1)).groupby(cls_us.values).median()}
                     ).reindex(comuns)
display(CORR.round(3)); print('31–86 Hz menos 86–250 Hz (dB), mediana por classe:'); display(BANDA.round(2))
'''


DADOS_CODE = r"""
# Dados do piloto: por classe, por zip, por hidrofone e por tipo (label AIS)
_C5 = 'data/uniqueship_processed/cache_lofar_5s.pkl'
CACHE5 = pd.read_pickle(_C5) if os.path.exists(_C5) else {}
P['janelas_5s'] = [len(CACHE5[p]) if p in CACHE5 else np.nan for p in P.index]
POR_CLASSE = P.groupby('classe').agg(**{'navios': ('MMSI', lambda s: s[s > 0].nunique()), 'passagens': ('dur_s', 'size'),
                                        'horas': ('dur_s', lambda s: s.sum() / 3600), 'janelas de 5,12 s': ('janelas_5s', 'sum'),
                                        'hidrofones': ('hydrophone', 'nunique')}).reindex(CLS)
POR_CLASSE.loc['TOTAL'] = [P[P.MMSI > 0].MMSI.nunique(), len(P), P.dur_s.sum() / 3600, P.janelas_5s.sum(),
                           P[P.MMSI > 0].hydrophone.nunique()]
display(POR_CLASSE.round(1))
POR_ZIP = P.assign(zip=P.zips.str.replace('ONC_segments_5s_', '').str.replace('.zip', '')).pivot_table(
    index='zip', columns='classe', values='dur_s', aggfunc='sum', fill_value=0).reindex(columns=CLS, fill_value=0) / 3600
POR_ZIP['total (h)'] = POR_ZIP.sum(1)
print('Horas por zip e classe:'); display(POR_ZIP.round(1))
HIDRO = pd.crosstab(P.hydrophone, P.classe).reindex(columns=CLS, fill_value=0)
print('Passagens por hidrofone (background sem hidrofone no metadado = "-"):'); display(HIDRO)
TIPOS = pd.crosstab(P[P.MMSI > 0].label, P[P.MMSI > 0].classe).reindex(columns=CLS[:3], fill_value=0)
print('Passagens por tipo AIS (label) e classe de tamanho:'); display(TIPOS)
"""

MODELOS_CODE = r"""
# Modelos LOFAR treinados no IARA (10 folds do split por navio) aplicados a TODAS as passagens da UniqueShip
MODS = {'mlp': 'MLP', 'svm': 'SVM', 'rf': 'RF', 'bigru': 'BiGRU'}
RES = pd.read_csv('reports/uniqueship/lofar_iara_resumo.csv')
MODS = {k: v for k, v in MODS.items() if os.path.exists(f'reports/uniqueship/lofar_iara_{k}_passagens.parquet')}
PRED = {k: pd.read_parquet(f'reports/uniqueship/lofar_iara_{k}_passagens.parquet') for k in MODS}

def sp(rec):
    rec = np.asarray(rec, float)
    return np.sqrt(rec.mean() * np.prod(rec) ** (1 / len(rec))) * 100 if np.all(rec > 0) else 0.0

def sp3(d):  # só as 3 classes de navio (passagens de background fora; prever BACKGROUND conta como erro)
    d = d[d.real < 3]
    return sp([np.mean(d.pred[d.real == c] == c) for c in range(3)])

linhas = []
for k, nome in MODS.items():
    for base in ['IARA (teste)', 'UniqueShip']:
        r = RES[(RES.modelo == k) & (RES.base == base)]
        linha = {'modelo': nome, 'base': base, 'SP 4 classes': f"{r.SP.mean():.1f} ± {r.SP.std():.1f}",
                 'folds com SP = 0': int((r.SP == 0).sum()), **{c: r[f'R_{c}'].mean() for c in CLS}}
        if base == 'UniqueShip':
            s3 = PRED[k].groupby('fold').apply(sp3)
            linha['SP só navios'] = f"{s3.mean():.1f} ± {s3.std():.1f}"
        linhas.append(linha)
TAB_MOD = pd.DataFrame(linhas).set_index(['modelo', 'base'])[['SP 4 classes', 'SP só navios', 'folds com SP = 0'] + CLS]
display(TAB_MOD.round(1))
SP3 = {nome: PRED[k].groupby('fold').apply(sp3).mean() for k, nome in MODS.items()}
REC = {nome: {base: RES[(RES.modelo == k) & (RES.base == base)][[f'R_{c}' for c in CLS]].mean().values
              for base in ['IARA (teste)', 'UniqueShip']} for k, nome in MODS.items()}
"""

CONF_CODE = r"""
# Matriz de confusão na UniqueShip (soma dos 10 folds; % por linha = classe real)
fig, ax = plt.subplots(1, len(MODS), figsize=(3.6 * len(MODS), 3.4), squeeze=False)
CONF = {}
for a, (k, nome) in zip(ax[0], MODS.items()):
    d = PRED[k]
    cm = pd.crosstab(d.real, d.pred).reindex(index=range(4), columns=range(4), fill_value=0).values
    cm = 100 * cm / cm.sum(1, keepdims=True)
    CONF[nome] = cm
    a.imshow(cm, cmap='Blues', vmin=0, vmax=100)
    for i in range(4):
        for j in range(4):
            a.text(j, i, f'{cm[i, j]:.0f}', ha='center', va='center', color='white' if cm[i, j] > 55 else 'black', fontsize=9)
    a.set_xticks(range(4)); a.set_xticklabels(['S', 'M', 'L', 'BG']); a.set_yticks(range(4)); a.set_yticklabels(['S', 'M', 'L', 'BG'])
    a.set_xlabel('predito'); a.set_title(nome)
ax[0][0].set_ylabel('real')
plt.suptitle('Modelos do IARA na UniqueShip: % por classe real (10 folds somados)', y=1.03); plt.tight_layout(); plt.show()
BG_COMO = {nome: dict(zip(CLS, CONF[nome][3])) for nome in CONF}
"""

DIST_CODE = r"""
# Acerto por distância mínima e por CPA dentro/fora (MLP; só navios; 10 folds somados)
k0 = 'mlp' if 'mlp' in PRED else list(PRED)[0]
d = PRED[k0].merge(P[['dist_min', 'cpa_dentro']], left_on='passagem', right_index=True)
d = d[d.real < 3].copy()
d['acerto'] = d.pred == d.real
d['distância'] = pd.cut(d.dist_min, [0, 500, 1000, 1500, 2000], labels=['< 0,5 km', '0,5–1 km', '1–1,5 km', '1,5–2 km'])
DIST = (100 * d.groupby(['distância', 'real']).acerto.mean()).unstack().rename(columns=dict(enumerate(CLS)))
DIST_N = (d[d.fold == 0].groupby(['distância', 'real']).size().unstack().rename(columns=dict(enumerate(CLS))))
CPA = (100 * d.groupby(['cpa_dentro', 'real']).acerto.mean()).unstack().rename(
    columns=dict(enumerate(CLS)), index={True: 'CPA dentro', False: 'CPA fora'})
print('Recall (%) por distância mínima (MLP):'); display(DIST.round(1))
print('Nº de passagens em cada faixa:'); display(DIST_N)
print('Recall (%) com o CPA dentro e fora da passagem (MLP):'); display(CPA.round(1))
"""

TREINO_US_CODE = r"""
# Modelos treinados DENTRO da UniqueShip (5x2cv) e testados na metade de teste da UniqueShip
# split navio: nenhum navio (MMSI) no treino e no teste ao mesmo tempo; background agrupado por dia
# split passagem: o mesmo navio pode ter passagens no treino e no teste
RUS = pd.read_csv('reports/uniqueship/treino_us_resumo.csv')
RUS = RUS[RUS.base == 'UniqueShip (teste)']
NOMES = {'mlp': 'MLP', 'svm': 'SVM', 'rf': 'RF', 'bigru': 'BiGRU'}
PRED_US = {}
for s in ['navio', 'passagem']:
    for k in NOMES:
        f = f'reports/uniqueship/treino_us_{s}_{k}_pred.parquet'   # só existe quando os 10 folds do modelo terminaram
        if os.path.exists(f):
            d = pd.read_parquet(f)
            PRED_US[(s, k)] = d[d.base == 'UniqueShip (teste)']
SPLITS_US = sorted({s for s, _ in PRED_US}, key=['navio', 'passagem'].index)
linhas = []
for (s, k), d in PRED_US.items():
    r = RUS[(RUS.split == s) & (RUS.modelo == k)]
    ref = RES[(RES.modelo == k) & (RES.base == 'IARA (teste)')].SP   # mesmo modelo treinado e testado no IARA (split navio)
    linhas.append({'split': s, 'modelo': NOMES[k], 'SP': f'{r.SP.mean():.1f} ± {r.SP.std():.1f}'.replace('.', ','), 'SP médio': r.SP.mean(),
                   'folds com SP = 0': int((r.SP == 0).sum()), **{c: r[f'R_{c}'].mean() for c in CLS},
                   'ref.: SP no IARA (split navio)': ref.mean()})
TAB_US = pd.DataFrame(linhas).set_index(['split', 'modelo'])
display(TAB_US.drop(columns='SP médio').round(1))
N_US = PRED_US[(SPLITS_US[0], 'mlp')].groupby('real').size().rename(dict(enumerate(CLS)))
print('Passagens de teste por classe (soma dos 10 folds; cada passagem é testada 5 vezes):', N_US.to_dict())
"""

CONF_US_CODE = r"""
# Matriz de confusão (% por classe real, 10 folds somados), uma linha de figuras por split
CONF_US = {}
fig, ax = plt.subplots(len(SPLITS_US), 4, figsize=(14, 3.5 * len(SPLITS_US)), squeeze=False)
for i, s in enumerate(SPLITS_US):
    for j, k in enumerate(NOMES):
        a = ax[i][j]
        if (s, k) not in PRED_US:
            a.axis('off'); a.set_title(f'{NOMES[k]} (rodando)'); continue
        d = PRED_US[(s, k)]
        cm = pd.crosstab(d.real, d.pred).reindex(index=range(4), columns=range(4), fill_value=0).values
        cm = 100 * cm / cm.sum(1, keepdims=True)
        CONF_US[(s, NOMES[k])] = cm
        a.imshow(cm, cmap='Blues', vmin=0, vmax=100)
        for x in range(4):
            for y in range(4):
                a.text(y, x, f'{cm[x, y]:.0f}', ha='center', va='center', color='white' if cm[x, y] > 55 else 'black', fontsize=9)
        a.set_xticks(range(4)); a.set_xticklabels(['S', 'M', 'L', 'BG']); a.set_yticks(range(4)); a.set_yticklabels(['S', 'M', 'L', 'BG'])
        a.set_xlabel('predito'); a.set_title(f'{NOMES[k]}, split {s}')
    ax[i][0].set_ylabel('real')
plt.suptitle('Treino e teste na UniqueShip: % por classe real', y=1.01); plt.tight_layout(); plt.show()
"""

ASSIN_CODE = r"""
# Média das janelas NORM_L2 (o que os modelos veem) de cada passagem; depois média por navio (MMSI) ou, no background,
# por dia: um navio com muitas passagens não pesa mais que os outros. Gerado por scratch/uniqueship/assinatura_small.py
MP = pd.read_pickle('data/uniqueship_processed/lofar_norml2_medio_passagem.pkl')
PP = P.loc[MP.index]
grupo = np.where(PP.MMSI > 0, PP.MMSI.astype(str), 'bg_' + PP.t0.str[:10])
G = MP.groupby(grupo).mean()
CG = PP.classe.groupby(grupo).first().loc[G.index]
MEDS = {c: G[CG.values == c].values for c in CLS}
N_GRUPOS = CG.value_counts().reindex(CLS)

def cohen(a, b):   # tamanho de efeito por navio; > 0: a primeira classe tem mais energia relativa
    s = np.sqrt(((len(a) - 1) * a.var(0, ddof=1) + (len(b) - 1) * b.var(0, ddof=1)) / (len(a) + len(b) - 2))
    return (a.mean(0) - b.mean(0)) / s

OUTRAS = ['LARGE', 'BACKGROUND', 'MEDIUM']
D = pd.DataFrame({o: cohen(MEDS['SMALL'], MEDS[o]) for o in OUTRAS}, index=F)
BANDAS = [(8, 31), (31, 86), (86, 200), (200, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000)]
linhas = []
for lo, hi in BANDAS:
    sel = (F >= lo) & (F < hi)
    linhas.append({'banda (Hz)': f'{lo}–{hi}',
                   **{f'média {c} (×1000)': 1e3 * MEDS[c][:, sel].mean() for c in CLS},
                   **{f'd SMALL × {o}': cohen(MEDS['SMALL'][:, sel].mean(1, keepdims=True),
                                               MEDS[o][:, sel].mean(1, keepdims=True))[0] for o in OUTRAS}})
TAB_BANDAS = pd.DataFrame(linhas).set_index('banda (Hz)')

fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
for c in CLS:
    ax[0].plot(F, 1e3 * MEDS[c].mean(0), color=COR[c], lw=1.2, label=f'{c} ({N_GRUPOS[c]} {"dias" if c == "BACKGROUND" else "navios"})')
ax[0].set_xscale('log'); ax[0].set_xlabel('frequência (Hz)'); ax[0].set_ylabel('LOFAR NORM_L2 médio (×1000)')
ax[0].set_title('Espectro médio por classe (média por navio)'); ax[0].legend(fontsize=8)
for o in OUTRAS:
    ax[1].plot(F, D[o].rolling(5, center=True, min_periods=1).mean(), color=COR[o], lw=1.2, label=f'SMALL × {o}')
for a in ax:
    a.axvspan(31, 86, color='#1baf7a', alpha=0.08)
ax[1].axhline(0, color='k', lw=0.6)
for v in (0.8, -0.8):
    ax[1].axhline(v, color='k', lw=0.6, ls=':')
ax[1].set_xscale('log'); ax[1].set_xlabel('frequência (Hz)'); ax[1].set_ylabel("d de Cohen (média móvel de 5 faixas)")
ax[1].set_title('Onde o SMALL difere de cada classe (> 0: SMALL tem mais)'); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.show()
display(TAB_BANDAS.round(2))
"""

ERROS_US_CODE = r"""
# Os erros da MLP (split navio, teste UniqueShip, 10 folds) e a corcova de 31–86 Hz
# corcova = energia média em 31–86 Hz / energia média do espectro todo (NORM_L2); ~1 = sem corcova
PP = PP.assign(corcova=MP.loc[:, (F >= 31) & (F < 86)].mean(1).values / MP.mean(1).values)
e = PRED_US[('navio', 'mlp')].join(PP[['corcova', 'dist_min', 'length']], on='id')
e['real_c'], e['pred_c'] = e.real.map(dict(enumerate(CLS))), e.pred.map(dict(enumerate(CLS)))
ERROS = (e.groupby(['real_c', 'pred_c']).agg(passagens=('id', 'size'), corcova_mediana=('corcova', 'median'),
                                              comprimento_mediano_m=('length', 'median'), dist_min_mediana_m=('dist_min', 'median'))
         .rename_axis(['real', 'previsto']))
GRUPOS_ERR = [('LARGE', 'LARGE'), ('LARGE', 'SMALL'), ('SMALL', 'SMALL'), ('SMALL', 'LARGE'), ('MEDIUM', 'SMALL'), ('BACKGROUND', 'SMALL')]
fig, a = plt.subplots(figsize=(10, 3.8))
dados = [e[(e.real_c == r) & (e.pred_c == p)].corcova.dropna().values for r, p in GRUPOS_ERR]
bp = a.boxplot(dados, showfliers=False, patch_artist=True, widths=0.55)
for patch, (r, p) in zip(bp['boxes'], GRUPOS_ERR):
    patch.set_facecolor(COR[p]); patch.set_alpha(0.55)
a.set_xticklabels([f'{r} → {p}\n(n = {len(x)})' for (r, p), x in zip(GRUPOS_ERR, dados)], fontsize=8)
a.axhline(1, color='k', lw=0.6, ls=':')
a.set_ylabel('corcova 31–86 Hz (razão)'); a.set_title('MLP, split navio: corcova por classe real → prevista (cor = prevista)')
plt.tight_layout(); plt.show()
display(ERROS.round(2))
"""

PISTAS_CODE = r"""
# Pista POSITIVA de SMALL? Regressão logística na média NORM_L2 de cada passagem, validação cruzada agrupada por navio
# (5 folds), AUC (0,5 = acaso). Calculado por scratch/uniqueship/pistas_small.py
PIS = pd.read_csv('reports/uniqueship/pistas_small.csv').set_index('teste')
GLOBAL = PIS[PIS['passagens SMALL'].notna()]
display(GLOBAL.round(3))
por_banda = PIS[PIS['passagens SMALL'].isna()].AUC
BANDAS_P = [(8, 31), (31, 86), (86, 200), (200, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000)]
AUC_B = pd.DataFrame({o: [por_banda[f'SMALL x {o}, só {lo}-{hi} Hz'] for lo, hi in BANDAS_P]
                      for o in ['LARGE sem corcova', 'MEDIUM']}, index=[f'{lo}–{hi}' for lo, hi in BANDAS_P])
fig, a = plt.subplots(figsize=(10, 3.6))
x = np.arange(len(AUC_B)); w = 0.38
for i, (o, c) in enumerate([('LARGE sem corcova', COR['LARGE']), ('MEDIUM', COR['MEDIUM'])]):
    a.bar(x + (i - 0.5) * w, AUC_B[o], w * 0.92, color=c, label=f'SMALL × {o}')
a.axhline(0.5, color='k', lw=0.7, ls=':'); a.set_ylim(0.35, 0.85)
a.set_xticks(x); a.set_xticklabels(AUC_B.index, fontsize=8); a.set_xlabel('banda (Hz)'); a.set_ylabel('AUC (0,5 = acaso)')
a.set_title('Uma banda por vez: quanto ela sozinha separa o SMALL'); a.legend(fontsize=8)
plt.tight_layout(); plt.show()
"""


def _t_passagem(T):
    nv, ps = T.loc["navio"], T.loc["passagem"]
    comuns = [n for n in nv.index if n in ps.index]
    ganho = {n: ps.loc[n, "SP médio"] - nv.loc[n, "SP médio"] for n in comuns}
    linhas = "\n".join(f"* **{n}:** SP {nv.loc[n, 'SP']} → **{ps.loc[n, 'SP']}**; MEDIUM {br(nv.loc[n, 'MEDIUM'], 0)}% → "
                       f"{br(ps.loc[n, 'MEDIUM'], 0)}%, LARGE {br(nv.loc[n, 'LARGE'], 0)}% → {br(ps.loc[n, 'LARGE'], 0)}%."
                       for n in comuns)
    mp = ps["SP médio"].idxmax()
    return (
        f"\n\n**Split por navio → split por passagem:**\n\n{linhas}\n\n"
        f"* Todos os modelos sobem ({br(min(ganho.values()), 0)} a {br(max(ganho.values()), 0)} pontos de SP), e quase todo o "
        f"ganho vem do MEDIUM. No split por passagem o modelo já viu outras passagens do mesmo navio; com poucos navios "
        f"MEDIUM, a maioria dos MEDIUM do teste foi vista no treino. A melhora indica que o modelo "
        f"reconhece **o navio** (assinatura individual), não a classe: é a mesma inflação do split por gravação no IARA.\n"
        f"* Mesmo vendo o navio, o MEDIUM não passa de {br(ps.MEDIUM.max(), 0)}%. O número que vale para navios nunca vistos "
        f"é o do split por navio; o split por passagem é o controle. Melhor modelo no split por passagem: **{mp}**.")


def textos(ns):
    US, IA, EQ, EXTR = ns["US"], ns["IA"], ns["EQ"], ns["EXTR"]
    ppn, gpn = ns["PASS_POR_NAVIO"], ns["GRAV_POR_NAVIO"]
    ns["T_PASS"] = (
        f"**Leitura:**\n\n"
        f"* O piloto tem **{US.loc['MEDIUM', 'navios']:.0f} navios MEDIUM** ({br(US.loc['MEDIUM', 'horas'], 1)} h), contra "
        f"{IA.loc['MEDIUM', 'navios']:.0f} no IARA. SMALL e LARGE têm muito mais navios que no IARA "
        f"({US.loc['SMALL', 'navios']:.0f} e {US.loc['LARGE', 'navios']:.0f}).\n"
        f"* Duração mediana das passagens: {br(US.loc['SMALL', 'duração mediana (min)'], 1)} min (SMALL), "
        f"{br(US.loc['MEDIUM', 'duração mediana (min)'], 1)} (MEDIUM) e {br(US.loc['LARGE', 'duração mediana (min)'], 1)} (LARGE); "
        f"no IARA, {br(IA.loc['SMALL', 'duração mediana (min)'], 1)}, {br(IA.loc['MEDIUM', 'duração mediana (min)'], 1)} e "
        f"{br(IA.loc['LARGE', 'duração mediana (min)'], 1)} min. Só os LARGE da UniqueShip são mais curtos "
        f"(velocidade mediana de {br(ns['SOG']['LARGE'], 1)} nós, contra {br(ns['SOG']['SMALL'], 1)} dos SMALL: "
        f"possivelmente atravessam a área de cobertura mais rápido). {br(ns['PCT_2MIN'], 1)}% das passagens de navio "
        f"têm pelo menos 2 min: a base já foi montada assim.\n"
        f"* Cada navio tem poucas passagens (mediana de {ppn['SMALL']:.0f}, {ppn['MEDIUM']:.0f} e {ppn['LARGE']:.0f} por navio em "
        f"SMALL, MEDIUM e LARGE; no IARA, {gpn['SMALL']:.0f}, {gpn['MEDIUM']:.0f} e {gpn['LARGE']:.0f} gravações). "
        f"O teste precisa continuar separando por navio.\n"
        f"* **Os LARGE passam mais perto** do hidrofone (mediana de {US.loc['LARGE', 'distância mínima mediana (m)']:.0f} m, contra "
        f"~{US.loc['SMALL', 'distância mínima mediana (m)']:.0f} m dos SMALL e MEDIUM). Isso pode ajudar o LARGE e precisa ser olhado "
        f"junto com os acertos.\n"
        f"* O CPA (ponto mais próximo) acontece dentro da passagem em {US.loc['SMALL', 'CPA dentro (%)']:.0f}–"
        f"{US.loc['LARGE', 'CPA dentro (%)']:.0f}% dos casos; no IARA todas as gravações são centradas no CPA.")
    ns["T_EQ"] = (
        f"**Leitura:** recalcular o LOFAR do IARA reproduz o arquivo salvo (diferença máxima {br(ns['DIF_RECALC'], 3)}). "
        f"Levando a mesma gravação a 32 kHz e usando o caminho da UniqueShip, o LOFAR sai com o mesmo número de quadros e "
        f"diferença média de **{br(EQ['diferença absoluta média (dB)'], 3)} dB** (correlação {br(EQ['correlação ponto a ponto'], 4)}). "
        f"A diferença fica maior só perto de 8 kHz ({br(EQ['diferença média acima de 7,5 kHz (dB)'], 3)} dB acima de 7,5 kHz, "
        f"contra {br(EQ['diferença média abaixo de 7,5 kHz (dB)'], 3)} dB abaixo), onde os dois filtros de decimação cortam de "
        f"forma um pouco diferente. **Conclusão: o LOFAR da UniqueShip está na mesma escala, grade e processamento do IARA.** "
        f"O que continua diferente é o local, o hidrofone e o ruído de fundo, que nenhum processamento iguala.")
    n_ok = int(EXTR.passagens.sum()); n_tot = int(EXTR.de.sum())
    corr = ns["CORR"]; banda = ns["BANDA"]
    falt = [c for c in ns["CLS"] if EXTR.loc[c, "passagens"] == 0]
    ns["T_EXTR"] = (f"Extraídas: **{n_ok} de {n_tot} passagens** do piloto "
                    f"({br(EXTR.horas.sum(), 1)} h)." + (f" Ainda sem dados: {', '.join(falt)} (zips não baixados)." if falt else ""))
    linhas = "\n".join(f"* {c}: correlação de {br(corr.loc[c].iloc[0], 2)}; nível de 31–86 Hz menos o de 86–250 Hz: "
                       f"{br(banda.loc[c, 'IARA'], 2)} dB no IARA e {br(banda.loc[c, 'UniqueShip'], 2)} dB na UniqueShip." for c in corr.index)
    ns["T_MEDIO"] = (
        f"**Leitura:** o formato do espectro médio por classe nas duas bases, até 2 kHz:\n\n{linhas}\n\n"
        f"Diferenças aqui misturam a classe com o local: hidrofone, profundidade e ruído do Estreito da Geórgia contra o do IARA. "
        f"Por isso a comparação justa é **dentro** de cada base (SMALL × MEDIUM × LARGE na UniqueShip), e o teste dos "
        f"modelos do IARA na UniqueShip mede quanto eles dependem do local.")
    MODS, rec, sp3 = ns["MODS"], ns["REC"], ns["SP3"]
    melhor = max(sp3, key=sp3.get)
    linhas = "\n".join(
        f"* **{n}:** recall SMALL {br(rec[n]['UniqueShip'][0], 0)}% (IARA {br(rec[n]['IARA (teste)'][0], 0)}%), "
        f"MEDIUM {br(rec[n]['UniqueShip'][1], 0)}% ({br(rec[n]['IARA (teste)'][1], 0)}%), "
        f"LARGE {br(rec[n]['UniqueShip'][2], 0)}% ({br(rec[n]['IARA (teste)'][2], 0)}%), "
        f"BACKGROUND {br(rec[n]['UniqueShip'][3], 0)}% ({br(rec[n]['IARA (teste)'][3], 0)}%); SP só navios {br(sp3[n], 1)}."
        for n in MODS.values())
    bg = ns["BG_COMO"]
    nb = next(iter(bg))
    ns["T_MODELOS"] = (
        f"**Leitura** (entre parênteses, o mesmo modelo no teste do IARA):\n\n{linhas}\n\n"
        f"* O **background da UniqueShip quase não é reconhecido**: na {nb}, {br(bg[nb]['SMALL'], 0)}% das passagens de "
        f"background viram SMALL, {br(bg[nb]['MEDIUM'], 0)}% MEDIUM e {br(bg[nb]['LARGE'], 0)}% LARGE. Como o SP de 4 classes "
        f"zera quando uma classe tem recall 0, ele cai a 0 em vários folds; o **SP só das 3 classes de navio** mostra "
        f"melhor o que sobra do aprendizado sobre tamanho.\n"
        f"* Maior SP só de navios: **{melhor}** ({br(sp3[melhor], 1)}). Para referência, chutar ao acaso entre 4 classes "
        f"daria recall de ~25% em cada uma.\n"
        f"* Os recalls variam muito de fold para fold. Cada fold é um modelo treinado com outra metade dos navios do "
        f"IARA, então o desempenho na UniqueShip depende de quais navios do IARA entraram no treino.")
    D, C = ns["DIST"], ns["CPA"]
    ns["T_DIST"] = (
        f"**Leitura:** o LARGE acerta {br(D['LARGE'].iloc[0], 0)}% abaixo de 0,5 km e {br(D['LARGE'].iloc[-1], 0)}% entre 1,5 e "
        f"2 km; o SMALL, {br(D['SMALL'].iloc[0], 0)}% e {br(D['SMALL'].iloc[-1], 0)}%; o MEDIUM, {br(D['MEDIUM'].iloc[0], 0)}% "
        f"e {br(D['MEDIUM'].iloc[-1], 0)}% (poucas passagens MEDIUM por faixa: ver a contagem). Com o CPA dentro da "
        f"passagem, os recalls são {br(C.loc['CPA dentro', 'SMALL'], 0)} / {br(C.loc['CPA dentro', 'MEDIUM'], 0)} / "
        f"{br(C.loc['CPA dentro', 'LARGE'], 0)}% (S/M/L); com o CPA fora, {br(C.loc['CPA fora', 'SMALL'], 0)} / "
        f"{br(C.loc['CPA fora', 'MEDIUM'], 0)} / {br(C.loc['CPA fora', 'LARGE'], 0)}%.")
    T, CU = ns["TAB_US"], ns["CONF_US"]
    sv = ns["SPLITS_US"][0]
    tn = T.loc[sv]
    mel = tn["SP médio"].idxmax()
    m2s = [CU[(sv, n)][1, 0] for n in tn.index]
    colm = [CU[(sv, n)][[0, 2, 3], 1].max() for n in tn.index]
    linhas = "\n".join(f"* **{n}:** SP {tn.loc[n, 'SP']}, recalls {br(tn.loc[n, 'SMALL'], 0)} / {br(tn.loc[n, 'MEDIUM'], 0)} / "
                       f"{br(tn.loc[n, 'LARGE'], 0)} / {br(tn.loc[n, 'BACKGROUND'], 0)}% (S/M/L/BG), "
                       f"{tn.loc[n, 'folds com SP = 0']} folds com SP = 0." for n in tn.index)
    rec_out = tn[["SMALL", "LARGE", "BACKGROUND"]]
    ns["T_US"] = (
        f"**Leitura (split por {sv}):**\n\n{linhas}\n\n"
        f"* SMALL, LARGE e BACKGROUND ficam entre {br(rec_out.values.min(), 0)}% e {br(rec_out.values.max(), 0)}% em todos os "
        f"modelos, mesmo sem nenhum navio do teste no treino. **O que derruba o SP é o MEDIUM** (recall de "
        f"{br(tn.MEDIUM.min(), 0)}% a {br(tn.MEDIUM.max(), 0)}%): o SP usa a média geométrica dos recalls e zera quando uma "
        f"classe fica em 0.\n"
        f"* **O MEDIUM vira SMALL**: de {br(min(m2s), 0)}% a {br(max(m2s), 0)}% das passagens MEDIUM, conforme o modelo. "
        f"E os modelos quase nunca respondem MEDIUM: no máximo {br(max(colm), 0)}% de qualquer outra classe vai para MEDIUM. "
        f"O MEDIUM tem só {US.loc['MEDIUM', 'navios']:.0f} navios no piloto.\n"
        f"* Melhor modelo: **{mel}** (SP {tn.loc[mel, 'SP']}); o mesmo modelo treinado e testado no IARA, também por navio, "
        f"tem SP {br(tn.loc[mel, 'ref.: SP no IARA (split navio)'], 1)}. O nível é parecido, mas o perfil é outro: na "
        f"UniqueShip as demais classes vão bem e só o MEDIUM falha."
        + (_t_passagem(T) if "passagem" in ns["SPLITS_US"] else
           "\n\n*O split por passagem ainda está rodando; ele entra aqui quando terminar.*"))
    TB, NG = ns["TAB_BANDAS"], ns["N_GRUPOS"]
    dmax_med = ns["D"]["MEDIUM"].abs().max()
    ns["T_ASSIN"] = (
        f"**Leitura** (d de Cohen por navio: {NG['SMALL']} SMALL, {NG['MEDIUM']} MEDIUM, {NG['LARGE']} LARGE, "
        f"{NG['BACKGROUND']} dias de background; |d| > 0,8 é considerado grande):\n\n"
        f"* **SMALL × LARGE:** a maior diferença é a **falta da corcova** de 31–86 Hz (d = {br(TB.loc['31–86', 'd SMALL × LARGE'], 2)}). "
        f"O SMALL tem algo próprio em 200–500 Hz (d = {br(TB.loc['200–500', 'd SMALL × LARGE'], 2)}), mais fraco.\n"
        f"* **SMALL × BACKGROUND:** aqui o SMALL tem assinatura positiva: mais energia em 86–200 Hz "
        f"(d = {br(TB.loc['86–200', 'd SMALL × BACKGROUND'], 2)}) e em banda larga acima de 500 Hz "
        f"(d = {br(TB.loc['2000–4000', 'd SMALL × BACKGROUND'], 2)} em 2–4 kHz), e menos abaixo de 31 Hz "
        f"(d = {br(TB.loc['8–31', 'd SMALL × BACKGROUND'], 2)}). Banda larga em alta frequência é compatível com cavitação de "
        f"hélices pequenas e rápidas (hipótese, não verificada).\n"
        f"* **SMALL × MEDIUM:** nenhuma faixa passa de |d| = {br(dmax_med, 2)}. Na forma do espectro, os dois são "
        f"praticamente iguais, o que explica o MEDIUM virar SMALL.\n\n"
        f"O NORM_L2 mede a **forma** do espectro, não o nível: diferenças de nível absoluto (barco pequeno mais silencioso, "
        f"por exemplo) não aparecem aqui.")
    E = ns["ERROS"]
    ns["T_ERROS"] = (
        f"**Leitura:** a corcova funciona como uma chave. LARGE acertados têm corcova mediana de "
        f"{br(E.loc[('LARGE', 'LARGE'), 'corcova_mediana'], 2)}; os LARGE que viram SMALL, "
        f"{br(E.loc[('LARGE', 'SMALL'), 'corcova_mediana'], 2)} (sem corcova), e são navios menores "
        f"({E.loc[('LARGE', 'SMALL'), 'comprimento_mediano_m']:.0f} m de mediana contra "
        f"{E.loc[('LARGE', 'LARGE'), 'comprimento_mediano_m']:.0f} m). No sentido inverso, os SMALL que viram LARGE têm corcova "
        f"de {br(E.loc[('SMALL', 'LARGE'), 'corcova_mediana'], 2)} (barcos de ~{E.loc[('SMALL', 'LARGE'), 'comprimento_mediano_m']:.0f} m "
        f"com energia em baixa frequência). Entre SMALL e LARGE, portanto, o modelo diz SMALL sobretudo pela **ausência** da "
        f"corcova; contra o background, o SMALL tem traços próprios (seção anterior).")
    GL, AB = ns["GLOBAL"].AUC, ns["AUC_B"]
    bl = AB["LARGE sem corcova"].idxmax()
    ns["T_PISTAS"] = (
        f"**Leitura:**\n\n"
        f"* Contra o LARGE **com** corcova, o espectro separa quase perfeitamente (AUC "
        f"{br(GL['SMALL x LARGE com corcova (referência)'], 2)}). Contra o LARGE **sem** corcova "
        f"({ns['GLOBAL'].loc['SMALL x LARGE sem corcova', 'navios outra']:.0f} navios), o resto do espectro quase não separa "
        f"(AUC {br(GL['SMALL x LARGE sem corcova'], 2)}; só acima de 100 Hz, {br(GL['SMALL x LARGE sem corcova, só > 100 Hz'], 2)}). "
        f"Contra o MEDIUM, {br(GL['SMALL x MEDIUM'], 2)}: perto do acaso.\n"
        f"* Uma banda por vez, a melhor contra o LARGE sem corcova é **{bl} Hz** (AUC {br(AB.loc[bl, 'LARGE sem corcova'], 2)}), "
        f"candidata a pista positiva de SMALL. Mas o modelo com o espectro inteiro fica bem abaixo disso: a informação "
        f"existe, porém fraca e diluída em 1024 faixas, e pode ser específica de poucos navios. Precisa ser confirmada.\n"
        f"* Contra o MEDIUM, nenhuma banda passa de {br(AB['MEDIUM'].max(), 2)}.\n\n"
        f"**Por que a média do LOFAR pode esconder pistas de SMALL:** barcos pequenos têm motor de rotação alta, então as "
        f"linhas tonais (eixo, passagem das pás) tendem a cair em frequências mais altas, mas **em frequências diferentes "
        f"para cada barco**; na média de muitos navios, elas se espalham. A corcova do LARGE sobrevive à média porque cai "
        f"sempre na mesma região. Próximo teste: descritores que não dependem da posição da linha (número e força das "
        f"linhas tonais, frequência fundamental) e o **DEMON**, que mede a rotação do eixo e das pás.")
    ns["CONCLUSOES"] = (
        "## Conclusões e próximos passos\n\n"
        "* As passagens da UniqueShip foram montadas e o LOFAR foi extraído com os mesmos parâmetros do IARA; a equivalência "
        "foi conferida numa gravação do próprio IARA.\n"
        "* O piloto tem quase o mesmo número de navios MEDIUM que o IARA, e muito mais SMALL e LARGE, mas em passagens curtas.\n"
        f"* Os modelos LOFAR do IARA, sem ver nenhum dado da UniqueShip, mantêm parte do acerto em SMALL e LARGE, perdem "
        f"mais em MEDIUM e quase não reconhecem o background de lá (maior SP só de navios: {melhor}, {br(sp3[melhor], 1)}). "
        f"O que o modelo aprende no IARA mistura o navio com o local de gravação.\n"
        f"* Treinados dentro da UniqueShip (split por navio), os modelos acertam bem SMALL, LARGE e background; o SP é "
        f"limitado pelo MEDIUM, que vira SMALL. Melhor modelo: {mel} (SP {tn.loc[mel, 'SP']}).\n"
        "* No LOFAR, o SMALL se separa do LARGE sobretudo pela ausência da corcova de 31–86 Hz, do background por energia "
        "de banda larga acima de 500 Hz, e praticamente não se separa do MEDIUM.\n"
        "* Próximos passos: (1) comparar com o split por passagem; (2) testar no IARA os modelos treinados na UniqueShip "
        "(já salvos em `results/trainings/uniqueship/`); (3) o DEMON da UniqueShip, com os parâmetros do IARA (`scratch/uniqueship/extrair_demon.py`), e depois o MEL.")


def celulas(ns):
    return [
        md("# UniqueShip: passagens e LOFAR com os parâmetros do IARA\n\n"
           "Piloto com 22 zips da UniqueShip (ONC, Estreito da Geórgia, Canadá): todos os zips com navios MEDIUM e 2 de "
           "background. Este notebook mostra (1) como os trechos de 5 s viraram passagens, (2) o ajuste dos parâmetros do "
           "LOFAR para 32 kHz, (3) o LOFAR extraído, (4) os modelos LOFAR do IARA testados na UniqueShip, (5) os mesmos modelos treinados dentro da UniqueShip e (6) se o SMALL tem assinatura própria no LOFAR.\n\n"
           "Scripts: `scratch/uniqueship/montar_passagens.py` (passagens) e `scratch/uniqueship/extrair_lofar.py` (LOFAR). "
           "Gerador: `notebooks/src/generate_uniqueship_lofar_notebook.py`."),
        code(SETUP_CODE),
        md("## 1. Passagens\n\n"
           "Cada `.wv` da UniqueShip tem só 5 s. Uma **passagem** junta os trechos de um mesmo navio (MMSI), no mesmo "
           "hidrofone, em que cada trecho começa onde o anterior termina. É o equivalente a uma gravação do IARA.\n\n"
           "O tamanho vem do AIS, com a mesma limpeza usada para escolher o piloto: saem navios sem comprimento, com "
           "menos de 5 m (erro de AIS) ou com comprimento variando mais de 10% entre trechos. Classes: SMALL < 50 m, "
           "MEDIUM 50–100 m, LARGE ≥ 100 m.\n\n"
           "*CPA dentro*: a menor distância não está no primeiro nem no último trecho, ou seja, o navio passou pelo ponto "
           "mais próximo durante a passagem. *Já baixado*: zips no disco (faltam 4 dos 22)."),
        code(PASSAGENS_CODE),
        code(FIG_PASS_CODE),
        md(ns["T_PASS"]),
        md("## 2. Parâmetros do LOFAR\n\n"
           "| | IARA | UniqueShip |\n|---|---|---|\n"
           "| áudio | 48 kHz, 16 bits | 32 kHz, 32 bits (WavPack) |\n"
           "| decimação | 3 → 16 kHz | **2** → 16 kHz |\n"
           "| FFT | 2048 pontos, Hanning, sem sobreposição (0,128 s) | igual |\n"
           "| LOFAR | 20·log10 − TPSW, valores < −0,2 zerados | igual |\n"
           "| integração | média de 4 quadros (0,512 s) | igual |\n"
           "| saída | 1024 faixas de 7,8 Hz (7,8 Hz a 8 kHz), 1 espectro a cada 0,512 s | igual |\n\n"
           "Como os dois chegam a 16 kHz, a grade de frequência e de tempo é **idêntica**. A conta usa a própria função do "
           "IARA (`SpectralAnalysis.LOFAR.apply`). O LOFAR é salvo sem normalização (como em "
           "`lofar_bc15…`); a NORM_L2 por quadro que os modelos usam (`lofar_c5de…`) é aplicada na leitura. A amplitude "
           "absoluta (16 × 32 bits) não importa: a TPSW subtrai o fundo em dB.\n\n"
           "Passagens com mais de ~2,5 min são processadas em blocos de ~150 s (múltiplo exato de 0,512 s), para caber na "
           "memória."),
        md("## 3. Equivalência\n\nUma gravação do IARA é reamostrada para 32 kHz e passa pelo mesmo código que extraiu a "
           "UniqueShip. Se o caminho estiver certo, o resultado deve ser praticamente igual ao LOFAR salvo do IARA."),
        code(EQUIV_CODE),
        md(ns["T_EQ"]),
        md("## 4. O LOFAR da UniqueShip"),
        code(LOFAR_CODE),
        md(ns["T_EXTR"]),
        md("### Exemplos\n\nUma passagem por classe, com o CPA dentro da passagem e distância mínima perto da mediana da "
           "classe (0–2 kHz)."),
        code(EXEMPLOS_CODE),
        md("### Espectro médio por classe"),
        code(MEDIO_CODE),
        md(ns["T_MEDIO"]),
        md("## 5. Dados do piloto\n\nPassagens, horas e janelas de 5,12 s (a entrada dos modelos) por classe, por zip, "
           "por hidrofone e por tipo de navio no AIS."),
        code(DADOS_CODE),
        md("## 6. Modelos LOFAR do IARA na UniqueShip\n\n"
           "Cada modelo (MLP, SVM, RF, BiGRU) é treinado nos **10 folds do split por navio do IARA** "
           "(`reports/split_navio/folds.csv`), com os mesmos hiperparâmetros e a mesma entrada dos experimentos "
           "`multirep/split_navio_*_lofar_4c` (LOFAR NORM_L2, janelas de 5,12 s). Cada modelo treinado é aplicado "
           "(1) à sua metade de teste do IARA, que reproduz os resultados salvos, e (2) a **todas** as passagens da "
           "UniqueShip, sem nenhum dado de lá no treino. Voto por passagem = classe mais votada entre as janelas. "
           "Script: `scratch/uniqueship/avaliar_lofar_iara.py`."),
        code(MODELOS_CODE),
        code(CONF_CODE),
        md(ns["T_MODELOS"]),
        md("### Acerto por distância e por CPA"),
        code(DIST_CODE),
        md(ns["T_DIST"]),
        md("## 7. Treino e teste dentro da UniqueShip\n\n"
           "Os mesmos modelos, hiperparâmetros e entrada da seção 6, agora **treinados na UniqueShip** em 5x2cv "
           "(StratifiedGroupKFold, 5 repetições × 2 metades), e testados na metade de teste da própria UniqueShip.\n\n"
           "* **split por navio:** nenhum navio (MMSI) aparece no treino e no teste ao mesmo tempo; o background é agrupado "
           "por dia;\n"
           "* **split por passagem:** o mesmo navio pode ter passagens nos dois lados (controle: quanto o modelo ganha quando "
           "já viu o navio).\n\n"
           "A coluna de referência é o SP do mesmo modelo treinado e testado no IARA (split por navio, seção 6). "
           "Os modelos de cada fold estão salvos em `results/trainings/uniqueship/<split>/<modelo>/`. "
           "Script: `scratch/uniqueship/treinar_uniqueship.py`."),
        code(TREINO_US_CODE),
        code(CONF_US_CODE),
        md(ns["T_US"]),
        md("## 8. O SMALL tem assinatura própria no LOFAR?\n\n"
           "Pergunta: o modelo diz SMALL porque reconhece algo do SMALL, ou porque a passagem não se encaixa no LARGE "
           "(sem a corcova de 31–86 Hz)? Compara-se o espectro que os modelos recebem (LOFAR NORM_L2), com a média feita "
           "**por navio**, e mede-se a diferença entre classes em cada faixa pelo d de Cohen. A faixa verde marca 31–86 Hz."),
        code(ASSIN_CODE),
        md(ns["T_ASSIN"]),
        md("### Os erros da MLP e a corcova"),
        code(ERROS_US_CODE),
        md(ns["T_ERROS"]),
        md("### Há pista positiva de SMALL, além da falta de corcova?\n\n"
           "Se o SMALL tem algo próprio, ele deve se separar também dos LARGE **sem** corcova (corcova < 1,3), que são "
           "justamente os que a MLP chama de SMALL. Teste com regressão logística na média de cada passagem, validação "
           "cruzada agrupada por navio, medida pela AUC (0,5 = acaso, 1 = separação perfeita)."),
        code(PISTAS_CODE),
        md(ns["T_PISTAS"]),
        md(ns["CONCLUSOES"]),
    ]


def build():
    filename = os.path.join(NOTEBOOKS_DIR, "45_uniqueship_lofar.ipynb")
    ns = {}
    for src in (SETUP_CODE, PASSAGENS_CODE, FIG_PASS_CODE, EQUIV_CODE, LOFAR_CODE, EXEMPLOS_CODE, MEDIO_CODE,
                DADOS_CODE, MODELOS_CODE, CONF_CODE, DIST_CODE, TREINO_US_CODE, CONF_US_CODE, ASSIN_CODE, ERROS_US_CODE, PISTAS_CODE):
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
