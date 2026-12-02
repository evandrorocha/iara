"""
Gera notebooks/51_corcova_uniqueship_iara.ipynb: o que é a corcova de 31–86 Hz e como ela aparece em SMALL, MEDIUM,
LARGE e BACKGROUND na UniqueShip e no IARA.

Passos:
  1. espectro médio NORM_L2 por classe nas duas bases (zoom 10–300 Hz)
  2. índice de corcova por classe e base (distribuição, % com corcova)
  3. corcova e decisão do modelo (MLP LOFAR, split por navio): para onde vai cada classe conforme a corcova; quanto da
     diferença de recall do SMALL (UniqueShip × IARA) a corcova explica
  4. corcova no SMALL: tipo de barco, comprimento, velocidade, distância, consistência por navio
  5. corcova ao longo do tempo (UniqueShip): por ano e por mês, nas 4 classes, com o fundo novo 2018–2022;
     tráfego simultâneo no hidrofone
  6. IARA: por campanha (A–D) e por condição do mar, vento e chuva
  7. discussão

Fontes (nenhum número digitado à mão):
  data/uniqueship_processed/lofar_norml2_medio_passagem.pkl (piloto) e fundo1822_medios_lofar.pkl (fundo 2018–2022)
  data/iara_processed/lofar_norml2_medio_gravacao.pkl; src/iara/dataset_info/iara.csv (metadata())
  data/uniqueship/piloto_passagens.csv, fundo_2018_2022/piloto_passagens.csv, ONC_segments_5s/metadata_5s.csv
  reports/uniqueship/hht_us_lofar20_mlp_pred.parquet e lofar_iara_iara_mlp_pred.parquet (previsões MLP LOFAR)

Rodar na raiz:  python notebooks/src/generate_corcova_notebook.py
Executar o notebook (nbclient) em -w notebooks.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("MPLBACKEND", "Agg")
from generate_eda_lofar_notebook import md, code, run  # noqa: E402

NOTEBOOKS_DIR = os.path.abspath(os.path.join(HERE, ".."))

SETUP_CODE = r'''
import os, sys, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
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
COR = {'SMALL': '#2a78d6', 'MEDIUM': '#eb6834', 'LARGE': '#1baf7a', 'BACKGROUND': '#eda100'}
CORB = {'IARA': '#d65a2a', 'UniqueShip': '#2a78d6'}
FL = (np.arange(1024) + 1) * 7.8125
LIM = 1.3  # "com corcova": corcova >= 1,3 (como nos notebooks 47 e 48)
br = lambda x, nd=1: f'{x:.{nd}f}'.replace('.', ',')


def corcova(M):
    """energia média em 31–86 Hz ÷ média do espectro inteiro (espectro médio NORM_L2)"""
    return M.loc[:, (FL >= 31) & (FL < 86)].mean(1) / M.mean(1)


# UniqueShip: passagens do piloto (4 classes) + fundo novo 2018–2022
MU = pd.read_pickle('data/uniqueship_processed/lofar_norml2_medio_passagem.pkl')
MN = pd.read_pickle('data/uniqueship_processed/fundo1822_medios_lofar.pkl'); MN.columns = MU.columns
PU = pd.read_csv('data/uniqueship/piloto_passagens.csv', index_col='passagem')
PU = PU[PU.completa & PU.classe.isin(CLS)].loc[lambda d: d.index.isin(MU.index)]
PU['fonte'] = 'piloto'
PN = pd.read_csv('data/uniqueship/fundo_2018_2022/piloto_passagens.csv', index_col='passagem').loc[lambda d: d.index.isin(MN.index)]
PN['fonte'] = 'fundo 2018–22'
PU = pd.concat([PU, PN[PU.columns]])
MU = pd.concat([MU, MN]).loc[PU.index]
PU['corcova'] = corcova(MU).values
PU['t0'] = pd.to_datetime(PU.t0)
PU['ano'], PU['mes'] = PU.t0.dt.year, PU.t0.dt.month
PU['grupo'] = np.where(PU.classe == 'BACKGROUND', 'dia_' + PU.t0.dt.date.astype(str), PU.MMSI.astype(str))
# IARA
MI = pd.read_pickle('data/iara_processed/lofar_norml2_medio_gravacao.pkl')
PI = metadata()
PI['classe'] = PI.Target.map(dict(enumerate(CLS)))
PI['corcova'] = corcova(MI).reindex(PI.index).values
PI['grupo'] = np.where(PI['Ship ID'] == '-', 'bg_' + PI.index.astype(str), PI['Ship ID'])
for D in (PU, PI):
    D['com'] = D.corcova >= LIM
print(f'UniqueShip: {len(PU)} passagens ({(PU.fonte == "fundo 2018–22").sum()} do fundo novo); IARA: {len(PI)} gravações')
'''

ESPEC_CODE = r'''
# Espectro médio NORM_L2 por classe: média das passagens/gravações de cada navio (fundo: de cada dia/gravação),
# depois média entre navios. Faixa da corcova sombreada.
fig, axs = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
for ax, (base, D, M) in zip(axs, [('IARA', PI, MI.loc[PI.index]), ('UniqueShip', PU, MU)]):
    ax.axvspan(31, 86, color='#e4e3df', lw=0)
    for c in CLS:
        S = D[D.classe == c]
        m = M.loc[S.index].groupby(S.grupo.values).mean().mean().values
        ax.plot(FL, 1000 * m, color=COR[c], lw=2, label=f'{c} ({S.grupo.nunique()} navios/dias)')
    ax.set_xscale('log'); ax.set_xlim(10, 300); ax.set_title(base); ax.set_xlabel('frequência (Hz)')
    ax.legend(fontsize=8)
axs[0].set_ylabel('LOFAR NORM_L2 (×1000)')
plt.tight_layout(); plt.show()
'''

INDICE_CODE = r'''
# Índice de corcova por classe e base
D = pd.concat([PI[['classe', 'corcova', 'com', 'grupo']].assign(base='IARA'),
               PU[['classe', 'corcova', 'com', 'grupo']].assign(base='UniqueShip')])
fig, ax = plt.subplots(figsize=(10, 3.6))
pos = 0; ticks = []
for c in CLS:
    for b in ['IARA', 'UniqueShip']:
        v = D[(D.classe == c) & (D.base == b)].corcova
        bp = ax.boxplot(v, positions=[pos], widths=0.6, showfliers=False, patch_artist=True)
        bp['boxes'][0].set_facecolor(CORB[b]); bp['medians'][0].set_color('k')
        pos += 1
    ticks.append(pos - 1.5); pos += 0.8
ax.axhline(LIM, color='gray', ls='--', lw=1); ax.set_xticks(ticks, CLS); ax.set_ylabel('corcova (31–86 Hz ÷ média)')
ax.set_title('Índice de corcova (caixa: IARA laranja, UniqueShip azul; tracejado: limiar 1,3)')
plt.tight_layout(); plt.show()
DESC = D.groupby(['classe', 'base']).agg(**{'passagens/gravações': ('corcova', 'size'), 'navios/dias': ('grupo', 'nunique'),
                                            'corcova mediana': ('corcova', 'median'), '% com corcova': ('com', 'mean')})
DESC['% com corcova'] *= 100
# % com corcova com peso igual por navio (um navio com muitas passagens não pesa mais)
DESC['% com corcova (média por navio)'] = D.groupby(['classe', 'base', 'grupo']).com.mean().groupby(level=[0, 1]).mean() * 100
DESC = DESC.loc[CLS]
display(DESC.round(2))
'''

MODELO_CODE = r'''
# Para onde o modelo manda cada classe, conforme a corcova (MLP LOFAR, split por navio, 10 folds; cada base com seu
# próprio treino). Uma linha por (fold, passagem/gravação de teste).
U = pd.read_parquet('reports/uniqueship/hht_us_lofar20_mlp_pred.parquet')
U = U[U.base == 'UniqueShip (teste)']
I = pd.read_parquet('reports/uniqueship/lofar_iara_iara_mlp_pred.parquet')
Q = pd.concat([U.assign(base='UniqueShip', corcova=U.id.map(PU.corcova).values),
               I.assign(base='IARA', corcova=I.id.map(PI.corcova).values)], ignore_index=True).dropna(subset=['corcova'])
FAIXAS, ROT = [0, 1.0, 1.3, 2.0, 3.0, np.inf], ['< 1,0', '1,0–1,3', '1,3–2,0', '2,0–3,0', '≥ 3,0']
Q['faixa'] = pd.cut(Q.corcova, FAIXAS, labels=ROT, right=False)
Q['real_n'], Q['pred_n'] = Q.real.map(dict(enumerate(CLS))), Q.pred.map(dict(enumerate(CLS)))
fig, axs = plt.subplots(2, 4, figsize=(14, 5.6), sharey=True)
for j, c in enumerate(CLS):
    for i, b in enumerate(['IARA', 'UniqueShip']):
        q = Q[(Q.base == b) & (Q.real_n == c)]
        T = pd.crosstab(q.faixa, q.pred_n, normalize='index').reindex(index=ROT, columns=CLS).fillna(0) * 100
        n = q.faixa.value_counts().reindex(ROT).fillna(0)
        bot = np.zeros(len(ROT))
        for p in CLS:
            axs[i, j].bar(range(len(ROT)), T[p].values, bottom=bot, color=COR[p], label=p, width=0.8)
            bot += T[p].values
        axs[i, j].set_xticks(range(len(ROT)), [f'{r}\n(n={int(k)})' for r, k in zip(ROT, n)], fontsize=7)
        axs[i, j].set_title(f'{c} real — {b}', fontsize=9)
axs[0, 0].set_ylabel('% predito (IARA)'); axs[1, 0].set_ylabel('% predito (UniqueShip)')
axs[0, 0].legend(fontsize=7, loc='lower left')
plt.suptitle('Decisão do modelo por faixa de corcova (cores = classe predita)', y=1.0); plt.tight_layout(); plt.show()

# SMALL: quanto da diferença de recall a corcova explica (padronização direta pela distribuição da outra base)
S = Q[Q.real_n == 'SMALL']
rec = S.groupby(['base', 'faixa'], observed=False).apply(lambda g: (g.pred_n == 'SMALL').mean() * 100).unstack(0)
dist = S.groupby(['base', 'faixa'], observed=False).size().unstack(0)
dist = dist / dist.sum()
REC_OBS = S.groupby('base').apply(lambda g: (g.pred_n == 'SMALL').mean() * 100)
REC_PAD = {'UniqueShip': (rec['UniqueShip'] * dist['IARA']).sum(), 'IARA': (rec['IARA'] * dist['UniqueShip']).sum()}
FRAC = (REC_OBS['UniqueShip'] - REC_PAD['UniqueShip']) / (REC_OBS['UniqueShip'] - REC_OBS['IARA'])
REC_SM = (S.assign(sm=S.pred_n.isin(['SMALL', 'MEDIUM'])).groupby(['base', 'faixa'], observed=False).sm.mean() * 100).unstack(0)
display(pd.DataFrame({'recall SMALL IARA': rec['IARA'], 'recall SMALL UniqueShip': rec['UniqueShip'],
                      'SMALL+MEDIUM IARA': REC_SM['IARA'], 'SMALL+MEDIUM UniqueShip': REC_SM['UniqueShip'],
                      '% dos SMALL IARA': dist['IARA'] * 100, '% dos SMALL UniqueShip': dist['UniqueShip'] * 100}).round(1))
print(f"recall SMALL observado: UniqueShip {br(REC_OBS['UniqueShip'])}, IARA {br(REC_OBS['IARA'])}; "
      f"com a corcova da outra base: UniqueShip {br(REC_PAD['UniqueShip'])}, IARA {br(REC_PAD['IARA'])}")
'''

SMALL_CODE = r'''
# Corcova no SMALL: tipo de barco, comprimento, velocidade, distância; consistência por navio
SU, SI = PU[PU.classe == 'SMALL'].copy(), PI[PI.classe == 'SMALL'].copy()
def por(df, col, nav):
    t = df.groupby(col, observed=True).agg(passagens=('corcova', 'size'), navios=(nav, 'nunique'), pct=('com', 'mean'))
    t['pct'] *= 100
    return t.rename(columns={'pct': '% com corcova'})
TIPOS = [('Rebocador', 'tug', 'Tug'), ('Pesca', 'fishing', 'Fishing Vessel'), ('Lazer', 'pleasurecraft', 'Pleasure Craft'),
         ('Prático', 'pilotvessel', 'Pilot Vessel'), ('Veleiro', 'sailing', None), ('Passageiros', 'passengership', 'Passenger Ship')]
tu, ti = por(SU, 'label', 'MMSI'), por(SI, 'DETAILED TYPE', 'Ship ID')
TT = pd.DataFrame([{'tipo': n, '% UniqueShip': tu.loc[u, '% com corcova'], 'navios US': tu.loc[u, 'navios'],
                    '% IARA': ti.loc[i, '% com corcova'] if i in ti.index else np.nan,
                    'navios IARA': ti.loc[i, 'navios'] if i in ti.index else np.nan} for n, u, i in TIPOS]).set_index('tipo')
display(TT.round(1))
SI['Length'] = pd.to_numeric(SI.Length, errors='coerce')
RHO = {'comprimento US': spearmanr(SU.corcova, SU.length, nan_policy='omit')[0],
       'comprimento IARA': spearmanr(SI.corcova, SI.Length, nan_policy='omit')[0],
       'velocidade US': spearmanr(SU.corcova, SU.sog_med, nan_policy='omit')[0],
       'distância mínima US': spearmanr(SU.corcova, SU.dist_min, nan_policy='omit')[0]}
print('Spearman da corcova (SMALL):', ', '.join(f'{k} {v:+.2f}' for k, v in RHO.items()))
SU['velocidade (nós)'] = pd.cut(SU.sog_med, [0, 5, 8, 11, 15, 50], right=False)
VEL = por(SU, 'velocidade (nós)', 'MMSI')
display(VEL.round(1))
CONS = {}
for b, df, nav in [('UniqueShip', SU, 'MMSI'), ('IARA', SI, 'Ship ID')]:
    g = df.groupby(nav).com.agg(['mean', 'size']); g = g[g['size'] >= 3]
    d = df[df[nav].isin(g.index)]
    CONS[b] = {'navios (≥ 3)': len(g), 'sempre': 100 * (g['mean'] == 1).mean(), 'nunca': 100 * (g['mean'] == 0).mean(),
               'às vezes': 100 * ((g['mean'] > 0) & (g['mean'] < 1)).mean(),
               '% da variância entre navios': 100 * (1 - d.groupby(nav).corcova.var().mean() / d.corcova.var())}
CONS = pd.DataFrame(CONS).T
display(CONS.round(0))
'''

TEMPO_CODE = r'''
# Corcova ao longo do tempo (UniqueShip): % de passagens com corcova por ano, nas 4 classes
# (fundo: piloto em 2016, 2017 e 2023; fundo novo em 2018–2022)
ANO = PU.groupby(['ano', 'classe']).com.mean().unstack()[CLS] * 100
NANO = PU.groupby(['ano', 'classe']).size().unstack()[CLS]
fig, axs = plt.subplots(1, 2, figsize=(13, 3.6))
x = np.arange(len(ANO)); w = 0.2
for i, c in enumerate(CLS):
    axs[0].bar(x + (i - 1.5) * w, ANO[c].values, w * 0.92, color=COR[c], label=c)
axs[0].set_xticks(x, ANO.index.astype(str)); axs[0].set_ylabel('% com corcova'); axs[0].set_ylim(0, 100)
axs[0].legend(ncol=4, fontsize=8, loc='upper left'); axs[0].set_title('Por ano')
# por mês, só o fundo (o fundo novo cobre quase todos os meses)
B = PU[PU.classe == 'BACKGROUND']
MES = B.groupby('mes').com.agg(['mean', 'size'])
axs[1].bar(MES.index, MES['mean'] * 100, color=COR['BACKGROUND'])
for m_, r in MES.iterrows():
    axs[1].text(m_, r['mean'] * 100 + 1, int(r['size']), ha='center', fontsize=7)
axs[1].set_xticks(range(1, 13)); axs[1].set_xlabel('mês'); axs[1].set_ylabel('% do fundo com corcova')
axs[1].set_title('Fundo, por mês (número: passagens)')
plt.tight_layout(); plt.show()
display(pd.concat({'% com corcova': ANO.round(0), 'passagens': NANO}, axis=1))
RHO_ANO = {c: spearmanr(ANO[c], ANO['BACKGROUND'], nan_policy='omit')[0] for c in ['SMALL', 'MEDIUM', 'LARGE']}
print('Spearman entre anos com o fundo:', ', '.join(f'{c} {v:+.2f}' for c, v in RHO_ANO.items()), f'({ANO.BACKGROUND.notna().sum()} anos)')
# fundo de 2018–22 (todos os meses): o ano pesa mais que o mês?
B2 = B[B.fonte == 'fundo 2018–22']
ANO_FN = B2.groupby('ano').com.mean() * 100
# estação (hemisfério norte): verão = jun–ago, inverno = dez–fev; SMALL e fundo mês a mês
EST = {c: {'verão (jun–ago)': PU[(PU.classe == c) & PU.mes.isin([6, 7, 8])].com.mean() * 100,
           'inverno (dez–fev)': PU[(PU.classe == c) & PU.mes.isin([12, 1, 2])].com.mean() * 100} for c in CLS}
EST = pd.DataFrame(EST).T
display(EST.round(0))
MES_C = PU.groupby(['mes', 'classe']).com.mean().unstack()[CLS] * 100
RHO_MES = {c: spearmanr(MES_C[c], MES_C['BACKGROUND'], nan_policy='omit')[0] for c in ['SMALL', 'MEDIUM', 'LARGE']}
print('Spearman entre meses com o fundo:', ', '.join(f'{c} {v:+.2f}' for c, v in RHO_MES.items()))
'''

TRAFEGO_CODE = r'''
# Tráfego simultâneo: algum outro navio (AIS) tem trechos no mesmo hidrofone durante uma passagem SMALL?
meta = pd.read_csv('data/uniqueship/ONC_segments_5s/metadata_5s.csv', usecols=['path', 'MMSI', 'hydrophone'],
                   low_memory=False, dtype={'hydrophone': str}).drop_duplicates('path')
V = meta[meta.MMSI > 0].copy()
V['t'] = pd.to_datetime(V.path.str.extract(r'(\d{8}T\d{6})')[0], format='%Y%m%dT%H%M%S')
V = V.sort_values('t'); IDX = {h: g for h, g in V.groupby('hydrophone')}
S = PU[(PU.classe == 'SMALL')].copy(); S['t1_'] = pd.to_datetime(S.t1)
def outros(r):
    g = IDX.get(r.hydrophone)
    if g is None:
        return 0
    w = g.iloc[g.t.searchsorted(r.t0):g.t.searchsorted(r.t1_)]
    return w[w.MMSI != r.MMSI].MMSI.nunique()
S['outros'] = S.apply(outros, axis=1)
OUTROS = (S.outros > 0).mean() * 100
print(f'passagens SMALL com outro navio no mesmo hidrofone durante a passagem: {br(OUTROS)}% de {len(S)}')
HID = PU[PU.classe.isin(['SMALL', 'LARGE'])].groupby(['classe', 'hydrophone']).agg(passagens=('com', 'size'),
                                                                                   pct=('com', 'mean'))
HID['pct'] *= 100
display(HID.rename(columns={'pct': '% com corcova'}).round(1))
del meta, V, IDX
'''

IARA_CODE = r'''
# IARA: não tem data nem AIS dos outros navios. Dá para olhar a campanha (A–D com navios, E = fundo) e o tempo
# (vento, estado do mar, chuva) registrados em cada gravação.
for c in ['Wind', 'Sea state', 'Rain']:
    PI[c + '_n'] = pd.to_numeric(PI[c], errors='coerce')
CAMP = (PI.groupby(['classe', 'Dataset']).com.mean().unstack() * 100).loc[CLS]
display(CAMP.round(0))
RHO_I = pd.DataFrame({c: {v: spearmanr(g.corcova, g[v + '_n'], nan_policy='omit')[0] for v in ['Wind', 'Sea state', 'Rain']}
                      for c, g in PI.groupby('classe')}).T.loc[CLS]
display(RHO_I.round(2))
PI['mar'] = pd.cut(PI['Sea state_n'], [-1, 1, 2, 3, 10], labels=['0–1', '2', '3', '≥ 4'])
MAR = (PI.groupby(['mar', 'classe'], observed=True).com.mean().unstack()[CLS] * 100)
fig, ax = plt.subplots(figsize=(7, 3.2))
x = np.arange(len(MAR)); w = 0.2
for i, c in enumerate(CLS):
    ax.bar(x + (i - 1.5) * w, MAR[c].values, w * 0.92, color=COR[c], label=c)
ax.set_xticks(x, MAR.index.astype(str)); ax.set_xlabel('estado do mar'); ax.set_ylabel('% com corcova'); ax.set_ylim(0, 100)
ax.legend(ncol=4, fontsize=8, loc='lower center', bbox_to_anchor=(0.5, 1.0)); plt.tight_layout(); plt.show()
'''

NIVEL_CODE = r'''
# Nível absoluto (espectro sem normalização; dB sem calibração, comparado só dentro da campanha ou do hidrofone)
# Gerado por scratch/uniqueship/corcova_nivel_{us,iara,iara_cpa}.py
NI = pd.read_csv('reports/uniqueship/corcova_nivel_abs_iara.csv', index_col=0)
NU = pd.read_csv('reports/uniqueship/corcova_nivel_abs_us.csv', index_col=0)
_l = NU[NU.classe == 'LARGE']
RHO_DIST = spearmanr(_l.dist_min, _l.L_31_86, nan_policy='omit')[0]
AMP_IARA = NI[NI.classe != 'BACKGROUND'].groupby('Dataset').L_31_86.agg(lambda x: x.quantile(0.95) - x.quantile(0.05))
print(f'Conferência: nível 31–86 Hz × distância nos LARGE da UniqueShip, Spearman {RHO_DIST:.2f}; '
      f'IARA, amplitude 5–95% do nível 31–86 Hz por campanha: {AMP_IARA.round(0).to_dict()} dB')
BD = {'L_31_86': '31–86 Hz', 'L_100_500': '100–500 Hz', 'L_1k_8k': '1–8 kHz'}
NIV = pd.DataFrame({d: {**{BD[k]: g[g.com][k].median() - g[~g.com][k].median() for k in BD},
                        'n com': int(g.com.sum()), 'n sem': int((~g.com).sum())}
                    for d, g in NI[NI.classe == 'SMALL'].groupby('Dataset')}).T
print('IARA: SMALL com corcova − sem corcova (dB, mediana), por campanha'); display(NIV.round(1))
CP = pd.read_csv('reports/uniqueship/corcova_nivel_abs_iara_cpa.csv')
CPA = CP.groupby(['classe', 'com']).agg(n=('ID', 'size'), subida_31_86=('subida_31_86', 'median'),
                                        pct_sobe=('subida_31_86', lambda x: 100 * (x > 3).mean()),
                                        subida_1k_8k=('subida_1k_8k', 'median'))
print('IARA: subida no CPA em relação ao início e fim da gravação (dB, mediana)'); display(CPA.round(1))
NU['periodo'] = np.where(NU.mes.isin(['2016-12', '2017-01', '2017-02']), 'dez–fev 2016-17',
                         np.where(NU.mes.isin([f'2023-{m:02d}' for m in range(6, 11)]), 'jun–out 2023', ''))
PER = {}
for p, g in NU[NU.periodo != ''].groupby('periodo'):
    fb = g[g.classe == 'BACKGROUND'].L_31_86.median()
    PER[p] = {'fundo (dB)': fb, 'n fundo': int((g.classe == 'BACKGROUND').sum()),
              'SMALL com − fundo': g[(g.classe == 'SMALL') & g.com].L_31_86.median() - fb,
              'SMALL sem − fundo': g[(g.classe == 'SMALL') & ~g.com].L_31_86.median() - fb,
              'LARGE com − fundo': g[(g.classe == 'LARGE') & g.com].L_31_86.median() - fb}
PER = pd.DataFrame(PER).T
print('UniqueShip: nível em 31–86 Hz em relação ao fundo do mesmo período (dB)'); display(PER.round(1))
INC = {('com' if c else 'sem'): np.polyfit(np.log10(g.dist_min.clip(50)), g.L_31_86, 1)[0]
       for c, g in NU[NU.classe == 'SMALL'].groupby('com')}
print('UniqueShip SMALL: queda do nível 31–86 Hz por década de distância (dB):', {k: round(v, 1) for k, v in INC.items()})
fig, ax = plt.subplots(figsize=(7, 3))
x = np.arange(3); w = 0.27
for i, (k, nome) in enumerate([(('SMALL', True), 'SMALL com corcova'), (('SMALL', False), 'SMALL sem corcova'),
                                (('LARGE', True), 'LARGE com corcova')]):
    g = CP[(CP.classe == k[0]) & (CP.com == k[1])]
    ax.bar(i - w / 2, g.subida_31_86.median(), w * 0.92, color=COR['LARGE'], label='31–86 Hz' if i == 0 else None)
    ax.bar(i + w / 2, g.subida_1k_8k.median(), w * 0.92, color=COR['SMALL'], label='1–8 kHz' if i == 0 else None)
ax.set_xticks(x, ['SMALL com corcova', 'SMALL sem corcova', 'LARGE com corcova'])
ax.set_ylabel('subida no CPA (dB)'); ax.legend(); ax.set_title('IARA: o nível sobe quando o barco passa mais perto?', fontsize=10)
plt.tight_layout(); plt.show()
'''

COMPL_CODE = r'''
# Complementaridade (scratch/uniqueship/corcova_complementaridade_iara.py) e faixas (corcova_bandas_iara.py)
CO = pd.read_csv('reports/uniqueship/corcova_complementaridade_iara.csv', index_col=0).drop(index='n')
CO = CO[['SMALL com corcova', 'SMALL sem corcova']].astype(float)
print('IARA: recall de SMALL (%), MLP, split por navio; oráculo = pelo menos um dos sistemas acerta'); display(CO.round(1))
LL = pd.read_csv('reports/uniqueship/corcova_complementaridade_iara_lofar_large.csv')
print('Gravações com corcova que o LOFAR chama de LARGE: o que são de verdade, conforme o HHT/DEMON'); display(LL)
BA = pd.read_csv('reports/uniqueship/corcova_bandas_iara.csv').pivot(index='faixa', columns='par', values='AUC')
print('IARA, só gravações com corcova: AUC por faixa (regressão logística, validação agrupada por navio)'); display(BA.round(2))
'''

DIN_CODE = r'''
# Dinâmica em torno do CPA (scratch/uniqueship/corcova_dinamica_cpa.py)
DS = pd.read_csv('reports/uniqueship/corcova_dinamica_descritores.csv', index_col=0)
FXN = ['31-86', '86-200', '200-500', '500-1k', '1-2k', '2-4k', '4-8k', '8-16k', '16-24k']
SUB = DS[[f'subida {n}' for n in FXN]]; SUB.columns = FXN
print('IARA: subida no CPA por faixa (dB, mediana por grupo; CPA estimado pelo pico de banda larga)'); display(SUB.round(1))
fig, ax = plt.subplots(figsize=(8, 3.2))
for g, c, est in [('LARGE com', COR['LARGE'], '-'), ('SMALL com', COR['SMALL'], '-'), ('SMALL sem', COR['SMALL'], '--'),
                  ('MEDIUM com', COR['MEDIUM'], '-')]:
    ax.plot(range(len(FXN)), SUB.loc[g].values, est, color=c, lw=2, marker='o', ms=4,
            label=g.replace('com', 'com corcova').replace('sem', 'sem corcova'))
ax.set_xticks(range(len(FXN)), FXN, fontsize=8); ax.set_xlabel('faixa (Hz)'); ax.set_ylabel('subida no CPA (dB)')
ax.legend(fontsize=8, ncol=4, loc='lower center', bbox_to_anchor=(0.5, 1.0)); plt.tight_layout(); plt.show()
AD = pd.read_csv('reports/uniqueship/corcova_dinamica_auc.csv')
print('Só gravações com corcova: AUC (regressão logística, validação agrupada por navio, 5 × 5)')
display(AD.pivot_table(index=['CPA', 'entrada'], columns='par', values='AUC').round(3))
'''

FUSD_CODE = r'''
# Fusão da MLP LOFAR com a dinâmica (scratch/uniqueship/fusao_dinamica_iara.py), 10 folds split_navio
from scipy.stats import wilcoxon
FD = pd.read_csv('reports/uniqueship/fusao_dinamica_iara_resumo.csv')
_r = FD[['R_SMALL', 'R_MEDIUM', 'R_LARGE']].values / 100
FD['SP só navios'] = 100 * np.sqrt(_r.mean(1) * np.prod(_r, 1) ** (1 / 3))
FDC = ['SP', 'R_SMALL', 'R_SMALL com corcova', 'R_MEDIUM', 'R_LARGE', 'R_BACKGROUND', 'SP só navios']
FDM = FD.groupby('sistema', sort=False)[FDC].mean()
display(FDM.round(1))
_b = FD[FD.sistema == 'LOFAR (votos)'].set_index('fold')
_t = FD[FD.sistema == 'tardia LOFAR + dinâmica'].set_index('fold')
DIF = pd.DataFrame({c: {'diferença média': (_t[c] - _b[c]).mean(), 'folds melhores': int(((_t[c] - _b[c]) > 0).sum()),
                        'p (Wilcoxon)': wilcoxon(_t[c] - _b[c]).pvalue} for c in FDC}).T
print('Fusão tardia − LOFAR sozinho, pareado por fold'); display(DIF.round(3))
'''


CADEIA_CODE = r'''
# Cadeia de evidências: tabela montada dos resultados das seções 7 a 10
_b = lambda x, nd=1: f'{x:.{nd}f}'.replace('.', ',')
_ad = lambda par, cpa, ent: AD[(AD.par == par) & (AD.CPA == cpa) & (AD.entrada == ent)].AUC.iloc[0]
_LL = LL.set_index(['sistema', 'diz'])
_fus = CO.loc[[i for i in CO.index if i.startswith('precoce') or i.endswith('(probabilidades)')], 'SMALL com corcova']
CADEIA = pd.DataFrame([
    {'pergunta': '1. A corcova do SMALL é do próprio barco?', 'teste': 'nível sem normalização; subida no CPA (seção 7)',
     'resultado': f"+{_b(NIV['31–86 Hz'].min())} a +{_b(NIV['31–86 Hz'].max())} dB em 31–86 Hz; sobe "
                  f"{_b(CPA.loc[('SMALL', True), 'subida_31_86'])} dB no CPA", 'conclusão': 'sim'},
    {'pergunta': '2. Alguma faixa do espectro médio separa do LARGE?', 'teste': 'AUC por faixa até 24 kHz, só com corcova (seção 8)',
     'resultado': f"AUC {_b(BA['SMALL × LARGE'].min(), 2)}–{_b(BA['SMALL × LARGE'].max(), 2)}", 'conclusão': 'fraco em todas'},
    {'pergunta': '3. Outras representações complementam?', 'teste': 'LOFAR, HHT, DEMON e fusões (seção 8)',
     'resultado': f"fusões {_b(_fus.min())}–{_b(_fus.max())}% (LOFAR {_b(CO.loc['lofar', 'SMALL com corcova'])}%); "
                  f"quando HHT/DEMON discordam do LOFAR, só {_b(_LL.loc[('hht ou demon', 'SMALL'), '% SMALL real'])}% são SMALL",
     'conclusão': 'não: o acerto a mais é palpite'},
    {'pergunta': '4. A evolução do som na passagem separa?', 'teste': 'dinâmica em 9 faixas em torno do CPA (seção 9)',
     'resultado': f"AUC {_b(_ad('SMALL × LARGE', 'estimado', 'espectro médio'), 2)} → "
                  f"{_b(_ad('SMALL × LARGE', 'estimado', 'espectro + dinâmica'), 2)} com modelo simples",
     'conclusão': 'um pouco, isoladamente'},
    {'pergunta': '5. A dinâmica soma ao modelo que usamos?', 'teste': 'fusão com a MLP LOFAR, 10 folds (seção 10)',
     'resultado': f"SMALL com corcova {_b(DIF.loc['R_SMALL com corcova', 'diferença média'])} pontos "
                  f"(p = {_b(DIF.loc['R_SMALL com corcova', 'p (Wilcoxon)'], 2)})", 'conclusão': 'não'},
]).set_index('pergunta')
with pd.option_context('display.max_colwidth', 200):
    display(CADEIA)
'''


def textos(ns):
    b = lambda x, nd=0: f"{x:.{nd}f}".replace(".", ",")  # noqa: E731
    s2 = lambda x: f"{x:+.2f}".replace(".", ",")  # noqa: E731
    D = ns["DESC"]
    g = lambda c, base, col="% com corcova": D.loc[(c, base), col]  # noqa: E731
    ns["T_INDICE"] = (
        "**Leitura:**\n\n"
        f"* **LARGE tem corcova nas duas bases** ({b(g('LARGE', 'IARA'))}% no IARA, {b(g('LARGE', 'UniqueShip'))}% na "
        f"UniqueShip). É a classe em que ela é mais estável.\n"
        f"* **SMALL e MEDIUM mudam muito de base para base:** SMALL {b(g('SMALL', 'IARA'))}% no IARA contra "
        f"{b(g('SMALL', 'UniqueShip'))}% na UniqueShip; MEDIUM {b(g('MEDIUM', 'IARA'))}% contra {b(g('MEDIUM', 'UniqueShip'))}%.\n"
        f"* **O fundo também tem corcova** ({b(g('BACKGROUND', 'IARA'))}% no IARA, {b(g('BACKGROUND', 'UniqueShip'))}% na "
        "UniqueShip, contando o fundo novo): a energia em 31–86 Hz não é exclusiva de navio.\n"
        "* No IARA, SMALL, MEDIUM e LARGE ficam todos com corcova na maioria das gravações; a corcova sozinha separa pouco "
        "as classes de navio. Na UniqueShip, separa bem o LARGE do resto.")
    ro, rp, fr = ns["REC_OBS"], ns["REC_PAD"], ns["FRAC"]
    ns["T_MODELO"] = (
        "**Leitura:**\n\n"
        "* Nas duas bases o modelo usa a corcova do mesmo jeito: **quanto mais corcova, mais LARGE**, em qualquer classe "
        "real. Com corcova forte (≥ 3), SMALL e MEDIUM viram LARGE nas duas bases.\n"
        f"* **Recall do SMALL:** {b(ro['UniqueShip'], 1)}% na UniqueShip e {b(ro['IARA'], 1)}% no IARA. Se os SMALL da "
        f"UniqueShip tivessem a corcova dos do IARA, o recall seria {b(rp['UniqueShip'], 1)}%; o IARA com a corcova da "
        f"UniqueShip teria {b(rp['IARA'], 1)}%. **A corcova explica cerca de {b(100 * fr)}% da diferença.**\n"
        "* O resto é o **MEDIUM**: no IARA, até o SMALL sem corcova vai em boa parte para MEDIUM (classe grande e "
        "acusticamente igual ao SMALL); na UniqueShip o MEDIUM quase não existe. Somando SMALL + MEDIUM, as duas bases "
        "ficam parecidas na maioria das faixas.")
    TT, C, R = ns["TT"], ns["CONS"], ns["RHO"]
    v = ns["VEL"]["% com corcova"]
    ns["T_SMALL"] = (
        "**Leitura:**\n\n"
        f"* **Não é o tipo de barco:** em todos os tipos a UniqueShip tem menos corcova que o IARA (rebocador "
        f"{b(TT.loc['Rebocador', '% UniqueShip'])}% × {b(TT.loc['Rebocador', '% IARA'])}%; pesca "
        f"{b(TT.loc['Pesca', '% UniqueShip'])}% × {b(TT.loc['Pesca', '% IARA'])}%; prático "
        f"{b(TT.loc['Prático', '% UniqueShip'])}% × {b(TT.loc['Prático', '% IARA'])}%). Não existe \"um tipo de lancha "
        "com corcova\": a diferença é da base.\n"
        f"* **Nem o comprimento** (Spearman {s2(R['comprimento US'])} na UniqueShip, {s2(R['comprimento IARA'])} no "
        f"IARA), **nem a distância** ({s2(R['distância mínima US'])}).\n"
        f"* **A velocidade pesa um pouco** (UniqueShip, Spearman {s2(R['velocidade US'])}): barcos lentos têm mais corcova "
        f"({b(v.iloc[0])}% abaixo de 5 nós, {b(v.iloc[3])}% entre 11 e 15 nós).\n"
        f"* **A corcova é da passagem, não do navio:** {b(C.loc['UniqueShip', 'às vezes'])}% dos navios da UniqueShip e "
        f"{b(C.loc['IARA', 'às vezes'])}% dos do IARA às vezes têm, às vezes não. Só {b(C.loc['UniqueShip', '% da variância entre navios'])}% "
        f"(UniqueShip) e {b(C.loc['IARA', '% da variância entre navios'])}% (IARA) da variação da corcova é entre navios.")
    A, ra, rm, E = ns["ANO"], ns["RHO_ANO"], ns["RHO_MES"], ns["EST"]
    fn = ns["ANO_FN"]
    ns["T_TEMPO"] = (
        "**Leitura:**\n\n"
        f"* **O fundo muda muito de ano para ano:** {b(A.loc[2016, 'BACKGROUND'])}% e {b(A.loc[2017, 'BACKGROUND'])}% em "
        f"2016–17, {b(A.loc[2023, 'BACKGROUND'])}% em 2023. Mesmo no fundo novo, que cobre quase todos os meses, o ano "
        f"pesa: {', '.join(f'{a}: {b(x)}%' for a, x in fn.items())}.\n"
        f"* **E muda com a estação:** no fundo, {b(E.loc['BACKGROUND', 'verão (jun–ago)'])}% no verão (jun–ago) contra "
        f"{b(E.loc['BACKGROUND', 'inverno (dez–fev)'])}% no inverno (dez–fev). Parte do \"efeito ano\" é estação: o fundo "
        "do piloto de 2016–17 é só de inverno, e o de 2023, só de junho a outubro.\n"
        f"* **O SMALL acompanha o fundo:** {b(E.loc['SMALL', 'verão (jun–ago)'])}% no verão contra "
        f"{b(E.loc['SMALL', 'inverno (dez–fev)'])}% no inverno; Spearman com o fundo {s2(ra['SMALL'])} entre anos e "
        f"{s2(rm['SMALL'])} entre meses. O LARGE muda pouco com a estação ({b(E.loc['LARGE', 'verão (jun–ago)'])}% × "
        f"{b(E.loc['LARGE', 'inverno (dez–fev)'])}%). São correlações com poucos pontos: indício, não prova.\n"
        f"* **O LARGE fica alto e estável até 2021** ({b(A.loc[[2016, 2017, 2018, 2019, 2021], 'LARGE'].min())}–"
        f"{b(A.loc[[2016, 2017, 2018, 2019, 2021], 'LARGE'].max())}%): nele a corcova é do navio. Em 2022–23 cai "
        f"({b(A.loc[2022, 'LARGE'])}% e {b(A.loc[2023, 'LARGE'])}%); algo mudou no local ou no sistema, ainda sem explicação.\n"
        f"* **Na UniqueShip não há tráfego simultâneo:** {b(ns['OUTROS'], 1)}% das passagens SMALL têm outro navio com AIS "
        "no mesmo hidrofone durante a passagem. Se a corcova do SMALL vem de tráfego, é de navios fora do alcance do "
        "AIS usado pela base, ou de outra fonte do ambiente.")
    CA, RI = ns["CAMP"], ns["RHO_I"]
    ns["T_IARA"] = (
        "**Leitura:**\n\n"
        f"* **Por campanha, o SMALL do IARA tem corcova em {b(CA.loc['SMALL', ['A', 'B', 'C', 'D']].min())}–"
        f"{b(CA.loc['SMALL', ['A', 'B', 'C', 'D']].max())}% das gravações**, sempre bem acima da UniqueShip. O fundo "
        f"(campanha E) tem {b(CA.loc['BACKGROUND', 'E'])}%.\n"
        f"* **Vento, estado do mar e chuva não explicam a corcova** em nenhuma classe (|Spearman| ≤ "
        f"{b(RI.abs().max().max(), 2)}).\n"
        "* **O que não dá para testar no IARA com os metadados atuais:** a data de cada gravação (para ver a corcova "
        "do fundo e do SMALL ao longo do tempo, como na UniqueShip) e o AIS dos outros navios na área (para ver se a "
        "corcova do SMALL acompanha tráfego de navios grandes). As campanhas A–D também não têm fundo próprio: todo o "
        "fundo é da campanha E.")
    NIV, CPA, PER, INC = ns["NIV"], ns["CPA"], ns["PER"], ns["INC"]
    ns["T_NIVEL"] = (
        "**Leitura:**\n\n"
        f"* **Os níveis são reais de arquivo:** nos LARGE da UniqueShip, o nível em 31–86 Hz cai com a distância "
        f"(Spearman {s2(ns['RHO_DIST'])}); no IARA, varia {b(ns['AMP_IARA'].min())}–{b(ns['AMP_IARA'].max())} dB entre "
        "gravações da mesma campanha (5–95%).\n"
        f"* **No IARA, a corcova do SMALL é energia a mais em 31–86 Hz:** {b(NIV['31–86 Hz'].min(), 1)} a "
        f"{b(NIV['31–86 Hz'].max(), 1)} dB acima dos SMALL sem corcova da mesma campanha. O resto do espectro muda no máximo "
        f"{b(NIV[['100–500 Hz', '1–8 kHz']].abs().max().max(), 1)} dB. Não é um efeito da normalização sobre um barco fraco.\n"
        f"* **Essa energia sobe no CPA do próprio barco:** {b(CPA.loc[('SMALL', True), 'subida_31_86'], 1)} dB "
        f"(mediana; {b(CPA.loc[('SMALL', True), 'pct_sobe'])}% sobem mais de 3 dB). No LARGE com corcova é "
        f"{b(CPA.loc[('LARGE', True), 'subida_31_86'], 1)} dB. Um navio distante e não registrado não teria pico justamente "
        "no CPA do barco gravado: **no IARA, a corcova do SMALL é do barco.**\n"
        f"* **UniqueShip:** no inverno de 2016-17, os SMALL com corcova ficam "
        f"{b(PER.loc['dez–fev 2016-17', 'SMALL com − fundo'], 1)} dB acima do fundo em 31–86 Hz. O nível cai com a "
        f"distância do barco igual com e sem corcova ({b(INC['com'], 1)} e {b(INC['sem'], 1)} dB por década). Também é o barco. "
        f"**A exceção é jun–out de 2023:** o fundo em 31–86 Hz é {b(PER.loc['jun–out 2023', 'fundo (dB)'] - PER.loc['dez–fev 2016-17', 'fundo (dB)'], 1)} "
        f"dB mais alto que no inverno de 2016-17, e os SMALL com corcova ficam só "
        f"{b(PER.loc['jun–out 2023', 'SMALL com − fundo'], 1)} dB acima dele. Aí o ambiente pode estar produzindo a corcova. "
        f"Ressalva: são poucas passagens de fundo ({int(PER['n fundo'].min())} a {int(PER['n fundo'].max())} por período).")
    CO, LL, BA = ns["CO"], ns["LL"].set_index(["sistema", "diz"]), ns["BA"]
    fus = CO.loc[[i for i in CO.index if i.startswith("precoce") or i.endswith("(probabilidades)")], "SMALL com corcova"]
    hd = LL.loc[("hht ou demon", "SMALL")]
    fora = BA.drop(index="LOFAR 31–86 Hz (a corcova)")
    ns["T_COMPL"] = (
        "**Leitura:**\n\n"
        f"* **As representações erram em gravações diferentes:** se escolhêssemos sempre a que acerta, o SMALL com "
        f"corcova iria de {b(CO.loc['lofar', 'SMALL com corcova'], 1)}% (LOFAR) a "
        f"{b(CO.loc['oráculo lofar|hht|demon', 'SMALL com corcova'], 1)}%. Mas as fusões ficam em "
        f"{b(fus.min(), 1)}–{b(fus.max(), 1)}%.\n"
        f"* **O motivo:** quando o LOFAR diz LARGE e o HHT ou o DEMON dizem SMALL, só {b(hd['% SMALL real'], 1)}% são "
        f"SMALL de verdade e {b(hd['% LARGE real'], 1)}% são LARGE. O \"SMALL\" deles é quase palpite. O ganho do oráculo "
        "existe só no papel: não há como saber em quem confiar.\n"
        f"* **Nenhuma faixa do espectro separa bem os SMALL com corcova:** SMALL × LARGE fica em "
        f"{b(BA['SMALL × LARGE'].min(), 2)}–{b(BA['SMALL × LARGE'].max(), 2)} de AUC em todas as faixas, mesmo tirando a "
        f"corcova ou indo até 24 kHz. SMALL × MEDIUM fica em {b(fora['SMALL × MEDIUM'].min(), 2)}–"
        f"{b(fora['SMALL × MEDIUM'].max(), 2)} fora da corcova (a própria corcova dá "
        f"{b(BA.loc['LOFAR 31–86 Hz (a corcova)', 'SMALL × MEDIUM'], 2)}).\n"
        "* A informação para separar existe, mas é fraca e espalhada pelo espectro. Juntar representações ou faixas não "
        "a torna forte. Resta a **dinâmica da passagem**, isto é, como cada faixa sobe e desce em torno do CPA. A seção "
        "7 deu uma pista: no CPA, os 1–8 kHz sobem "
        f"{b(CPA.loc[('SMALL', True), 'subida_1k_8k'], 1)} dB nos SMALL com corcova e "
        f"{b(CPA.loc[('LARGE', True), 'subida_1k_8k'], 1)} dB nos LARGE. As seções 9 e 10 testam essa pista.")
    SUB, AD = ns["SUB"], ns["AD"]
    ad = lambda par, cpa, ent: AD[(AD.par == par) & (AD.CPA == cpa) & (AD.entrada == ent)].AUC.iloc[0]  # noqa: E731
    ns["ad"] = ad
    ns["T_DIN"] = (
        "**Leitura:**\n\n"
        "* **Como medimos:** espectro de 0–24 kHz em blocos de 10 s. Para cada uma de 9 faixas: quanto o nível sobe no "
        "CPA em relação ao início e ao fim, como sobe na chegada e desce na saída, a largura do pico, o desvio no tempo "
        "e a correlação com a banda larga. Todos são diferenças dentro da gravação, então não dependem do ganho. O CPA "
        "é o bloco de maior nível de banda larga, sem usar o metadado.\n"
        f"* **O LARGE sobe por igual em todas as faixas**, inclusive em 8–24 kHz ({b(SUB.loc['LARGE com', '8-16k'], 1)} e "
        f"{b(SUB.loc['LARGE com', '16-24k'], 1)} dB). **O SMALL com corcova sobe mais nas graves** "
        f"({b(SUB.loc['SMALL com', '31-86'], 1)} dB em 31–86 Hz) e pouco acima de 4 kHz "
        f"({b(SUB.loc['SMALL com', ['4-8k', '8-16k', '16-24k']].min(), 1)} a "
        f"{b(SUB.loc['SMALL com', ['4-8k', '8-16k', '16-24k']].max(), 1)} dB).\n"
        f"* **Com um modelo simples, a dinâmica acrescenta ao espectro:** SMALL × LARGE, só gravações com corcova, vai de "
        f"{b(ad('SMALL × LARGE', 'estimado', 'espectro médio'), 2)} (espectro) para "
        f"{b(ad('SMALL × LARGE', 'estimado', 'espectro + dinâmica'), 2)} (espectro + dinâmica), e para "
        f"{b(ad('SMALL × LARGE', 'metadado', 'espectro + dinâmica'), 2)} com o CPA do metadado.\n"
        f"* **Não é só o LARGE ser mais alto:** só o tamanho médio da subida dá "
        f"{b(ad('SMALL × LARGE', 'estimado', 'só tamanho da subida (média das faixas)'), 2)}; espectro + só a forma da "
        f"dinâmica (quais faixas sobem mais que as outras) dá {b(ad('SMALL × LARGE', 'estimado', 'espectro + forma'), 2)}.\n"
        f"* SMALL × MEDIUM continua difícil ({b(ad('SMALL × MEDIUM', 'estimado', 'espectro + dinâmica'), 2)}).")
    FDM, DIF = ns["FDM"], ns["DIF"]
    d = lambda c: DIF.loc[c, "diferença média"]  # noqa: E731
    pp = lambda c: b(DIF.loc[c, "p (Wilcoxon)"], 3)  # noqa: E731
    sg1 = lambda x: f"{x:+.1f}".replace(".", ",").replace("-", "−")  # noqa: E731
    ns["T_FUSD"] = (
        "**Leitura:**\n\n"
        f"* **O SP sobe** de {b(FDM.loc['LOFAR (votos)', 'SP'], 1)} para {b(FDM.loc['tardia LOFAR + dinâmica', 'SP'], 1)} "
        f"(melhor em {int(DIF.loc['SP', 'folds melhores'])}/10 folds, p = {pp('SP')}), **mas o ganho vem do fundo** "
        f"({b(d('R_BACKGROUND'), 1)} pontos a mais): gravação sem navio não tem pico de passagem.\n"
        f"* **O SMALL com corcova não melhora:** {b(d('R_SMALL com corcova'), 1)} pontos (p = {pp('R_SMALL com corcova')}). "
        f"O SMALL todo: {b(d('R_SMALL'), 1)} (p = {pp('R_SMALL')}).\n"
        f"* **Entre os navios só há troca:** MEDIUM {sg1(d('R_MEDIUM'))}, LARGE {sg1(d('R_LARGE'))}. O SP só das 3 classes "
        f"de navio muda {sg1(d('SP só navios'))} (p = {pp('SP só navios')}).\n"
        "* **A MLP LOFAR já captura o que a dinâmica acrescentava ao modelo simples.** Ela olha o espectro janela a janela "
        "ao longo de toda a passagem, e a evolução do som está nessas janelas.\n"
        "* **Cautela com o ganho no fundo:** todo o fundo do IARA é da campanha E (gravações de 150 s, sem passagem). "
        "Parte do ganho pode ser reconhecer a campanha, e não a ausência de navio.")


def celulas(ns):
    return [
        md("# A corcova de 31–86 Hz: o que é e como aparece na UniqueShip e no IARA\n\n"
           "Nos notebooks 35, 47 e 48, a energia entre 31 e 86 Hz (a **corcova**) apareceu como a marca do LARGE: o "
           "modelo chama de LARGE o que tem corcova e de SMALL o barco sem ela. Aqui olhamos a corcova nas quatro "
           "classes e nas duas bases, para entender o que ela representa.\n\n"
           "**Definição:** corcova = energia média do espectro LOFAR NORM_L2 médio da passagem (UniqueShip) ou da "
           "gravação (IARA) entre 31 e 86 Hz ÷ energia média do espectro inteiro. \"Com corcova\" = corcova ≥ 1,3.\n\n"
           "Gerador: `notebooks/src/generate_corcova_notebook.py`. Scripts de apoio: "
           "`scratch/uniqueship/small_corcova_recall.py`, `small_distancia_tipo.py`, `small_corcova_ambiente.py`, `corcova_nivel_{us,iara,iara_cpa}.py`, `corcova_complementaridade_iara.py`, `corcova_bandas_iara.py`, `corcova_dinamica_cpa.py`, `fusao_dinamica_iara.py`."),
        code(SETUP_CODE),
        md("## 1. Espectro médio por classe\n\nMédia por navio (fundo: por dia na UniqueShip, por gravação no IARA). "
           "A faixa sombreada é a corcova."),
        code(ESPEC_CODE),
        md("## 2. Índice de corcova por classe e base"),
        code(INDICE_CODE),
        md(ns["T_INDICE"]),
        md("## 3. Corcova e decisão do modelo\n\nMLP LOFAR, split por navio, 10 folds (5x2cv); cada base com seu "
           "próprio treino. As barras mostram, para cada classe real e faixa de corcova, para onde o modelo manda."),
        code(MODELO_CODE),
        md(ns["T_MODELO"]),
        md("## 4. Corcova no SMALL: tipo, tamanho, velocidade e navio"),
        code(SMALL_CODE),
        md(ns["T_SMALL"]),
        md("## 5. Corcova ao longo do tempo (UniqueShip)\n\nO fundo do piloto só cobre 2016, 2017 e 2023; o fundo novo "
           "(508 passagens, 7 zips baixados depois) cobre 2018, 2019, 2021 e 2022, em quase todos os meses."),
        code(TEMPO_CODE),
        code(TRAFEGO_CODE),
        md(ns["T_TEMPO"]),
        md("## 6. IARA: campanha e condições do mar"),
        code(IARA_CODE),
        md(ns["T_IARA"]),
        md("## 7. De onde vem a corcova do SMALL? Nível absoluto\n\n"
           "Até aqui a corcova é uma razão sobre o espectro normalizado. Para saber se ela é energia a mais em 31–86 Hz "
           "ou só um barco fraco no resto do espectro, e se vem do barco ou de fora, usamos o espectro **sem "
           "normalização**: PSD 0–16 kHz das passagens da UniqueShip e PSD 0–24 kHz das gravações do IARA. Os níveis não "
           "são calibrados: comparamos só dentro do mesmo hidrofone (UniqueShip) ou da mesma campanha (IARA). A primeira "
           "linha da saída abaixo confere que os níveis não foram normalizados por arquivo."),
        code(NIVEL_CODE),
        md(ns["T_NIVEL"]),
        md("## 8. Representações ou faixas juntas separam o SMALL com corcova?\n\n"
           "Previsões por gravação da fusão LOFAR + HHT modificada + DEMON no IARA (`scratch/uniqueship/fusao_iara.py`, "
           "split por navio, 10 folds) e um classificador simples por faixa do espectro, só nas gravações com corcova."),
        code(COMPL_CODE),
        md(ns["T_COMPL"]),
        md("## 9. A evolução do som na passagem separa?\n\n"
           "Descritores da dinâmica em torno do CPA, calculados de `data/iara_processed/psd24k` "
           "(`scratch/uniqueship/corcova_dinamica_cpa.py`). Primeiro, só as gravações com corcova e um classificador "
           "simples (regressão logística)."),
        code(DIN_CODE),
        md(ns["T_DIN"]),
        md("## 10. A dinâmica soma ao modelo que usamos (MLP LOFAR)?\n\n"
           "O teste que decide: a MLP LOFAR de sempre (split por navio, 10 folds oficiais) junto de uma regressão "
           "logística na dinâmica (`scratch/uniqueship/fusao_dinamica_iara.py`). Regras fixadas antes de ver o teste:\n\n"
           "* **tardia:** média simples das probabilidades das duas;\n"
           "* **empilhamento:** logística sobre as probabilidades da MLP e a dinâmica; no treino, as probabilidades da MLP "
           "vêm de 3 dobras internas agrupadas por navio (fora da dobra), para não vazar.\n\n"
           "Referência: LOFAR sozinho (voto por gravação), o mesmo dos notebooks anteriores."),
        code(FUSD_CODE),
        md(ns["T_FUSD"]),
        md("## 11. Como chegamos à conclusão sobre o SMALL com corcova\n\n"
           "A conclusão vem de uma cadeia de cinco perguntas. Cada uma fecha uma saída possível. A tabela abaixo é "
           "montada dos resultados das seções 7 a 10."),
        code(CADEIA_CODE),
        md("**Leitura da cadeia:**\n\n"
           "1. **O SMALL com corcova não é um SMALL \"contaminado\" pelo ambiente.** O próprio barco emite energia em "
           "31–86 Hz, e ela sobe quando ele passa mais perto do hidrofone, como no LARGE. Logo, o modelo não erra por "
           "ver algo que não está lá: nessa faixa, o barco **soa** como navio grande.\n"
           "2. **Fora da corcova, a diferença para o LARGE existe mas é pequena**, e fica espalhada por todas as faixas, "
           "até 24 kHz. Nenhuma faixa sozinha tem a resposta.\n"
           "3. **Outras representações não trazem a peça que falta.** HHT e DEMON às vezes acertam onde o LOFAR erra, "
           "mas não há como saber quando: quando discordam do LOFAR, quase sempre estão errados.\n"
           "4. **A evolução do som na passagem acrescenta algo a um modelo simples** de espectro médio: o LARGE sobe "
           "em todas as faixas, e o SMALL com corcova sobe mais nas graves.\n"
           "5. **Mas não acrescenta à MLP LOFAR**, que já vê o espectro janela a janela ao longo da passagem. O SMALL com "
           "corcova continua no mesmo lugar.\n\n"
           "**Conclusão:** com as entradas testadas e os dados do IARA, os SMALL com corcova soam como navio grande no "
           "espectro médio, em todas as faixas até 24 kHz e na forma como o som evolui na passagem. Não achamos "
           "informação acústica que os separe do LARGE melhor do que a MLP LOFAR já separa.\n\n"
           "**Alcance:** não testamos o MEL nesta fusão (as previsões que existem dele são de outro split), nem fundo "
           "gravado nas mesmas campanhas dos navios, nem informação de fora do áudio (velocidade, distância, rotação). "
           "Essas são as portas que continuam abertas."),
        md("## 12. Discussão: o que é a corcova?\n\n"
           "* **A corcova é baixa frequência irradiada pelo navio**, provavelmente máquina e hélice. No LARGE ela aparece "
           "quase sempre, nas duas bases, em dois oceanos diferentes: é a marca do navio grande.\n"
           "* **Barcos pequenos também a produzem.** No IARA, a corcova do SMALL é energia a mais em 31–86 Hz que sobe "
           "no CPA do próprio barco, como no LARGE. Na UniqueShip também é do barco na maior parte. A exceção é "
           "o verão de 2023, quando o fundo nessa faixa está alto. A hipótese de um navio grande distante, levantada na seção "
           "5, **não se sustenta** para o IARA.\n"
           "* **O que muda entre as bases é quantos barcos pequenos a produzem** (cerca de 3 em 4 no IARA, 1 em 3 na "
           "UniqueShip), para os mesmos tipos de barco. Pode ser o modo de operação (carga, rotação, velocidade), já que "
           "o mesmo barco ora tem, ora não tem corcova. Não medimos isso.\n"
           "* **Por isso os SMALL com corcova viram LARGE:** eles soam como navio grande (seção 11). Fusão de "
           "representações, faixas até 24 kHz e a dinâmica da passagem não os separam além do que a MLP LOFAR já faz.\n"
           "* **Limites:** dB sem calibração; o fundo do IARA é de outra campanha; poucas passagens de fundo por mês na "
           "UniqueShip; ano e estação se confundem no fundo do piloto; a queda da corcova do LARGE em 2022–23 não tem "
           "explicação; o CPA estimado coincide com o do metadado (até 10 s) em só parte das gravações.\n"
           "* **O que ainda pode ajudar no IARA:** incluir o MEL na fusão; fundo gravado nas mesmas campanhas; e "
           "informação de fora do áudio (velocidade, distância, rotação do motor), pedida ao PMPAS-BS."),
    ]


def build():
    filename = os.path.join(NOTEBOOKS_DIR, "51_corcova_uniqueship_iara.ipynb")
    ns = {}
    for src in (SETUP_CODE, ESPEC_CODE, INDICE_CODE, MODELO_CODE, SMALL_CODE, TEMPO_CODE, TRAFEGO_CODE, IARA_CODE, NIVEL_CODE, COMPL_CODE, DIN_CODE, FUSD_CODE, CADEIA_CODE):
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
