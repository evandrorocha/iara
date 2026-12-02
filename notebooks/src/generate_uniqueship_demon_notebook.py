"""
Gera notebooks/46_uniqueship_demon_small.ipynb: há pista POSITIVA de SMALL no DEMON? (base UniqueShip)

Passos:
  1. o que é o DEMON, o multibanda e o rápido; conferência da extração
  2. dados: passagens e navios por grupo (SMALL, MEDIUM, LARGE com e sem corcova de 31–86 Hz no LOFAR, background)
  3. DEMON multibanda (modulação até 25 Hz, 5 bandas de cavitação): perfil por classe, AUC por navio, descritores de linha
  4. DEMON rápido (modulação até 250 Hz, 3 bandas): o mesmo, e se o SMALL tem linhas acima de 25 Hz
  5. conclusões

Fontes (nenhum número digitado à mão): data/uniqueship_processed/demon_multibanda/<passagem>.pkl
(scratch/uniqueship/extrair_demon_multibanda.py), data/uniqueship/piloto_passagens.csv,
data/uniqueship_processed/lofar_norml2_medio_passagem.pkl (corcova do LOFAR; scratch/uniqueship/assinatura_small.py),
reports/uniqueship/demon_multibanda_check.csv.

Rodar no container iara-dev, na raiz:  python notebooks/src/generate_uniqueship_demon_notebook.py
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings('ignore')
try:
    from IPython.display import display
except ImportError:
    display = print
ROOT = next(os.path.abspath(p) for p in ('.', '..') if os.path.exists(os.path.join(p, 'scratch', 'uniqueship')))
os.chdir(ROOT)
plt.rcParams.update({'font.size': 10, 'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False})
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 30)

GRUPOS = ['SMALL', 'MEDIUM', 'LARGE com corcova', 'LARGE sem corcova', 'BACKGROUND']
COR = {'SMALL': '#2a78d6', 'MEDIUM': '#e8a33d', 'LARGE com corcova': '#1baf7a', 'LARGE sem corcova': '#0b5e40',
       'BACKGROUND': '#7f7f7f'}
ESTILO = {g: ('--' if g == 'LARGE sem corcova' else '-') for g in GRUPOS}
FL = (np.arange(1024) + 1) * 7.8125
'''

CARGA_CODE = r'''
# Resumo por passagem (rel_db = dB acima do fundo TPSW; pers6 = fração das janelas com a faixa > 6 dB acima do fundo)
CACHE = 'data/uniqueship_processed/cache_demon_multibanda_us_resumo.pkl'
arqs = sorted(glob.glob('data/uniqueship_processed/demon_multibanda/*.pkl'))
arqs = [a for a in arqs if not a.endswith('.tmp.pkl')]
if os.path.exists(CACHE) and pd.read_pickle(CACHE)['n_arquivos'] == len(arqs):
    R = pd.read_pickle(CACHE)
else:
    rel, pers, freqs = {}, {}, None
    for a in arqs:
        d = pd.read_pickle(a); pid = int(os.path.basename(a)[:-4]); freqs = d['freqs']
        for c in ('multibanda', 'rapido'):
            for b, v in d[c].items():
                rel.setdefault((c, b), {})[pid] = v['rel_db']; pers.setdefault((c, b), {})[pid] = v['pers6']
    R = {'freqs': freqs, 'n_arquivos': len(arqs),
         'rel_db': {k: pd.DataFrame(v).T.sort_index() for k, v in rel.items()},
         'pers6': {k: pd.DataFrame(v).T.sort_index() for k, v in pers.items()}}
    pd.to_pickle(R, CACHE)
CHAVES = list(R['rel_db'])
FQ = {c: np.asarray(f) for c, f in R['freqs'].items()}

P = pd.read_csv('data/uniqueship/piloto_passagens.csv', index_col='passagem')
L = pd.read_pickle('data/uniqueship_processed/lofar_norml2_medio_passagem.pkl')
ids = R['rel_db'][CHAVES[0]].index.intersection(L.index)
P = P.loc[ids]
P = P[P.classe.isin(['SMALL', 'MEDIUM', 'LARGE', 'BACKGROUND'])]
P['corcova'] = (L.loc[P.index, (FL >= 31) & (FL < 86)].mean(1) / L.loc[P.index].mean(1)).values
P['grupo_cls'] = np.where(P.classe != 'LARGE', P.classe, np.where(P.corcova >= 1.3, 'LARGE com corcova', 'LARGE sem corcova'))
P['navio'] = np.where(P.MMSI > 0, P.MMSI.astype(str), 'bg_' + P.t0.str[:10])   # background agrupado por dia
CHECK = pd.read_csv('reports/uniqueship/demon_multibanda_check.csv')
N = P.groupby('grupo_cls').agg(passagens=('navio', 'size'), navios=('navio', 'nunique')).reindex(GRUPOS)
display(N)
'''

PERFIS_CODE = r'''
# Perfil médio por grupo: média das passagens de cada navio, depois média dos navios (um navio = um voto)
def por_navio(X):
    return X.loc[P.index].groupby(P.navio.values).mean()

GC = P.groupby('navio').grupo_cls.first()

def figura_perfis(config):
    bandas = [b for c, b in CHAVES if c == config]
    fig, ax = plt.subplots(1, len(bandas), figsize=(3.3 * len(bandas), 3.4), sharey=True, squeeze=False)
    for a, b in zip(ax[0], bandas):
        G = por_navio(R['rel_db'][(config, b)])
        for g in GRUPOS:
            a.plot(FQ[config], G[GC.loc[G.index].values == g].mean(), color=COR[g], ls=ESTILO[g], lw=1.1, label=g)
        a.set_xscale('log'); a.set_title(f'{b}'); a.set_xlabel('modulação (Hz)')
        if config == 'rapido':
            a.axvline(25, color='k', lw=0.6, ls=':')
    ax[0][0].set_ylabel('dB acima do fundo (TPSW)'); ax[0][-1].legend(fontsize=7)
    plt.suptitle(f'DEMON {config}: perfil médio por grupo (média por navio)', y=1.02); plt.tight_layout(); plt.show()
'''

FIG_MB_CODE = "figura_perfis('multibanda')"
FIG_RAP_CODE = "figura_perfis('rapido')"

AUC_CODE = r'''
# AUC por navio: regressão logística no rel_db (253 faixas de modulação) de cada passagem, validação cruzada
# agrupada por navio (background por dia), 5 folds. 0,5 = acaso; < 0,5 não tem leitura útil (instabilidade).
def auc(alvo, outro, X):
    sel = P.grupo_cls.isin([alvo, outro]).values
    X, y, g = X[sel], (P.grupo_cls.values[sel] == alvo).astype(int), P.navio.values[sel]
    pr = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, g):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000, class_weight='balanced'))
        pr[te] = m.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return roc_auc_score(y, pr)

CONTRA = ['LARGE com corcova', 'LARGE sem corcova', 'MEDIUM', 'BACKGROUND']
linhas = []
for c, b in CHAVES:
    X = R['rel_db'][(c, b)].loc[P.index].values
    linhas.append({'DEMON': c, 'banda': b, **{o: auc('SMALL', o, X) for o in CONTRA}})
for c in ('multibanda', 'rapido'):
    X = np.hstack([R['rel_db'][k].loc[P.index].values for k in CHAVES if k[0] == c])
    linhas.append({'DEMON': c, 'banda': 'todas juntas', **{o: auc('SMALL', o, X) for o in CONTRA}})
AUC = pd.DataFrame(linhas).set_index(['DEMON', 'banda'])
print('AUC, SMALL contra cada grupo:'); display(AUC.round(3))

fig, a = plt.subplots(figsize=(11, 3.6))
x = np.arange(len(AUC)); w = 0.2
for i, o in enumerate(CONTRA):
    a.bar(x + (i - 1.5) * w, AUC[o], w * 0.92, color=COR[o], label=f'SMALL × {o}')
a.axhline(0.5, color='k', lw=0.7, ls=':'); a.set_ylim(0.3, 1.0)
a.set_xticks(x); a.set_xticklabels([f'{c[:5]}.\n{b}' for c, b in AUC.index], fontsize=7)
a.set_ylabel('AUC (0,5 = acaso)'); a.legend(fontsize=7, ncol=4, loc='upper left')
a.set_title('Quanto cada banda do DEMON separa o SMALL de cada grupo (por navio)'); plt.tight_layout(); plt.show()
'''

DESC_CODE = r'''
# Descritores de linha, que não dependem da posição exata da linha (muda de navio para navio):
#   pico_dB = altura da linha mais forte acima do fundo; f_pico = frequência dessa linha;
#   pers_max = persistência da linha mais persistente (fração das janelas > 6 dB acima do fundo)
D = {}
for k in CHAVES:
    rel = R['rel_db'][k].loc[P.index]; per = R['pers6'][k].loc[P.index]
    D[k] = pd.DataFrame({'pico_dB': rel.max(1).values, 'f_pico_Hz': FQ[k[0]][rel.values.argmax(1)],
                         'pers_max': per.max(1).values}, index=P.index)
MED_DESC = pd.concat({f'{c} {b}': D[(c, b)].groupby(P.grupo_cls).median().reindex(GRUPOS) for c, b in CHAVES}, axis=0)

def auc1(alvo, outro, v):   # AUC de um descritor sozinho, por navio (média das passagens de cada navio)
    s = v.groupby(P.navio).mean(); g = GC.loc[s.index]
    a, o = s[g == alvo], s[g == outro]
    return roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(o))], np.r_[a, o])

AUC_DESC = pd.DataFrame([{'DEMON': c, 'banda': b, 'descritor': d, **{o: auc1('SMALL', o, D[(c, b)][d]) for o in CONTRA}}
                         for c, b in CHAVES for d in ('pico_dB', 'pers_max')]).set_index(['DEMON', 'banda', 'descritor'])
print('Medianas por passagem:'); display(MED_DESC.round(2))
print('AUC de cada descritor sozinho, por navio (> 0,5: SMALL tem valor maior):'); display(AUC_DESC.round(2))
'''

RAPIDO_CODE = r'''
# DEMON rápido: o SMALL tem linhas ACIMA de 25 Hz (fora do alcance do DEMON do IARA)?
# Linha forte = pico >= 6 dB acima do fundo. Por grupo: % de passagens com linha forte, e onde ela cai.
LIM = 6
linhas = []
for b in [b for c, b in CHAVES if c == 'rapido']:
    d = D[('rapido', b)]
    for g in GRUPOS:
        x = d[P.grupo_cls == g]
        forte = x[x.pico_dB >= LIM]
        linhas.append({'banda': b, 'grupo': g, 'passagens': len(x), '% com linha forte': 100 * len(forte) / len(x),
                       '% com linha forte acima de 25 Hz': 100 * (forte.f_pico_Hz > 25).sum() / len(x),
                       'f da linha forte (mediana, Hz)': forte.f_pico_Hz.median()})
RAP = pd.DataFrame(linhas).set_index(['banda', 'grupo'])
display(RAP.round(1))

bandas_r = [b for c, b in CHAVES if c == 'rapido']
fig, ax = plt.subplots(1, len(bandas_r), figsize=(4.2 * len(bandas_r), 3.4), sharey=True)
bins = np.logspace(np.log10(3.9), np.log10(250), 30)
for a, b in zip(ax, bandas_r):
    d = D[('rapido', b)]
    for g in ['SMALL', 'MEDIUM', 'LARGE com corcova', 'LARGE sem corcova']:
        f = d[(P.grupo_cls == g) & (d.pico_dB >= LIM)].f_pico_Hz
        if len(f) >= 10:
            a.hist(f, bins=bins, density=True, histtype='step', lw=1.3, color=COR[g], ls=ESTILO[g], label=f'{g} (n = {len(f)})')
    a.set_xscale('log'); a.axvline(25, color='k', lw=0.6, ls=':'); a.set_title(b); a.set_xlabel('frequência da linha mais forte (Hz)')
ax[0].set_ylabel('densidade'); ax[-1].legend(fontsize=7)
plt.suptitle('DEMON rápido: onde cai a linha mais forte (passagens com linha ≥ 6 dB; pontilhado = 25 Hz)', y=1.02)
plt.tight_layout(); plt.show()
'''


def textos(ns):
    N, A, CK = ns["N"], ns["AUC"], ns["CHECK"]
    ns["T_CHECK"] = (
        f"**Conferência:** numa passagem de ~10 min, o cálculo em blocos reproduz `compute_demon` do pipeline em todas as "
        f"{len(CK) - 1} bandas (diferença relativa máxima {CK.dif_rel_max.iloc[:-1].max():.0e}); a banda de 1–2 kHz do "
        f"multibanda é idêntica ao DEMON já extraído (diferença {CK.dif_rel_max.iloc[-1]:.0e}). "
        f"Passagens: {int(N.passagens.sum())}; navios: {int(N.navios.drop('BACKGROUND').sum())} "
        f"(background: {int(N.loc['BACKGROUND', 'navios'])} dias).")

    def faixa(c, o, excluir_todas=True):
        s = A.loc[c][o]
        if excluir_todas:
            s = s.drop("todas juntas")
        return s

    linhas = []
    for c, nome in [("multibanda", "multibanda (até 25 Hz)"), ("rapido", "rápido (até 250 Hz)")]:
        s_lsem, s_med, s_bg, s_lcom = (faixa(c, o) for o in ["LARGE sem corcova", "MEDIUM", "BACKGROUND", "LARGE com corcova"])
        linhas.append(
            f"* **DEMON {nome}:** contra o background, de {br(s_bg.min(), 2)} a {br(s_bg.max(), 2)}; contra o LARGE com "
            f"corcova, de {br(s_lcom.min(), 2)} a {br(s_lcom.max(), 2)}; contra o **LARGE sem corcova**, de "
            f"{br(s_lsem.min(), 2)} a **{br(s_lsem.max(), 2)}** (melhor: {s_lsem.idxmax()}); contra o **MEDIUM**, de "
            f"{br(s_med.min(), 2)} a **{br(s_med.max(), 2)}** (melhor: {s_med.idxmax()}). Todas as bandas juntas: "
            f"{br(A.loc[(c, 'todas juntas'), 'LARGE sem corcova'], 2)} e {br(A.loc[(c, 'todas juntas'), 'MEDIUM'], 2)}.")
    ns["T_AUC"] = "**Leitura** (AUC; 0,5 = acaso):\n\n" + "\n".join(linhas) + (
        "\n\nA separação do background diz que **há um barco** (o ruído de cavitação pulsa), e não que ele é pequeno. "
        "A pista positiva de SMALL apareceria como AUC alta contra o LARGE sem corcova e contra o MEDIUM.")
    RAP = ns["RAP"]
    lin = []
    for b in RAP.index.get_level_values(0).unique():
        r = RAP.loc[b]
        lin.append(f"* **{b}:** passagens com linha forte: SMALL {br(r.loc['SMALL', '% com linha forte'], 0)}%, MEDIUM "
                   f"{br(r.loc['MEDIUM', '% com linha forte'], 0)}%, LARGE com corcova "
                   f"{br(r.loc['LARGE com corcova', '% com linha forte'], 0)}%, LARGE sem corcova "
                   f"{br(r.loc['LARGE sem corcova', '% com linha forte'], 0)}%, background "
                   f"{br(r.loc['BACKGROUND', '% com linha forte'], 0)}%. Com a linha forte **acima de 25 Hz**: SMALL "
                   f"{br(r.loc['SMALL', '% com linha forte acima de 25 Hz'], 1)}%, MEDIUM "
                   f"{br(r.loc['MEDIUM', '% com linha forte acima de 25 Hz'], 1)}%, LARGE sem corcova "
                   f"{br(r.loc['LARGE sem corcova', '% com linha forte acima de 25 Hz'], 1)}%, background "
                   f"{br(r.loc['BACKGROUND', '% com linha forte acima de 25 Hz'], 1)}%.")
    ns["T_RAP"] = "**Leitura:**\n\n" + "\n".join(lin)

    DOM, ROB, AC, AD = ns["DOM"], ns["ROB"], ns["ACIMA"], ns["AUC_DESC"]
    dl = DOM.loc["LARGE sem corcova"]
    nd = ns["NAV_DOM"]
    r = ROB.xs("LARGE sem corcova", level="SMALL contra")
    lin = []
    for c, nome in [("multibanda", "multibanda"), ("rapido", "rápido")]:
        t, s = r.loc[(c, "todos os navios")], r.loc[(c, f"sem o navio {nd}")]
        lin.append(f"* **{nome}, todas as bandas:** AUC por passagem {br(t['AUC por passagem'], 2)} → "
                   f"{br(s['AUC por passagem'], 2)} sem o navio {nd}; com peso igual por navio, "
                   f"{br(t['AUC com peso igual por navio'], 2)} → {br(s['AUC com peso igual por navio'], 2)}.")
    desc_lsem = AD.xs("pico_dB", level="descritor")["LARGE sem corcova"]
    ns["T_ROB"] = (
        f"**Leitura:** o LARGE sem corcova tem {int(dl['passagens do grupo'])} passagens, e "
        f"**{int(dl['passagens dele'])} ({br(dl['% do grupo'], 0)}%) são de um único navio** ({nd}, "
        f"{br(dl['comprimento (m)'], 0)} m). Ele tem uma linha de ~{br(AC['f mediana no navio dominante (Hz)'].median(), 0)} Hz "
        f"no DEMON rápido e responde por {int(AC['do navio dominante'].max())} das "
        f"{int(AC['passagens com linha forte > 25 Hz'].max())} passagens LARGE sem corcova com linha forte acima de 25 Hz. "
        f"Sem ele, só {br(AC['% sem o navio dominante'].min(), 1)}–{br(AC['% sem o navio dominante'].max(), 1)}% das "
        f"passagens LARGE sem corcova têm linha forte acima de 25 Hz.\n\n" + "\n".join(lin) +
        f"\n\nOs descritores da seção 4 apontam no mesmo sentido: a AUC da altura da linha mais forte, SMALL contra LARGE "
        f"sem corcova, fica entre {br(desc_lsem.min(), 2)} e {br(desc_lsem.max(), 2)}, **abaixo de 0,5**. Ou seja, o "
        f"que separa é o SMALL ter linhas **mais fracas**: de novo uma ausência, e não um sinal próprio do SMALL.")
    ns["CONCLUSOES"] = "## Conclusões\n\n" + ns.get("T_CONC", "")


ROBUSTO_CODE = r'''
# Quanto de cada grupo vem de um navio só? E a AUC contra o LARGE sem corcova sem o navio dominante e com
# peso igual por navio (cada navio soma 1 na AUC, por mais passagens que tenha)
DOM = (P.groupby('grupo_cls').navio.agg(lambda s: s.value_counts().index[0]).to_frame('navio dominante')
       .assign(**{'passagens dele': P.groupby('grupo_cls').navio.agg(lambda s: s.value_counts().iloc[0])})
       .join(N.passagens.rename('passagens do grupo')).reindex(GRUPOS))
DOM['% do grupo'] = 100 * DOM['passagens dele'] / DOM['passagens do grupo']
DOM['comprimento (m)'] = [P[P.navio == n].length.iloc[0] if not str(n).startswith('bg_') else np.nan for n in DOM['navio dominante']]
display(DOM.round(1))
NAV_DOM = DOM.loc['LARGE sem corcova', 'navio dominante']

def auc2(alvo, outro, X, fora=None):
    sel = P.grupo_cls.isin([alvo, outro]).values
    if fora is not None:
        sel &= (P.navio != fora).values
    X, y, g = X[sel], (P.grupo_cls.values[sel] == alvo).astype(int), P.navio.values[sel]
    pr = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, g):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000, class_weight='balanced'))
        pr[te] = m.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    w = 1 / pd.Series(g).map(pd.Series(g).value_counts()).values
    return roc_auc_score(y, pr), roc_auc_score(y, pr, sample_weight=w)

linhas = []
for c in ('multibanda', 'rapido'):
    X = np.hstack([R['rel_db'][k].loc[P.index].values for k in CHAVES if k[0] == c])
    for o, foras in [('LARGE sem corcova', [None, NAV_DOM]), ('MEDIUM', [None])]:
        for fora in foras:
            nome = 'todos os navios' if fora is None else f'sem o navio {fora}'
            a, aw = auc2('SMALL', o, X, fora)
            linhas.append({'DEMON': c, 'SMALL contra': o, 'navios': nome, 'AUC por passagem': a, 'AUC com peso igual por navio': aw})
ROB = pd.DataFrame(linhas).set_index(['DEMON', 'SMALL contra', 'navios'])
display(ROB.round(3))

# Linhas fortes acima de 25 Hz no LARGE sem corcova: quantas são do navio dominante?
ACIMA = []
for b in [b for c, b in CHAVES if c == 'rapido']:
    d = D[('rapido', b)]
    q = (P.grupo_cls == 'LARGE sem corcova') & (d.pico_dB >= LIM) & (d.f_pico_Hz > 25)
    resto = (P.grupo_cls == 'LARGE sem corcova') & (P.navio != NAV_DOM)
    ACIMA.append({'banda': b, 'passagens com linha forte > 25 Hz': int(q.sum()),
                  'do navio dominante': int((q & (P.navio == NAV_DOM)).sum()),
                  'f mediana no navio dominante (Hz)': d[q & (P.navio == NAV_DOM)].f_pico_Hz.median(),
                  '% sem o navio dominante': 100 * (q & resto).sum() / resto.sum()})
ACIMA = pd.DataFrame(ACIMA).set_index('banda')
display(ACIMA.round(1))
'''

T_CONC_CODE = r'''
# Resumo numérico para as conclusões
mb, rp = AUC.loc['multibanda'], AUC.loc['rapido']
RESUMO = pd.DataFrame({'melhor AUC × LARGE sem corcova': [mb['LARGE sem corcova'].max(), rp['LARGE sem corcova'].max()],
                       'melhor AUC × MEDIUM': [mb['MEDIUM'].max(), rp['MEDIUM'].max()],
                       'melhor AUC × BACKGROUND': [mb['BACKGROUND'].max(), rp['BACKGROUND'].max()]},
                      index=['multibanda (até 25 Hz)', 'rápido (até 250 Hz)'])
display(RESUMO.round(3))
'''


def conclusoes(ns):
    RS, RAP = ns["RESUMO"], ns["RAP"]
    acima_s = RAP.xs("SMALL", level="grupo")["% com linha forte acima de 25 Hz"]
    acima_l = RAP.xs("LARGE sem corcova", level="grupo")["% com linha forte acima de 25 Hz"]
    lsem = RS["melhor AUC × LARGE sem corcova"].max()
    med = RS["melhor AUC × MEDIUM"].max()
    ROB, nd, AC = ns["ROB"], ns["NAV_DOM"], ns["ACIMA"]
    rob = ROB.xs("LARGE sem corcova", level="SMALL contra").xs(f"sem o navio {nd}", level="navios")["AUC com peso igual por navio"]
    medw = ROB.xs("MEDIUM", level="SMALL contra")["AUC com peso igual por navio"]
    return (
        "## Conclusões\n\n"
        f"* O DEMON, em qualquer banda e alcance, separa bem o SMALL do background (melhor AUC "
        f"{br(RS['melhor AUC × BACKGROUND'].max(), 2)}): ele detecta que há um barco, e não o tamanho.\n"
        f"* Contra o LARGE sem corcova, a melhor AUC por passagem é {br(lsem, 2)}. Sem o navio {nd} e com peso igual por "
        f"navio, ela fica em {br(rob.min(), 2)}–{br(rob.max(), 2)}. Contra o MEDIUM, {br(med, 2)} por passagem e "
        f"{br(medw.min(), 2)}–{br(medw.max(), 2)} com peso igual por navio. "
        + ("Isso fica perto do acaso: **o DEMON não mostra pista positiva de SMALL**, nem com 5 bandas de cavitação nem "
           "com a modulação até 250 Hz."
           if max(rob.max(), medw.max()) < 0.7 else
           "Há uma separação moderada, que precisa ser confirmada antes de ser chamada de pista.")
        + " Essa separação vem de o SMALL ter linhas de hélice mais fracas e menos persistentes que o LARGE (AUC dos "
        "descritores abaixo de 0,5), e não de um sinal próprio do SMALL. Mesmo sendo uma ausência, ela é útil: os LARGE "
        "sem corcova são justamente os que o LOFAR confunde com SMALL, e o DEMON os distingue em parte, o que sugere "
        "combinar LOFAR e DEMON no modelo. Contra o MEDIUM, nada separa.\n"
        f"* Linhas fortes acima de 25 Hz: {br(acima_s.min(), 1)}–{br(acima_s.max(), 1)}% das passagens SMALL, contra "
        f"{br(AC['% sem o navio dominante'].min(), 1)}–{br(AC['% sem o navio dominante'].max(), 1)}% das LARGE sem corcova "
        f"sem o navio dominante ({br(acima_l.min(), 1)}–{br(acima_l.max(), 1)}% com ele). A hipótese de que o DEMON do IARA "
        f"perde o SMALL por não enxergar acima de 25 Hz "
        f"{'não se confirma' if acima_s.max() < 20 else 'merece atenção'}: a maioria das passagens SMALL não tem linha "
        f"forte acima de 25 Hz.\n"
        "* Limitações: o DEMON aqui é resumido pela média da passagem (linhas que mudam de frequência durante a passagem "
        "se espalham); a UniqueShip é um único local (Estreito da Geórgia), e a classe vem do comprimento no AIS.")


def celulas(ns):
    return [
        md("# UniqueShip: há pista positiva de SMALL no DEMON?\n\n"
           "No notebook 45, o modelo LOFAR diz SMALL sobretudo quando **falta** a corcova de 31–86 Hz do LARGE, e o "
           "DEMON do IARA (banda 1–2 kHz, modulação até 25 Hz) também não mostrou pista própria de SMALL. Aqui o DEMON da "
           "UniqueShip é recalculado de duas formas, com muito mais navios que no IARA:\n\n"
           "* **multibanda:** os mesmos parâmetros do `demon_multibanda` do IARA, em 5 bandas de cavitação. Pergunta: a "
           "pulsação do SMALL aparece melhor em outra banda?\n"
           "* **rápido:** banda-base de 500 Hz, modulação até 250 Hz. Pergunta: o SMALL pulsa mais rápido do que o "
           "DEMON atual (até 25 Hz) consegue ver?\n\n"
           "Scripts: `scratch/uniqueship/extrair_demon.py` e `scratch/uniqueship/extrair_demon_multibanda.py`. "
           "Gerador: `notebooks/src/generate_uniqueship_demon_notebook.py`."),
        code(SETUP_CODE),
        md("## 1. O DEMON, o multibanda e o rápido\n\n"
           "O hélice forma e estoura bolhas (cavitação), um chiado de banda larga que **pulsa** no ritmo do hélice. O "
           "DEMON (1) filtra uma banda desse chiado, (2) tira o envelope (o volume ao longo do tempo) e (3) calcula o "
           "espectro do envelope: as linhas mostram a rotação do eixo e a passagem das pás.\n\n"
           "| | banda-base | modulação | resolução | janela | bandas de cavitação |\n|---|---|---|---|---|---|\n"
           "| DEMON do IARA | 50 Hz | 0,4–25 Hz | 0,098 Hz | 10,24 s a cada 5,12 s | 1–2 kHz |\n"
           "| **multibanda** | 50 Hz | 0,4–25 Hz | 0,098 Hz | 10,24 s a cada 5,12 s | 0,5–1, 1–2, 2–4, 4–8, 8–14 kHz |\n"
           "| **rápido** | 500 Hz | 3,9–250 Hz | 0,98 Hz | 1,024 s a cada 0,512 s | 1–2, 2–4, 4–8 kHz |\n\n"
           "Mesmo cálculo do pipeline (`compute_demon`: Chebyshev II, envelope |x|, decimação FIR, STFT de 512 pontos). "
           "No IARA, a última banda do multibanda é 8–16 kHz; a UniqueShip (32 kHz) só vai até 16 kHz, por isso 8–14 kHz.\n\n"
           "Cada passagem é resumida como no `demon_multibanda` do IARA: **rel_db**, o espectro médio em dB acima do fundo "
           "(TPSW), e **pers6**, a fração das janelas em que cada faixa fica mais de 6 dB acima do fundo.\n\n"
           "**Grupos:** o LARGE é dividido pela corcova de 31–86 Hz no LOFAR (razão ≥ 1,3: com corcova). Os LARGE sem "
           "corcova são os que o modelo LOFAR chama de SMALL: uma pista positiva de SMALL tem que separar o SMALL "
           "deles também."),
        code(CARGA_CODE),
        md(ns["T_CHECK"]),
        md("## 2. Perfis por grupo"),
        code(PERFIS_CODE),
        md("### Multibanda (modulação até 25 Hz)"),
        code(FIG_MB_CODE),
        md("### Rápido (modulação até 250 Hz; pontilhado = 25 Hz, o limite do DEMON do IARA)"),
        code(FIG_RAP_CODE),
        md("## 3. O DEMON separa o SMALL?\n\n"
           "Regressão logística no rel_db de cada passagem, validação cruzada agrupada por navio (nenhum navio no treino "
           "e no teste ao mesmo tempo; background agrupado por dia), medida pela AUC."),
        code(AUC_CODE),
        md(ns["T_AUC"]),
        md("## 4. Descritores de linha\n\n"
           "A posição da linha muda de navio para navio, e a média pode apagá-la. Estes descritores não dependem da "
           "posição: a altura da linha mais forte acima do fundo e a persistência da linha mais persistente."),
        code(DESC_CODE),
        md("## 5. O SMALL tem linhas acima de 25 Hz?\n\n"
           "Barcos pequenos têm motor de rotação alta: se o eixo ou as pás pulsam acima de 25 Hz, o DEMON do IARA não "
           "enxerga. O DEMON rápido vai até 250 Hz."),
        code(RAPIDO_CODE),
        md(ns["T_RAP"]),
        md("## 6. A separação do LARGE sem corcova é robusta?\n\n"
           "A AUC por passagem dá mais peso aos navios com muitas passagens. Aqui: quanto de cada grupo vem de um navio "
           "só, e a AUC sem o navio dominante e com peso igual por navio."),
        code(ROBUSTO_CODE),
        md(ns["T_ROB"]),
        code(T_CONC_CODE),
        md(conclusoes(ns)),
    ]


def build():
    filename = os.path.join(NOTEBOOKS_DIR, "46_uniqueship_demon_small.ipynb")
    ns = {}
    for src in (SETUP_CODE, CARGA_CODE, PERFIS_CODE, AUC_CODE, DESC_CODE, RAPIDO_CODE, ROBUSTO_CODE, T_CONC_CODE):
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
