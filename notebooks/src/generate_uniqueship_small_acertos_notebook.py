"""
Gera notebooks/47_uniqueship_small_acertos.ipynb: o que faz o modelo ACERTAR o SMALL? (base UniqueShip)

Dentro do próprio SMALL: as passagens que a MLP (split por navio, 5x2cv, teste UniqueShip) chama de SMALL contra as que
ela chama de LARGE ou de BACKGROUND. Cada passagem foi testada 5 vezes (uma por repetição do 5x2cv); o desfecho da
passagem é a classe prevista mais vezes.

Passos:
  1. desfechos; o acerto é do navio ou da passagem? (navios sempre acertados, sempre errados, mistos)
  2. contexto da passagem: distância mínima, velocidade, comprimento, duração, tipo AIS, hidrofone, hora
  3. acústica (o que o modelo vê): espectro médio NORM_L2 por desfecho, corcova 31–86 Hz, energia acima de 500 Hz,
     linhas do DEMON
  4. dentro do mesmo navio: passagens acertadas x erradas (controla o navio)
  5. tudo junto: regressão logística, validação cruzada agrupada por navio
  6. conclusões

Fontes (nenhum número digitado à mão): reports/uniqueship/treino_us_navio_mlp_pred.parquet
(scratch/uniqueship/treinar_uniqueship.py), data/uniqueship/piloto_passagens.csv,
data/uniqueship_processed/lofar_norml2_medio_passagem.pkl (scratch/uniqueship/assinatura_small.py),
data/uniqueship_processed/cache_demon_multibanda_us_resumo.pkl (notebook 46).

Rodar no container iara-dev, na raiz:  python notebooks/src/generate_uniqueship_small_acertos_notebook.py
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
from scipy import stats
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

CLS = ['SMALL', 'MEDIUM', 'LARGE', 'BACKGROUND']
FL = (np.arange(1024) + 1) * 7.8125
DESF = ['acerto', '→ LARGE', '→ BACKGROUND']          # desfechos das passagens SMALL
REF = ['LARGE acertado', 'BACKGROUND acertado']        # referências
COR = {'acerto': '#2a78d6', '→ LARGE': '#1baf7a', '→ BACKGROUND': '#7f7f7f', '→ MEDIUM': '#e8a33d',
       'LARGE acertado': '#0b5e40', 'BACKGROUND acertado': '#3d3d3d'}
ESTILO = {**{d: '-' for d in DESF}, '→ MEDIUM': '-', 'LARGE acertado': ':', 'BACKGROUND acertado': ':'}
'''

CARGA_CODE = r'''
# Predições da MLP no split por navio: cada passagem da UniqueShip foi testada 5 vezes (uma por repetição do 5x2cv)
PR = pd.read_parquet('reports/uniqueship/treino_us_navio_mlp_pred.parquet')
PR = PR[PR.base == 'UniqueShip (teste)']
votos = PR.groupby('id')[[f'voto_{c}' for c in CLS]].mean()
cont = pd.crosstab(PR.id, PR.pred).reindex(columns=range(4), fill_value=0)
cont = cont + 1e-3 * votos.values            # empate entre repetições: decide a média dos votos das janelas
Q = pd.DataFrame({'real': PR.groupby('id').real.first().map(dict(enumerate(CLS))),
                  'previsto': cont.values.argmax(1), 'testes': PR.groupby('id').size(),
                  '% de testes SMALL': 100 * (PR.pred == 0).groupby(PR.id).mean()}, index=cont.index)
Q['previsto'] = Q.previsto.map(dict(enumerate(CLS)))
Q = Q.join(votos)

P = pd.read_csv('data/uniqueship/piloto_passagens.csv', index_col='passagem').loc[Q.index]
P = P.join(Q)
P['navio'] = np.where(P.MMSI > 0, P.MMSI.astype(str), 'bg_' + P.t0.str[:10])
P['hora_local'] = (pd.to_datetime(P.t0).dt.hour - 8) % 24            # UTC-8 (Pacífico, sem horário de verão)
P['tipo AIS'] = P.label

# O que o modelo vê: média NORM_L2 da passagem
L = pd.read_pickle('data/uniqueship_processed/lofar_norml2_medio_passagem.pkl').loc[P.index]
P['corcova 31–86 Hz'] = (L.loc[:, (FL >= 31) & (FL < 86)].mean(1) / L.mean(1)).values
P['energia acima de 500 Hz'] = (L.loc[:, FL >= 500].mean(1) / L.mean(1)).values
P['energia abaixo de 31 Hz'] = (L.loc[:, FL < 31].mean(1) / L.mean(1)).values
# DEMON multibanda 4–8 kHz (notebook 46): altura da linha mais forte e persistência da linha mais persistente
DM = pd.read_pickle('data/uniqueship_processed/cache_demon_multibanda_us_resumo.pkl')
k = ('multibanda', '4–8 kHz')
P['linha DEMON (dB)'] = DM['rel_db'][k].max(1).reindex(P.index).values
P['persistência DEMON'] = DM['pers6'][k].max(1).reindex(P.index).values

def desfecho(r):
    if r.real == 'SMALL':
        return 'acerto' if r.previsto == 'SMALL' else f'→ {r.previsto}'
    if r.real == r.previsto and r.real in ('LARGE', 'BACKGROUND'):
        return f'{r.real} acertado'
    return 'outro'
P['desfecho'] = P.apply(desfecho, axis=1)
S = P[P.real == 'SMALL'].copy()
TAB = (S.groupby('desfecho').agg(passagens=('navio', 'size'), navios=('navio', 'nunique'))
       .reindex(DESF + ['→ MEDIUM']).fillna(0).astype(int))
TAB['% das passagens SMALL'] = 100 * TAB.passagens / len(S)
display(TAB.round(1))
'''

NAVIO_CODE = r'''
# O acerto é do NAVIO ou da PASSAGEM? Para navios com >= 3 passagens: fração das passagens acertadas.
# Comparação com o acaso: o mesmo cálculo com os desfechos embaralhados entre as passagens (mesmo nº por navio).
S['ok'] = (S.desfecho == 'acerto').astype(int)
n_pas = S.groupby('navio').size()
nav3 = n_pas[n_pas >= 3].index
S3 = S[S.navio.isin(nav3)]
taxa = S3.groupby('navio').ok.mean()

def perfil(t):
    return pd.Series({'sempre acertados (≥ 80%)': (t >= 0.8).mean() * 100, 'mistos': ((t > 0.2) & (t < 0.8)).mean() * 100,
                      'sempre errados (≤ 20%)': (t <= 0.2).mean() * 100})

rng = np.random.default_rng(0)
emb = [perfil(S3.assign(ok=rng.permutation(S3.ok.values)).groupby('navio').ok.mean()) for _ in range(200)]
NAV = pd.DataFrame({'observado (% dos navios)': perfil(taxa), 'se o acerto fosse sorteado (% dos navios)': pd.concat(emb, axis=1).mean(1)})
display(NAV.round(1))

fig, a = plt.subplots(figsize=(8, 3.4))
a.hist(taxa * 100, bins=np.linspace(0, 100, 11), color=COR['acerto'], alpha=0.8, label='observado')
a.hist(S3.assign(ok=rng.permutation(S3.ok.values)).groupby('navio').ok.mean() * 100, bins=np.linspace(0, 100, 11),
       histtype='step', color='k', lw=1.3, label='acerto sorteado (uma rodada)')
a.set_xlabel('% das passagens do navio acertadas'); a.set_ylabel('navios')
a.set_title(f'SMALL: acerto por navio ({len(taxa)} navios com ≥ 3 passagens)'); a.legend(fontsize=8)
plt.tight_layout(); plt.show()
'''

CONTEXTO_CODE = r'''
# Taxa de cada desfecho por faixa (quintis) de cada variável de contexto. Passagens SMALL.
VARS_C = [('dist_min', 'distância mínima ao hidrofone (m)'), ('sog_med', 'velocidade média (nós)'),
          ('length', 'comprimento no AIS (m)'), ('dur_s', 'duração da passagem (s)'), ('hora_local', 'hora local')]
fig, ax = plt.subplots(1, len(VARS_C), figsize=(3.3 * len(VARS_C), 3.3), sharey=True)
QUINT = {}
for a, (v, nome) in zip(ax, VARS_C):
    q = pd.qcut(S[v], 5, duplicates='drop')
    t = pd.crosstab(q, S.desfecho, normalize='index').reindex(columns=DESF, fill_value=0) * 100
    QUINT[v] = t
    x = [iv.mid for iv in t.index]
    for d in DESF:
        a.plot(x, t[d], marker='o', ms=4, color=COR[d], label=d)
    a.set_xlabel(nome); a.set_ylim(0, 100)
ax[0].set_ylabel('% das passagens SMALL'); ax[-1].legend(fontsize=7)
plt.suptitle('SMALL: desfecho por quintil de cada variável de contexto', y=1.02); plt.tight_layout(); plt.show()

# Correlação (Spearman) de cada variável com o acerto, e AUC da variável sozinha com peso igual por navio
def auc_navio(y, v, g):
    m = ~np.isnan(v)
    w = 1 / pd.Series(g[m]).map(pd.Series(g[m]).value_counts()).values
    return roc_auc_score(y[m], v[m], sample_weight=w)

linhas = []
for v, nome in VARS_C:
    for d in ['→ LARGE', '→ BACKGROUND']:
        s = S[S.desfecho.isin(['acerto', d])]
        linhas.append({'variável': nome, 'acerto contra': d,
                       'mediana acerto': s[s.desfecho == 'acerto'][v].median(), f'mediana erro': s[s.desfecho == d][v].median(),
                       'AUC (peso igual por navio)': auc_navio((s.desfecho == 'acerto').astype(int).values, s[v].values.astype(float), s.navio.values)})
CTX = pd.DataFrame(linhas).set_index(['variável', 'acerto contra'])
print('AUC > 0,5: a variável é MAIOR nas passagens acertadas; < 0,5: menor.')
display(CTX.round(2))
'''

TIPO_CODE = r'''
# Por tipo de embarcação no AIS e por hidrofone
def tabela(col):
    t = pd.crosstab(S[col], S.desfecho).reindex(columns=DESF, fill_value=0)
    r = (100 * t.div(t.sum(1), axis=0)).add_prefix('% ')
    r.insert(0, 'navios', S.groupby(col).navio.nunique()); r.insert(0, 'passagens', t.sum(1))
    r.insert(2, 'comprimento mediano (m)', S.groupby(col).length.median())
    return r.sort_values('passagens', ascending=False)
TIPO = tabela('tipo AIS')
HID = tabela('hydrophone')
display(TIPO.round(1)); display(HID.round(1))
'''

ESPECTRO_CODE = r'''
# Espectro médio NORM_L2 (o que o modelo vê) por desfecho, com peso igual por navio (média das passagens de cada navio,
# depois média dos navios). Referências: LARGE e BACKGROUND acertados.
GRUPOS_E = DESF + REF
def media_navio(idx):
    return L.loc[idx].groupby(P.loc[idx, 'navio'].values).mean().mean()
ESP = pd.DataFrame({g: media_navio(P.index[P.desfecho == g]) for g in GRUPOS_E})
ESP.index = FL
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
for g in GRUPOS_E:
    ax[0].plot(FL, ESP[g], color=COR[g], ls=ESTILO[g], lw=1.2, label=f'{g} ({P[P.desfecho == g].navio.nunique()} navios)')
ax[0].set_xscale('log'); ax[0].set_xlabel('frequência (Hz)'); ax[0].set_ylabel('NORM_L2 médio')
ax[0].axvspan(31, 86, color='k', alpha=0.06); ax[0].legend(fontsize=7); ax[0].set_title('espectro médio por desfecho')
for g in ['→ LARGE', '→ BACKGROUND', 'LARGE acertado', 'BACKGROUND acertado']:
    ax[1].plot(FL, 20 * np.log10(ESP[g] / ESP['acerto']), color=COR[g], ls=ESTILO[g], lw=1.2, label=f'{g} ÷ SMALL acertado')
ax[1].axhline(0, color=COR['acerto'], lw=1); ax[1].axvspan(31, 86, color='k', alpha=0.06)
ax[1].set_xscale('log'); ax[1].set_xlabel('frequência (Hz)'); ax[1].set_ylabel('dB em relação ao SMALL acertado')
ax[1].legend(fontsize=7); ax[1].set_title('diferença para o SMALL acertado')
plt.tight_layout(); plt.show()
'''

BANDA_CODE = r'''
# No gráfico, entre ~100 e 300 Hz o SMALL acertado fica acima de todos os outros grupos, e acima de 300 Hz todos coincidem.
# É uma pista positiva? Medida que não depende da corcova nem do extremo grave: energia em 100–300 Hz ÷ energia em
# 300–2000 Hz (dB), comparada com TODOS os grupos (inclusive o LARGE sem corcova). AUC com peso igual por navio.
P['100–300 ÷ 300–2000 Hz (dB)'] = 10 * np.log10(L.loc[:, (FL >= 100) & (FL < 300)].mean(1) / L.loc[:, (FL >= 300) & (FL < 2000)].mean(1)).values
P['grupo'] = np.where(P.real != 'LARGE', P.real, np.where(P['corcova 31–86 Hz'] >= 1.3, 'LARGE com corcova', 'LARGE sem corcova'))
v = '100–300 ÷ 300–2000 Hz (dB)'
OUTROS = ['LARGE com corcova', 'LARGE sem corcova', 'MEDIUM', 'BACKGROUND']
B13 = pd.DataFrame({'mediana por navio (dB)': P.groupby(['grupo', 'navio'])[v].median().groupby('grupo').median()}).reindex(['SMALL'] + OUTROS)
sel = lambda o: P[P.grupo.isin(['SMALL', o])]
B13['AUC SMALL × grupo'] = [np.nan] + [auc_navio((sel(o).grupo == 'SMALL').astype(int).values, sel(o)[v].values, sel(o).navio.values) for o in OUTROS]
display(B13.round(2))
'''

ACUST_CODE = r'''
# Descritores acústicos por desfecho (cinza claro = faixa 31–86 Hz da corcova)
VARS_A = ['corcova 31–86 Hz', 'energia acima de 500 Hz', 'energia abaixo de 31 Hz', 'linha DEMON (dB)', 'persistência DEMON']
fig, ax = plt.subplots(1, len(VARS_A), figsize=(3.2 * len(VARS_A), 3.6))
for a, v in zip(ax, VARS_A):
    dados = [P[P.desfecho == g][v].dropna().values for g in GRUPOS_E]
    bp = a.boxplot(dados, showfliers=False, patch_artist=True, widths=0.6)
    for patch, g in zip(bp['boxes'], GRUPOS_E):
        patch.set_facecolor(COR[g]); patch.set_alpha(0.6)
    a.set_xticklabels(['SMALL\nacerto', 'SMALL\n→ LARGE', 'SMALL\n→ BG', 'LARGE\nacerto', 'BG\nacerto'], fontsize=7)
    a.set_title(v, fontsize=9)
plt.tight_layout(); plt.show()
linhas = []
for v in VARS_A:
    for d in ['→ LARGE', '→ BACKGROUND']:
        s = S[S.desfecho.isin(['acerto', d])]
        linhas.append({'variável': v, 'acerto contra': d, 'mediana acerto': s[s.desfecho == 'acerto'][v].median(),
                       'mediana erro': s[s.desfecho == d][v].median(),
                       'AUC (peso igual por navio)': auc_navio((s.desfecho == 'acerto').astype(int).values, s[v].values.astype(float), s.navio.values)})
ACU = pd.DataFrame(linhas).set_index(['variável', 'acerto contra'])
MED_REF = P[P.desfecho.isin(REF)].groupby('desfecho')[VARS_A].median()
print('AUC > 0,5: a variável é MAIOR nas passagens acertadas; < 0,5: menor.')
display(ACU.round(2)); print('Medianas das referências:'); display(MED_REF.round(2))
'''

PAREADO_CODE = r'''
# Dentro do MESMO navio: navios SMALL com passagens acertadas E erradas. Para cada navio, mediana da variável nas
# acertadas menos a mediana nas erradas; teste de Wilcoxon pareado (navio = unidade).
VARS_P = [('dist_min', 'distância mínima (m)'), ('sog_med', 'velocidade (nós)'), ('dur_s', 'duração (s)'),
          ('corcova 31–86 Hz', 'corcova 31–86 Hz'), ('energia acima de 500 Hz', 'energia acima de 500 Hz'),
          ('linha DEMON (dB)', 'linha DEMON (dB)')]
linhas = []
for d in ['→ LARGE', '→ BACKGROUND']:
    s = S[S.desfecho.isin(['acerto', d])]
    ambos = s.groupby('navio').desfecho.nunique()
    s = s[s.navio.isin(ambos[ambos == 2].index)]
    for v, nome in VARS_P:
        m = s.groupby(['navio', 'desfecho'])[v].median().unstack()
        dif = (m['acerto'] - m[d]).dropna()
        linhas.append({'erro': d, 'variável': nome, 'navios': len(dif), 'mediana (acerto − erro)': dif.median(),
                       '% dos navios com acerto maior': 100 * (dif > 0).mean(), 'p (Wilcoxon)': stats.wilcoxon(dif).pvalue})
PAR = pd.DataFrame(linhas).set_index(['erro', 'variável'])
display(PAR.round(3))
'''

VIZINHO_CODE = r'''
# A corcova das passagens SMALL chamadas de LARGE vem de um navio grande por perto? A UniqueShip só guarda trechos com
# um único navio dentro do raio, mas um navio grande que acabou de sair (ou vai entrar) continua audível.
# Tempo até o trecho mais próximo de um navio LARGE no mesmo hidrofone, na base UniqueShip inteira
# (scratch/uniqueship/vizinho_large.py).
V = pd.read_csv('reports/uniqueship/vizinho_large.csv', index_col='passagem')
S = S.join(V[['min_ate_large']])
FAIXAS_V = [0, 10, 20, 40, 80, 160, np.inf]
fx = pd.cut(S.min_ate_large, FAIXAS_V, include_lowest=True,
            labels=[f'{a:.0f}–{b:.0f} min' if np.isfinite(b) else f'> {a:.0f} min' for a, b in zip(FAIXAS_V[:-1], FAIXAS_V[1:])])
VIZ = pd.crosstab(fx, S.desfecho, normalize='index').reindex(columns=DESF + ['→ MEDIUM'], fill_value=0).mul(100)
VIZ.insert(0, 'passagens', fx.value_counts().reindex(VIZ.index))
VIZ['corcova mediana'] = S.groupby(fx)['corcova 31–86 Hz'].median()
VIZ_MED = S.groupby('desfecho').min_ate_large.median().reindex(DESF)
display(VIZ.round(1))
print('Mediana do tempo até o LARGE mais próximo (min):'); display(VIZ_MED.round(1))
'''

MULTI_CODE = r'''
# Tudo junto: regressão logística prevendo o acerto, validação cruzada agrupada por navio (5 folds).
# AUC com peso igual por navio. Coeficientes padronizados do modelo ajustado em todas as passagens.
CTX_V = ['dist_min', 'sog_med', 'length', 'dur_s']
ACU_V = ['corcova 31–86 Hz', 'energia acima de 500 Hz', 'energia abaixo de 31 Hz', 'linha DEMON (dB)', 'persistência DEMON']
def cv_auc(s, cols):
    X, y, g = s[cols].values, (s.desfecho == 'acerto').astype(int).values, s.navio.values
    pr = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, g):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000, class_weight='balanced'))
        pr[te] = m.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    w = 1 / pd.Series(g).map(pd.Series(g).value_counts()).values
    return roc_auc_score(y, pr, sample_weight=w)

linhas, coefs = [], {}
for d in ['→ LARGE', '→ BACKGROUND']:
    s = S[S.desfecho.isin(['acerto', d])].dropna(subset=CTX_V + ACU_V)
    linhas.append({'acerto contra': d, 'passagens': len(s), 'navios': s.navio.nunique(),
                   'contexto': cv_auc(s, CTX_V), 'acústica': cv_auc(s, ACU_V), 'contexto + acústica': cv_auc(s, CTX_V + ACU_V)})
    m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000, class_weight='balanced'))
    m.fit(s[CTX_V + ACU_V].values, (s.desfecho == 'acerto').astype(int).values)
    coefs[f'acerto × {d}'] = pd.Series(m[-1].coef_[0], index=CTX_V + ACU_V)
MULTI = pd.DataFrame(linhas).set_index('acerto contra')
COEF = pd.DataFrame(coefs)
print('AUC (validação cruzada por navio, peso igual por navio):'); display(MULTI.round(3))
print('Coeficientes padronizados (> 0: valor maior favorece o acerto):'); display(COEF.round(2))
fig, a = plt.subplots(figsize=(8, 3.6))
y = np.arange(len(COEF)); h = 0.38
for i, (c, cor) in enumerate(zip(COEF.columns, [COR['→ LARGE'], COR['→ BACKGROUND']])):
    a.barh(y + (i - 0.5) * h, COEF[c], h * 0.9, color=cor, label=c)
a.set_yticks(y); a.set_yticklabels(COEF.index, fontsize=8); a.axvline(0, color='k', lw=0.6); a.invert_yaxis()
a.set_xlabel('coeficiente padronizado (> 0 favorece o acerto)'); a.legend(fontsize=8)
a.set_title('O que pesa no acerto do SMALL'); plt.tight_layout(); plt.show()
'''


def textos(ns):
    TAB, NAV, CTX, ACU, PAR, MULTI, TIPO, HID, MR = (ns[k] for k in
                                                     ("TAB", "NAV", "CTX", "ACU", "PAR", "MULTI", "TIPO", "HID", "MED_REF"))
    S = ns["S"]
    t = {}
    t["T_TAB"] = (
        f"**{len(S)} passagens SMALL de {S.navio.nunique()} navios.** O modelo acerta "
        f"{br(TAB.loc['acerto', '% das passagens SMALL'], 1)}%; erra para LARGE em "
        f"{br(TAB.loc['→ LARGE', '% das passagens SMALL'], 1)}% e para BACKGROUND em "
        f"{br(TAB.loc['→ BACKGROUND', '% das passagens SMALL'], 1)}% "
        f"(para MEDIUM, {br(TAB.loc['→ MEDIUM', '% das passagens SMALL'], 1)}%, que fica fora da análise).")
    o, e = NAV.iloc[:, 0], NAV.iloc[:, 1]
    t["T_NAV"] = (
        f"**Leitura:** dos navios com 3 ou mais passagens, {br(o['sempre acertados (≥ 80%)'], 0)}% são quase sempre "
        f"acertados, {br(o['sempre errados (≤ 20%)'], 0)}% quase sempre errados e {br(o['mistos'], 0)}% mistos. Se o acerto "
        f"fosse sorteado entre as passagens, sem relação com o navio, seriam {br(e['sempre acertados (≥ 80%)'], 0)}%, "
        f"{br(e['sempre errados (≤ 20%)'], 0)}% e {br(e['mistos'], 0)}%. "
        + ("Há mais navios nos extremos do que o acaso daria: **parte do acerto é do navio** (o som dele), e não só da "
           "passagem." if o['sempre errados (≤ 20%)'] + o['sempre acertados (≥ 80%)'] >
           e['sempre errados (≤ 20%)'] + e['sempre acertados (≥ 80%)'] + 5 else
           "A distribuição é parecida com a do acaso: o acerto depende mais da passagem do que do navio."))

    def frase(tab, v, d):
        r = tab.loc[(v, d)]
        return (f"{v.split(' (')[0]}: mediana {br(r['mediana acerto'], 1)} nos acertos e {br(r.iloc[1], 1)} nos erros "
                f"(AUC {br(r['AUC (peso igual por navio)'], 2)})")
    lin = []
    for d in ["→ LARGE", "→ BACKGROUND"]:
        sub = CTX.xs(d, level=1)["AUC (peso igual por navio)"]
        forte = sub[(sub - 0.5).abs() >= 0.1].index.tolist()
        lin.append(f"* **acerto × {d}:** " + "; ".join(frase(CTX, v, d) for v in CTX.xs(d, level=1).index) + ". "
                   + (f"As que mais separam: {', '.join(forte)}." if forte else "Nenhuma variável separa bem sozinha (AUC entre 0,4 e 0,6)."))
    t["T_CTX"] = "**Leitura** (AUC > 0,5: maior nos acertos; 0,5 = não separa):\n\n" + "\n".join(lin)

    tl = TIPO[TIPO.passagens >= 50]
    melhor, pior = tl["% acerto"].idxmax(), tl["% acerto"].idxmin()
    t["T_TIPO"] = (
        f"**Leitura:** entre os tipos com ao menos 50 passagens, o mais acertado é **{melhor}** "
        f"({br(tl.loc[melhor, '% acerto'], 0)}%, comprimento mediano {br(tl.loc[melhor, 'comprimento mediano (m)'], 0)} m) e o "
        f"menos acertado é **{pior}** ({br(tl.loc[pior, '% acerto'], 0)}%, {br(tl.loc[pior, 'comprimento mediano (m)'], 0)} m). "
        f"Tug é {br(100 * TIPO.loc['tug', 'passagens'] / TIPO.passagens.sum(), 0)}% das passagens SMALL. Por hidrofone: "
        + "; ".join(f"{h}: {br(HID.loc[h, '% acerto'], 0)}% de acerto ({int(HID.loc[h, 'passagens'])} passagens)" for h in HID.index) + ".")

    lin = []
    for d in ["→ LARGE", "→ BACKGROUND"]:
        lin.append(f"* **acerto × {d}:** " + "; ".join(frase(ACU, v, d) for v in ACU.xs(d, level=1).index) + ".")
    t["T_ACU"] = ("**Leitura** (AUC > 0,5: maior nos acertos):\n\n" + "\n".join(lin) +
                  f"\n\nReferências (medianas): LARGE acertado, corcova {br(MR.loc['LARGE acertado', 'corcova 31–86 Hz'], 2)} e "
                  f"energia acima de 500 Hz {br(MR.loc['LARGE acertado', 'energia acima de 500 Hz'], 2)}; BACKGROUND acertado, "
                  f"{br(MR.loc['BACKGROUND acertado', 'corcova 31–86 Hz'], 2)} e "
                  f"{br(MR.loc['BACKGROUND acertado', 'energia acima de 500 Hz'], 2)}.")

    lin = []
    for (d, v), r in PAR.iterrows():
        sig = r['p (Wilcoxon)'] < 0.01
        lin.append(f"| {d} | {v} | {int(r['navios'])} | {br(r['mediana (acerto − erro)'], 2)} | "
                   f"{br(r['% dos navios com acerto maior'], 0)}% | {pv(r['p (Wilcoxon)'])}{' **' if sig else ''} |")
    t["T_PAR"] = ("**Leitura:** com o navio fixo, só muda a passagem. (** = p < 0,01)\n\n"
                  "| erro | variável | navios | mediana (acerto − erro) | navios com acerto maior | p |\n|---|---|---|---|---|---|\n"
                  + "\n".join(lin))
    lin = []
    for d, r in MULTI.iterrows():
        lin.append(f"* **acerto × {d}** ({int(r['passagens'])} passagens, {int(r['navios'])} navios): só contexto, AUC "
                   f"{br(r['contexto'], 2)}; só acústica, {br(r['acústica'], 2)}; os dois, {br(r['contexto + acústica'], 2)}.")
    t["T_MULTI"] = "**Leitura:**\n\n" + "\n".join(lin)
    B = ns["B13"]
    t["T_B13"] = (
        f"**Leitura:** a razão 100–300 Hz ÷ 300–2000 Hz é {br(B.loc['SMALL', 'mediana por navio (dB)'], 2)} dB no SMALL, "
        f"{br(B.loc['LARGE com corcova', 'mediana por navio (dB)'], 2)} dB no LARGE com corcova e "
        f"{br(B.loc['BACKGROUND', 'mediana por navio (dB)'], 2)} dB no background (AUC "
        f"{br(B.loc['LARGE com corcova', 'AUC SMALL × grupo'], 2)} e {br(B.loc['BACKGROUND', 'AUC SMALL × grupo'], 2)}), mas "
        f"{br(B.loc['LARGE sem corcova', 'mediana por navio (dB)'], 2)} dB no LARGE sem corcova (AUC "
        f"{br(B.loc['LARGE sem corcova', 'AUC SMALL × grupo'], 2)}) e {br(B.loc['MEDIUM', 'mediana por navio (dB)'], 2)} dB no "
        f"MEDIUM. "
        + ("**Não é uma pista própria do SMALL**: os LARGE sem corcova têm ainda mais energia nessa faixa. O excesso de "
           "100–300 Hz é de navio sem corcova, não de navio pequeno."
           if B.loc['LARGE sem corcova', 'AUC SMALL × grupo'] < 0.55 else
           "O SMALL tem mais energia nessa faixa que todos os outros grupos: é uma candidata a pista positiva."))
    VIZ, VM = ns["VIZ"], ns["VIZ_MED"]
    t["T_VIZ"] = (
        f"**Leitura:** a mediana do tempo até o LARGE mais próximo é {br(VM['acerto'], 0)} min nos acertos, "
        f"{br(VM['→ LARGE'], 0)} min nas chamadas de LARGE e {br(VM['→ BACKGROUND'], 0)} min nas chamadas de BACKGROUND. Com um "
        f"LARGE a até 10 min, {br(VIZ['→ LARGE'].iloc[0], 1)}% das passagens SMALL viram LARGE; com o LARGE a mais de "
        f"160 min, {br(VIZ['→ LARGE'].iloc[-1], 1)}%. "
        + ("**Um navio grande por perto não explica o erro para LARGE**: a corcova vem da própria passagem do barco "
           "pequeno. Ressalva: só vemos os navios que entram na UniqueShip (com AIS e sozinhos no raio)."
           if VIZ['→ LARGE'].iloc[0] <= 1.5 * VIZ['→ LARGE'].iloc[-1] else
           "Há mais erro para LARGE quando um navio grande está por perto: parte da corcova pode ser do vizinho."))
    ns.update(t)


def conclusoes(ns):
    MULTI, PAR, COEF, ACU, CTX = ns["MULTI"], ns["PAR"], ns["COEF"], ns["ACU"], ns["CTX"]

    def top(col, n=3):
        c = COEF[col]
        return ", ".join(f"{i} ({'+' if c[i] > 0 else '−'})" for i in c.abs().sort_values(ascending=False).index[:n])
    sigL = PAR.loc["→ LARGE"]; sigL = sigL[sigL["p (Wilcoxon)"] < 0.01].index.tolist()
    sigB = PAR.loc["→ BACKGROUND"]; sigB = sigB[sigB["p (Wilcoxon)"] < 0.01].index.tolist()
    TAB, NAV, MR, TIPO = ns["TAB"], ns["NAV"], ns["MED_REF"], ns["TIPO"]
    a = ACU.xs("→ LARGE", level=1)["mediana acerto"]        # medianas das passagens SMALL acertadas
    l = ACU.xs("→ LARGE", level=1)["mediana erro"]           # ... das chamadas de LARGE
    b = ACU.xs("→ BACKGROUND", level=1)["mediana erro"]      # ... das chamadas de BACKGROUND
    c, e500, e31 = "corcova 31–86 Hz", "energia acima de 500 Hz", "energia abaixo de 31 Hz"
    pc = PAR.loc[("→ LARGE", c)]
    pd_ = PAR.loc[("→ BACKGROUND", "distância mínima (m)")]
    sail = TIPO.loc["sailing"] if "sailing" in TIPO.index else None
    return (
        "## Conclusões\n\n"
        "**O que faz o modelo acertar o SMALL**, em resumo:\n\n"
        f"1. **Ouvir o barco com clareza** (separa do BACKGROUND). Nas passagens acertadas, a linha mais forte do DEMON fica "
        f"{br(a['linha DEMON (dB)'], 1)} dB acima do fundo, contra {br(b['linha DEMON (dB)'], 1)} dB nas chamadas de BACKGROUND "
        f"(background real: {br(MR.loc['BACKGROUND acertado', 'linha DEMON (dB)'], 1)} dB). A energia abaixo de 31 Hz, que domina o "
        f"background, é {br(a[e31], 2)} contra {br(b[e31], 2)}. Dentro do mesmo navio, as passagens chamadas de BACKGROUND são "
        f"as mais distantes (mediana {br(-pd_['mediana (acerto − erro)'], 0)} m mais longe) e mais lentas"
        + (f"; e o veleiro, que pode navegar sem motor, é o tipo mais confundido com BACKGROUND "
           f"({br(sail['% → BACKGROUND'], 0)}% das passagens)" if sail is not None else "") + ".\n"
        f"2. **Não ter corcova de 31–86 Hz** (separa do LARGE). Corcova mediana {br(a[c], 2)} nas acertadas, {br(l[c], 2)} nas "
        f"chamadas de LARGE e {br(MR.loc['LARGE acertado', c], 2)} no LARGE real. A corcova muda **dentro do mesmo navio**: em "
        f"{br(100 - pc['% dos navios com acerto maior'], 0)}% dos navios com os dois desfechos, a passagem chamada de LARGE tem "
        f"mais corcova ({pv(pc['p (Wilcoxon)'])}), sem diferença de distância nem de velocidade, e sem um navio grande mais "
        "perto no tempo. A corcova vem do próprio barco pequeno em certas passagens; a causa (carga do motor, reboque, "
        "rotação) não está nos dados do AIS.\n"
        f"3. **O acerto é da passagem, não do navio:** a proporção de navios sempre acertados, sempre errados ou mistos é "
        f"parecida com a do acaso. Não há um grupo de barcos pequenos com um som próprio que o modelo reconheça.\n\n"
        f"Juntando: **o modelo reconhece o SMALL como \"um barco audível sem a assinatura de navio grande\"**. A parte positiva "
        f"é \"há um barco\" (linhas de hélice e banda larga acima do fundo); o que o faz ser SMALL, e não LARGE, é uma "
        f"ausência. Com a acústica de cada passagem, dá para prever o acerto com AUC "
        f"{br(MULTI.loc['→ LARGE', 'acústica'], 2)} (contra LARGE) e {br(MULTI.loc['→ BACKGROUND', 'acústica'], 2)} (contra "
        f"BACKGROUND); o contexto (distância, velocidade, comprimento) sozinho dá só {br(MULTI.loc['→ LARGE', 'contexto'], 2)} e "
        f"{br(MULTI.loc['→ BACKGROUND', 'contexto'], 2)}.\n\n"
        "**Detalhe dos modelos:**\n\n"
        f"* **SMALL acertado × SMALL chamado de LARGE:** com contexto e acústica juntos, a AUC é "
        f"{br(MULTI.loc['→ LARGE', 'contexto + acústica'], 2)} (só acústica, {br(MULTI.loc['→ LARGE', 'acústica'], 2)}; só "
        f"contexto, {br(MULTI.loc['→ LARGE', 'contexto'], 2)}). O que mais pesa: {top('acerto × → LARGE')}. Dentro do mesmo "
        f"navio, diferem com p < 0,01: {', '.join(sigL) if sigL else 'nenhuma variável'}.\n"
        f"* **SMALL acertado × SMALL chamado de BACKGROUND:** AUC {br(MULTI.loc['→ BACKGROUND', 'contexto + acústica'], 2)} "
        f"(só acústica, {br(MULTI.loc['→ BACKGROUND', 'acústica'], 2)}; só contexto, {br(MULTI.loc['→ BACKGROUND', 'contexto'], 2)}). "
        f"O que mais pesa: {top('acerto × → BACKGROUND')}. Dentro do mesmo navio: {', '.join(sigB) if sigB else 'nenhuma variável'}.\n"
        "* Os sinais (+/−) dizem a direção: + = valor maior nas passagens acertadas. Leia junto com as seções 3 e 4 para "
        "separar o que é do navio (som próprio) do que é da passagem (distância, velocidade).\n"
        "* Limitações: um modelo (MLP), um local (Estreito da Geórgia), classe pelo comprimento no AIS; a 'linha DEMON' "
        "usa só a banda de 4–8 kHz; a hora local ignora o horário de verão.")


def celulas(ns):
    return [
        md("# UniqueShip: o que faz o modelo acertar o SMALL?\n\n"
           "Os notebooks 45 e 46 mostraram que não há uma assinatura **própria** de SMALL no LOFAR nem no DEMON: o modelo diz "
           "SMALL quando ouve um barco sem a assinatura de navio grande (corcova de 31–86 Hz, linhas de hélice fortes). "
           "Aqui a pergunta muda de lado: **dentro do próprio SMALL**, o que distingue as passagens que o modelo acerta das "
           "que ele erra?\n\n"
           "* **Modelo:** MLP treinada e testada na UniqueShip, split por navio (5x2cv: cada passagem é testada 5 vezes, "
           "uma por repetição). Desfecho da passagem = classe prevista mais vezes.\n"
           "* **Comparações:** SMALL acertado × SMALL chamado de LARGE, e SMALL acertado × SMALL chamado de BACKGROUND.\n"
           "* **Variáveis:** contexto da passagem (distância, velocidade, comprimento, duração, tipo AIS, hidrofone, hora) "
           "e acústica (o que o modelo vê no LOFAR NORM_L2, mais as linhas do DEMON).\n\n"
           "Gerador: `notebooks/src/generate_uniqueship_small_acertos_notebook.py`."),
        code(SETUP_CODE),
        md("## 1. Desfechos"),
        code(CARGA_CODE),
        md(ns["T_TAB"]),
        md("### O acerto é do navio ou da passagem?\n\n"
           "Se o acerto depende do **som do navio**, um mesmo navio tende a ser sempre acertado ou sempre errado. Se depende "
           "da **passagem** (distância, velocidade, ruído do dia), o mesmo navio aparece misto."),
        code(NAVIO_CODE),
        md(ns["T_NAV"]),
        md("## 2. Contexto da passagem"),
        code(CONTEXTO_CODE),
        md(ns["T_CTX"]),
        code(TIPO_CODE),
        md(ns["T_TIPO"]),
        md("## 3. Acústica: o que o modelo vê\n\n"
           "Espectro médio NORM_L2 (a entrada do modelo) por desfecho, com peso igual por navio, e descritores: corcova "
           "31–86 Hz, energia acima de 500 Hz e abaixo de 31 Hz (razão para a média do espectro), linha mais forte e "
           "persistência no DEMON de 4–8 kHz."),
        code(ESPECTRO_CODE),
        md("### O excesso de 100–300 Hz é uma pista positiva?\n\n"
           "No gráfico, entre ~100 e 300 Hz o SMALL acertado fica acima de todos os outros grupos. A medida abaixo não "
           "depende da corcova nem do extremo grave: energia em 100–300 Hz dividida pela energia em 300–2000 Hz."),
        code(BANDA_CODE),
        md(ns["T_B13"]),
        code(ACUST_CODE),
        md(ns["T_ACU"]),
        md("## 4. Dentro do mesmo navio\n\n"
           "Navios SMALL com passagens acertadas **e** erradas: comparar as passagens do mesmo navio tira o efeito do "
           "navio (motor, casco, hélice) e deixa só o que muda de uma passagem para outra."),
        code(PAREADO_CODE),
        md(ns["T_PAR"]),
        md("### A corcova vem de um navio grande por perto?\n\n"
           "A UniqueShip só guarda trechos com um único navio dentro do raio, mas um navio grande que acabou de sair do "
           "raio (ou vai entrar) continua audível, sobretudo em baixa frequência. Aqui, o tempo entre cada passagem SMALL "
           "e o trecho mais próximo de um navio LARGE no mesmo hidrofone, na base UniqueShip inteira."),
        code(VIZINHO_CODE),
        md(ns["T_VIZ"]),
        md("## 5. Tudo junto\n\n"
           "Regressão logística prevendo o acerto a partir do contexto, da acústica ou dos dois, com validação cruzada "
           "agrupada por navio (nenhum navio no treino e no teste ao mesmo tempo)."),
        code(MULTI_CODE),
        md(ns["T_MULTI"]),
        md(conclusoes(ns)),
    ]


def build():
    filename = os.path.join(NOTEBOOKS_DIR, "47_uniqueship_small_acertos.ipynb")
    ns = {}
    for src in (SETUP_CODE, CARGA_CODE, NAVIO_CODE, CONTEXTO_CODE, TIPO_CODE, ESPECTRO_CODE, BANDA_CODE, ACUST_CODE, PAREADO_CODE,
                VIZINHO_CODE, MULTI_CODE):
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
