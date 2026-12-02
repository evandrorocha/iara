"""Rascunho: comparação BEATs × LOFAR (pareada por fold) e pista do SMALL acima de 8 kHz (espectro 0–16 kHz)."""
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold

B = pd.read_csv('reports/uniqueship/beats_resumo.csv')
U = pd.read_csv('reports/uniqueship/treino_us_resumo.csv'); U = U[(U.split == 'navio') & (U.modelo == 'mlp')]
I = pd.read_csv('reports/uniqueship/lofar_iara_resumo.csv'); I = I[I.modelo == 'mlp']
M = pd.read_csv('reports/uniqueship/treino_misto_resumo.csv'); M = M[(M.config == 'misto') & (M.modelo == 'mlp')]
L = {'us_us': U[U.base == 'UniqueShip (teste)'], 'us_iara': U[U.base == 'IARA (todo)'],
     'iara_iara': I[I.base == 'IARA (teste)'], 'iara_us': I[I.base == 'UniqueShip'], 'misto': M}
print('BEATs x LOFAR MLP (SP por fold)')
for e, l in L.items():
    b = B[B.exp == e].set_index('fold').SP; a = l.set_index('fold').SP.reindex(b.index)
    d = b - a
    print(f'{e:10s} BEATs {b.mean():5.1f}±{b.std():.1f}  LOFAR {a.mean():5.1f}  dif {d.mean():+5.1f} melhor {int((d>0).sum())}/10 p={wilcoxon(d).pvalue:.3f}')

# ---- espectro 0-16 kHz
S = pd.read_pickle('data/uniqueship_processed/psd16k_medio_passagem.pkl')
F = S.columns.values.astype(float)
P = pd.read_csv('data/uniqueship/piloto_passagens.csv', index_col='passagem')
P = P[P.completa & P.classe.isin(['SMALL', 'MEDIUM', 'LARGE', 'BACKGROUND'])]
Lf = pd.read_pickle('data/uniqueship_processed/lofar_norml2_medio_passagem.pkl')
P = P.loc[P.index.intersection(S.index).intersection(Lf.index)]
P['navio'] = np.where(P.MMSI > 0, P.MMSI.astype(str), 'bg_' + P.t0.str[:10])
Lf = Lf.loc[P.index]
FL = (np.arange(Lf.shape[1]) + 1) * 7.8125
P['corcova'] = (Lf.loc[:, (FL >= 31) & (FL < 86)].mean(1) / Lf.mean(1)).values
P['grupo'] = np.where(P.classe != 'LARGE', P.classe, np.where(P.corcova >= 1.3, 'LARGE com corcova', 'LARGE sem corcova'))
S = S.loc[P.index].values.astype(float)
tot = S[:, (F >= 31) & (F < 15000)].mean(1)
bordas = [31, 125, 250, 500, 1000, 2000, 4000, 6000, 8000, 10000, 12000, 14000, 15000]
for lo, hi in zip(bordas[:-1], bordas[1:]):
    P[f'{lo}-{hi}'] = 10 * np.log10(S[:, (F >= lo) & (F < hi)].mean(1) / tot)
BANDAS = [f'{lo}-{hi}' for lo, hi in zip(bordas[:-1], bordas[1:])]
print('\nn passagens por grupo:', P.grupo.value_counts().to_dict())
def auc(a, b, v):
    s = P[P.grupo.isin([a, b])]; y = (s.grupo == a).astype(int).values
    w = 1 / s.navio.map(s.navio.value_counts()).values
    return roc_auc_score(y, s[v].values, sample_weight=w)
OUT = ['LARGE sem corcova', 'LARGE com corcova', 'MEDIUM', 'BACKGROUND']
T = pd.DataFrame({o: [auc('SMALL', o, b) for b in BANDAS] for o in OUT}, index=BANDAS)
T.insert(0, 'mediana SMALL (dB)', [P[P.grupo == 'SMALL'].groupby('navio')[b].median().median() for b in BANDAS])
print('\nAUC (peso por navio) SMALL x grupo, nível da banda relativo a 31 Hz-15 kHz:'); print(T.round(2).to_string())
# a banda 8-15 kHz acrescenta algo à 31 Hz-8 kHz? regressão logística, CV agrupada por navio
BAIXO, ALTO = BANDAS[:8], BANDAS[8:]
def cv(cols, a, b):
    s = P[P.grupo.isin([a, b])].reset_index(); y = (s.grupo == a).astype(int).values; g = s.navio.values
    pr = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(s, y, g):
        m = make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced', max_iter=2000)).fit(s.loc[tr, cols], y[tr])
        pr[te] = m.predict_proba(s.loc[te, cols])[:, 1]
    w = 1 / pd.Series(g).map(pd.Series(g).value_counts()).values
    return roc_auc_score(y, pr, sample_weight=w)
print('\nCV por navio (AUC peso por navio): bandas 31 Hz-8 kHz | 8-15 kHz | todas')
for o in OUT:
    print(f'SMALL x {o:18s} {cv(BAIXO,"SMALL",o):.2f} | {cv(ALTO,"SMALL",o):.2f} | {cv(BANDAS,"SMALL",o):.2f}')
P[['grupo', 'navio', 'corcova'] + BANDAS].to_csv('reports/uniqueship/psd16k_bandas.csv')
