"""Rascunho: SMALL do IARA — o que distingue as gravações que o BEATs acerta e o LOFAR erra (e vice-versa)?"""
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, 'scratch')
from eval_ship_split_5x2cv import metadata

CLS = ['SMALL', 'MEDIUM', 'LARGE', 'BACKGROUND']
def maioria(df, col_id='id'):
    c = pd.crosstab(df[col_id], df.pred).reindex(columns=range(4), fill_value=0)
    return pd.Series(c.values.argmax(1), index=c.index), (df.pred == 0).groupby(df[col_id]).mean()
lo = pd.read_parquet('reports/uniqueship/lofar_iara_iara_mlp_pred.parquet')
cl = pd.read_parquet('reports/uniqueship/beats_classificadores_pred.parquet'); sv = cl[cl.classificador == 'svm_rbf']
ft = pd.read_parquet('reports/uniqueship/beats_ft_pred.parquet')
m = metadata()
P = m[m.Target == 0].copy()
P['navio'] = P['Ship ID']
for nome, d in [('LOFAR', lo), ('BEATs', sv), ('BEATs ft', ft)]:
    p, f = maioria(d)
    P[f'prev {nome}'] = p.reindex(P.index).map(dict(enumerate(CLS)))
    P[f'acerto {nome}'] = P[f'prev {nome}'] == 'SMALL'
print('n SMALL', len(P), 'navios', P.navio.nunique())
print(P[['acerto LOFAR', 'acerto BEATs', 'acerto BEATs ft']].mean().round(3).to_dict())
P['grupo'] = np.select([P['acerto LOFAR'] & P['acerto BEATs'], ~P['acerto LOFAR'] & P['acerto BEATs'],
                        P['acerto LOFAR'] & ~P['acerto BEATs']], ['ambos', 'só BEATs', 'só LOFAR'], 'nenhum')
print(pd.crosstab(P['acerto LOFAR'], P['acerto BEATs'], margins=True))
print('BEATs ft x BEATs:'); print(pd.crosstab(P['acerto BEATs'], P['acerto BEATs ft']))
# variáveis físicas
FL = (np.arange(1024) + 1) * 7.8125
L = pd.read_pickle('data/iara_processed/lofar_norml2_medio_gravacao.pkl').reindex(P.index)
P['corcova'] = (L.loc[:, (FL >= 31) & (FL < 86)].mean(1) / L.mean(1)).values
P['acima 500 Hz'] = (L.loc[:, FL >= 500].mean(1) / L.mean(1)).values
P['abaixo 31 Hz'] = (L.loc[:, FL < 31].mean(1) / L.mean(1)).values
DM = pd.read_pickle('data/iara_processed/cache_demon_multibanda_resumo.pkl')
P['linha DEMON 4–8k (dB)'] = DM['rel_db']['4–8 kHz'].max(1).reindex(P.index).values
PS = pd.read_pickle('data/iara_processed/cache_psd24k_resumo.pkl'); F = PS['freqs']
lin = 10 ** (PS['psd_db'].reindex(P.index).values / 10)
tot = lin[:, (F >= 31) & (F < 15000)].mean(1)
P['8–15 kHz rel (dB)'] = 10 * np.log10(lin[:, (F >= 8000) & (F < 15000)].mean(1) / tot)
P['2–8 kHz rel (dB)'] = 10 * np.log10(lin[:, (F >= 2000) & (F < 8000)].mean(1) / tot)
P['comprimento (m)'] = pd.to_numeric(P.Length, errors='coerce')
P['CPA na gravação'] = pd.to_numeric(P['CPA time'], errors='coerce') < pd.to_numeric(P['Recording time'], errors='coerce')
for c in ['Sea state', 'Wind', 'Rain']:
    P[c] = pd.to_numeric(P[c], errors='coerce')
V = ['corcova', 'acima 500 Hz', 'abaixo 31 Hz', 'linha DEMON 4–8k (dB)', '2–8 kHz rel (dB)', '8–15 kHz rel (dB)',
     'comprimento (m)', 'Sea state', 'Wind']
G = ['ambos', 'só BEATs', 'só LOFAR', 'nenhum']
T = pd.DataFrame({g: P[P.grupo == g].groupby('navio')[V].median().median() for g in G}).T
T.insert(0, 'navios', P.groupby('grupo').navio.nunique().reindex(G))
T.insert(0, 'gravações', P.grupo.value_counts().reindex(G))
T['% CPA'] = 100 * P.groupby('grupo')['CPA na gravação'].mean().reindex(G)
print(T.round(2).to_string())
def auc(a, b, v):
    s = P[P.grupo.isin([a, b])].dropna(subset=[v]); y = (s.grupo == a).astype(int)
    return roc_auc_score(y, s[v], sample_weight=1 / s.navio.map(s.navio.value_counts()))
print('AUC peso por navio, só BEATs x só LOFAR / só BEATs x nenhum / ambos x nenhum:')
for v in V:
    print(f'  {v:24s} {auc("só BEATs","só LOFAR",v):.2f}  {auc("só BEATs","nenhum",v):.2f}  {auc("ambos","nenhum",v):.2f}')
print(pd.crosstab(P['DETAILED TYPE'], P.grupo).reindex(columns=G).loc[lambda x: x.sum(1) >= 5])
print(pd.crosstab(P.Dataset, P.grupo).reindex(columns=G))
print('previsão quando erram:'); print(pd.crosstab(P.grupo, P['prev LOFAR'])); print(pd.crosstab(P.grupo, P['prev BEATs']))
# navios: quantos navios têm gravações 'só BEATs' e 'só LOFAR'?
nv = P.groupby('navio').grupo.agg(lambda x: x.value_counts().to_dict())
print('navios com só BEATs:', (P[P.grupo=='só BEATs'].navio.value_counts()).head(10).to_dict())
print('navios com só LOFAR:', (P[P.grupo=='só LOFAR'].navio.value_counts()).head(10).to_dict())
P.to_csv('reports/uniqueship/small_iara_sistemas.csv')
