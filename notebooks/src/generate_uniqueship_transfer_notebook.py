"""
Gera notebooks/48_uniqueship_iara_transferencia.ipynb: os modelos treinados na UniqueShip funcionam no IARA? (e o inverso)

Passos:
  1. SP e recalls: treino UniqueShip -> teste IARA inteiro (1.706 gravações), ao lado do teste dentro da UniqueShip;
     e a direção inversa (modelos do IARA, split por navio, testados na UniqueShip)
  2. matrizes de confusão nas duas direções (MLP, split por navio)
  3. por que não transfere: espectro médio NORM_L2 por classe nas duas bases, corcova de 31–86 Hz e energia abaixo de
     31 Hz
  4. conclusões

Fontes (nenhum número digitado à mão):
  reports/uniqueship/treino_us_resumo.csv e treino_us_<split>_<modelo>_pred.parquet (scratch/uniqueship/treinar_uniqueship.py)
  reports/uniqueship/lofar_iara_resumo.csv e lofar_iara_<modelo>_passagens.parquet (scratch/uniqueship/avaliar_lofar_iara.py)
  data/iara_processed/cache_lofar.pkl (LOFAR NORM_L2 do IARA, janelas de 5,12 s) -> cache da média por gravação em
      data/iara_processed/lofar_norml2_medio_gravacao.pkl
  data/uniqueship_processed/lofar_norml2_medio_passagem.pkl (scratch/uniqueship/assinatura_small.py)

Rodar no container iara-dev, na raiz:  python notebooks/src/generate_uniqueship_transfer_notebook.py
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
MODELOS = ['mlp', 'bigru', 'svm', 'rf']
FL = (np.arange(1024) + 1) * 7.8125
COR = {'IARA': '#d65a2a', 'UniqueShip': '#2a78d6'}
br = lambda x, nd=1: f'{x:.{nd}f}'.replace('.', ',')
'''

SP_CODE = r'''
# SP e recalls médios nos 10 folds (5x2cv). Treino UniqueShip: teste na metade da UniqueShip e no IARA inteiro.
# Treino IARA (split por navio): teste na metade do IARA e na UniqueShip inteira.
R = pd.read_csv('reports/uniqueship/treino_us_resumo.csv')
R['treino'] = 'UniqueShip'; R['teste'] = R.base.map({'UniqueShip (teste)': 'UniqueShip', 'IARA (todo)': 'IARA'})
Ri = pd.read_csv('reports/uniqueship/lofar_iara_resumo.csv')
Ri['treino'] = 'IARA'; Ri['split'] = 'navio'; Ri['teste'] = Ri.base.map({'IARA (teste)': 'IARA', 'UniqueShip': 'UniqueShip'})
A = pd.concat([R, Ri], ignore_index=True)
A['SP = 0'] = A.SP == 0
g = A.groupby(['split', 'modelo', 'treino', 'teste'])
TAB = g[['SP', 'R_SMALL', 'R_MEDIUM', 'R_LARGE', 'R_BACKGROUND']].mean().join(g.SP.std().rename('SP dp')).join(
    g['SP = 0'].sum().rename('folds com SP = 0'))
TAB.columns = ['SP', 'SMALL', 'MEDIUM', 'LARGE', 'BACKGROUND', 'SP dp', 'folds com SP = 0']
TAB = TAB[['SP', 'SP dp', 'SMALL', 'MEDIUM', 'LARGE', 'BACKGROUND', 'folds com SP = 0']]
display(TAB.loc['navio'].reindex(MODELOS, level=0).round(1))
print('split por passagem (só treino UniqueShip):'); display(TAB.loc['passagem'].reindex(MODELOS, level=0).round(1))

# Quadro 2 x 2 do SP (MLP, split por navio)
Q22 = TAB.loc[('navio', 'mlp')].SP.unstack('teste')
Q22.index.name = 'treino'; Q22.columns.name = 'teste'
fig, a = plt.subplots(figsize=(4.4, 3.4))
a.imshow(Q22.values, cmap='Blues', vmin=0, vmax=80)
for i in range(2):
    for j in range(2):
        a.text(j, i, br(Q22.values[i, j], 1), ha='center', va='center', fontsize=13,
               color='white' if Q22.values[i, j] > 45 else 'black')
a.set_xticks([0, 1]); a.set_xticklabels([f'teste {c}' for c in Q22.columns])
a.set_yticks([0, 1]); a.set_yticklabels([f'treino {c}' for c in Q22.index])
a.set_title('SP da MLP (split por navio)'); plt.tight_layout(); plt.show()
'''

CONF_CODE = r'''
# Matrizes de confusão (% da classe real), MLP, split por navio, 10 folds somados
def matriz(p):
    return (pd.crosstab(p.real.map(dict(enumerate(CLS))), p.pred.map(dict(enumerate(CLS))), normalize='index')
            .reindex(index=CLS, columns=CLS, fill_value=0) * 100)
p_us = pd.read_parquet('reports/uniqueship/treino_us_navio_mlp_pred.parquet')
p_ia = pd.read_parquet('reports/uniqueship/lofar_iara_mlp_passagens.parquet')
N_IARA = p_us[p_us.base == 'IARA (todo)'].id.nunique()
CONF = {'treino UniqueShip → teste UniqueShip': matriz(p_us[p_us.base == 'UniqueShip (teste)']),
        'treino UniqueShip → teste IARA': matriz(p_us[p_us.base == 'IARA (todo)']),
        'treino IARA → teste UniqueShip': matriz(p_ia)}
fig, ax = plt.subplots(1, 3, figsize=(13, 4))
for a, (nome, M) in zip(ax, CONF.items()):
    a.imshow(M.values, cmap='Blues', vmin=0, vmax=100)
    for i in range(4):
        for j in range(4):
            a.text(j, i, f'{M.values[i, j]:.0f}', ha='center', va='center', fontsize=9,
                   color='white' if M.values[i, j] > 55 else 'black')
    a.set_xticks(range(4)); a.set_xticklabels(['S', 'M', 'L', 'BG']); a.set_yticks(range(4)); a.set_yticklabels(['S', 'M', 'L', 'BG'])
    a.set_xlabel('previsto'); a.set_title(nome, fontsize=9)
ax[0].set_ylabel('real'); plt.tight_layout(); plt.show()
'''

ESPEC_CODE = r'''
# Espectro médio NORM_L2 (a entrada dos modelos) por classe nas duas bases. Média de cada gravação/passagem, depois
# média por navio (IARA: Ship ID; UniqueShip: MMSI; background: cada gravação / cada dia), depois média dos navios.
CI = 'data/iara_processed/lofar_norml2_medio_gravacao.pkl'
if os.path.exists(CI):
    MI = pd.read_pickle(CI)
else:
    with open('data/iara_processed/cache_lofar.pkl', 'rb') as fh:
        I = pickle.load(fh)
    MI = pd.DataFrame({int(k): np.asarray(v, dtype=np.float32).mean(0) for k, v in I.items() if len(v)}).T.sort_index()
    MI.to_pickle(CI); del I
m = metadata(); m.index = m.index.astype(int)
MI = MI.loc[MI.index.intersection(m.index)]
cI = m.loc[MI.index, 'Target'].astype(int).map(dict(enumerate(CLS)))
gI = np.where(cI == 'BACKGROUND', 'bg_' + MI.index.astype(str), 'n_' + m.loc[MI.index, 'Ship ID'].astype(str))

MU = pd.read_pickle('data/uniqueship_processed/lofar_norml2_medio_passagem.pkl')
PU = pd.read_csv('data/uniqueship/piloto_passagens.csv', index_col='passagem').loc[MU.index]
MU, PU = MU[PU.classe.isin(CLS).values], PU[PU.classe.isin(CLS)]
cU = PU.classe
gU = np.where(PU.MMSI > 0, PU.MMSI.astype(str), 'bg_' + PU.t0.str[:10])

def por_classe(M, c, g):
    G = M.groupby(g).mean(); gc = pd.Series(c.values, index=g).groupby(level=0).first().loc[G.index]
    return pd.DataFrame({k: G[gc.values == k].mean() for k in CLS}), pd.Series(gc).value_counts()
EI, NI = por_classe(MI, cI, gI)
EU, NU = por_classe(MU, cU, gU)
fig, ax = plt.subplots(1, 4, figsize=(17, 3.6), sharey=True)
for a, k in zip(ax, CLS):
    a.plot(FL, EI[k], color=COR['IARA'], lw=1.2, label=f'IARA ({NI[k]} navios/grav.)')
    a.plot(FL, EU[k], color=COR['UniqueShip'], lw=1.2, label=f'UniqueShip ({NU[k]} navios/dias)')
    a.axvspan(31, 86, color='k', alpha=0.06); a.set_xscale('log'); a.set_title(k); a.set_xlabel('frequência (Hz)')
    a.legend(fontsize=7)
ax[0].set_ylabel('NORM_L2 médio')
plt.suptitle('Espectro médio por classe: IARA × UniqueShip (cinza: 31–86 Hz)', y=1.02); plt.tight_layout(); plt.show()
'''

DESC_CODE = r'''
# Descritores por gravação/passagem: corcova = energia em 31–86 Hz ÷ média do espectro; grave = energia abaixo de 31 Hz
# ÷ média do espectro.
def desc(M):
    return pd.DataFrame({'corcova 31–86 Hz': (M.loc[:, (FL >= 31) & (FL < 86)].mean(1) / M.mean(1)).values,
                         'energia abaixo de 31 Hz': (M.loc[:, FL < 31].mean(1) / M.mean(1)).values}, index=M.index)
DI = desc(MI).assign(classe=cI.values, base='IARA')
DU = desc(MU).assign(classe=cU.values, base='UniqueShip')
D = pd.concat([DI, DU])
D['com corcova (≥ 1,3)'] = D['corcova 31–86 Hz'] >= 1.3
DESC = D.groupby(['classe', 'base']).agg(**{'gravações/passagens': ('corcova 31–86 Hz', 'size'),
                                            'corcova mediana': ('corcova 31–86 Hz', 'median'),
                                            '% com corcova': ('com corcova (≥ 1,3)', 'mean'),
                                            'grave mediano': ('energia abaixo de 31 Hz', 'median')}).reindex(CLS, level=0)
DESC['% com corcova'] *= 100
display(DESC.round(2))
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
for a, v in zip(ax, ['corcova 31–86 Hz', 'energia abaixo de 31 Hz']):
    dados, cores, rot = [], [], []
    for k in CLS:
        for b in ['IARA', 'UniqueShip']:
            dados.append(D[(D.classe == k) & (D.base == b)][v].values); cores.append(COR[b]); rot.append(f'{k[:5]}\n{b[:4]}')
    bp = a.boxplot(dados, showfliers=False, patch_artist=True, widths=0.6)
    for patch, c in zip(bp['boxes'], cores):
        patch.set_facecolor(c); patch.set_alpha(0.6)
    a.set_xticklabels(rot, fontsize=7); a.set_title(v); a.set_yscale('log')
ax[0].axhline(1.3, color='k', lw=0.6, ls=':')
plt.tight_layout(); plt.show()
'''


def textos(ns):
    T, C, D = ns["TAB"], ns["CONF"], ns["DESC"]
    tn = T.loc["navio"]
    mus, mia = tn.loc[("mlp", "UniqueShip", "UniqueShip")], tn.loc[("mlp", "UniqueShip", "IARA")]
    iia, ius = tn.loc[("mlp", "IARA", "IARA")], tn.loc[("mlp", "IARA", "UniqueShip")]
    sp_ia = tn.xs(("UniqueShip", "IARA"), level=("treino", "teste")).SP
    t = {}
    t["T_SP"] = (
        f"**Leitura:** treinados na UniqueShip, os modelos têm SP de {br(sp_ia.min(), 1)} a {br(sp_ia.max(), 1)} no IARA "
        f"(MLP: {br(mus.SP, 1)} na própria UniqueShip e {br(mia.SP, 1)} no IARA, com SP = 0 em {int(mia['folds com SP = 0'])} "
        f"dos 10 folds). O caminho inverso também cai: a MLP treinada no IARA tem SP {br(iia.SP, 1)} no próprio IARA e "
        f"{br(ius.SP, 1)} na UniqueShip. Nos dois sentidos, o recall de BACKGROUND desaba (UniqueShip → IARA: "
        f"{br(mia.BACKGROUND, 1)}%; IARA → UniqueShip: {br(ius.BACKGROUND, 1)}%), e o de MEDIUM do modelo da UniqueShip "
        f"fica em {br(mia.MEDIUM, 1)}% (a UniqueShip inteira tem só {ns['NU']['MEDIUM']} navios MEDIUM).")
    c = C["treino UniqueShip → teste IARA"]
    ci = C["treino IARA → teste UniqueShip"]
    t["T_CONF"] = (
        f"**Leitura:** com o modelo da UniqueShip, {br(c.loc['SMALL', 'LARGE'], 0)}% das gravações SMALL do IARA viram LARGE, "
        f"e o background do IARA vira SMALL ({br(c.loc['BACKGROUND', 'SMALL'], 0)}%) ou LARGE "
        f"({br(c.loc['BACKGROUND', 'LARGE'], 0)}%). Com o modelo do IARA, o background da UniqueShip vira "
        f"{ci.loc['BACKGROUND'].drop('BACKGROUND').idxmax()} ({br(ci.loc['BACKGROUND'].drop('BACKGROUND').max(), 0)}%).")
    g = lambda k, b, col: D.loc[(k, b), col]
    t["T_DESC"] = (
        f"**Leitura:**\n\n"
        f"* **Corcova:** {br(g('SMALL', 'IARA', '% com corcova'), 0)}% das gravações SMALL do IARA têm corcova, contra "
        f"{br(g('SMALL', 'UniqueShip', '% com corcova'), 0)}% das passagens SMALL da UniqueShip (LARGE: "
        f"{br(g('LARGE', 'IARA', '% com corcova'), 0)}% e {br(g('LARGE', 'UniqueShip', '% com corcova'), 0)}%). Na UniqueShip, o "
        f"modelo aprende \"corcova = LARGE, sem corcova = SMALL\" (notebooks 45 e 47); no IARA, a maioria dos SMALL tem "
        f"corcova e vira LARGE.\n"
        f"* **Grave (abaixo de 31 Hz):** no background da UniqueShip a mediana é {br(g('BACKGROUND', 'UniqueShip', 'grave mediano'), 2)}, "
        f"no do IARA {br(g('BACKGROUND', 'IARA', 'grave mediano'), 2)}. O modelo da UniqueShip aprende \"muito grave = "
        f"BACKGROUND\"; o background do IARA não tem esse grave e vira barco. O excesso de grave aparece em todas as "
        f"classes da UniqueShip (SMALL: {br(g('SMALL', 'UniqueShip', 'grave mediano'), 2)} contra "
        f"{br(g('SMALL', 'IARA', 'grave mediano'), 2)} no IARA): é provavelmente do local ou da instalação do hidrofone "
        f"(corrente, cabo), e não dos barcos.")
    ns.update(t)


def conclusoes(ns):
    T = ns["TAB"].loc["navio"]
    return (
        "## Conclusões\n\n"
        f"* Modelos treinados só na UniqueShip **não servem para o IARA** (SP da MLP "
        f"{br(T.loc[('mlp', 'UniqueShip', 'IARA'), 'SP'], 1)}), e os do IARA também caem na UniqueShip (SP "
        f"{br(T.loc[('mlp', 'IARA', 'UniqueShip'), 'SP'], 1)}).\n"
        "* O que cada modelo usa para SMALL e para BACKGROUND é, em boa parte, **característica do local de gravação**: a "
        "proporção de barcos pequenos com corcova e o nível de grave do ambiente mudam de uma base para a outra.\n"
        f"* O que transfere melhor é o LARGE (recall {br(T.loc[('mlp', 'UniqueShip', 'IARA'), 'LARGE'], 0)}% no sentido "
        f"UniqueShip → IARA e {br(T.loc[('mlp', 'IARA', 'UniqueShip'), 'LARGE'], 0)}% no inverso): o espectro médio do "
        "LARGE é quase igual nas duas bases, com a mesma corcova de 31–86 Hz. Mas no IARA o SMALL e o MEDIUM também têm "
        "corcova, e por isso o modelo da UniqueShip chama quase tudo de LARGE.\n"
        "* Limitações: só LOFAR NORM_L2; nenhuma tentativa de adaptação de domínio (normalizar o espectro por base, cortar "
        "o grave, treinar com as duas bases juntas).")


def celulas(ns):
    return [
        md("# UniqueShip × IARA: os modelos transferem de uma base para a outra?\n\n"
           "Os notebooks 45–47 trabalharam só dentro da UniqueShip. Aqui, os mesmos modelos LOFAR (MLP, BiGRU, SVM, RF; "
           f"entrada NORM_L2, janelas de 5,12 s, voto por gravação) **treinados só na UniqueShip** são testados nas {br(ns['N_IARA'], 0)} "
           "gravações do IARA, sem nenhum dado do IARA no treino. Para comparar, a direção inversa: os modelos do IARA "
           "(split por navio) testados na UniqueShip.\n\n"
           "Treino: `scratch/uniqueship/treinar_uniqueship.py` (UniqueShip) e `scratch/uniqueship/avaliar_lofar_iara.py` "
           "(IARA). Gerador: `notebooks/src/generate_uniqueship_transfer_notebook.py`."),
        code(SETUP_CODE),
        md("## 1. SP e recalls\n\n"
           "Média dos 10 folds (5x2cv). Treino UniqueShip: cada fold testado na metade de teste da UniqueShip e no IARA "
           "inteiro. Treino IARA: cada fold testado na metade de teste do IARA e na UniqueShip inteira."),
        code(SP_CODE),
        md(ns["T_SP"]),
        md("## 2. Matrizes de confusão (MLP, split por navio)"),
        code(CONF_CODE),
        md(ns["T_CONF"]),
        md("## 3. Por que não transfere\n\n"
           "O modelo só vê o espectro NORM_L2. Se a mesma classe tem espectros diferentes nas duas bases, o que ele "
           "aprende numa não vale na outra."),
        code(ESPEC_CODE),
        code(DESC_CODE),
        md(ns["T_DESC"]),
        md(conclusoes(ns)),
    ]


def build():
    filename = os.path.join(NOTEBOOKS_DIR, "48_uniqueship_iara_transferencia.ipynb")
    ns = {}
    for src in (SETUP_CODE, SP_CODE, CONF_CODE, ESPEC_CODE, DESC_CODE):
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
