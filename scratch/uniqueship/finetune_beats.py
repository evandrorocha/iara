"""Ajuste fino do BEATs no IARA (split por navio, mesmos 10 folds do 5x2cv).

Modelo: BEATs_iter3+ (AS2M) inteiro + média no tempo da última camada + Dropout + Linear(768, 4). Nada congelado.
Treino (por fold): metade de treino do IARA; a cada época, de cada gravação saem N_POR_GRAV recortes aleatórios de
10 s tirados dos 4 min centrais (aumento de dados por deslocamento + ganho aleatório de ±6 dB). Perda: entropia
cruzada com peso por classe (inverso da frequência das gravações). AdamW, lr 1e-5 no BEATs e 1e-3 na cabeça,
aquecimento linear de 10% e decaimento linear; ÉPOCAS fixas (sem validação interna: nada é escolhido olhando o teste).
Teste: os 12 recortes de 10 s centrais de cada gravação (os mesmos da sonda linear, avaliar_beats.py), voto dos
recortes (empate -> média das probabilidades).

Etapa 0 (uma vez): cache do áudio a 16 kHz, int16, até 4 min centrais por gravação em
    data/iara_processed/beats_audio16k/<ID>.npy
Saídas: reports/uniqueship/beats_ft_resumo.csv, reports/uniqueship/beats_ft_pred.parquet
Rodar num container com GPU e N:/iara em /iara (PYTHONPATH=/workspace/IARA/src:/workspace/IARA):
    python scratch/uniqueship/finetune_beats.py [--folds 0,1,...] [--epocas 4] [--bench]
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import scipy.signal as ss
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extrair_beats import CLIP, DEV, SR, escala, modelo, recortes  # noqa: E402
from avaliar_lofar_iara import CLS, FOLDS_CSV, fold_files, sp_recalls  # noqa: E402

CACHE = "data/iara_processed/beats_audio16k"
OUT = "reports/uniqueship"
MAX_S = 240 * SR
N_POR_GRAV = 8
LOTE = 8


def cache(d):
    from scipy.io import wavfile
    os.makedirs(CACHE, exist_ok=True)
    meta = pd.read_csv("src/iara/dataset_info/iara.csv")
    meta = meta[meta.Dataset.isin(list("ABCDE"))]
    t0 = time.time()
    for n, (_, r) in enumerate(meta.iterrows()):
        fp = f"{CACHE}/{int(r.ID)}.npy"
        if os.path.exists(fp):
            continue
        fs, x = wavfile.read(f"{d}/{r.Dataset}/{r.Dataset}-{int(r.ID):04d}.wav")
        x = escala(x if x.ndim == 1 else x[:, 0])
        x = ss.resample_poly(x, SR, fs).astype(np.float32)
        i = max(0, (len(x) - MAX_S) // 2)
        np.save(fp, (np.clip(x[i:i + MAX_S], -1, 1) * 32767).astype(np.int16))
        if n % 200 == 0:
            print(f"cache: {n}/{len(meta)} ({time.time() - t0:.0f}s)", flush=True)


def audio(i):
    return np.load(f"{CACHE}/{i}.npy", mmap_mode="r")


class Rede(nn.Module):
    def __init__(self):
        super().__init__()
        self.beats = modelo()
        self.cabeca = nn.Sequential(nn.Dropout(0.1), nn.Linear(768, len(CLS)))

    def forward(self, x):
        h = self.beats.extract_features(x, padding_mask=torch.zeros_like(x, dtype=torch.bool))[0]
        return self.cabeca(h.mean(1))


def lote_treino(ids, rng):
    xs = []
    for i in ids:
        a = audio(i)
        j = rng.integers(0, len(a) - CLIP + 1)
        x = a[j:j + CLIP].astype(np.float32) / 32767 * 10 ** (rng.uniform(-6, 6) / 20)
        xs.append(x)
    return torch.from_numpy(np.stack(xs)).to(DEV)


def treinar(tr, k, epocas, bench=False):
    torch.manual_seed(k)
    rng = np.random.default_rng(k)
    net = Rede().to(DEV).train()
    ids = np.array(list(tr))
    y = np.array([tr[i] for i in ids])
    w = torch.tensor(len(y) / (len(CLS) * np.bincount(y, minlength=len(CLS))), dtype=torch.float32, device=DEV)
    perda = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW([{"params": net.beats.parameters(), "lr": 1e-5},
                             {"params": net.cabeca.parameters(), "lr": 1e-3}], weight_decay=0.01)
    passos = epocas * int(np.ceil(len(ids) * N_POR_GRAV / LOTE))
    aq = max(1, passos // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / aq, max(0.0, (passos - s) / (passos - aq))))
    t0, s = time.time(), 0
    for ep in range(epocas):
        ordem = rng.permutation(np.repeat(np.arange(len(ids)), N_POR_GRAV))
        soma = 0.0
        for b in range(0, len(ordem), LOTE):
            sel = ordem[b:b + LOTE]
            x = lote_treino(ids[sel], rng)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = net(x)
            loss = perda(lg.float(), torch.from_numpy(y[sel]).to(DEV))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sched.step(); s += 1
            soma += loss.item()
            if bench and s == 50:
                dt = (time.time() - t0) / 50
                print(f"bench: {dt:.2f} s/lote -> {dt * passos / 60:.0f} min de treino por fold "
                      f"({passos} lotes)", flush=True)
                return None
        print(f"  fold {k} época {ep + 1}/{epocas}: perda {soma / (len(ordem) / LOTE):.3f} "
              f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    return net.eval()


@torch.no_grad()
def testar(net, te):
    linhas = []
    for i, real in te.items():
        c = recortes(np.asarray(audio(i), np.float32) / 32767)
        pr = []
        for b in range(0, len(c), 12):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pr.append(torch.softmax(net(torch.from_numpy(c[b:b + 12]).to(DEV)).float(), 1).cpu().numpy())
        pr = np.concatenate(pr)
        voto = pr.argmax(1)
        cont = np.bincount(voto, minlength=len(CLS)) + 1e-3 * pr.mean(0)
        linhas.append({"id": i, "pred": int(cont.argmax()), "real": real, "n_trechos": len(pr),
                       **{f"p_{c}": pr[:, j].mean() for j, c in enumerate(CLS)}})
    return pd.DataFrame(linhas)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--iara_dir", default="/iara")
    ap.add_argument("--folds", default=",".join(map(str, range(10))))
    ap.add_argument("--epocas", type=int, default=4)
    ap.add_argument("--bench", action="store_true")
    a = ap.parse_args()
    cache(a.iara_dir)
    F = pd.read_csv(FOLDS_CSV)
    fp_res, fp_pred = f"{OUT}/beats_ft_resumo.csv", f"{OUT}/beats_ft_pred.parquet"
    res = pd.read_csv(fp_res) if os.path.exists(fp_res) else pd.DataFrame(columns=["fold"])
    preds = pd.read_parquet(fp_pred) if os.path.exists(fp_pred) else pd.DataFrame(columns=["fold"])
    for k in map(int, a.folds.split(",")):
        if not a.bench and k in set(res.fold.astype(int)):
            continue
        tr = fold_files(F, "split_navio", k, "trn")
        te = fold_files(F, "split_navio", k, "test")
        t1 = time.time()
        net = treinar(tr, k, a.epocas, a.bench)
        if net is None:
            break
        v = testar(net, te)
        sp, rec = sp_recalls(v.real.values, v.pred.values)
        res = pd.concat([res, pd.DataFrame([{"fold": k, "SP": sp, "epocas": a.epocas,
                                             **{f"R_{c}": r for c, r in zip(CLS, rec)}}])], ignore_index=True)
        preds = pd.concat([preds, v.assign(fold=k)], ignore_index=True)
        res.to_csv(fp_res, index=False); preds.to_parquet(fp_pred, index=False)
        print(f"fold {k}: SP {sp:.1f} (recalls {' / '.join(f'{r:.0f}' for r in rec)}) em {(time.time() - t1) / 60:.0f} min",
              flush=True)
        del net; torch.cuda.empty_cache()
    if len(res):
        print(f"SP {res.SP.mean():.1f} ± {res.SP.std():.1f} ({len(res)} folds)")
    print("FIM")
