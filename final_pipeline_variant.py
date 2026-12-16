"""全量训练带额外统计先验的 v6 变体，保存测试 logits 与 submission（不覆盖已有目录）。

当前支持:
  base        v6 原配方（cond+pop）
  maxp        cond+pop + 逐症状条件概率最大值（805）
  count       cond+pop + 症状数 one-hot（10）
  count_maxp  cond+pop + maxp + 症状数 one-hot

用于全量 10 成员（E_fresh 20001~20010）、固定 15 轮训练；输出到独立目录。
"""
import argparse
import json
import random
import time
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from data import load_data, load_name_vectors, pad_symptoms, write_submission
from final_pipeline import build_statistics, build_prior_features, HerbNet

E_MEMBERS = [(20001, 5e-4, 0.1), (20002, 5e-4, 0.1), (20003, 5e-4, 0.1),
             (20004, 5e-4, 0.1), (20005, 5e-4, 0.1), (20006, 5e-4, 0.2),
             (20007, 5e-4, 0.2), (20008, 5e-4, 0.2), (20009, 1e-3, 0.1),
             (20010, 1e-3, 0.1)]


def per_herb_probabilities(train_ids, features, labels, n_symptoms, n_herbs):
    counts = np.zeros((n_symptoms, n_herbs), dtype=np.float32)
    ns = np.zeros(n_symptoms, dtype=np.float64)
    for u in train_ids:
        pos = sorted(labels[u])
        for s in set(features[u]):
            ns[s] += 1
            counts[s, pos] += 1
    return counts / np.maximum(ns, 1)[:, None].astype(np.float32)


def maxp_feature(ids, features, P):
    out = np.zeros((len(ids), P.shape[1]), dtype=np.float32)
    for row, u in enumerate(ids):
        arr = P[sorted(set(features[u]))].max(axis=0)
        mx = arr.max()
        if mx > 0:
            arr = arr / mx
        out[row] = arr
    return out


def minp_feature(ids, features, P):
    out = np.zeros((len(ids), P.shape[1]), dtype=np.float32)
    for row, u in enumerate(ids):
        arr = P[sorted(set(features[u]))].min(axis=0)
        mx = arr.max()
        if mx > 0:
            arr = arr / mx
        out[row] = arr
    return out


def vote_feature(ids, features, P, k=10):
    topk = np.zeros_like(P, dtype=np.float32)
    for s in range(P.shape[0]):
        nz = np.where(P[s] > 0)[0]
        if len(nz) == 0:
            continue
        kk = min(k, len(nz))
        top = nz[np.argsort(-P[s, nz])[:kk]]
        topk[s, top] = 1.0
    out = np.zeros((len(ids), P.shape[1]), dtype=np.float32)
    for row, u in enumerate(ids):
        arr = topk[sorted(set(features[u]))].mean(axis=0)
        mx = arr.max()
        if mx > 0:
            arr = arr / mx
        out[row] = arr
    return out


def count_feature(ids, features):
    out = np.zeros((len(ids), 10), dtype=np.float32)
    for row, u in enumerate(ids):
        out[row, min(len(set(features[u])), 10) - 1] = 1.0
    return out


def run(output_dir, batch_size=256, epochs=15, variant='base', threads=8, nseeds=10):
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(output_dir)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    t0 = time.time()
    features, labels, test, herbs, symptoms = load_data(ROOT / 'data')
    n_h, n_s = len(herbs), len(symptoms)
    train_ids = sorted(labels)
    test_ids = sorted(test)
    pop, s2h, sc, c2h = build_statistics(train_ids, features, labels)
    ptr = build_prior_features(train_ids, features, pop, s2h, sc, c2h, n_h, use_combo=False)
    pte = build_prior_features(test_ids, features, pop, s2h, sc, c2h, n_h, use_combo=False)
    if variant in ('maxp', 'count_maxp', 'count_maxp_minp', 'count_maxp_minp_vote10'):
        P = per_herb_probabilities(train_ids, features, labels, n_s, n_h)
        ptr = np.concatenate([ptr, maxp_feature(train_ids, features, P)], axis=1)
        pte = np.concatenate([pte, maxp_feature(test_ids, features, P)], axis=1)
    if variant in ('count_maxp_minp', 'count_maxp_minp_vote10'):
        ptr = np.concatenate([ptr, minp_feature(train_ids, features, P)], axis=1)
        pte = np.concatenate([pte, minp_feature(test_ids, features, P)], axis=1)
    if variant == 'count_maxp_minp_vote10':
        ptr = np.concatenate([ptr, vote_feature(train_ids, features, P)], axis=1)
        pte = np.concatenate([pte, vote_feature(test_ids, features, P)], axis=1)
    if variant in ('count', 'count_maxp', 'count_maxp_minp', 'count_maxp_minp_vote10'):
        ptr = np.concatenate([ptr, count_feature(train_ids, features)], axis=1)
        pte = np.concatenate([pte, count_feature(test_ids, features)], axis=1)
    ptr = torch.from_numpy(ptr.astype(np.float32))
    pte = torch.from_numpy(pte.astype(np.float32))
    xtr = pad_symptoms(features, train_ids, 'cpu')
    xte = pad_symptoms(features, test_ids, 'cpu')
    ytr = torch.zeros((len(train_ids), n_h))
    for i, u in enumerate(train_ids):
        ytr[i, sorted(labels[u])] = 1.0
    sym_bge = load_name_vectors(ROOT / 'features' / 'symptom_bge.npz',
                                symptoms, 'symptom_ids', 'symptom_names')
    sym_bge = nn.functional.pad(sym_bge, (0, 0, 1, 0))
    output_dir.mkdir(parents=True, exist_ok=True)
    lgs = []
    for seed, lr, dp in E_MEMBERS[:nseeds]:
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        model = HerbNet(n_s, n_h, sym_bge, ptr.shape[1], dim=64, hidden=256, dropout=dp)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        loss_fn = nn.BCEWithLogitsLoss()
        rng = np.random.default_rng(seed)
        for ep in range(epochs):
            model.train()
            perm = rng.permutation(len(train_ids))
            for st in range(0, len(perm), batch_size):
                idx = torch.as_tensor(perm[st:st + batch_size], dtype=torch.long)
                loss = loss_fn(model(xtr[idx], ptr[idx]), ytr[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        print(f'member {seed} done t={time.time()-t0:.0f}s', flush=True)
        model.eval()
        with torch.inference_mode():
            lgs.append(model(xte, pte).numpy())
    lg = np.mean(lgs, axis=0)
    np.save(output_dir / 'logits_test.npy', lg)
    pred = {u: np.argsort(-lg[i], kind='stable')[:5].tolist() for i, u in enumerate(test_ids)}
    write_submission(output_dir / 'submission.csv', pred)
    meta = {'variant': variant, 'batch_size': batch_size, 'epochs': epochs,
            'members': [m[0] for m in E_MEMBERS[:nseeds]], 'input_dim': int(ptr.shape[1])}
    (output_dir / 'meta.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(f'done {output_dir} variant={variant} batch={batch_size} t={time.time()-t0:.0f}s',
          flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--batch-size', type=int, default=256)
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--variant', choices=['base', 'maxp', 'count', 'count_maxp', 'count_maxp_minp',
                                          'count_maxp_minp_vote10'],
                    default='base')
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--nseeds', type=int, default=10)
    a = ap.parse_args()
    run(a.output_dir, a.batch_size, a.epochs, a.variant, a.threads, a.nseeds)
