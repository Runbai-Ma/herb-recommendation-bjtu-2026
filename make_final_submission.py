"""Rebuild the final routed 4m submission from the five component logits.

Final recipe (platform 0.19240564048075529, 2026-12-16):
  * one-symptom records  -> base E (10-member ensemble, b256, 15 epochs) logits
  * multi-symptom records -> 0.1*minp + 0.2*vote10 + 0.5*count_maxp + 0.2*maxp_b256

Inputs are `logits_test.npy` files written by final_pipeline.py /
final_pipeline_variant.py (test order = sorted(test user ids)).

Usage:
  python make_final_submission.py \
      --base  result_base_full_e_t8/logits_test.npy \
      --minp  result_countmaxp_minp_b64/logits_test.npy \
      --vote10 result_countmaxp_minp_vote10_b64/logits_test.npy \
      --countmaxp result_countmaxp_b64/logits_test.npy \
      --maxp256 result_maxp_b256/logits_test.npy \
      --output submission_routed_4m.csv
"""
import argparse
from pathlib import Path

import numpy as np

from data import load_data, write_submission


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', type=Path, required=True)
    ap.add_argument('--minp', type=Path, required=True)
    ap.add_argument('--vote10', type=Path, required=True)
    ap.add_argument('--countmaxp', type=Path, required=True)
    ap.add_argument('--maxp256', type=Path, required=True)
    ap.add_argument('--output', type=Path, default=Path('submission_routed_4m.csv'))
    ap.add_argument('--data-dir', type=Path, default=Path('data'))
    a = ap.parse_args()

    features, labels, test, herbs, symptoms = load_data(a.data_dir)
    test_ids = sorted(test)
    base = np.load(a.base)
    minp = np.load(a.minp)
    vote10 = np.load(a.vote10)
    countmaxp = np.load(a.countmaxp)
    maxp256 = np.load(a.maxp256)
    n = len(test_ids)
    for name, arr in [('base', base), ('minp', minp), ('vote10', vote10),
                      ('countmaxp', countmaxp), ('maxp256', maxp256)]:
        assert arr.shape == (n, len(herbs)), (name, arr.shape)

    multi = 0.1 * minp + 0.2 * vote10 + 0.5 * countmaxp + 0.2 * maxp256
    pred = {}
    for i, u in enumerate(test_ids):
        score = multi[i] if len(set(features[u])) > 1 else base[i]
        pred[u] = np.argsort(-score, kind='stable')[:5].tolist()
    write_submission(a.output, pred)
    print('wrote', a.output, n, 'rows')


if __name__ == '__main__':
    main()
