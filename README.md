# Herb Prescription Recommendation (BJTU Web Search & Recommendation 2026)

Top-5 herb recommendation for the TCM prescription competition (Web Search and
Recommendation Systems course project, Beijing Jiaotong University, Fall 2026).
Given a patient's symptoms, recommend 5 herbs out of 805 candidates.
Primary metric: macro-averaged **F1@5** over prescription records.

**Final platform score: 0.1924056405 (+10.41%, rank 30/88 on 2026-12-16)** —
the routed 4m ensemble. This is above the strengthened baseline
(0.19183738) and below the top-15 cut (0.19308954). Local sequential
validation: 75/25 route **0.23034**, 80/20 route **0.23409**.

## Data

Five CSV files (UTF-8 BOM, list fields are JSON integer arrays), provided on the
course platform. Place them under `data/`:

| file | columns | rows | meaning |
| --- | --- | ---: | --- |
| data/user_features.csv | user_id, symptom_ids | 33,765 | symptoms of every record |
| data/items.csv | item_id, herb_name | 805 | herb vocabulary |
| data/symptoms.csv | symptom_id, symptom_name | 390 | symptom vocabulary |
| data/train_interactions.csv | user_id, item_id | 175,943 | positive interactions of 27,012 training records |
| data/test.csv | user_id, symptom_ids | 6,753 | test records (train/test split by record, 8:2) |

`features/*.npz` contains pre-computed 512-d name vectors (`BAAI/bge-small-zh-v1.5`)
for the symptom and herb vocabularies, so no model download is needed.

## Key facts that shaped the method

- Records carry on average **1.48 symptoms** but **6.5 herbs** - the
  symptom-set -> prescription conditional distribution is the main signal.
- Train/test are split **by user_id order**, and the symptom->herb mapping
  **drifts along that order** (top-8 conditional herbs of frequent symptoms
  agree only 66% between early/late segments). Random-split validation
  overestimates platform score by ~0.065; all tuning below uses sequential
  block splits cross-checked at two cut points (80/20 and 75/25).
- Under drift, the exact symptom-combination hit feature is misleading:
  removing it improved every member by +0.009 (exp15).
- After the local gains were checked against the platform, the **75/25 route**
  proved to be the more faithful criterion (platform/local delta slope ~0.42).

## Final recipe: routed 4m ensemble

`submission_routed_4m.csv` is rebuilt exactly by `make_final_submission.py`
from five `logits_test.npy` files. The route is by symptom count:

- **one-symptom records** -> base E ensemble logits (`result_base_full_e_t8`);
- **multi-symptom records** -> weighted logits
  `0.10*minp + 0.20*vote10 + 0.50*count_maxp + 0.20*maxp_b256`.

Every component is itself a 10-member MLP ensemble (seeds 20001..20010, 15 epochs).
Shared member backbone: symptom-ID embedding (64d) mean + mean-pooled BGE
symptom-name vectors (512d) + statistical priors -> two-layer 256d MLP
(BN + ReLU + dropout) -> 805 logits.
Priors = `cond` (sum over the record's symptoms of P(herb|symptom), 805d) +
`pop` (log popularity, 805d), plus the extra blocks below.
`count` is a 10-way symptom-count one-hot; `maxp`/`minp` are the row-normalised
max/min over the symptoms of P(herb|symptom); `vote10` is the mean top-10 vote
share of per-symptom conditional probabilities.

| model | extra prior blocks after cond+pop | input dim | batch | weight in 4m |
| --- | --- | ---: | ---: | ---: |
| base E | — | 2186 | 256 | single-symptom route |
| count_maxp | maxp + count | 2425 | 64 | 0.50 |
| count_maxp_minp | maxp + minp + count | 3230 | 64 | 0.10 |
| count_maxp_minp_vote10 | maxp + minp + vote10 + count | 4035 | 64 | 0.20 |
| maxp | maxp | 2415 | 256 | 0.20 |

Members: 5 x (lr 5e-4, dropout 0.1) + 3 x (5e-4, 0.2) + 2 x (1e-3, 0.1).
Combination-hit features and semantic-matching features are deliberately excluded
(they failed under drift / on the platform).

Local sequential validation (threads=8; route = base on single, 4m on multi):

| model / route | local 75/25 | local 80/20 | platform |
| --- | ---: | ---: | ---: |
| v6 base E (10-member pure ensemble) | 0.22754 | 0.23163 | 0.19123586 |
| count_maxp route (b64) | 0.22981 | 0.23304 | 0.19220114 |
| 1:2:1 (minp + count_maxp + maxp-b256) | 0.23003 | 0.23403 | 0.19227563 |
| **4m (final)** | **0.23034** | **0.23409** | **0.19240564** |

At the 75/25 cut, multi-only F1: count_maxp 0.25803 -> minp 0.25867 ->
vote10 0.25906 -> 4m **0.25975** (2,084 multi records).
The 4m weights 0.1/0.2/0.5/0.2 were picked by a grid search on both cuts.

## Version history

| version | recipe | platform |
| --- | --- | ---: |
| baseline (two-tower, dim=32) | provided | 0.17427 |
| v1 | tuned on random split (lesson: miscalibrated) | 0.18145 |
| v2 | sequential-block protocol + shrunk combination statistics | 0.18341 |
| v3 | + 5-member MLP ensemble, lr5e-4 | 0.18484 |
| v4 | + semantic-name feature (platform-negative, reverted) | 0.18255 |
| v5 | no semantics + 10 members | 0.18505 |
| v6 (E_fresh) | drop combination-hit feature, pure ensemble | 0.19124 |
| v6 + count_maxp prior, b64 route | per-symptom maxp + count one-hot | 0.19220 |
| 1:2:1 route | + minp, three-model logits blend | 0.19228 |
| **4m route (final)** | **+ vote10, four-model logits blend** | **0.19241** |

## Reproduce

```bash
conda create -n herb2026 python=3.12.2 pip -y
conda activate herb2026
python -m pip install numpy==1.26.4 torch==2.5.1 --index-url https://pypi.org/simple

# 1) base E ensemble (10 members, batch 256, 15 epochs, ~7.5 min CPU)
python final_pipeline.py --output-dir result_base_full_e_t8 --threads 8

# 2) four multi-symptom components (10 members each, 15 epochs)
python final_pipeline_variant.py --variant count_maxp --batch-size 64 --output-dir result_countmaxp_b64 --threads 8
python final_pipeline_variant.py --variant count_maxp_minp --batch-size 64 --output-dir result_countmaxp_minp_b64 --threads 8
python final_pipeline_variant.py --variant count_maxp_minp_vote10 --batch-size 64 --output-dir result_countmaxp_minp_vote10_b64 --threads 8
python final_pipeline_variant.py --variant maxp --batch-size 256 --output-dir result_maxp_b256 --threads 8

# 3) blend + route (reproduces submission_routed_4m.csv byte-for-byte here)
python make_final_submission.py \
  --base result_base_full_e_t8/logits_test.npy \
  --minp result_countmaxp_minp_b64/logits_test.npy \
  --vote10 result_countmaxp_minp_vote10_b64/logits_test.npy \
  --countmaxp result_countmaxp_b64/logits_test.npy \
  --maxp256 result_maxp_b256/logits_test.npy \
  --output submission_routed_4m.csv
```

`final_pipeline.py` defaults are the v6 configuration
(`--use-combo 0 --sem-feat 0 --w-stat 0 --w-model 1 --w-cond 0`; the default
members are the E_fresh seeds 20001..20010).
`final_pipeline_variant.py` adds `maxp` / `count_maxp` / `count_maxp_minp` /
`count_maxp_minp_vote10` variants to the same backbone.
Both set `torch.set_num_threads(threads)`; **thread count affects the numeric
trajectory**, and threads=8 reproduces the submitted E ensemble.
Submission format: header `user_id,item_ids`, one row per test record with 5
distinct herb IDs. `submission_routed_4m.csv` (in this repo) has MD5
`6f018678a037b4f36c88ed502e3a1740`.

## Experiments

`experiments/exp1-16` cover the first stage: statistical baselines,
sequential-drift diagnostics, estimator variants, hyper-parameter grids,
ensembling and the cross-split confirmations. The later feature search
(exp97+, e.g. batch-size scan, maxp/minp/vote10 priors, blend weights) and the
new-paradigm attempts (output MoE, label-size auxiliary task, per-candidate
GBDT, kNN retrieval posterior, seed-group re-draws, per-herb F1 coefficient
re-ranking) are documented in the course submission archive and in the report
tables; all failed to beat 4m under the 75/25 + 80/20 protocol.

## Negative results (ablation summary)

- random-split tuning, semantic-name features, kNN records, IDF weighting,
  herb co-occurrence re-ranking, time-decayed statistics, symptom-neighbor
  expansion, wider/deeper towers, pos_weight, >10 ensemble members,
  per-group fusion weights - all failed to help.
- the combination-hit feature is a *negative* signal under drift: the clearest
  single finding of the study.
- later attempts that did not beat 4m: output-layer MoE (K=4/8, prob/logit),
  label-size auxiliary task, per-candidate GBDT ranker, kNN retrieval posterior
  (as blend and as input feature), two fresh seed groups (40001-40010,
  40011-40020: multi F1 0.25607/0.25641 vs E 0.25975), per-herb F1
  coefficient re-ranking (75 +0.00038, 80 -0.00053).

## License

MIT
