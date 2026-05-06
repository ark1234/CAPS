# CAPS: Cascaded Adaptive Pairwise Selection for Efficient Parallel Reasoning

Anonymous code release accompanying the NeurIPS 2026 submission
*"CAPS: Cascaded Adaptive Pairwise Selection for Efficient Parallel Reasoning"*.

> This repository is anonymized for double-blind review. It bundles the CAPS
> implementation, the baselines used in the paper (Pass@1, Self-Consistency
> majority voting, pointwise verification, and pairwise Swiss-tournament
> verification), and the scripts to reproduce all reported numbers on
> LiveCodeBench-v5/v6, CodeContests, AIME 2025, and HMMT Feb 2025.

---

## Overview

CAPS selects the best answer from `N` parallel candidate solutions of a single
LLM by performing **pairwise comparisons under a strict comparison budget**.
The method is built around three orthogonal cascade axes:

| Axis | Stage |
|---|---|
| **Candidates** (Axis 1) | E0 signature dedup collapses identical answers / behaviorally equivalent code into clusters before any judging happens. |
| **Evidence** (Axis 2)   | Comparisons begin at evidence level **E0** (answer-only / behavior fingerprint), escalate to **E1** (short rationale) for survivors, and finally **E2** (full chain-of-thought) only for the finalists. |
| **Judge strength** (Axis 3) | Cheap-judge calls (small LLM) drive the high-throughput E0/E1 stages; the strong judge (the same LLM that produced the candidates) is reserved for the small E2 round-robin. |

The paper reports three CAPS variants:

- **CAPS-Core** — dedup → E0 elimination (`N → N/2`) → E1 elimination
  (`N/2 → f`) → E2 round-robin among `f` finalists (default `f=4`).
- **CAPS-XF** — same cascade, but the E2 finals are judged by a
  cross-family LLM (different model from the candidate generator) to break
  judge-generator co-bias.
- **CAPS-R**  — adds a *best-loser rescue* hop that reinstates a high-margin
  E1 loser when the E2 winner does not clear a confidence threshold.

Compared with the strongest pairwise-tournament baseline at the same
final-answer accuracy, CAPS-Core consumes substantially fewer verification
tokens; CAPS-R recovers most of the remaining accuracy gap at a small
additional budget. Full numbers and ablations are in the paper.

---

## Repository layout

```
caps/
├── README.md                          # this file
├── requirements.txt                   # pip dependencies
├── config/
│   └── generation.yaml                # Hydra config (CAPS options included)
├── data/                              # parquet files auto-downloaded here
│   └── README.md
├── eval/
│   ├── verify_caps.py                 # CAPS algorithm (3-axis cascade)
│   ├── verify_utils_caps.py           # CAPS prompts + W/L/T parsing
│   ├── verify_pairwise.py             # pairwise Swiss-tournament baseline
│   ├── verify_pointwise.py            # pointwise verification baseline
│   ├── verify_utils.py                # shared prompts / aggregation helpers
│   ├── eval_e2e_pairwise.py           # end-to-end entry (dispatches CAPS)
│   ├── eval_e2e_pointwise.py          # pointwise pipeline entry
│   ├── eval_results_parallel.py       # parallel grading harness
│   ├── utils.py                       # API client + caching helpers
│   ├── test_caps_dry_run.py           # mock-judge smoke test for CAPS
│   └── scripts/
│       ├── run_caps_code.sh           # CAPS on code benchmarks
│       ├── run_caps_math.sh           # CAPS on math benchmarks
│       ├── run_caps_ablation.sh       # full CAPS ablation suite
│       ├── run_e2e_pairwise.sh        # pairwise baseline (code)
│       ├── run_e2e_pairwise_math.sh   # pairwise baseline (math)
│       ├── run_e2e_pointwise.sh       # pointwise baseline (code)
│       └── run_e2e_pointwise_math.sh  # pointwise baseline (math)
└── graders/                           # inference-time graders (no RL training)
    ├── __init__.py                    # `grade(data_source, response, gt)` dispatcher
    ├── code_grader.py                 # runs generated code against unit tests
    ├── math_grader.py                 # extracts boxed answer + math_verify equality
    ├── code_utils/                    # per-benchmark code execution sandbox
    └── math_utils/                    # math answer parsing
```

---

## Installation

Tested on Linux + CUDA 12.x + Python 3.10.

```bash
pip install -r requirements.txt
```

`sglang[all]` pulls a heavyweight inference stack; install it inside a clean
virtualenv or conda env. Multi-GPU loading (DP/TP) is auto-configured by the
shell scripts based on `torch.cuda.device_count()`.

---

## Quick start

### 1. Run CAPS on AIME 2025 with Qwen3-14B (single GPU)

```bash
./eval/scripts/run_caps_math.sh \
    Qwen/Qwen3-14B "" aime_2025 0 -1 \
    1.0 false 1234 16 false true "" \
    caps 4 wlt true true
```

Positional arguments (in order):
`MODEL_PATH MODEL_DIR_NAME DATASET START_IDX TOTAL_SAMPLES TEMPERATURE LOAD_CACHE SEED N_PASSES FLEXIBLE_THINK USE_SGLANG GENERATIONS_PATH CAPS_VARIANT CAPS_FINALIST_COUNT CAPS_E2_FORMAT CAPS_ENABLE_DEDUP CAPS_ENABLE_EVIDENCE_CASCADE`

### 2. Run CAPS on LiveCodeBench-v6 with GPT-OSS-20B (2× A100)

```bash
./eval/scripts/run_caps_code.sh \
    openai/gpt-oss-20b "" test_livecodebench_v6 0 -1 \
    livecodebench_v6_prompt_default 0.6 false livecodebench 1234 16 false true "" \
    caps 4 wlt true true
```

### 3. CAPS-R variant (rescue enabled)

Replace the `caps` argument with `caps_r`:

```bash
./eval/scripts/run_caps_math.sh \
    Qwen/Qwen3-14B "" aime_2025 0 -1 \
    1.0 false 1234 16 false true "" \
    caps_r 4 wlt true true
```

### 4. Reusing previously generated candidates

To skip generation and re-run only the CAPS verification stage on a previous
candidate pool, pass the generations parquet as the 12th argument (e.g.,
the `generations_checkpoint.parquet` written by an earlier pairwise run):

```bash
./eval/scripts/run_caps_math.sh \
    Qwen/Qwen3-14B "" aime_2025 0 -1 \
    1.0 false 1234 16 false true \
    ./results/Qwen3-14B/aime_2025_n16_budget3_0_seed1234/generations_checkpoint.parquet \
    caps 4 wlt true true
```

This is how all of the paper's CAPS-vs-baseline comparisons are run on the
**same** candidate pool, so the only thing being measured is the verification
stage.

### 5. Full ablation suite

```bash
./eval/scripts/run_caps_ablation.sh \
    Qwen/Qwen3-14B test_livecodebench_v6 \
    ./results/Qwen3-14B/test_livecodebench_v6_n16_budget3_0_seed1234/generations_checkpoint.parquet \
    false
```

Sweeps over: CAPS-Core, no-dedup, no-cascade, W/L/T vs. 1–10 rating, finalist
count `f ∈ {2,4,6}`, and CAPS-R.

---

## Reproducing the paper

The reported numbers are obtained with the recipe below. Each model is run on
each benchmark with the same seed pool to keep the candidate set fixed across
methods.

| Step | Script | What it produces |
|------|--------|------------------|
| 1. Generate `N=16` candidates and run pairwise baseline | `run_e2e_pairwise.sh` (code) / `run_e2e_pairwise_math.sh` (math) | `generations_checkpoint.parquet` (candidate pool) + pairwise baseline metrics |
| 2. Pointwise baseline on the same candidates | `run_e2e_pointwise.sh` / `run_e2e_pointwise_math.sh` with the `GENERATIONS_PATH` argument | pointwise metrics |
| 3. CAPS variants on the same candidates | `run_caps_code.sh` / `run_caps_math.sh` with the `GENERATIONS_PATH` argument; vary `CAPS_VARIANT` ∈ {`caps`, `caps_xf`, `caps_r`} | CAPS metrics |
| 4. Ablations | `run_caps_ablation.sh` | every ablation row in the paper |

Each run writes a `metrics.json` and `result-00000-of-00001.parquet` under
`./results/<model>/<dataset>_n16_<variant>_seed<seed>/`. The `metrics.json`
contains per-problem accuracy, total verification tokens, and number of judge
calls — these are the columns we use to plot the accuracy/cost Pareto curves.

### Smoke-testing the CAPS implementation without LLM calls

```bash
python eval/test_caps_dry_run.py
```

This runs the full cascade with a deterministic mock judge to verify the
clustering, elimination, and aggregation logic.

---

## Key configuration knobs

CAPS is configured through Hydra overrides on top of `config/generation.yaml`.
The shell scripts already pass sensible defaults; the most useful knobs are:

| Override | Meaning | Default |
|---|---|---|
| `verifier.coverage_strategy` | `caps` / `caps_xf` / `caps_r` selects the CAPS variant; `min_degree` / `swiss_parallel` / `random` selects a pairwise baseline. | `min_degree` |
| `verifier.caps_finalist_count` | `f`, the number of finalists for the E2 round-robin. | `4` |
| `verifier.caps_e2_format` | `wlt` (W/L/T + confidence) or `v1_rating` (1–10 scale, used as an ablation). | `wlt` |
| `verifier.caps_enable_dedup` | E0 signature dedup on/off (Axis 1 ablation). | `true` |
| `verifier.caps_enable_evidence_cascade` | E0 → E1 → E2 cascade on/off (Axis 2 ablation). | `true` |
| `verifier.caps_rescue_enabled` | best-loser rescue (CAPS-R). | `false` |
| `verifier.caps_rescue_margin` | rescue trigger threshold for CAPS-R. | `0.2` |

---

## Hardware

The numbers in the paper were collected on machines with 2× and 8× NVIDIA A100
(80 GB) GPUs. The 4B / 14B candidate generators run on a single GPU; the 20B
generator uses 2 GPUs (DP=2, TP=1). The small cheap-judge model (Qwen3-4B-
Instruct) shares one of the candidate-generator GPUs.

The shell scripts auto-detect `torch.cuda.device_count()` and adjust DP size
accordingly, so the same scripts run on 1 / 2 / 4 / 8 GPU machines.

---

## Citing prior work

CAPS builds on top of the **V1** pairwise self-verification framework:

```bibtex
@misc{singh2026v1unifyinggenerationselfverification,
      title={$V_1$: Unifying Generation and Self-Verification for Parallel Reasoners},
      author={Singh, Harman and Li, Xiuyu and Sareen, Kusha and Maheswaran, Monishwaran and Tan, Sijun and Wu, Xiaoxia and Wang, Junxiong and Ariyak, Alpay and Wu, Qingyang and Khaki, Samir and Tiwari, Rishabh and Lian, Long and Lu, Yucheng and Li, Boyi and Suhr, Alane and Athiwaratkun, Ben and Keutzer, Kurt},
      year={2026},
      eprint={2603.04304},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2603.04304},
}
```

The pairwise baseline (`verify_pairwise.py`, `run_e2e_pairwise*.sh`) and the
released benchmark parquets are taken from the V1 release. CAPS introduces
the cascade (Axes 1–3), the W/L/T+confidence judge format, the E0/E1/E2
prompt families, the dedup + rescue logic, and the CAPS-XF / CAPS-R
variants — all in `eval/verify_caps.py` and `eval/verify_utils_caps.py`.

---

## License

This anonymous release is provided for the sole purpose of NeurIPS 2026
peer review. Author identity, license, and acknowledgements will be added on
de-anonymization.
