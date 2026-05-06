# Datasets

Evaluation datasets are not bundled with this repository because they are large
(combined ~16 GB). They will be **downloaded on demand** by the run scripts
from the public HuggingFace dataset published by the V1 paper authors
([huggingface.co/datasets/harman/v1-verification-datasets](https://huggingface.co/datasets/harman/v1-verification-datasets)).

| File | Benchmark | Domain |
|------|-----------|--------|
| `test_livecodebench.parquet`    | LiveCodeBench-v5 | Code |
| `test_livecodebench_v6.parquet` | LiveCodeBench-v6 | Code |
| `test_code_contests.parquet`    | CodeContests     | Code |
| `aime_2025.parquet`             | AIME 2025        | Math |
| `hmmt_feb_2025.parquet`         | HMMT Feb 2025    | Math |

To pre-download all datasets in one shot:

```bash
python -c "
from huggingface_hub import hf_hub_download
for f in [
    'test_livecodebench.parquet',
    'test_livecodebench_v6.parquet',
    'test_code_contests.parquet',
    'aime_2025.parquet',
    'hmmt_feb_2025.parquet',
]:
    hf_hub_download('harman/v1-verification-datasets', f,
                    repo_type='dataset', local_dir='data')
"
```

Each parquet has a `prompt` column (chat template messages), a
`reward_model` column with a `ground_truth` field, and (for code datasets)
`extra_info` with the unit-test payload.
