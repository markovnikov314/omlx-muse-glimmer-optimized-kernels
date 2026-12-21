# Reproducing the Benchmarks

## Requirements
- oMLX `0.8.7` on Apple Silicon (NAX Metal 4 kernels target `M5` / `M6`; fused `CenteredRMSNorm` and `--tree-only` also run on Metal 3.1+ `M1–M4`).
- `datasets` installed in the Python environment used to run the benchmark (`pip install datasets`).
- `Muse-Glimmer-1.5-30B-QAD-INT4-MLX-4bit` + `Muse-Glimmer-1.5-30B-QAT-INT4-DFlash2-MLX-4bit` loaded in oMLX.

## Running the Public Suite (HumanEval + GSM8K + MT-Bench)
```bash
export OMLX_BASE_URL="http://127.0.0.1:8000"
export OMLX_API_KEY="your-api-key-if-enabled"   # omit if auth is disabled
export OMLX_MODEL="Muse-Glimmer-1.5-30B-QAD-INT4-MLX-4bit"

# 1. Benchmark stock oMLX 0.8.7
python3 benchmarks/bench_public_suite.py stock_omlx_087 20 20

# 2. Apply patches & restart oMLX
python3 apply.py
launchctl kickstart -k gui/$(id -u)/sh.brew.omlx

# 3. Benchmark patched stack (works with either BF16 KV or 8-bit Affine8 KV)
python3 benchmarks/bench_public_suite.py optimized_full 20 20
```

Official FastChat MT-Bench questions (`question.jsonl`) are automatically fetched and cached to `~/.cache/omlx-turbo-bench/mt_bench_questions.jsonl`.

Reference measurements (Apple M6 12-core, 32 GB RAM) are stored in [`results_m6_12core_32gb.json`](results_m6_12core_32gb.json).
