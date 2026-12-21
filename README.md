# omlx-muse-glimmer-optimized-kernels

Experimental Metal 4 NAX kernel and speculative decoding patches for running **Muse Glimmer 1.5 30B + DFlash2** on Apple Silicon via [oMLX](https://github.com/jundot/omlx) `0.8.7`.

This experiment explores three layers of decode optimization — compact-GPU NAX split-K & fused SwiGLU kernels, Muse Glimmer / DFlash2 operator fusion, and zero-bubble GPU speculative tree verification — yielding **`+34%` to `+53%` faster decode** across text, coding-agent, and vision-language workloads with **zero accuracy regression**.

> **Status:** Experimental patch set pinned to **oMLX `0.8.7`**. Works natively with standard **BF16 KV cache** as well as quantized **8-bit `Affine8` / 4-bit `Affine4` KV caches** (auto-detected per layer at runtime). Tested on an **Apple M6 Mac mini (12-core Metal 4 GPU, 145.1 GB/s, 32 GB RAM)** using `Muse-Glimmer-1.5-30B-QAD-INT4-MLX-4bit` + `Muse-Glimmer-1.5-30B-QAT-INT4-DFlash2-MLX-4bit`.

---

## Modular Patch Options (Choose What to Apply)

Each layer can be applied independently or cumulatively using `apply.py` (with automatic backups, SHA-256 verification, and one-command rollback):

| Option | Included Changes | Command | Measured Speedup vs. Stock | Permanent Extra GPU RAM |
| :--- | :--- | :--- | :---: | :---: |
| **Patch 1 — Core NAX & Fused SwiGLU** | `nax_skinny_qmm.py`, `qwen35_packed_linear.py`: `S=8` split-K for hidden projections (`N ≥ 4096`) and `S=2` for vocab heads (`N ≥ 100k`) on `≤16`-core NAX GPUs (`>16`-core GPUs keep stock `split(N)`); fused Metal 4 NAX `skinny_swiglu` kernel; tile-128 weight packing enabled for `muse_glimmer`; padded `PackedLinear` for non-128-multiple `lm_head` (`202,048 → 202,112`). | `python3 apply.py --stage 1` | ~`+15–22%` | **`+4.3 MB`** |
| **Patch 1 + 2 — + Model & Drafter Fusion** | Patch 1 **+** `language.py`, `variants.py`, `depth.py`, `vocabulary.py`: three fused FP32-exact Metal `CenteredRMSNorm` kernels (`mg_crms_single`, `mg_crms_prep`, `mg_crms_res`), fused `Q/K/V/Gate` & `SwiGLU` dispatch for target and DFlash2 drafter, lossless packed `~141K` `DraftVocabulary`, adaptive wide-block threshold `4 → 2`. Keeps stock 1D verify (`batch_generator.py` untouched). | `python3 apply.py --stage 2` | **`+33%` to `+40%`** | **`+508 MB`** *(99% from cached packed draft vocab)* |
| **Patch 3 Only — Standalone GPU Speculative Tree** | `kernels.py`, `selection.py`, `batch_generator.py`, `language.py` tree hooks only (`0` core NAX/packer edits): 5 µs GPU Metal tree builder (`omlx_build_spec_tree`), lossless greedy & stochastic tree verify, overlapped `predraft`, non-aliasing `kv_sink` compaction, fast 256K tree attention masks (BF16 additive & quantized bool). | `python3 apply.py --tree-only` | ~`+15–20%` | **`+0.2 MB`** |
| **All Patches (1 + 2 + 3) — Full Stack** | Combines all 9 modified files (`+1,659 / -129` lines). Tree verification can also be toggled off at runtime via `OMLX_TREE_VERIFY=0`. | `python3 apply.py` *(or `--stage 3`)* | **`+34%` to `+53%`** *(up to **`62.4 t/s` @ 40.6K**)* | **`+508 MB`** *(or net negative vs. Stock BF16 at long context if using 8-bit KV)* |

### Hardware Notes
- **M5 / M6 (`≤16`-core NAX):** Uses all optimizations including compact-GPU `S=8` / `S=2` split-K tuning.
- **M5 Pro / Max (`>16`-core NAX):** Automatically preserves stock `split(N)` while enabling `skinny_swiglu`, Muse Glimmer packing, fused `CenteredRMSNorm`, and GPU tree verification.
- **M1–M4 (non-NAX, Metal 3.1+):** Automatically skips NAX packing while supporting fused `CenteredRMSNorm` (`-14.6 ms/cyc`, `-358 MB` peak RAM) and `--tree-only`.

---

## Install, Verify & Revert

```bash
# Inspect your oMLX 0.8.7 install & verify stock checksums
python3 apply.py --check

# Dry-run without modifying any files
python3 apply.py --dry-run

# Backup originals to ~/.omlx-turbo-backups/0.8.7/ and apply your chosen option
python3 apply.py --stage 1    # Patch 1 only
python3 apply.py --stage 2    # Patches 1 + 2 (stock 1D verify)
python3 apply.py --tree-only  # Patch 3 standalone on stock oMLX
python3 apply.py --stage 3    # All 3 patches (default)

# Restart oMLX
launchctl kickstart -k gui/$(id -u)/sh.brew.omlx

# Run all 7 kernel stress, boundary, and tree-verification unit suites
/opt/homebrew/Cellar/omlx/0.8.7/libexec/bin/python3 tests/verify_kernels_and_tree.py

# Restore byte-exact stock oMLX 0.8.7
python3 apply.py --revert
launchctl kickstart -k gui/$(id -u)/sh.brew.omlx
```

<details>
<summary><b>Manual application via <code>patch -p1</code></b></summary>

```bash
OMLX_DIR=/opt/homebrew/Cellar/omlx/0.8.7/libexec/lib/python3.11/site-packages/omlx

# Patch 1 only:
patch -p1 -d "$OMLX_DIR" < patches/01_compact_nax_and_fused_swiglu.patch

# Patch 2 (on top of Patch 1):
patch -p1 -d "$OMLX_DIR" < patches/02_muse_glimmer_and_dflash2_fusion.patch

# Patch 3 (on top of Patches 1 + 2) — or apply patches/combined_omlx_0.8.7.patch directly on stock:
patch -p1 -d "$OMLX_DIR" < patches/03_gpu_speculative_tree_verify.patch

# Standalone Patch 3 only (directly on stock oMLX 0.8.7):
patch -p1 -d "$OMLX_DIR" < patches/03_standalone_tree_only.patch
```

</details>

---

## Benchmarks

All runs were measured on an **Apple M6 Mac mini (12-core GPU, 145.1 GB/s, 32 GB RAM)** with cold prefix caches on identical prompts. Raw metrics JSON: [`benchmarks/results_m6_12core_32gb.json`](benchmarks/results_m6_12core_32gb.json).

### 1. Public Benchmark Suite (HumanEval, GSM8K, MT-Bench — 64 Turns, ~43.8K Tokens)

Compared pure **Stock oMLX 0.8.7 (BF16 KV)** against the **Full Stack** (tested with 8-bit `Affine8` KV enabled; see Section 2 & 3 below for BF16 KV parity):

| Benchmark | Stock oMLX 0.8.7 (BF16) | **Full Stack (tested w/ `Affine8` KV)** | Speedup (Mean / Wall) | Accuracy & Quality |
| :--- | ---: | ---: | :---: | :--- |
| **HumanEval** (20, `t=0.0`, `max=1536`) | `38.26 t/s` (`146.3 ms/c`, $\tau=4.85$) | **`52.26 t/s`** (`136.3 ms/c`, $\tau=5.98$) | **`1.37x` (+36.6%) / `1.48x`** | `17/17` vs `16/16` (`100%` finished; `HE/18` verified PASS @ `max=2560`, peak `78.8 t/s`) |
| **GSM8K** (20, `t=0.0`, `max=1536`) | `36.74 t/s` (`146.9 ms/c`, $\tau=5.01$) | **`49.66 t/s`** (`136.1 ms/c`, $\tau=6.12$) | **`1.35x` (+35.2%) / `1.46x`** | **`18/20` vs `18/20`** (`20/20` exact item-for-item outcome match, peak `66.0 t/s`) |
| **MT-Bench** (16Q / 24 turns, 8 cats) | `27.22 t/s` (`148.5 ms/c`, $\tau=3.54$) | **`35.45 t/s`** (`135.9 ms/c`, $\tau=4.22$) | **`1.30x` (+30.2%) / `1.43x`** | `0/24` loops/gibberish; all 8 categories faster (`1.24x–1.44x`) |
| **Combined (64 turns)** | `33.65 t/s` (`28.80 min` wall) | **`45.15 t/s` (`19.95 min` wall)** | **`1.34x` (+34.2%) / `1.45x`** | `20/20` HumanEval prompt echo fidelity, `0` server errors |

#### MT-Bench Per-Category Breakdown

| Category (`temp`) | Stock Mean | **Full Stack Mean** | Speedup | Stock $\tau$ | Opt $\tau$ | Stock ms/cyc | Opt ms/cyc |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| **Writing** (`0.7`) | `23.08 t/s` | **`33.34 t/s`** | **`1.44x`** | `3.06` | `4.00` | `143.6 ms` | `136.0 ms` |
| **Roleplay** (`0.7`) | `20.23 t/s` | **`27.58 t/s`** | **`1.36x`** | `2.69` | `3.56` | `139.1 ms` | `136.2 ms` |
| **Coding** (`0.0`) | `24.91 t/s` | **`32.47 t/s`** | **`1.30x`** | `3.41` | `4.30` | `138.0 ms` | `134.9 ms` |
| **Extraction** (`0.0`) | `44.52 t/s` | **`57.79 t/s`** | **`1.30x`** | `6.66` | `7.69` | `151.3 ms` | `134.5 ms` |
| **Math** (`0.0`) | `38.87 t/s` | **`49.60 t/s`** | **`1.28x`** | `5.80` | `6.71` | `152.8 ms` | `136.4 ms` |
| **Reasoning** (`0.0`) | `29.64 t/s` | **`37.37 t/s`** | **`1.26x`** | `4.27` | `5.09` | `143.6 ms` | `136.2 ms` |
| **Humanities** (`0.1`) | `17.09 t/s` | **`21.42 t/s`** | **`1.25x`** | `2.62` | `2.90` | `157.9 ms` | `136.2 ms` |
| **STEM** (`0.1`) | `19.41 t/s` | **`24.07 t/s`** | **`1.24x`** | `3.13` | `3.25` | `162.8 ms` | `136.3 ms` |

---

### 2. Component Attribution & Exact GPU Memory Cost (BF16 & `Affine8`, Isolated Instances)

Measured via `mx.get_active_memory()` and `mx.get_peak_memory()` across 5 isolated oMLX instances on 7 prompts (`HumanEval/0, 3, 7`, `GSM8K/0, 4`, `CodeGen t=0.7`, `Long4K_Code`):

| Configuration | Mean Decode | Long 4K | $\tau$ | ms/cyc | Speedup | Steady Active GPU | Permanent Delta | Peak GPU (incl. 4K) |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | :---: | ---: |
| **Pure Stock oMLX 0.8.7 (BF16 KV)** | `34.61 t/s` | `23.39 t/s` | `5.74` | `163.1 ms` | `1.00x` | `18,891.1 MB` | — | `20,314.1 MB` |
| **Stock core + `language.py` & drafter only** *(no packing)* | `34.59 t/s` | `22.64 t/s` | `5.55` | `148.4 ms` | `1.00x` *(`+6.2%` wtd)* | `18,891.5 MB` | **`+0.4 MB`** | **`19,956.5 MB`** *(`-358 MB`)* |
| **Model & Drafter packing/fusion on Stock `S` & 1D** *(BF16 KV)* | **`46.08 t/s`** | `28.09 t/s` | `6.05` | **`130.1 ms`** | **`1.33x` (+33.1%)** | `19,399.5 MB` | **`+508.4 MB`** | `21,966.2 MB` |
| **Full Stack (BF16 KV)** | **`53.00 t/s`** | `31.75 t/s` | **`6.87`** | `134.8 ms` | **`1.53x` (+53.1%)** | `19,399.7 MB` | **`+508.6 MB`** | `21,966.5 MB` |
| **Full Stack (`Affine8` KV)** | **`52.82 t/s`** | **`32.17 t/s`** | `6.75` | `136.8 ms` | **`1.53x` (+52.6%)** | `19,399.2 MB` | **`+508.1 MB`** | **`21,653.5 MB`** *(`-313 MB` vs BF16)* |

Memory breakdown of the `+508.6 MB` steady-state overhead: **`+504.1 MB`** is the lazily-cached lossless `~141K` packed `DraftVocabulary`, **`+4.3 MB`** is the 64 zero-padded rows on `lm_head`, and **`+0.2 MB`** is `S=8` + GPU tree verification + `kv_sink`.

---

### 3. Long-Context Coding Agents (`2.4K–40.6K`), 256K SDPA & Multimodal Check

#### Long-Context Coding Agents (`2.4K–40.6K` prompt lengths)
| Config | Mean Decode | Peak (`40.6K` tok) | Output Parity |
| :--- | ---: | ---: | :--- |
| BF16 KV — 1D Baseline | `39.24 t/s` | — | Reference |
| **BF16 KV — Full Stack (additive tree mask)** | **`50.46 t/s` (+28.6%)** | — | — |
| `Affine8` KV — 1D Baseline | `36.97 t/s` | — | `100.0%` reference |
| **`Affine8` KV — Full Stack (native `bool` tree mask)** | **`50.19 t/s` (+35.8%)** | **`62.4 t/s`** | **`2,515 / 2,515` (`100.0%`) vs `Affine8` 1D** (`98.8%` vs BF16) |

#### 256K Full-Attention SDPA Microbenchmark (13 Full-Attn Layers, `M=16`)
| Attention Mask / KV Type | Latency @ 256K | Notes |
| :--- | ---: | :--- |
| BF16 KV — `"causal"` | `258.2 ms` | Standard 1D verify baseline |
| BF16 KV — `bool` tree mask *(naive)* | `414.3 ms` | Falls off MLX fused SDPA path (`+156.1 ms`) |
| **BF16 KV — `bfloat16` additive tree mask** *(used here)* | **`306.5 ms`** | **`-107.8 ms` vs `bool`**, `max_diff = 0.0` bit-exact |
| `Affine8` KV — `"causal"` | `173.9 ms` | Native Metal 4 TensorOps FlashAttention |
| **`Affine8` KV — `bool` tree mask** *(used here)* | **`187.2 ms`** | **`+13.3 ms`** tree overhead, `~1.88 GB` KV @ 256K |

#### Vision-Language (Multimodal) Verification
Tested live on the Full Stack (`Affine8` KV) across single-image OCR + colored shapes (`586` tok), multi-turn cached vision follow-up (`649` tok, `584` cached in `0.74 ms`), and dual-image cross-reasoning (`906` tok):
- **Throughput:** **`43.3–50.2 t/s`** cold / **`39.7–44.1 t/s`** full completion (`126.6–132.1 ms/cyc`, $\tau = 5.35–6.74$, full 16-node tree active).
- **Accuracy:** `100%` exact OCR, color/shape identification, arithmetic, and cross-image chart summing; `0` server log errors. *(The ViT vision encoder itself is untouched and runs once per unique image.)*

---

## Verification & Safety Testing

- **Standalone test suite ([`tests/verify_kernels_and_tree.py`](tests/verify_kernels_and_tree.py)) — `7/7` passing:**
  1. `500 × 294`-row stress test on fused Metal `CenteredRMSNorm` kernels (`0/500` WAR race errors, `max_diff ≤ 0.03125` = 1 BF16 ULP).
  2. Padded `PackedLinear` across `M = 1..300` (matvec, NAX skinny, tiled GEMM) + bit-exact `quantized_rows`.
  3. Fused `skinny_swiglu` across all `S ∈ {1, 2, 4, 8}` and `M ∈ [9..48]` (`max_diff ≤ 0.000122`).
  4. `omlx_build_spec_tree` GPU kernel invariants across 70 normal + pathological inputs (`L = 2..15`).
  5. `RotatingKVCache` verify + post-commit SDPA across 72 boundary/sibling cases around `offset = 2,048`.
  6. `Affine8` & `Affine4` native `bool` tree attention + 5-cycle compaction across `step=256` boundaries (`max_diff = 0.000000`).
  7. Lossless stochastic GPU tree verification across `top_p`, `top_k`, `min_p`, `temp=1.0`, combined samplers, and dense fallback.
- **Live HTTP edge-case check:** Verified `max_tokens=1/2/17/256`, SSE streaming, `logprobs`, `stop` sequences, combined stochastic samplers, `repetition_penalty` (1D fallback), `response_format=json_object` (grammar fallback), concurrent `batch=2` handoff, and post-burst solo recovery with `0` errors in `server.log`.
- **Reproducing benchmarks:** See [`benchmarks/README.md`](benchmarks/README.md) and [`benchmarks/bench_public_suite.py`](benchmarks/bench_public_suite.py).

## License
Apache-2.0 (matching oMLX).
