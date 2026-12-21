# omlx-muse-glimmer-optimized-kernels

Experimental Metal 4 NAX kernel and speculative decoding patches for running **Muse Glimmer 1.5 30B + DFlash2** on Apple Silicon via [oMLX](https://github.com/jundot/omlx) `0.8.7`.

This experiment tests three layers of decode optimization — compact-GPU NAX split-K & fused SwiGLU kernels, Muse Glimmer / DFlash2 operator fusion with bounded per-segment packed `DraftVocabulary`, and zero-bubble GPU speculative tree verification. On a **12-core Apple M6 (32 GB)**, expect roughly **`+34%` faster mean decode** (`1.45x` end-to-end wall time) on the 64-turn HumanEval / GSM8K / MT-Bench suite (combined stack with `Affine8` KV vs. stock BF16 KV), and up to **`+55%`** on a smaller 7-prompt same-KV coding/math comparison (`34.61 → 53.59 t/s` BF16-vs-BF16).

> **Status & Scope:** Experimental 9-file patch set (`+1,773 / -117` lines) pinned to **oMLX `0.8.7`**. Works with both standard **BF16 KV cache** and quantized **8-bit `Affine8` / 4-bit `Affine4` KV caches** (auto-detected per layer at runtime). **Only tested on an Apple M6 Mac mini (12-core Metal 4 GPU, 145.1 GB/s, 32 GB RAM)** running `Muse-Glimmer-1.5-30B-QAD-INT4-MLX-4bit` + `Muse-Glimmer-1.5-30B-QAT-INT4-DFlash2-MLX-4bit` with cold prefix caches.

---

## Modular Patch Options (Choose What to Apply)

Each layer can be applied independently or cumulatively using `apply.py` (with automatic backups, SHA-256 verification, and one-command rollback):

| Option | Included Changes | Command | Measured Speedup (M6 12-core) | Steady / Peak GPU Delta vs. Stock BF16 |
| :--- | :--- | :--- | :---: | :---: |
| **Patch 1 — Core NAX & Fused SwiGLU** | `nax_skinny_qmm.py`, `qwen35_packed_linear.py`: `S=8` split-K for hidden projections (`N ≥ 4096`) and `S=2` for vocab heads (`N ≥ 100k`) on `≤16`-core NAX GPUs (`>16`-core GPUs keep stock `split(N)`); fused Metal 4 NAX `skinny_swiglu` kernel; tile-128 weight packing enabled for `muse_glimmer`; padded `PackedLinear` for non-128-multiple `lm_head` (`202,048 → 202,112`) and single-pass `omlx_qwen35_gather_pack` Metal kernel. | `python3 apply.py --stage 1` | ~`+15–22%` | **`+4.3 MB`** steady *(load peak `-131 MB`)* |
| **Patch 1 + 2 — + Model & Drafter Fusion** | Patch 1 **+** `language.py`, `variants.py`, `depth.py`, `vocabulary.py`: three fused FP32-exact Metal `CenteredRMSNorm` kernels (`mg_crms_single`, `mg_crms_prep`, `mg_crms_res`), fused `Q/K/V/Gate` & `SwiGLU` dispatch for target and DFlash2 drafter, bounded per-segment packed `DraftVocabulary` (with zero-copy aligned views and 32-entry selection LRU), adaptive wide-block threshold `4 → 2`. Keeps stock 1D verify (`batch_generator.py` untouched). *(Note: most of Stage 2's speedup relies on Patch 1 packing — see Section 2.)* | `python3 apply.py --stage 2` | **`+30%` to `+40%`** | **`+4.8 MB`** steady / **`+1.15 GB`** peak @ 4K |
| **Patch 3 Only — Standalone GPU Speculative Tree** | `kernels.py`, `selection.py`, `batch_generator.py`, `language.py` tree hooks only (`0` core NAX/packer edits): 5 µs GPU Metal tree builder (`omlx_build_spec_tree`), lossless greedy & stochastic tree verify, overlapped `predraft`, non-aliasing `kv_sink` compaction, fast 256K tree attention masks (BF16 additive & quantized bool). | `python3 apply.py --tree-only` | ~`+15–20%` | **`+0.2 MB`** steady |
| **All Patches (1 + 2 + 3) — Full Stack** | Combines all 9 modified files (`+1,773 / -117` lines). Tree verification can also be disabled at runtime via `OMLX_TREE_VERIFY=0`. | `python3 apply.py` *(or `--stage 3`)* | **`+34%`** *(64-turn suite)* / **`+55%`** *(7-prompt BF16)* | **`+5.0 MB`** steady / **`+1.15 GB`** BF16 (`+0.84 GB` `Affine8`) peak @ 4K |

### Hardware & Compatibility Notes
- **Apple M6 (12-core NAX, 32 GB) — Benchmarked:** All numbers below were measured on this machine. Uses all optimizations including compact-GPU `S=8` / `S=2` split-K tuning.
- **Apple M5 (≤16-core NAX) / M5 Pro & Max (>16-core NAX) — Guarded in code, unbenchmarked:** `nax_skinny_qmm.split(N)` checks `get_gpu_core_count()` so `>16`-core NAX GPUs keep stock `split(N)` while still using `skinny_swiglu`, Muse Glimmer packing, fused `CenteredRMSNorm`, and GPU tree verification.
- **Apple M1–M4 (non-NAX, Metal 3.1+) — Guarded in code, unbenchmarked:** `qwen35_packed_linear.enabled()` checks `is_nax_available()` and skips NAX packing automatically. Fused `CenteredRMSNorm` and `--tree-only` are Metal 3.1+ compatible, **but have not been benchmarked on M1–M4 hardware** (see Known Tradeoffs below regarding fixed 16-node tree verification on non-NAX GPUs).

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

# Run all 8 kernel stress, boundary, tree-verify, and multi-script memory suites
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

This larger suite compares **Stock oMLX 0.8.7 (BF16 KV)** against the **Full Stack with 8-bit `Affine8` KV enabled** — treat `+34.2%` mean / `1.45x` wall time as the realistic combined-stack expectation (see Section 2 & 3 below for isolated same-KV BF16-vs-BF16 and `Affine8`-vs-`Affine8` comparisons):

| Benchmark | Stock oMLX 0.8.7 (BF16 KV) | **Full Stack (`Affine8` KV)** | Speedup (Mean / Wall) | Sanity Accuracy Notes *(small sample)* |
| :--- | ---: | ---: | :---: | :--- |
| **HumanEval** (20, `t=0.0`, `max=1536`) | `38.26 t/s` (`146.3 ms/c`, $\tau=4.85$) | **`52.26 t/s`** (`136.3 ms/c`, $\tau=5.98$) | **`1.37x` (+36.6%) / `1.48x`** | Raw **`17/20`** stock vs **`16/20`** patched (`17/17` vs `16/16` non-truncated; `HE/18` hit the `1536`-tok cap under `Affine8` and passed at `max=2560`, peak `78.8 t/s`) |
| **GSM8K** (20, `t=0.0`, `max=1536`) | `36.74 t/s` (`146.9 ms/c`, $\tau=5.01$) | **`49.66 t/s`** (`136.1 ms/c`, $\tau=6.12$) | **`1.35x` (+35.2%) / `1.46x`** | **`18/20` vs `18/20`** (`20/20` item-for-item match, peak `66.0 t/s`) |
| **MT-Bench** (16Q / 24 turns, 8 cats) | `27.22 t/s` (`148.5 ms/c`, $\tau=3.54$) | **`35.45 t/s`** (`135.9 ms/c`, $\tau=4.22$) | **`1.30x` (+30.2%) / `1.43x`** | `0/24` degenerate loops/gibberish; all 8 categories faster (`1.24x–1.44x`) |
| **Combined (64 turns)** | `33.65 t/s` (`28.80 min` wall) | **`45.15 t/s` (`19.95 min` wall)** | **`1.34x` (+34.2%) / `1.45x`** | `20/20` HumanEval prompt echo fidelity, `0` server errors |

*(A 20-problem HumanEval + 20-problem GSM8K run is a regression sanity check, not statistical proof of zero accuracy delta — especially when `Affine8` KV quantization is enabled alongside kernel changes.)*

#### MT-Bench Per-Category Breakdown

| Category (`temp`) | Stock Mean (BF16) | **Full Stack (`Affine8`)** | Speedup | Stock $\tau$ | Opt $\tau$ | Stock ms/cyc | Opt ms/cyc |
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

### 2. Same-KV Component Attribution & Exact GPU Memory (Steady + Peak + Multi-Script)

Measured via `mx.get_active_memory()` and `mx.get_peak_memory()` across 5 isolated oMLX instances on 7 prompts (`HumanEval/0, 3, 7`, `GSM8K/0, 4`, `CodeGen t=0.7`, `Long4K_Code`). This isolates **pure BF16-vs-BF16** kernel speedups from `Affine8` KV effects and tracks **both steady active and transient peak GPU memory**:

| Configuration | Mean Decode | Long 4K | $\tau$ | ms/cyc | Speedup vs. Stock BF16 | Load Peak GPU | Steady Active GPU *(Delta)* | Peak GPU incl. 4K *(Delta)* |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| **Pure Stock oMLX 0.8.7 (BF16 KV)** | `34.61 t/s` | `23.39 t/s` | `5.74` | `163.1 ms` | `1.00x` | `19,259.3 MB` | `18,891.1 MB` *(—)* | `20,314.1 MB` *(—)* |
| **Stock core + `language.py` & drafter only** *(no packing)* | `34.59 t/s` | `22.64 t/s` | `5.55` | `148.4 ms` | `1.00x` *(flat mean)* | `19,071.0 MB` | `18,891.5 MB` *(`+0.4 MB`)* | **`19,956.5 MB`** *(`-357.6 MB`)* |
| **Model & Drafter packing/fusion on Stock `S` & 1D** *(BF16 KV)* | **`44.86 t/s`** | `27.11 t/s` | `5.88` | **`128.0 ms`** | **`1.30x` (+29.6%)** | `19,128.7 MB` | `18,895.9 MB` *(`+4.8 MB`)* | `21,462.7 MB` *(`+1,148.6 MB`)* |
| **Full Stack (BF16 KV — same KV as Stock)** | **`53.59 t/s`** | **`32.43 t/s`** | **`6.93`** | `133.4 ms` | **`1.55x` (+54.8%)** | `19,128.7 MB` | `18,896.1 MB` *(`+5.0 MB`)* | `21,462.8 MB` *(`+1,148.7 MB`)* |
| **Full Stack (`Affine8` KV)** | **`53.88 t/s`** | `32.27 t/s` | `6.87` | `134.3 ms` | **`1.56x` (+55.7%)** | `19,125.8 MB` | **`18,895.5 MB`** *(`+4.4 MB`)* | `21,149.8 MB` *(`+835.7 MB`)* |

**Memory takeaways (read peak numbers carefully on 32 GB Macs):**
- **Steady active GPU delta is only `+4.4–5.0 MB` over stock:** Stock oMLX 0.8.7 already caches the `~504 MB` Latin `DraftVocabulary` segment once per segment (`18,355 MB` raw weights → `18,891 MB` active). Because `vocabulary.py` now caches packed segments **per segment** (`_packed_segments[index]`, with zero-copy views for 128-aligned ranges and a 32-entry LRU on selection wrappers) using the single-pass Metal `omlx_qwen35_gather_pack` kernel, steady GPU RAM matches stock within `5 MB` — and an earlier monolithic-cache bug that duplicated `~504 MB` on every new Unicode script combination is eliminated.
- **Transient peak GPU RAM climbs `+1.15 GB` (BF16) / `+0.84 GB` (`Affine8`) during 4K prefill:** Even after eliminating the `+504 MB` duplicate-segment spike and cutting load peak to `19,129 MB` (below stock's `19,259 MB`), fused `PackedLinear` prefill stores (`QKV+Gate` and `Gate+Up`) allocate larger temporary activation buffers during 4K prefill (`21.46 GB` BF16 / `21.15 GB` `Affine8` vs. `20.31 GB` stock). On a 32 GB Mac with heavy background apps or tight wired-memory limits, account for that transient headroom.
- **Multi-script memory cap verification:** Running 12 consecutive live multilingual and 4-script mixed prompts (Chinese, Russian, Arabic, Greek, Hebrew, Japanese, Korean, Hindi, Thai, and three 4-script combinations) on `Full Stack (Affine8)` increased steady active GPU memory by only **`+78.0 MB` total** (`18,895.5 → 18,973.5 MB`) with **`0.0 MB` peak increase** (`21,149.8 MB` flat throughout). In standalone GPU stress tests across **80 distinct script combinations** on Muse Glimmer's real `202,048`-row tokenizer, packed segment memory stays strictly bounded below `1×` vocabulary (`+624.7 MB` active / `+625.2 MB` peak vs. `756.5 MB` full vocab).
- **Packing dependence:** Without Patch 1 weight packing, the `language.py` + drafter edits reduced cycle time (`163.1 → 148.4 ms/c`) and peak RAM (`-358 MB`) on M6, but unweighted 7-prompt mean decode was flat (`34.59` vs `34.61 t/s`). Most of Stage 2's speedup comes from pairing model/drafter fusion with Patch 1 packing.

---

### 3. Long-Context Coding Agents (`2.4K–40.6K`), 256K SDPA & Multimodal Check

#### Long-Context Coding Agents (`2.4K–40.6K` prompt lengths — Same-KV Comparisons)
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
| **`Affine8` KV — `bool` tree mask** *(used here)* | **`187.2 ms`** | **`+13.3 ms` tree overhead**, `~1.88 GB` KV @ 256K |

#### Vision-Language (Multimodal) Verification
Tested live on the Full Stack (`Affine8` KV) across single-image OCR + colored shapes (`586` tok), multi-turn cached vision follow-up (`649` tok, `584` cached in `0.74 ms`), and dual-image cross-reasoning (`906` tok):
- **Throughput:** **`43.3–50.2 t/s`** cold / **`39.7–44.1 t/s`** full completion (`126.6–132.1 ms/cyc`, $\tau = 5.35–6.74$, full 16-node tree active).
- **Accuracy:** Exact OCR, color/shape identification, arithmetic, and cross-image chart summing on all 3 test prompts; `0` server log errors. *(The ViT vision encoder itself is untouched and runs once per unique image.)*

---

## Known Tradeoffs & Limitations

- **Fixed 16-node tree verify bypasses adaptive depth shrinkage:** On the tested M6 NAX GPU, `M=16` verify fits in a single `RF=1` NAX tile (`~133 ms/cyc`, almost identical to `M=8` at `~128 ms/cyc`), so spending all 16 slots on a primary chain + sibling branches consistently paid off across all 8 MT-Bench categories. However, on **non-NAX GPUs (M1–M4)** or workloads with very low acceptance ($\tau \lesssim 2$), forcing `M=16` instead of shrinking to `M=4–8` can be slower than stock adaptive 1D depth. You can disable tree verification at runtime with `OMLX_TREE_VERIFY=0` (or install `--stage 2` instead).
- **Tight version & model coupling:** This patch set edits 9 files directly inside installed oMLX `0.8.7` (`+1,773 / -117` lines). Upstream oMLX upgrades will likely require rebasing; `apply.py` checks SHA-256 hashes before patching and backs up originals for clean rollback. Benchmarks are specific to **Muse Glimmer 1.5 30B + DFlash2 INT4** with single-request cold-cache prompts; acceptance lengths ($\tau$) and speedups will vary on other models, heavy batching (`batch > 1` automatically falls back to stock 1D verify), or messy multi-file diffs.
- **Unsupported samplers fall back to stock 1D:** Requests using `repetition_penalty`, grammar-constrained `response_format=json_object`, or `batch > 1` automatically route through stock 1D speculative verification without error.

---

## Verification & Safety Testing

- **Standalone test suite ([`tests/verify_kernels_and_tree.py`](tests/verify_kernels_and_tree.py)) — `8/8` passing:**
  1. `500 × 294`-row stress test on fused Metal `CenteredRMSNorm` kernels (`0/500` WAR race errors, `max_diff ≤ 0.03125` = 1 BF16 ULP).
  2. Padded `PackedLinear` across `M = 1..300` (matvec, NAX skinny, tiled GEMM) + bit-exact `quantized_rows`.
  3. Fused `skinny_swiglu` across all `S ∈ {1, 2, 4, 8}` and `M ∈ [9..48]` (`max_diff ≤ 0.000122`).
  4. `omlx_build_spec_tree` GPU kernel invariants across 70 normal + pathological inputs (`L = 2..15`).
  5. `RotatingKVCache` verify + post-commit SDPA across 72 boundary/sibling cases around `offset = 2,048`.
  6. `Affine8` & `Affine4` native `bool` tree attention + 5-cycle compaction across `step=256` boundaries (`max_diff = 0.000000`).
  7. Lossless stochastic GPU tree verification across `top_p`, `top_k`, `min_p`, `temp=1.0`, combined samplers, and dense fallback.
  8. Bounded per-segment `DraftVocabulary` + single-pass `pack_rows_from_packed` across 60 GPU and 15 CPU multi-script combinations (strictly `< 1×` vocab weight cap, zero-copy aligned ranges, 32-entry LRU cap, logit parity).
- **Live HTTP edge-case check:** Verified `max_tokens=1/2/17/256`, SSE streaming, `logprobs`, `stop` sequences, combined stochastic samplers, `repetition_penalty` (1D fallback), `response_format=json_object` (grammar fallback), concurrent `batch=2` handoff, post-burst solo recovery, and 12 live multilingual / mixed-script prompts with `0` errors in `server.log`.
- **Reproducing benchmarks:** See [`benchmarks/README.md`](benchmarks/README.md) and [`benchmarks/bench_public_suite.py`](benchmarks/bench_public_suite.py).

## License
Apache-2.0 (matching oMLX).
