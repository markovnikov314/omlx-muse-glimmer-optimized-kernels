# omlx-muse-glimmer-optimized-kernels

Experimental Metal 4 NAX kernel and speculative decoding patches for running **Muse Glimmer 1.5 30B + DFlash2** on Apple Silicon via [oMLX](https://github.com/jundot/omlx) `0.8.7`.

This experiment explores three layers of decode optimization — compact-GPU NAX split-K & fused SwiGLU kernels, Muse Glimmer / DFlash2 operator fusion (including packed drafter `Q + concat(KV)` fusion and bounded per-segment `DraftVocabulary`), and filtration-safe zero-bubble GPU speculative tree verification. On a **12-core Apple M6 (32 GB)** using **identical BF16 KV cache on both sides**, the full stack yields **`+32.7%` faster mean decode** (`33.65 → 44.64 t/s`), **`+33.3%` decode-weighted throughput** (`30.04 → 40.04 t/s`), and **`1.51x` end-to-end wall throughput** (`25.20 → 37.96 t/s`; `28.80 → 19.90 min`) across the 64-turn HumanEval / GSM8K / MT-Bench suite, and up to **`+55%`** on a 7-prompt coding/math suite (`34.61 → 53.59 t/s`).

> **Status & Scope:** Experimental 9-file patch set (`+1,900 / -127` lines) pinned to **oMLX `0.8.7`**. Works with standard **BF16 KV cache** as well as quantized **8-bit `Affine8` / 4-bit `Affine4` KV caches** (auto-detected per layer at runtime). **Only tested on an Apple M6 Mac mini (12-core Metal 4 GPU, 145.1 GB/s, 32 GB RAM)** running `Muse-Glimmer-1.5-30B-QAD-INT4-MLX-4bit` + `Muse-Glimmer-1.5-30B-QAT-INT4-DFlash2-MLX-4bit` with cold prefix caches.

---

## Modular Patch Options (Choose What to Apply)

Each layer can be applied independently or cumulatively using `apply.py` (with scoped backups, atomic pre-validated rollback, SHA-256 verification, and one-command revert):

| Option | Included Changes | Command | Measured Speedup (M6 12-core) | Steady / Peak GPU Delta vs. Stock BF16 |
| :--- | :--- | :--- | :---: | :---: |
| **Patch 1 — Core NAX & Fused SwiGLU** | `nax_skinny_qmm.py`, `qwen35_packed_linear.py`: `S=8` split-K for hidden projections (`N ≥ 4096`) and `S=2` for vocab heads (`N ≥ 100k`) on `≤16`-core NAX GPUs (`>16`-core GPUs keep stock `split(N)`); fused Metal 4 NAX `skinny_swiglu` kernel; tile-128 weight packing enabled for `muse_glimmer`; padded `PackedLinear` for non-128-multiple `lm_head` (`202,048 → 202,112`) and single-pass `omlx_qwen35_gather_pack` Metal kernel. | `python3 apply.py --stage 1` | ~`+15–22%` | **`+4.3 MB`** steady *(load peak `-131 MB`)* |
| **Patch 1 + 2 — + Model & Drafter Fusion** | Patch 1 **+** `language.py`, `variants.py`, `depth.py`, `vocabulary.py`: three fused FP32-exact Metal `CenteredRMSNorm` kernels (`mg_crms_single`, `mg_crms_prep`, `mg_crms_res`), fused `Q/K/V/Gate` & `SwiGLU` dispatch for target and DFlash2 drafter (including packed `q(x) + kv(concat([ctx, x]))` single-read KV projection), bounded per-segment packed `DraftVocabulary` (keeping target output width vs. valid proposal IDs distinct, zero-copy aligned views, 32-entry LRU), adaptive wide-block threshold `4 → 2`. Keeps stock 1D verify (`batch_generator.py` untouched). *(Note: most of Stage 2's speedup relies on Patch 1 packing — see Section 2.)* | `python3 apply.py --stage 2` | **`+30%` to `+40%`** | **`+4.8 MB`** steady / **`+1.15 GB`** peak @ 4K |
| **Patch 3 Only — Standalone GPU Speculative Tree** | `kernels.py`, `selection.py`, `batch_generator.py`, `language.py` tree hooks only (`0` core NAX/packer edits): 5 µs GPU Metal tree builder (`omlx_build_spec_tree` for greedy / filtration-safe `omlx_build_spec_tree_stochastic` for sampled), BF16-normalized greedy parity, lean 1-row dense stochastic verifier (`5.85x` faster dense path), capacity-checked `L+1` overlapped `predraft`, non-aliasing `kv_sink` compaction, fast 256K tree attention masks (BF16 additive & quantized bool), `OMLX_TREE_MIN_CHAIN` bounds check. | `python3 apply.py --tree-only` | ~`+15–20%` | **`+0.2 MB`** steady |
| **All Patches (1 + 2 + 3) — Full Stack** | Combines all 9 modified files (`+1,900 / -127` lines). Tree verification can also be disabled at runtime via `OMLX_TREE_VERIFY=0`. | `python3 apply.py` *(or `--stage 3`)* | **`+33%` mean / `1.51x` wall** *(64-turn BF16)* / **`+55%`** *(7-prompt BF16)* | **`+5.0 MB`** steady / **`+1.15 GB`** BF16 (`+0.84 GB` `Affine8`) peak @ 4K |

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

# Run kernel, cache, compatibility & installer suite (modular: works on all 4 install modes)
/opt/homebrew/Cellar/omlx/0.8.7/libexec/bin/python3 tests/verify_kernels_and_tree.py

# Run deterministic & Monte Carlo stochastic tree unbiasedness suite
# (works on both --stage 3 and standalone --tree-only builds)
/opt/homebrew/Cellar/omlx/0.8.7/libexec/bin/python3 tests/test_tree_stochastic_unbiased.py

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

All runs were measured on an **Apple M6 Mac mini (12-core `applegpu_g18g`, 145.1 GB/s, 32 GB RAM, macOS 27.0 `26A425`, Python 3.11.18, MLX 0.32.5, oMLX 0.8.7)** with cold prefix caches (`--no-cache`) on identical prompts. Raw metrics JSON: [`benchmarks/results_m6_12core_32gb.json`](benchmarks/results_m6_12core_32gb.json).

### 1. Public Benchmark Suite — Same-KV BF16 vs. BF16 (64 Turns, ~45.3K Tokens)

Both **Stock oMLX 0.8.7** and **Full Stack** were measured with identical **BF16 KV cache** (`64/64` turns timed directly from `usage.generation_tokens_per_second`, plus end-to-end wall throughput `completion_tokens / total_wall_s`). Across all 64 turns, the tree verifier completed `8,291` cycles (`33.3%` sibling hit rate, `11.47` mean chain length, `100%` predraft overlap, `20.71 GB` peak GPU, `0` server log errors):

| Benchmark | Stock oMLX 0.8.7 (BF16 KV) | **Full Stack (BF16 KV)** | Speedup (Mean / Decode-Wtd / Wall t/s) | Sanity Accuracy Notes *(small sample)* |
| :--- | ---: | ---: | :---: | :--- |
| **HumanEval** (20, `t=0.0`, `max=1536`) | `38.26 t/s` mean / `27.59 t/s` wall (`146.3 ms/c`, $\tau=4.85$) | **`51.27 t/s`** mean / **`41.55 t/s`** wall (`134.5 ms/c`, $\tau=5.98$) | **`1.34x` (+34.0%) / `1.32x` / `1.51x`** | **`17/20` vs `17/20`** (`17/17` vs `17/17` non-truncated; all 3 misses hit the `1536`-tok cap) |
| **GSM8K** (20, `t=0.0`, `max=1536`) | `36.74 t/s` mean / `28.18 t/s` wall (`146.8 ms/c`, $\tau=5.01$) | **`48.27 t/s`** mean / **`42.10 t/s`** wall (`134.4 ms/c`, $\tau=6.14$) | **`1.31x` (+31.4%) / `1.31x` / `1.49x`** | **`18/20` vs `19/20`** (`GSM8K/12` finished within cap on Opt; `GSM8K/16` hit `1536` cap on both) |
| **MT-Bench** (16Q / 24 turns, 8 cats) | `27.22 t/s` mean / `20.24 t/s` wall (`148.5 ms/c`, $\tau=3.54$) | **`36.09 t/s`** mean / **`30.46 t/s`** wall (`132.5 ms/c`, $\tau=4.36$) | **`1.33x` (+32.6%) / `1.36x` / `1.50x`** | `0/24` degenerate loops/gibberish; all 8 categories faster (`1.19x–1.47x`) |
| **Combined (64 turns)** | `33.65 t/s` mean / `30.04` dec-wtd / `25.20` wall (`28.80 min`) | **`44.64 t/s`** mean / **`40.04`** dec-wtd / **`37.96`** wall (**`19.90 min`**) | **`1.33x` (+32.7%) / `1.33x` / `1.51x`** *(wall time `1.45x`)* | `0` server errors; backbone-only metric `30.13 → 40.93 t/s` (`1.36x`) |

*(A 20-problem HumanEval + 20-problem GSM8K run is a small sanity check, not statistical proof of zero accuracy delta; long reasoning traces can cross a `1536`-token cap on minor BF16 reduction-order differences.)*

#### MT-Bench Per-Category Breakdown (Same-KV BF16 vs. BF16)

| Category (`temp`) | Stock Mean (BF16) | **Full Stack Mean (BF16)** | Speedup | Stock $\tau$ | Opt $\tau$ | Stock ms/cyc | Opt ms/cyc |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| **Writing** (`0.7`) | `23.08 t/s` | **`33.99 t/s`** | **`1.47x`** | `3.06` | `4.30` | `143.6 ms` | `132.4 ms` |
| **Humanities** (`0.1`) | `17.09 t/s` | **`25.14 t/s`** | **`1.47x`** | `2.62` | `3.10` | `157.9 ms` | `132.0 ms` |
| **STEM** (`0.1`) | `19.41 t/s` | **`27.08 t/s`** | **`1.40x`** | `3.13` | `3.56` | `162.8 ms` | `132.2 ms` |
| **Extraction** (`0.0`) | `44.52 t/s` | **`59.39 t/s`** | **`1.33x`** | `6.66` | `8.17` | `151.3 ms` | `134.1 ms` |
| **Roleplay** (`0.7`) | `20.23 t/s` | **`26.98 t/s`** | **`1.33x`** | `2.69` | `3.53` | `139.1 ms` | `131.8 ms` |
| **Coding** (`0.0`) | `24.91 t/s` | **`32.23 t/s`** | **`1.29x`** | `3.41` | `4.38` | `138.0 ms` | `133.7 ms` |
| **Math** (`0.0`) | `38.87 t/s` | **`48.73 t/s`** | **`1.25x`** | `5.80` | `6.48` | `152.8 ms` | `132.2 ms` |
| **Reasoning** (`0.0`) | `29.64 t/s` | **`35.19 t/s`** | **`1.19x`** | `4.27` | `4.76` | `143.6 ms` | `132.6 ms` |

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

**Memory & attribution notes:**
- **Steady active GPU overhead is `+4.4–5.0 MB` over stock:** Stock oMLX 0.8.7 already caches the `~504 MB` Latin `DraftVocabulary` segment once per segment (`18,355 MB` raw weights → `18,891 MB` active). Here, `vocabulary.py` caches packed segments **per segment** (`_packed_segments[index]`, using zero-copy views for 128-aligned ranges and a 32-entry LRU for selection wrappers) via the single-pass Metal `omlx_qwen35_gather_pack` kernel — keeping steady GPU RAM within `5 MB` of stock and load peak at `19,129 MB` (below stock's `19,259 MB`).
- **4K prefill transient peak climbs `+1.15 GB` (BF16) / `+0.84 GB` (`Affine8`):** Fused `PackedLinear` prefill stores (`QKV+Gate` and `Gate+Up`) allocate larger temporary activation buffers during 4K prefill (`21.46 GB` BF16 / `21.15 GB` `Affine8` vs. `20.31 GB` stock). On a 32 GB Mac with heavy background apps or tight wired-memory limits, leave headroom for that transient spike.
- **Bounded per-segment multi-script memory:** Each non-zero-copy packed segment rounds up to `TILE_N = 128` rows, so total allocated weight storage across all disjoint segments is bounded by `sum(ceil(seg.rows / 128) * 128)` rows (at most `vocab + 127 × num_packed_segments` — about `1.016×` vocab on Muse Glimmer's 25 segments) plus the 32-entry selection ID LRU. Across 12 consecutive live multilingual and 4-script mixed prompts (Chinese, Russian, Arabic, Greek, Hebrew, Japanese, Korean, Hindi, Thai, and three 4-script mixes) on `Full Stack (Affine8)`, steady active GPU memory grew by **`+78.0 MB` total** (`18,895.5 → 18,973.5 MB`) with **`0.0 MB` peak increase** (`21,149.8 MB` flat throughout).
- **Packing dependence:** Without Patch 1 weight packing, the `language.py` + drafter edits reduced cycle time (`163.1 → 148.4 ms/c`) and peak RAM (`-358 MB`) on M6, while unweighted 7-prompt mean decode stayed flat (`34.59` vs `34.61 t/s`). Most of Stage 2's speedup comes from pairing model/drafter fusion with Patch 1 packing.

---

### 3. Long-Context Coding Agents (`2.4K–40.6K`), 256K SDPA, Kernel Microbenchmarks & Multimodal Check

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

#### Targeted Kernel & Verifier Microbenchmarks (M6 12-Core)
- **Packed DFlash2 drafter `project_qkv` (5 layers, `K=6656, Q=4096, KV=1024`, `blk=16`):** Fused `q(x) + kv(concat([ctx, x]))` cuts 5-layer attention projection time from `2.97 ms` (5 separate calls) to **`1.68 ms`** (`-1.29 ms`, `1.77x`) at `ctx=6`, and `1.82 → 1.73 ms` at `ctx=16`.
- **Lean 1-row dense stochastic tree verifier (`V=202,048`, `min_p=0.05, temp=0.7`):** Computing sparse `q_at` and gathering only the single rejection row and winning bonus row cuts dense verify latency from `6.49 ms` (`152.4 MB` peak) to **`1.11 ms`** (`58.9 MB` peak) — **`5.85x` faster, `-93.5 MB` peak**.
- **Fused `skinny_swiglu` `S`-split sweep (`52` layers, `K=6656, N_half=19968`):** At `M=16`, `S=8` (`60.9 ms`) beats `S=2` (`64.7 ms`) and `S=4` (`66.9 ms`).

#### Vision-Language (Multimodal) Verification
Tested live on the Full Stack (`Affine8` KV) across single-image OCR + colored shapes (`586` tok), multi-turn cached vision follow-up (`649` tok, `584` cached in `0.74 ms`), and dual-image cross-reasoning (`906` tok):
- **Throughput:** **`43.3–50.2 t/s`** cold / **`39.7–44.1 t/s`** full completion (`126.6–132.1 ms/cyc`, $\tau = 5.35–6.74$, full 16-node tree active).
- **Accuracy:** Exact OCR, color/shape identification, arithmetic, and cross-image chart summing on all 3 test prompts; `0` server log errors. *(The ViT vision encoder itself is untouched and runs once per unique image.)*

---

### 4. Paired Greedy vs. Sampled Tree Benchmark (Stage 2 vs. Pre-Fix Stage 3 vs. Unbiased Stochastic Tree)

Measured with identical BF16 KV cache and `--no-cache` cold prefix caches across 2 repeated trials per prompt (`max_tokens=384`) after warmup:

- **Greedy block (3 prompts × 2 repeats = 6 runs, `temp=0.0`):**

| Configuration | Mean Decode | Total Wall | $\tau$ (tok/cyc) | ms/cyc | Mean Chain | Sib Hit Rate | Steady / Peak GPU |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Stage 2** (stock 1D adaptive) | `30.69 t/s` | `85.4 s` | `3.90` | `126.5 ms` | — | — | `19,794.9 / 20,202.6 MB` |
| **Original Stage 3 (`fbcd669`)** | `32.96 t/s` | `80.2 s` | `4.24` | `135.2 ms` | `10.92` | `39.7%` | `19,795.0 / 20,202.6 MB` |
| **Unbiased Stochastic Tree (Stage 3)** | **`32.58 t/s`** | **`81.2 s`** | **`4.24`** | `136.6 ms` | **`10.92`** | **`39.7%`** | **`19,795.0 / 20,202.6 MB`** |

- **Sampled block (4 prompts × 2 repeats = 8 runs: 2× `temp=0.7, top_p=0.95` + 2× `temp=0.7–0.8, top_k=40, top_p=0.95`):**

| Configuration | Mean Decode | Total Wall | $\tau$ (tok/cyc) | ms/cyc | Mean Chain | Sib Hit Rate | Steady / Peak GPU |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Stage 2** (stock 1D adaptive) | `21.06 t/s` | `154.1 s` | `2.81` | `129.4 ms` | — | — | `19,819.9 / 20,150.8 MB` |
| **Original Stage 3 (`fbcd669`, biased)** | `22.94 t/s` | `141.2 s` | `3.21` | `137.5 ms` | `9.83` | `27.8%` | `19,820.0 / 20,150.8 MB` |
| **Unbiased Stochastic Tree (Stage 3)** | **`25.12 t/s`** | **`131.0 s`** | **`3.43`** | **`136.8 ms`** | **`9.73`** | **`28.8%`** | **`19,820.0 / 20,150.8 MB`** |

---

## Known Tradeoffs & Limitations

- **Fixed 16-node tree verify bypasses adaptive depth shrinkage:** On the tested M6 NAX GPU, `M=16` verify fits in a single `RF=1` NAX tile (`~132–137 ms/cyc`, close to `M=8` at `~128 ms/cyc`), so spending all 16 slots on a primary chain + sibling branches consistently paid off on M6. However, on **non-NAX GPUs (M1–M4)** or workloads with very low acceptance ($\tau \lesssim 2$), forcing `M=16` instead of shrinking to `M=4–8` can be slower than stock adaptive 1D depth. You can disable tree verification at runtime with `OMLX_TREE_VERIFY=0` (or install `--stage 2` instead).
- **Tight version & model coupling:** This patch set edits 9 files directly inside installed oMLX `0.8.7` (`+1,900 / -127` lines). Upstream oMLX upgrades will likely require rebasing; `apply.py` validates SHA-256 hashes before patching, scopes backups to the target install, and rolls back atomically on error. Benchmarks are specific to **Muse Glimmer 1.5 30B + DFlash2 INT4** with single-request cold-cache prompts; acceptance lengths ($\tau$) and speedups will vary on other models, heavy batching (`batch > 1` automatically falls back to stock 1D verify), or messy multi-file diffs.
- **Unsupported samplers & draft formats fall back to stock 1D:** Requests using `repetition_penalty`, grammar-constrained `response_format=json_object`, `xtc_probability > 0`, non-`SparseDraftQ` stochastic drafts, or `batch > 1` automatically route through stock 1D speculative verification without error.

---

## Verification & Safety Testing

- **Modular kernel, cache, compatibility & installer suite ([`tests/verify_kernels_and_tree.py`](tests/verify_kernels_and_tree.py)) — verified on all 4 install modes (`11/11` on `--stage 3`, `6/11` + `5` skips on `--stage 2` & `--tree-only`, `3/11` + `8` skips on `--stage 1`, `0` failures):**
  1. `500 × 294`-row stress test on fused Metal `CenteredRMSNorm` kernels with finite tolerance assertions (`0/500` WAR race errors, `single/res ≤ 0.0156`, `prep ≤ 0.0312` = 1 BF16 ULP).
  2. Padded `PackedLinear` across `M = 1..300` (matvec, NAX skinny, tiled GEMM) + bit-exact `quantized_rows`.
  3. Fused `skinny_swiglu` across all `S ∈ {1, 2, 4, 8}` and `M ∈ [9..48]` (`max_diff < 0.01`).
  4. Packed DFlash2 drafter `project_qkv`: verifies plain `DFlashAttention` hits fused `q(x) + kv(concat([ctx, x]))` (`max_diff ≤ 0.0010`) while custom `_project_kv` subclass overrides are preserved.
  5. `omlx_build_spec_tree` / `omlx_build_spec_tree_stochastic` invariants across 140 normal + pathological inputs (`L = 2..15`) and `OMLX_TREE_MIN_CHAIN` bounds validation (`1..15`, rejecting invalid values).
  6. Upstream serial greedy BF16 tie parity (`id 5` vs raw `id 100`), `selection.q_arrays(GreedyDraft)` confidence-last ordering, and short-block `L+1` predraft ring-history retention across block sizes `8, 9, 12, 16`.
  7. `RotatingKVCache` verify + post-commit SDPA across 72 boundary/sibling cases around `offset = 2,048`.
  8. `Affine8` & `Affine4` native `bool` tree attention (explicitly verified `native` on Metal GPU, not silent fallback) + 5-cycle compaction across `step=256` boundaries.
  9. Stochastic GPU tree verification across real `omlx.utils.sampling.make_sampler` routes (`nucleus`, `sparse`, `dense_minp`, `dense_temp`, `dense_combo`).
  10. Bounded per-segment `DraftVocabulary` (4-arg upstream constructor, padded-head `valid_vocab < head_rows` dense broadcast, 60 GPU + 15 CPU multi-script combinations, zero-copy aligned views, 32-entry LRU cap).
  11. `apply.py` fault-injection checks (atomic pre-validated revert, `--tree-only` vs Stage-3 conflict detection, `python -O` hash-mismatch rollback, cross-install backup isolation).
- **Stochastic sampling unbiasedness suite ([`tests/test_tree_stochastic_unbiased.py`](tests/test_tree_stochastic_unbiased.py)) — `6/6` passing on both `--stage 3` and `--tree-only`:**
  1. Ninth-token conditional bias regression (`P = Q = 5%`, `P = 10% / Q = 5%`, `P = 2% / Q = 20%`) across `L ∈ {9, 15}`, `MIN_CHAIN ∈ {8, L}`, and varied suffixes: deterministic inclusion invariance + 20,000-trial seeded Monte Carlo checks within pre-registered `4σ` bounds, plus greedy `p_main` preservation check.
  2. Filtration measurability sweep: 816 checks across `L ∈ {2, 8, 9, 15}` and `MIN_CHAIN ∈ {1, 4, 8, 12}` confirming inclusion of position `i` never depends on `d_i` or any later draw/row.
  3. Disjoint supports (`100%` rejection) and prefix-dependent two-token joints `(Y_0, Y_1)` (with and without sibling hits, `12,000` trials each) and `(Y_8, Y_9)` (`C_A = 15` vs `C_B = 9`, `12,000` trials) matching exact joint probabilities (`max cell error ≤ 0.0041`).
  4. All 7 stochastic verification paths (`sparse top_k`, `sparse top_k + top_p`, `nucleus exact`, `nucleus inexact → dense fallback`, `dense min_p`, `dense combined filters`, `dense temp-only`, plus stock 1D control) sampled from `Q` over `8,000` trials each against an independent target-only `sampler(lp)` reference (`max |z| ≤ 1.87`).
  5. Post-sibling-hit KV compaction, next-step SDPA logits, `max_tokens` clamp limits, and predraft hidden-state gather / inexact-nucleus discard across BF16 `KVCache`, `Affine8KVCache`, `Affine4KVCache`, and `RotatingKVCache` (`2048` boundary).
  6. Structural invariants across normal and pathological inputs for both `stochastic=False` and `stochastic=True` Metal kernels.
- **Reproducing benchmarks:** See [`benchmarks/README.md`](benchmarks/README.md) and [`benchmarks/bench_public_suite.py`](benchmarks/bench_public_suite.py).

## License
Apache-2.0 (matching oMLX).
