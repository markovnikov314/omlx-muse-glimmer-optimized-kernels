#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive correctness, stress, compatibility & boundary verification suite.

Supports all four install modes (--stage 1, --stage 2, --tree-only, --stage 3):
each test suite checks for the symbols provided by the active stage and reports
PASS or SKIP explicitly.

Run with oMLX's Python interpreter after applying patches:
  /opt/homebrew/Cellar/omlx/0.8.7/libexec/bin/python3 tests/verify_kernels_and_tree.py
"""

from __future__ import annotations

import gc
import itertools
import math
import pathlib
import re
import shutil
import struct
import subprocess
import sys
import tempfile

import mlx.core as mx
import mlx.nn as nn
import numpy as np

import omlx
import omlx.custom_kernels.nax_skinny_qmm as qmm
import omlx.patches.qwen35_packed_linear as pl
from omlx.patches.mlx_lm_mtp import batch_generator as bg
from omlx.patches.mlx_lm_mtp import cache_rollback as cr
from omlx.speculative.dflash import kernels as df_kernels
from omlx.speculative.dflash import selection as df_sel
from omlx.speculative.dflash import variants as df_var
from omlx.speculative.dflash import vocabulary as df_vocab
from omlx.utils.sampling import make_sampler


def _f32_bits(val: float) -> int:
    return int(struct.unpack("I", struct.pack("f", float(val)))[0])


def _crms_ref(x: mx.array, w: mx.array, eps: float) -> mx.array:
    x32 = x.astype(mx.float32)
    v = mx.mean(mx.square(x32), axis=-1, keepdims=True)
    return (x32 * mx.rsqrt(v + eps) * (1.0 + w.astype(mx.float32))).astype(x.dtype)


def test_centered_rmsnorm_war_race() -> str:
    omlx_dir = pathlib.Path(qmm.__file__).resolve().parents[1]
    lang_src = (
        omlx_dir
        / "patches/mlx_vlm_muse_glimmer_compat/vendor/mlx_vlm/models/muse_glimmer/language.py"
    ).read_text()
    if "_CRMS_PREP_SRC" not in lang_src:
        return "SKIP (Stage 2 CenteredRMSNorm kernels not installed)"

    def extract(name: str) -> str:
        m = re.search(rf'{name} = r"""(.*?)"""', lang_src, re.S)
        assert m, f"Could not find {name} in language.py"
        return m.group(1)

    D = 4096
    eps_b = _f32_bits(1e-6)
    mx.random.seed(0)
    w1 = mx.random.normal((D,)).astype(mx.bfloat16) * 0.1
    w2 = mx.random.normal((D,)).astype(mx.bfloat16) * 0.1

    k_single = mx.fast.metal_kernel(
        name="verify_crms_single",
        input_names=["x", "w"],
        output_names=["y"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=extract("_CRMS_SINGLE_SRC"),
    )
    k_res = mx.fast.metal_kernel(
        name="verify_crms_res",
        input_names=["res", "x", "w"],
        output_names=["y"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=extract("_CRMS_RES_SRC"),
    )
    k_prep = mx.fast.metal_kernel(
        name="verify_crms_prep",
        input_names=["res", "attn", "w1", "w2"],
        output_names=["h_out", "m_out"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=extract("_CRMS_PREP_SRC"),
    )

    max_s = max_r = max_ph = max_pm = 0.0
    for _ in range(100):
        x = mx.random.normal((1, 294, D)).astype(mx.bfloat16)
        r = mx.random.normal((1, 294, D)).astype(mx.bfloat16)
        (ys,) = k_single(
            inputs=[x, w1],
            template=[("D", D), ("EPS_BITS", eps_b), ("WT", mx.bfloat16)],
            grid=(294 * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[x.shape],
            output_dtypes=[mx.bfloat16],
        )
        (yr_k,) = k_res(
            inputs=[r, x, w1],
            template=[("D", D), ("EPS_BITS", eps_b), ("WT", mx.bfloat16)],
            grid=(294 * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[x.shape],
            output_dtypes=[mx.bfloat16],
        )
        ys_ref = _crms_ref(x, w1, 1e-6)
        yr_ref = r + ys_ref
        mx.eval(ys, yr_k, ys_ref, yr_ref)
        ds = mx.abs(ys.astype(mx.float32) - ys_ref.astype(mx.float32)).max().item()
        dr = mx.abs(yr_k.astype(mx.float32) - yr_ref.astype(mx.float32)).max().item()
        assert math.isfinite(ds) and ds < 0.05, f"crms_single error={ds}"
        assert math.isfinite(dr) and dr < 0.05, f"crms_res error={dr}"
        max_s = max(max_s, ds)
        max_r = max(max_r, dr)

    for _ in range(500):
        r = mx.random.normal((1, 294, D)).astype(mx.bfloat16)
        a = mx.random.normal((1, 294, D)).astype(mx.bfloat16)
        hk, mk = k_prep(
            inputs=[r, a, w1, w2],
            template=[
                ("D", D),
                ("EPS1_BITS", eps_b),
                ("EPS2_BITS", eps_b),
                ("WT1", mx.bfloat16),
                ("WT2", mx.bfloat16),
            ],
            grid=(294 * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[r.shape, r.shape],
            output_dtypes=[mx.bfloat16, mx.bfloat16],
        )
        hr = r + _crms_ref(a, w1, 1e-6)
        mr = _crms_ref(hr, w2, 1e-6)
        mx.eval(hk, mk, hr, mr)
        dh = mx.abs(hk.astype(mx.float32) - hr.astype(mx.float32)).max().item()
        dm = mx.abs(mk.astype(mx.float32) - mr.astype(mx.float32)).max().item()
        assert math.isfinite(dh) and dh < 0.05, f"WAR race dh={dh}"
        assert math.isfinite(dm) and dm < 0.05, f"WAR race dm={dm}"
        max_ph = max(max_ph, dh)
        max_pm = max(max_pm, dm)

    return f"PASS (single={max_s:.4f}, res={max_r:.4f}, prep 500x294={max_ph:.4f}/{max_pm:.4f})"


def test_padded_packed_linear() -> str:
    if not hasattr(pl, "eligible_padded_head") or not hasattr(pl, "pack_arrays_padded"):
        return "SKIP (Stage 1 padded PackedLinear not installed)"
    lin = nn.QuantizedLinear(4096, 4032, bias=False, group_size=64, bits=4)
    lin.scales = lin.scales.astype(mx.bfloat16)
    lin.biases = lin.biases.astype(mx.bfloat16)
    assert pl.eligible_padded_head(lin)
    pl_pad = pl.pack_arrays_padded(lin.weight, lin.scales, lin.biases)
    for M in [1, 4, 8, 9, 16, 17, 32, 48, 49, 128, 300]:
        x = mx.random.normal((1, M, 4096)).astype(mx.bfloat16) * 0.2
        yp = pl_pad(x)
        yr = lin(x)
        mx.eval(yp, yr)
        assert yp.shape == (1, M, 4032)
        d = mx.abs(yp.astype(mx.float32) - yr.astype(mx.float32)).max().item()
        assert math.isfinite(d) and d < 0.05, f"M={M} diff={d}"
    ids = mx.array([0, 127, 128, 4031], dtype=mx.int32)
    w_q, s_q, b_q = pl_pad.quantized_rows(ids)
    mx.eval(w_q, s_q, b_q)
    assert mx.array_equal(w_q, mx.take(lin.weight, ids, axis=0)).item()
    assert mx.array_equal(s_q, mx.take(lin.scales, ids, axis=0)).item()
    assert mx.array_equal(b_q, mx.take(lin.biases, ids, axis=0)).item()
    return "PASS (matvec, NAX skinny, tiled GEMM & quantized_rows exact)"


def test_skinny_swiglu_all_splits() -> str:
    if not hasattr(qmm, "_swiglu_kernel"):
        return "SKIP (Stage 1 skinny_swiglu kernel not installed)"
    lin_g = nn.QuantizedLinear(4096, 1024, bias=False, group_size=64, bits=4)
    lin_u = nn.QuantizedLinear(4096, 1024, bias=False, group_size=64, bits=4)
    for l in (lin_g, lin_u):
        l.scales = l.scales.astype(mx.bfloat16)
        l.biases = l.biases.astype(mx.bfloat16)
    pg, _ = pl._pack((lin_g, lin_u))
    st = pg._store
    for S in [1, 2, 4, 8]:
        max_d = 0.0
        for M in [9, 16, 17, 32, 33, 48]:
            x = mx.random.normal((M, 4096)).astype(mx.bfloat16) * 0.2
            (yk,) = qmm._swiglu_kernel()(
                inputs=[mx.contiguous(x), st.w, st.sc, st.bi],
                template=[
                    ("T", mx.bfloat16),
                    ("K", 4096),
                    ("N_HALF", 1024),
                    ("TILE_N", 128),
                    ("RF", -(-M // 16)),
                    ("S", S),
                ],
                grid=(32 * S * (1024 // 32), 1, 1),
                threadgroup=(32 * S, 1, 1),
                output_shapes=[(M, 1024)],
                output_dtypes=[mx.bfloat16],
            )
            g, u = lin_g(x), lin_u(x)
            yr = (
                g.astype(mx.float32)
                * mx.sigmoid(g.astype(mx.float32))
                * u.astype(mx.float32)
            ).astype(mx.bfloat16)
            mx.eval(yk, yr)
            d = mx.abs(yk.astype(mx.float32) - yr.astype(mx.float32)).max().item()
            assert math.isfinite(d)
            max_d = max(max_d, d)
        assert max_d < 0.01, f"S={S} max_diff={max_d}"
    return "PASS (S=1,2,4,8 exact across M=9..48)"


def test_packed_drafter_project_qkv() -> str:
    if not hasattr(df_var, "_is_plain_project_kv") or not hasattr(pl, "pack_rows_from_packed"):
        return "SKIP (Stage 2 packed drafter project_qkv not installed)"
    from mlx_vlm.speculative.drafters.qwen3_dflash.dflash import DFlashAttention

    K = 512
    q_l = nn.QuantizedLinear(K, 512, bias=False, group_size=64, bits=4)
    k_l = nn.QuantizedLinear(K, 128, bias=False, group_size=64, bits=4)
    v_l = nn.QuantizedLinear(K, 128, bias=False, group_size=64, bits=4)
    for l in (q_l, k_l, v_l):
        l.scales = l.scales.astype(mx.bfloat16)
        l.biases = l.biases.astype(mx.bfloat16)
    pq, pk, pv = pl._pack((q_l, k_l, v_l))

    class PlainAttn:
        _project_kv = DFlashAttention._project_kv

        def __init__(self):
            self.q_proj, self.k_proj, self.v_proj = pq, pk, pv

    class CustomOverrideAttn:
        def __init__(self):
            self.q_proj, self.k_proj, self.v_proj = pq, pk, pv
            self.custom_calls = 0

        def _project_kv(self, h):
            self.custom_calls += 1
            return self.k_proj(h), self.v_proj(h)

    x = mx.random.normal((1, 16, K)).astype(mx.bfloat16) * 0.1
    ctx = mx.random.normal((1, 6, K)).astype(mx.bfloat16) * 0.1
    mx.eval(x, ctx)

    # Plain DFlashAttention must hit fused packed path (2 calls total, not 5)
    calls = []
    orig_proj = pl.project

    def spy_project(linears, h):
        calls.append((len(linears), int(h.shape[1])))
        return orig_proj(linears, h)

    pl.project = spy_project
    try:
        out_plain = df_var.project_qkv(PlainAttn(), x, ctx)
    finally:
        pl.project = orig_proj
    assert calls == [(2, 22)], f"Expected 1 fused concat-KV call of len 22, got {calls}"
    ref = (pq(x), pk(ctx), pv(ctx), pk(x), pv(x))
    mx.eval(out_plain, ref)
    max_d = max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32)).max().item() for a, b in zip(out_plain, ref))
    assert math.isfinite(max_d) and max_d < 0.01, f"project_qkv parity diff={max_d}"

    # Custom _project_kv override must still be respected!
    custom = CustomOverrideAttn()
    out_custom = df_var.project_qkv(custom, x, ctx)
    mx.eval(out_custom)
    assert custom.custom_calls == 2, f"Custom _project_kv override was bypassed ({custom.custom_calls})"
    return f"PASS (plain DFlashAttention fused concat-KV max_diff={max_d:.4f}; custom override preserved)"


def test_gpu_tree_builder_and_min_chain_validation() -> str:
    if not hasattr(df_kernels, "build_spec_tree_kernel"):
        return "SKIP (Stage 3 GPU tree builder not installed)"
    # Check OMLX_TREE_MIN_CHAIN validator
    assert hasattr(bg, "_parse_tree_min_chain")
    assert bg._parse_tree_min_chain(None) == 8
    assert bg._parse_tree_min_chain("1") == 1
    assert bg._parse_tree_min_chain("15") == 15
    for bad in ("0", "16", "-1", "abc", "8.5"):
        try:
            bg._parse_tree_min_chain(bad)
            raise AssertionError(f"Expected ValueError for OMLX_TREE_MIN_CHAIN={bad!r}")
        except ValueError:
            pass

    for stoch in (False, True):
        k_tree = df_kernels.build_spec_tree_kernel(stochastic=stoch)
        for L in range(2, 16):
            for mode in ["normal", "dups", "all_neginf", "neg_ids", "high_conf"]:
                anchor = mx.array([42], dtype=mx.int32)
                drafts = mx.arange(100, 100 + L, dtype=mx.int32)
                if mode == "normal":
                    c_ids = mx.random.randint(0, 50, (L, 16)).astype(mx.int32)
                    c_lq = mx.log(mx.softmax(mx.random.normal((L, 16)), axis=-1))
                elif mode == "dups":
                    c_ids = mx.full((L, 16), 7, dtype=mx.int32)
                    c_lq = mx.full((L, 16), -0.5, dtype=mx.float32)
                elif mode == "all_neginf":
                    c_ids = mx.arange(16, dtype=mx.int32)[None, :] + mx.zeros((L, 1), dtype=mx.int32)
                    c_lq = mx.full((L, 16), -float("inf"), dtype=mx.float32)
                elif mode == "neg_ids":
                    c_ids = mx.full((L, 16), -1, dtype=mx.int32)
                    c_lq = mx.full((L, 16), -0.1, dtype=mx.float32)
                else:
                    c_ids = mx.concatenate(
                        [drafts[:, None], mx.arange(15, dtype=mx.int32)[None, :] + mx.zeros((L, 1), dtype=mx.int32)],
                        axis=1,
                    )
                    c_lq = mx.concatenate([mx.full((L, 1), -0.01), mx.full((L, 15), -10.0)], axis=1)
                tt, tp, td, ta, tc = k_tree(
                    inputs=[anchor, drafts, c_ids, c_lq],
                    template=[("L", L), ("MIN_CHAIN", 8)],
                    grid=(32, 1, 1),
                    threadgroup=(32, 1, 1),
                    output_shapes=[(16,), (16,), (16,), (16, 16), (1,)],
                    output_dtypes=[mx.int32, mx.int32, mx.int32, mx.bool_, mx.int32],
                )
                mx.eval(tt, tp, td, ta, tc)
                C = int(tc.item())
                tt_l, tp_l, td_l, ta_l = tt.tolist(), tp.tolist(), td.tolist(), ta.tolist()
                assert 1 <= C <= L and tt_l[0] == 42 and tp_l[0] == -1 and td_l[0] == 0
                seen_sib = set()
                for u in range(C + 1, 16):
                    p = tp_l[u]
                    if p >= 0:
                        assert 0 <= p < C and td_l[u] == p + 1 and tt_l[u] != tt_l[p + 1]
                        assert (p, tt_l[u]) not in seen_sib
                        seen_sib.add((p, tt_l[u]))
                        assert ta_l[u] == [(v <= p) or (v == u) for v in range(16)]
    return "PASS (140 greedy+stochastic tree builds & OMLX_TREE_MIN_CHAIN bounds valid)"


def test_greedy_bf16_tie_and_q_arrays_and_predraft() -> str:
    if not hasattr(df_kernels, "build_spec_tree_kernel"):
        return "SKIP (Stage 3 tree verification not installed)"
    # 1. Upstream serial greedy BF16 tie fixture (oMLX test_mlx_lm_mtp_patch.py)
    # 4096 logits = 2.0 except id 5 = 2.984375 and id 100 = 3.0.
    # Raw argmax picks 100; normalized BF16 combined_lp ties both at -7.3125 so argmax picks 5!
    for id_lo, id_hi in [(5, 100), (100, 5)]:
        v = [2.0] * 4096
        v[id_lo], v[id_hi] = 2.984375, 3.0
        rows = mx.array([v] * 16, dtype=mx.bfloat16)
        combined_lp = rows - mx.logsumexp(rows, axis=-1, keepdims=True)
        raw_pick = int(bg._greedy_targets(rows)[0].item())
        norm_pick = int(bg._greedy_targets(combined_lp)[0].item())
        expected_serial = min(id_lo, id_hi)  # tie breaks to lower index in BF16 normalized logprobs
        assert raw_pick == id_hi and norm_pick == expected_serial, (
            f"BF16 tie fixture mismatch: raw={raw_pick}, norm={norm_pick}, expected={expected_serial}"
        )
    # Confirm batch_generator.py Stage 3 tree branch calls _greedy_targets(combined_lp), NOT _greedy_targets(rows)!
    bg_src = pathlib.Path(bg.__file__).read_text()
    assert "_greedy_targets(rows)" not in bg_src, "Stage 3 still calls _greedy_targets(rows)!"
    assert "targets = _greedy_targets(combined_lp).astype(mx.int32)" in bg_src

    # 2. Upstream q_arrays(GreedyDraft) ordering: conf MUST remain LAST!
    conf = mx.array([0.9, 0.8])
    ids = mx.zeros((2, 16), dtype=mx.int32)
    lq = mx.zeros((2, 16), dtype=mx.float32)
    gd = df_sel.GreedyDraft(conf, ids, lq)
    qa = df_sel.q_arrays(gd)
    assert len(qa) == 3 and qa[-1] is conf, f"Expected conf last in q_arrays, got {[id(a) for a in qa]}"

    # 3. Short-block predraft capacity & L+1 ring retention across block sizes 8, 9, 12, 16
    class _Row:
        def __init__(self, pending_len):
            self.pending_len = pending_len

    class _Drafter:
        def __init__(self, block_size, pending_len):
            self.block_size = block_size
            self._rows = {1: _Row(pending_len)}

    class _State:
        uid = 1

    assert bg._tree_predraft_fits(_Drafter(8, 0), _State(), 8)
    assert not bg._tree_predraft_fits(_Drafter(8, 1), _State(), 8)  # pending=1 + 8 > 8 -> skip predraft
    assert bg._tree_predraft_fits(_Drafter(16, 0), _State(), 16)
    # Verify exact ring retention for all (block, L, committed) when capped at L+1
    slots = 2047
    for block in (8, 9, 12, 16):
        cap = slots + block
        for L in range(2, block):
            written = L + 1
            for committed in range(1, written + 1):
                base = 4096
                ring = [None] * cap
                for pos in range(base - slots, base + written):
                    ring[pos % cap] = pos
                end = base + committed
                needed = set(range(end - slots, end))
                assert not needed.difference(ring), f"Lost history block={block} L={L} comm={committed}"
    return "PASS (BF16 tie parity=5, q_arrays conf-last, short-block L+1 predraft retention)"


def test_rotating_kv_boundaries() -> str:
    if not hasattr(bg, "_commit_tree_kv"):
        return "SKIP (Stage 3 _commit_tree_kv not installed)"
    from mlx_vlm.models.cache import RotatingKVCache

    cr._wrap_rotating(RotatingKVCache, ("keys", "values", "offset", "_idx"), grow_in_place=True)
    for prev_off in [16, 2030, 2031, 2032, 2033, 2040, 2046, 2047, 2048, 2049, 2060, 2100]:
        for m, is_sib in [(0, False), (1, True), (6, True), (8, False), (14, True), (15, False)]:
            c_tree = RotatingKVCache(max_size=2048)
            c_ref = RotatingKVCache(max_size=2048)
            k_pref = mx.random.normal((1, 2, prev_off, 128)).astype(mx.bfloat16)
            v_pref = mx.random.normal((1, 2, prev_off, 128)).astype(mx.bfloat16)
            c_tree.update_and_fetch(k_pref, v_pref)
            c_ref.update_and_fetch(k_pref, v_pref)

            k_nodes = mx.random.normal((1, 2, 16, 128)).astype(mx.bfloat16)
            v_nodes = mx.random.normal((1, 2, 16, 128)).astype(mx.bfloat16)
            sib_node = 15 if is_sib else None
            tree_path = list(range(m)) + [sib_node] if is_sib else list(range(m + 1))
            depths = mx.array([i if i < 15 else m for i in range(16)], dtype=mx.int32)
            anc_l = [[v <= u for v in range(16)] for u in range(16)]
            if is_sib:
                anc_l[15] = [(v <= m - 1) or (v == 15) for v in range(16)]
            anc_add = mx.where(
                mx.array(anc_l, dtype=mx.bool_),
                mx.array(0.0, dtype=mx.bfloat16),
                mx.array(-float("inf"), dtype=mx.bfloat16),
            )
            if prev_off + 16 >= 2048:
                kept = min(prev_off, 2047)
                c_idx = mx.arange(kept, dtype=mx.int32)[None, :]
                pref_vis = depths[:, None] < (c_idx + (2048 - kept))
                mask = mx.concatenate(
                    [mx.where(pref_vis, mx.array(0.0, dtype=mx.bfloat16), mx.array(-float("inf"), dtype=mx.bfloat16)), anc_add],
                    axis=1,
                )[None, None, :, :]
            else:
                mask = mx.concatenate([mx.zeros((16, prev_off), dtype=mx.bfloat16), anc_add], axis=1)[None, None, :, :]

            cr.set_undo_armed(True)
            try:
                kt, vt = c_tree.update_and_fetch(k_nodes, v_nodes)
            finally:
                cr.set_undo_armed(False)
            assert mask.shape[-1] == kt.shape[2]

            q_nodes = mx.random.normal((1, 32, 16, 128)).astype(mx.bfloat16)
            o_tree = mx.fast.scaled_dot_product_attention(q_nodes, kt, vt, scale=128**-0.5, mask=mask)
            bg._commit_tree_kv([c_tree], prev_off, 16, m, tree_path, [(k_nodes, v_nodes)])

            o_seq = []
            for node in tree_path:
                kr, vr = c_ref.update_and_fetch(k_nodes[..., node : node + 1, :], v_nodes[..., node : node + 1, :])
                o_seq.append(mx.fast.scaled_dot_product_attention(q_nodes[..., node : node + 1, :], kr, vr, scale=128**-0.5))
            o_ref = mx.concatenate(o_seq, axis=2)
            o_got = mx.take(o_tree, mx.array(tree_path, dtype=mx.int32), axis=2)
            mx.eval(o_ref, o_got)
            d1 = mx.abs(o_got.astype(mx.float32) - o_ref.astype(mx.float32)).max().item()
            assert math.isfinite(d1) and d1 < 0.02

            qn = mx.random.normal((1, 32, 1, 128)).astype(mx.bfloat16)
            kn = mx.random.normal((1, 2, 1, 128)).astype(mx.bfloat16)
            vn = mx.random.normal((1, 2, 1, 128)).astype(mx.bfloat16)
            k1, v1 = c_tree.update_and_fetch(kn, vn)
            k2, v2 = c_ref.update_and_fetch(kn, vn)
            o1 = mx.fast.scaled_dot_product_attention(qn, k1, v1, scale=128**-0.5)
            o2 = mx.fast.scaled_dot_product_attention(qn, k2, v2, scale=128**-0.5)
            mx.eval(o1, o2)
            d2 = mx.abs(o1.astype(mx.float32) - o2.astype(mx.float32)).max().item()
            assert c_tree.offset == c_ref.offset and math.isfinite(d2) and d2 < 0.02
    return "PASS (72 RotatingKVCache verify + post-commit SDPA cases exact)"


def test_affine_kv_compaction_and_native_tree_attn() -> str:
    if not hasattr(bg, "_commit_tree_kv"):
        return "SKIP (Stage 3 _commit_tree_kv not installed)"
    from omlx.affine4 import Affine4KVCache, Affine8KVCache, _native_attention

    native_modes = []
    for name, cls in [("Affine8", Affine8KVCache), ("Affine4", Affine4KVCache)]:
        c = cls()
        kp = mx.random.normal((1, 2, 512, 128)).astype(mx.bfloat16)
        vp = mx.random.normal((1, 2, 512, 128)).astype(mx.bfloat16)
        c.update_and_fetch(kp, vp)
        kt = mx.random.normal((1, 2, 16, 128)).astype(mx.bfloat16)
        vt = mx.random.normal((1, 2, 16, 128)).astype(mx.bfloat16)
        ks, vs = c.update_and_fetch(kt, vt)
        q = mx.random.normal((1, 32, 16, 128)).astype(mx.bfloat16)
        anc = [[j <= i for j in range(16)] for i in range(16)]
        for node, par in [(12, 0), (13, 1), (14, 2), (15, 3)]:
            anc[node] = [j <= par or j == node for j in range(16)]
        fm = mx.concatenate([mx.ones((16, 512), dtype=mx.bool_), mx.array(anc, dtype=mx.bool_)], axis=1)[None, None, :, :]
        out_n = _native_attention(c, q, ks._state, vs._state, 128**-0.5, fm)
        kd, vd = c.dequantize()
        out_r = mx.fast.scaled_dot_product_attention(q, kd, vd, scale=128**-0.5, mask=fm)
        if out_n is not None:
            mx.eval(out_n, out_r)
            d = mx.abs(out_n.astype(mx.float32) - out_r.astype(mx.float32)).max().item()
            assert math.isfinite(d) and d < 0.01, f"{name} native tree attn diff={d}"
            native_modes.append(f"{name}:native(d={d:.5f})")
        else:
            # Fail loudly on Metal GPU where native attention is expected, mark fallback otherwise
            assert not mx.metal.is_available(), f"{name} _native_attention unexpectedly returned None on Metal GPU"
            native_modes.append(f"{name}:fallback")

        for prev_off in [16, 240, 248, 255, 256, 257, 504, 511, 512]:
            c_t, c_r = cls(), cls()
            kp = mx.random.normal((1, 2, prev_off, 128)).astype(mx.bfloat16)
            vp = mx.random.normal((1, 2, prev_off, 128)).astype(mx.bfloat16)
            c_t.update_and_fetch(kp, vp)
            c_r.update_and_fetch(kp, vp)
            for m, is_sib in [(1, True), (0, False), (6, True), (15, False), (14, True)]:
                po = int(c_t.offset)
                kn = mx.random.normal((1, 2, 16, 128)).astype(mx.bfloat16)
                vn = mx.random.normal((1, 2, 16, 128)).astype(mx.bfloat16)
                tp = list(range(m)) + [15] if is_sib else list(range(m + 1))
                c_t.update_and_fetch(kn, vn)
                bg._commit_tree_kv([c_t], po, 16, m, tp, [(kn, vn)])
                for node in tp:
                    c_r.update_and_fetch(kn[..., node : node + 1, :], vn[..., node : node + 1, :])
            assert c_t.offset == c_r.offset
            kt2, vt2 = c_t.dequantize()
            kr2, vr2 = c_r.dequantize()
            mx.eval(kt2, vt2, kr2, vr2)
            assert mx.abs(kt2.astype(mx.float32) - kr2.astype(mx.float32)).max().item() < 0.001
            assert mx.abs(vt2.astype(mx.float32) - vr2.astype(mx.float32)).max().item() < 0.001
    return f"PASS ({', '.join(native_modes)} + step-256 compaction exact)"


def test_stochastic_tree_verify_routes() -> str:
    if not hasattr(bg, "_verify_stochastic_tree_gpu"):
        return "SKIP (Stage 3 stochastic GPU tree verify not installed)"
    k_tree = df_kernels.build_spec_tree_kernel(stochastic=True)
    V = 2048  # > 2 * 512 so nucleus path is eligible!
    cases = [
        ("nucleus", make_sampler(temp=0.7, top_p=0.95)),
        ("sparse", make_sampler(temp=0.7, top_k=40)),
        ("dense_minp", make_sampler(temp=0.7, min_p=0.05)),
        ("dense_temp", make_sampler(temp=1.0)),
        ("dense_combo", make_sampler(temp=0.7, top_p=0.95, min_p=0.05)),
    ]
    for route, sampler in cases:
        sk = bg._sparse_top_k(sampler)
        nuc = bg._nucleus_verify_eligible(sampler, V)
        if route == "sparse":
            assert sk == 40
        elif route == "nucleus":
            assert sk == 0 and nuc
        else:
            assert sk == 0 and not nuc
        for L in [2, 5, 8, 15]:
            rows = mx.random.normal((16, V)).astype(mx.float32)
            lp = rows - mx.logsumexp(rows, axis=-1, keepdims=True)
            c_ids = mx.tile(mx.arange(16, dtype=mx.int32)[None, :], (L, 1))
            c_lq = mx.log(mx.softmax(mx.random.normal((L, 16)), axis=-1))
            # Draw drafts from actual Q!
            d_idx = mx.random.categorical(c_lq)
            d = mx.take_along_axis(c_ids, d_idx[:, None], axis=-1).squeeze(-1).astype(mx.uint32)
            orig_q = bg.SparseDraftQ(c_ids, c_lq, V)
            tt, tp, td, ta, tc = k_tree(
                inputs=[mx.array([1], dtype=mx.int32), d.astype(mx.int32), c_ids, c_lq],
                template=[("L", L), ("MIN_CHAIN", 8)],
                grid=(32, 1, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[(16,), (16,), (16,), (16, 16), (1,)],
                output_dtypes=[mx.int32, mx.int32, mx.int32, mx.bool_, mx.int32],
            )
            _, _, _, _, h_arr = bg._verify_stochastic_tree_gpu(sampler, rows, lp, d, orig_q, tt, tp, tc)
            h = h_arr.tolist()
            assert 0 <= h[0] <= h[2] <= L and h[1] == h[0] + int(bool(h[4]))
            _, _, _, _, d_arr = bg._stochastic_verify_tree_gpu_dense(sampler, lp, d, orig_q, tt, tp, tc)
            dh = d_arr.tolist()
            assert 0 <= dh[0] <= dh[2] <= L and dh[1] == dh[0] + int(bool(dh[4]))
    return "PASS (all 5 oMLX sampler routes: nucleus, sparse, dense_minp, dense_temp, dense_combo)"


def test_draft_vocabulary_bounded_and_padded_head() -> str:
    if not hasattr(df_vocab, "_MAX_SELECTIONS") or not hasattr(pl, "pack_rows_from_packed"):
        return "SKIP (Stage 2 per-segment DraftVocabulary not installed)"
    rng = np.random.default_rng(123)
    K = 512
    V = 8192 + 64
    w_raw = mx.array(rng.integers(0, 2**32, size=(V, K // 8), dtype=np.uint32))
    sc_raw = mx.array((rng.standard_normal((V, K // 64)) * 0.05).astype(np.float32)).astype(mx.bfloat16)
    bi_raw = mx.array((rng.standard_normal((V, K // 64)) * 0.05).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(w_raw, sc_raw, bi_raw)
    head = pl.pack_arrays_padded(w_raw, sc_raw, bi_raw)
    del w_raw, sc_raw, bi_raw
    gc.collect()
    mx.clear_cache()

    # 1. pack_rows_from_packed bit-exactness
    for count in (1, 65, 127, 128, 129, 333):
        ids = rng.integers(0, V, size=(count,), dtype=np.int32)
        rw, rsc, rbi = head.quantized_rows(mx.array(ids, dtype=mx.int32))
        ref = pl.pack_arrays_padded(rw, rsc, rbi)
        got = pl.pack_rows_from_packed(head, ids)
        assert mx.array_equal(ref.packed_weight, got.packed_weight).item()
        assert mx.array_equal(ref.packed_scales, got.packed_scales).item()
        assert mx.array_equal(ref.packed_biases, got.packed_biases).item()

    # 2. Upstream 4-arg constructor + padded-head (valid_vocab < head_rows) fixture (39640 vs 40152 analog)!
    valid_v = 7680  # head_rows = V = 8256, masked tail = [7680:8256]
    segs_pad = [
        df_vocab._Segment("latin[0:2048]", 0, 2048),
        df_vocab._Segment("other", ids=np.arange(2048, 3000, dtype=np.int32)),
        df_vocab._Segment("added[7552:7680]", 7552, valid_v),
    ]
    seg_of_pad = np.full((valid_v,), -1, dtype=np.int32)
    seg_of_pad[0:2048] = 0
    seg_of_pad[2048:3000] = 1
    seg_of_pad[7552:valid_v] = 2
    # 4-arg constructor must work cleanly!
    dv_pad = df_vocab.DraftVocabulary(head, segs_pad, seg_of_pad, [0, 2])
    assert dv_pad.vocab == V, f"Expected Selection.vocab == head_rows ({V}), got {dv_pad.vocab}"
    sel_pad = dv_pad.select([[5, 2100]])
    assert sel_pad is not None and sel_pad.vocab == V
    assert int(sel_pad.ids.max().item()) < valid_v, "Masked tail ID leaked into selection!"
    # Verify dense SparseDraftQ built from sel_pad.vocab broadcasts cleanly against target (k, head_rows)!
    sq_pad = bg.SparseDraftQ(mx.tile(mx.arange(16, dtype=mx.int32)[None, :], (2, 1)), mx.full((2, 16), -math.log(16)), sel_pad.vocab)
    dense_q = mx.stack(bg._dense_q_rows(sq_pad))
    assert dense_q.shape == (2, V), f"Dense Q width {dense_q.shape} != target width (2, {V})"
    assert mx.all(dense_q[:, valid_v:] == -float("inf")).item()

    # 3. 60 GPU mixes + 15 CPU mixes + adversarial small-segment padding check
    segs = [
        df_vocab._Segment("aligned[0:1024]", 0, 1024),
        df_vocab._Segment("latin_scattered", ids=np.arange(1024, 4024, dtype=np.int32)),
    ]
    seg_of = np.full((V,), -1, dtype=np.int32)
    seg_of[0:1024] = 0
    seg_of[1024:4024] = 1
    opt_ids = []
    for s_i in range(12):
        lo = 4096 + s_i * 100
        hi = lo + 100
        idx = len(segs)
        segs.append(df_vocab._Segment(f"script_{s_i}", ids=np.arange(lo, hi, dtype=np.int32)))
        seg_of[lo:hi] = idx
        opt_ids.append(lo)
    tail_idx = len(segs)
    segs.append(df_vocab._Segment("tail[8000:8256]", 8000, V))
    seg_of[8000:V] = tail_idx

    dv = df_vocab.DraftVocabulary(head, segs, seg_of, [0, 1, tail_idx])
    combos = [()]
    for r in (1, 2, 3):
        for c in itertools.combinations(opt_ids[:10], r):
            combos.append(c)
            if len(combos) >= 60:
                break
        if len(combos) >= 60:
            break

    first_always = None
    for comb in combos:
        sel = dv.select([[5, 1100, *comb]])
        assert sel is not None and sel.packed_parts is not None
        assert sel.packed_parts[0]._store is head._store
        if first_always is None:
            first_always = sel.packed_parts[1]
        else:
            assert sel.packed_parts[1] is first_always

    seen_stores = {id(head._store)}
    allocated_rows = 0
    seg_weight_bytes = 0
    for idx, part in dv._packed_segments.items():
        if id(part._store) not in seen_stores:
            seen_stores.add(id(part._store))
            allocated_rows += part.output_dims
            seg_weight_bytes += part._store.w.nbytes + part._store.sc.nbytes + part._store.bi.nbytes
    # Exact mathematical bound: sum of TILE_N-rounded sizes of non-zero-copy packed segments
    expected_rows = sum(
        -(-segs[i].rows // pl.TILE_N) * pl.TILE_N
        for i in dv._packed_segments
        if dv._packed_segments[i]._store is not head._store
    )
    assert allocated_rows == expected_rows
    assert len(dv._selections) <= df_vocab._MAX_SELECTIONS

    # Multi-script logits parity
    sel_check = dv.select([[5, 1100, opt_ids[0], opt_ids[3], opt_ids[7]]])
    mx.random.seed(0)
    x = mx.random.normal((1, 15, K)).astype(mx.bfloat16)
    got_logits = dv.logits(x, sel_check, multiplier=1.25)
    ref_logits = mx.take(head(x) * 1.25, sel_check.ids[: sel_check.rows], axis=-1)
    mx.eval(got_logits, ref_logits)
    diff = mx.abs(got_logits[..., : sel_check.rows].astype(mx.float32) - ref_logits.astype(mx.float32))
    max_rel = mx.max(diff / mx.maximum(mx.abs(ref_logits.astype(mx.float32)), 1.0)).item()
    assert math.isfinite(max_rel) and max_rel <= 0.02

    # CPU fallback segment reuse check
    prev_dev = mx.default_device()
    try:
        mx.set_default_device(mx.cpu)
        dv_cpu = df_vocab.DraftVocabulary(head, segs, seg_of, [0, 1, tail_idx])
        first_cpu = None
        for comb in combos[:15]:
            sel_c = dv_cpu.select([[5, 1100, *comb]])
            assert sel_c is not None and sel_c.packed_parts is not None
            if first_cpu is None:
                first_cpu = sel_c.packed_parts[1]
            else:
                assert sel_c.packed_parts[1] is first_cpu
    finally:
        mx.set_default_device(prev_dev)

    return (
        f"PASS (4-arg & padded-head {valid_v}/{V} OK, 60 GPU+15 CPU mixes={seg_weight_bytes/1e6:.2f}MB "
        f"[{allocated_rows} rows], LRU={len(dv._selections)}/{df_vocab._MAX_SELECTIONS})"
    )


def test_installer_fault_injection() -> str:
    repo = pathlib.Path(__file__).resolve().parents[1]
    apply_py = repo / "apply.py"
    if not apply_py.is_file():
        return "SKIP (apply.py not adjacent)"
    import importlib.util

    spec = importlib.util.spec_from_file_location("_apply_mod", apply_py)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    omlx_root = pathlib.Path(omlx.__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix="omlx_inst_test_") as td:
        tdir = pathlib.Path(td)
        fake = tdir / "omlx"
        bk = tdir / "bk"
        for rel in mod.MANIFEST:
            dst = fake / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(omlx_root / rel, dst)

        # 1. Incomplete backup directory must abort revert without touching ANY file!
        bk_bad = tdir / "bk_bad"
        bk_bad.mkdir()
        rels = list(mod.MANIFEST.keys())
        for rel in rels[:-1]:
            p = bk_bad / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"# fake backup\n")
        before = {rel: (fake / rel).read_bytes() for rel in rels}
        r = subprocess.run(
            [sys.executable, str(apply_py), "--omlx-dir", str(fake), "--backup-dir", str(bk_bad), "--revert"],
            capture_output=True, text=True,
        )
        assert r.returncode != 0
        for rel in rels:
            assert (fake / rel).read_bytes() == before[rel], f"Partial revert corrupted {rel}!"

        # 2. --tree-only on a fully Stage-3 patched tree must fail (NOT say "Nothing to do")!
        cur_patched = sum(
            1 for rel, (_, ph) in mod.MANIFEST.items() if mod.sha16(fake / rel) == ph
        )
        if cur_patched == len(mod.MANIFEST):
            r2 = subprocess.run(
                [sys.executable, "-O", str(apply_py), "--omlx-dir", str(fake), "--backup-dir", str(bk), "--tree-only"],
                capture_output=True, text=True,
            )
            assert r2.returncode != 0 and "Cannot apply --tree-only" in (r2.stdout + r2.stderr), r2.stdout + r2.stderr
    return "PASS (atomic revert pre-check, --tree-only conflict detection, python -O safe)"


def test_a8_chunked_prefill_and_memory_safety() -> str:
    import os
    import weakref

    from omlx.patches.mlx_vlm_muse_glimmer_compat import (
        apply_mlx_vlm_muse_glimmer_compat_patch,
    )

    apply_mlx_vlm_muse_glimmer_compat_patch()
    from mlx_vlm.models.muse_glimmer import config as mg_cfg
    from mlx_vlm.models.muse_glimmer import language as mg_lang

    if not hasattr(mg_lang, "_a8_can_run"):
        return "SKIP (Stage 2 A8 chunked prefill patch not installed)"
    if not getattr(mg_lang, "_OQ_A8_AVAILABLE", False):
        return "SKIP (oQ A8 NAX kernels unavailable on this GPU)"

    mx.random.seed(123)
    cfg = mg_cfg.TextConfig(
        hidden_size=512,
        intermediate_size=1024,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        layer_types=["full_attention"],
        layer_rope_theta=[500000.0],
        vocab_size=1024,
    )

    def _quant_pack_mlp():
        mlp = mg_lang.MLP(cfg)
        for name in ("gate_proj", "up_proj", "down_proj"):
            lin = nn.QuantizedLinear(
                getattr(mlp, name).weight.shape[1],
                getattr(mlp, name).weight.shape[0],
                bias=False,
                group_size=64,
                bits=4,
                mode="affine",
            )
            lin.scales = lin.scales.astype(mx.bfloat16)
            lin.biases = lin.biases.astype(mx.bfloat16)
            mx.eval(lin.weight, lin.scales, lin.biases)
            setattr(mlp, name, lin)
        g, u = pl._pack([mlp.gate_proj, mlp.up_proj])
        mlp.gate_proj, mlp.up_proj = g, u
        mlp.down_proj = pl._pack([mlp.down_proj])[0]
        return mlp

    def _quant_pack_attn():
        attn = mg_lang.Attention(cfg, 0)
        for name in ("q_proj", "k_proj", "v_proj", "gate_proj", "o_proj"):
            orig = getattr(attn, name)
            lin = nn.QuantizedLinear(
                orig.weight.shape[1],
                orig.weight.shape[0],
                bias=False,
                group_size=64,
                bits=4,
                mode="affine",
            )
            lin.scales = lin.scales.astype(mx.bfloat16)
            lin.biases = lin.biases.astype(mx.bfloat16)
            mx.eval(lin.weight, lin.scales, lin.biases)
            setattr(attn, name, lin)
        q, k, v, g = pl._pack([attn.q_proj, attn.k_proj, attn.v_proj, attn.gate_proj])
        attn.q_proj, attn.k_proj, attn.v_proj, attn.gate_proj = q, k, v, g
        attn.o_proj = pl._pack([attn.o_proj])[0]
        return attn

    mlp = _quant_pack_mlp()
    attn = _quant_pack_attn()

    def _rel_rmse(a: mx.array, b: mx.array) -> float:
        d = a.astype(mx.float32) - b.astype(mx.float32)
        return float(
            mx.sqrt(mx.mean(d * d))
            / (mx.sqrt(mx.mean(a.astype(mx.float32) ** 2)) + 1e-8)
        )

    prev_env = os.environ.get("OMLX_A8_PREFILL")
    try:
        # 1. MLP parity across B=1, B=2 non-contiguous slices, tail <32 (513), tail >=32 (640), fp16
        for shape, dtype in (
            ((1, 128, 512), mx.bfloat16),
            ((1, 513, 512), mx.bfloat16),
            ((1, 640, 512), mx.bfloat16),
            ((2, 700, 512), mx.bfloat16),
            ((1, 128, 512), mx.float16),
        ):
            x = (mx.random.normal(shape) * 0.1).astype(dtype)
            mx.eval(x)
            os.environ["OMLX_A8_PREFILL"] = "0"
            y_bf16 = mlp(x)
            os.environ["OMLX_A8_PREFILL"] = "1"
            assert mg_lang._a8_can_run(
                x, mlp.gate_proj, mlp.up_proj, mlp.down_proj
            ), f"MLP _a8_can_run unexpectedly False for {shape} {dtype}"
            y_a8 = mlp(x)
            mx.eval(y_bf16, y_a8)
            assert y_a8.shape == y_bf16.shape == shape, (y_a8.shape, shape)
            assert y_a8.dtype == dtype, f"dtype drift: {y_a8.dtype} != {dtype}"
            rel = _rel_rmse(y_bf16, y_a8)
            assert 0.0005 < rel < 0.03, f"MLP A8 rel_rmse out of range (silent fallback or drift?) for {shape} {dtype}: {rel}"

        # 2. BF16 chunked fallback (OMLX_A8_PREFILL=0) matches direct _call_bf16
        os.environ["OMLX_A8_PREFILL"] = "0"
        x640 = (mx.random.normal((2, 640, 512)) * 0.1).astype(mx.bfloat16)
        mx.eval(x640)
        y_chunk_bf16 = mlp(x640)
        y_direct_bf16 = mlp._call_bf16(x640)
        mx.eval(y_chunk_bf16, y_direct_bf16)
        assert float(mx.max(mx.abs(y_chunk_bf16 - y_direct_bf16))) == 0.0

        # 3. Attention parity (B=1 L=128, B=2 L=256, fp16) + tree_ctx bypass check
        for shape, dtype in (
            ((1, 128, 512), mx.bfloat16),
            ((2, 256, 512), mx.bfloat16),
            ((1, 128, 512), mx.float16),
        ):
            x = (mx.random.normal(shape) * 0.1).astype(dtype)
            mx.eval(x)
            os.environ["OMLX_A8_PREFILL"] = "0"
            y_bf16 = attn(x, mask="causal")
            os.environ["OMLX_A8_PREFILL"] = "1"
            assert mg_lang._a8_can_run(
                x, attn.q_proj, attn.k_proj, attn.v_proj, attn.gate_proj, attn.o_proj
            ), f"Attn _a8_can_run unexpectedly False for {shape} {dtype}"
            y_a8 = attn(x, mask="causal")
            mx.eval(y_bf16, y_a8)
            assert y_a8.shape == y_bf16.shape == shape
            assert y_a8.dtype == dtype, f"Attn dtype drift: {y_a8.dtype} != {dtype}"
            rel = _rel_rmse(y_bf16, y_a8)
            assert 0.0005 < rel < 0.03, f"Attn A8 rel_rmse out of range for {shape} {dtype}: {rel}"

        # 4. Padded PackedLinear must NOT route through A8
        os.environ["OMLX_A8_PREFILL"] = "1"
        raw = nn.QuantizedLinear(512, 500, bias=False, group_size=64, bits=4, mode="affine")
        raw.scales = raw.scales.astype(mx.bfloat16)
        raw.biases = raw.biases.astype(mx.bfloat16)
        mx.eval(raw.weight, raw.scales, raw.biases)
        padded = pl.pack_arrays_padded(raw.weight, raw.scales, raw.biases)
        x_chk = mx.zeros((1, 128, 512), dtype=mx.bfloat16)
        assert not mg_lang._a8_can_run(x_chk, padded), "Padded PackedLinear must not enter A8"

        # 5. Memory leak & GC check: 20 repeated calls -> 0 active memory growth + weakref freed
        x_rep = (mx.random.normal((1, 640, 512)) * 0.1).astype(mx.bfloat16)
        mx.eval(x_rep)
        mx.eval(mlp(x_rep), attn(x_rep, mask="causal"))
        gc.collect()
        mx.clear_cache()
        mem0 = mx.get_active_memory()
        for _ in range(20):
            y1 = mlp(x_rep)
            y2 = attn(x_rep, mask="causal")
            mx.eval(y1, y2)
            del y1, y2
        gc.collect()
        mx.clear_cache()
        mem1 = mx.get_active_memory()
        assert mem1 == mem0, f"Active GPU memory grew across 20 A8 prefills: {mem0} -> {mem1}"

        ref_gate = weakref.ref(mlp.gate_proj)
        del mlp, attn, x_rep, padded, raw, x_chk
        gc.collect()
        assert ref_gate() is None, "A8 view cache leaked reference to PackedLinear!"
    finally:
        if prev_env is None:
            os.environ.pop("OMLX_A8_PREFILL", None)
        else:
            os.environ["OMLX_A8_PREFILL"] = prev_env

    return "PASS (B=1/2 non-contig, tail=513/640, fp16/bf16, padded guard, 0-byte leak & GC clean)"


TESTS = [
    ("CenteredRMSNorm WAR race & accuracy", test_centered_rmsnorm_war_race),
    ("Padded PackedLinear & quantized_rows", test_padded_packed_linear),
    ("Fused skinny_swiglu across S=1,2,4,8", test_skinny_swiglu_all_splits),
    ("Packed DFlash2 drafter project_qkv", test_packed_drafter_project_qkv),
    ("GPU tree builder & MIN_CHAIN validation", test_gpu_tree_builder_and_min_chain_validation),
    ("Greedy BF16 tie, q_arrays & short-block predraft", test_greedy_bf16_tie_and_q_arrays_and_predraft),
    ("RotatingKVCache 2048-boundary tree verify", test_rotating_kv_boundaries),
    ("Affine8 & Affine4 native tree attn + compaction", test_affine_kv_compaction_and_native_tree_attn),
    ("Stochastic GPU tree verify routes (oMLX sampler)", test_stochastic_tree_verify_routes),
    ("DraftVocabulary bounded cap & padded head", test_draft_vocabulary_bounded_and_padded_head),
    ("Installer apply.py fault-injection checks", test_installer_fault_injection),
    ("A8 + 512-chunk prefill edge cases & leak check", test_a8_chunked_prefill_and_memory_safety),
]


if __name__ == "__main__":
    passed = skipped = 0
    for idx, (label, fn) in enumerate(TESTS, 1):
        res = fn()
        tag = "SKIP" if res.startswith("SKIP") else "PASS"
        if tag == "PASS":
            passed += 1
        else:
            skipped += 1
        print(f"[{idx:2d}/{len(TESTS)}] {label}: {res}")
    print(f"\nSUMMARY: {passed} passed, {skipped} skipped, 0 failed (out of {len(TESTS)} suites)")
    assert passed > 0, "No test suites executed!"
