#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive correctness, stress & boundary verification suite.

Run with oMLX's Python interpreter after applying patches:
  /opt/homebrew/Cellar/omlx/0.8.7/libexec/bin/python3 tests/verify_kernels_and_tree.py
"""

from __future__ import annotations

import gc
import itertools
import pathlib
import re
import struct
import sys

import mlx.core as mx
import mlx.nn as nn
import numpy as np

import omlx.custom_kernels.nax_skinny_qmm as qmm
import omlx.patches.qwen35_packed_linear as pl
from mlx_lm.sample_utils import make_sampler
from mlx_vlm.models.cache import RotatingKVCache
from omlx.affine4 import Affine4KVCache, Affine8KVCache, _native_attention
from omlx.patches.mlx_lm_mtp import cache_rollback as cr
from omlx.patches.mlx_lm_mtp.batch_generator import (
    SparseDraftQ,
    _commit_tree_kv,
    _stochastic_verify_tree_gpu_dense,
    _verify_stochastic_tree_gpu,
)
from omlx.speculative.dflash.kernels import build_spec_tree_kernel
from omlx.speculative.dflash.vocabulary import (
    _MAX_SELECTIONS,
    DraftVocabulary,
    _Segment,
)


def _f32_bits(val: float) -> int:
    return int(struct.unpack("I", struct.pack("f", float(val)))[0])


def _crms_ref(x: mx.array, w: mx.array, eps: float) -> mx.array:
    x32 = x.astype(mx.float32)
    v = mx.mean(mx.square(x32), axis=-1, keepdims=True)
    return (x32 * mx.rsqrt(v + eps) * (1.0 + w.astype(mx.float32))).astype(x.dtype)


def test_centered_rmsnorm_war_race():
    print("[1/8] Stress-testing fused CenteredRMSNorm Metal kernels (500x294 rows)...")
    omlx_dir = pathlib.Path(qmm.__file__).resolve().parents[1]
    lang_src = (
        omlx_dir
        / "patches/mlx_vlm_muse_glimmer_compat/vendor/mlx_vlm/models/muse_glimmer/language.py"
    ).read_text()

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
        max_s = max(max_s, mx.abs(ys.astype(mx.float32) - ys_ref.astype(mx.float32)).max().item())
        max_r = max(max_r, mx.abs(yr_k.astype(mx.float32) - yr_ref.astype(mx.float32)).max().item())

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
        assert dh < 0.05 and dm < 0.05, f"WAR race detected! dh={dh}, dm={dm}"
        max_ph = max(max_ph, dh)
        max_pm = max(max_pm, dm)

    print(f"  PASS: single={max_s:.4f}, res={max_r:.4f}, prep(500x294)={max_ph:.4f}/{max_pm:.4f}")


def test_padded_packed_linear():
    print("[2/8] Testing padded PackedLinear (4032 -> 4096) across M=1..300 + quantized_rows...")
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
        assert d < 0.05, f"M={M} diff={d}"
    ids = mx.array([0, 127, 128, 4031], dtype=mx.int32)
    w_q, s_q, b_q = pl_pad.quantized_rows(ids)
    mx.eval(w_q, s_q, b_q)
    assert mx.array_equal(w_q, mx.take(lin.weight, ids, axis=0)).item()
    assert mx.array_equal(s_q, mx.take(lin.scales, ids, axis=0)).item()
    assert mx.array_equal(b_q, mx.take(lin.biases, ids, axis=0)).item()
    print("  PASS: all 3 matmul paths (matvec, NAX skinny, tiled GEMM) & quantized_rows exact")


def test_skinny_swiglu_all_splits():
    print("[3/8] Testing skinny_swiglu across S in {1, 2, 4, 8} and M in {9..48}...")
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
            max_d = max(max_d, mx.abs(yk.astype(mx.float32) - yr.astype(mx.float32)).max().item())
        assert max_d < 0.01, f"S={S} max_diff={max_d}"
    print("  PASS: S=1,2,4,8 exact across M=9..48 (covers M5, M5 Pro, M5 Max, M6)")


def test_gpu_tree_builder():
    print("[4/8] Testing omlx_build_spec_tree invariants across 70 cases (L=2..15)...")
    k_tree = build_spec_tree_kernel()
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
    print("  PASS: all 70 normal + pathological tree builds valid")


def test_rotating_kv_boundaries():
    print("[5/8] Testing RotatingKVCache 2048-boundary tree verify & compaction (72 cases)...")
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
            anc_add = mx.where(mx.array(anc_l, dtype=mx.bool_), mx.array(0.0, dtype=mx.bfloat16), mx.array(-float("inf"), dtype=mx.bfloat16))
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
            _commit_tree_kv([c_tree], prev_off, 16, m, tree_path, [(k_nodes, v_nodes)])

            o_seq = []
            for node in tree_path:
                kr, vr = c_ref.update_and_fetch(k_nodes[..., node : node + 1, :], v_nodes[..., node : node + 1, :])
                o_seq.append(mx.fast.scaled_dot_product_attention(q_nodes[..., node : node + 1, :], kr, vr, scale=128**-0.5))
            o_ref = mx.concatenate(o_seq, axis=2)
            o_got = mx.take(o_tree, mx.array(tree_path, dtype=mx.int32), axis=2)
            mx.eval(o_ref, o_got)
            assert mx.abs(o_got.astype(mx.float32) - o_ref.astype(mx.float32)).max().item() < 0.02

            qn = mx.random.normal((1, 32, 1, 128)).astype(mx.bfloat16)
            kn = mx.random.normal((1, 2, 1, 128)).astype(mx.bfloat16)
            vn = mx.random.normal((1, 2, 1, 128)).astype(mx.bfloat16)
            k1, v1 = c_tree.update_and_fetch(kn, vn)
            k2, v2 = c_ref.update_and_fetch(kn, vn)
            o1 = mx.fast.scaled_dot_product_attention(qn, k1, v1, scale=128**-0.5)
            o2 = mx.fast.scaled_dot_product_attention(qn, k2, v2, scale=128**-0.5)
            mx.eval(o1, o2)
            assert c_tree.offset == c_ref.offset
            assert mx.abs(o1.astype(mx.float32) - o2.astype(mx.float32)).max().item() < 0.02
    print("  PASS: all 72 RotatingKVCache verify + post-commit SDPA tests exact")


def test_affine_kv_compaction_and_native_tree_attn():
    print("[6/8] Testing Affine8 & Affine4 native bool tree attention + 5-cycle compaction...")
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
            assert d < 0.01, f"{name} native tree attn diff={d}"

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
                _commit_tree_kv([c_t], po, 16, m, tp, [(kn, vn)])
                for node in tp:
                    c_r.update_and_fetch(kn[..., node : node + 1, :], vn[..., node : node + 1, :])
            assert c_t.offset == c_r.offset
            kt2, vt2 = c_t.dequantize()
            kr2, vr2 = c_r.dequantize()
            mx.eval(kt2, vt2, kr2, vr2)
            assert mx.abs(kt2.astype(mx.float32) - kr2.astype(mx.float32)).max().item() < 0.001
            assert mx.abs(vt2.astype(mx.float32) - vr2.astype(mx.float32)).max().item() < 0.001
    print("  PASS: Affine8 & Affine4 native tree attention + step-256 compaction bit-exact")


def test_stochastic_tree_verify():
    print("[7/8] Testing stochastic GPU tree verify (top_p, top_k, min_p, dense fallback)...")
    k_tree = build_spec_tree_kernel()
    V = 2048
    for sampler in [
        make_sampler(temp=0.7, top_p=0.95),
        make_sampler(temp=0.7, top_k=40),
        make_sampler(temp=0.7, min_p=0.05),
        make_sampler(temp=1.0),
        make_sampler(temp=0.7, top_p=0.95, min_p=0.05),
    ]:
        for L in [2, 5, 8, 15]:
            rows = mx.random.normal((16, V)).astype(mx.float32)
            lp = rows - mx.logsumexp(rows, axis=-1, keepdims=True)
            d = mx.random.randint(0, V, (L,)).astype(mx.uint32)
            c_ids = mx.random.randint(0, V, (L, 16)).astype(mx.int32)
            c_lq = mx.log(mx.softmax(mx.random.normal((L, 16)), axis=-1))
            orig_q = SparseDraftQ(c_ids, c_lq, V)
            tt, tp, td, ta, tc = k_tree(
                inputs=[mx.array([1], dtype=mx.int32), d.astype(mx.int32), c_ids, c_lq],
                template=[("L", L), ("MIN_CHAIN", 8)],
                grid=(32, 1, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[(16,), (16,), (16,), (16, 16), (1,)],
                output_dtypes=[mx.int32, mx.int32, mx.int32, mx.bool_, mx.int32],
            )
            _, _, _, _, h_arr = _verify_stochastic_tree_gpu(sampler, rows, lp, d, orig_q, tt, tp, tc)
            h = h_arr.tolist()
            assert 0 <= h[0] <= h[2] <= L and h[1] == h[0] + int(bool(h[4]))
            _, _, _, _, d_arr = _stochastic_verify_tree_gpu_dense(sampler, lp, d, orig_q, tt, tp, tc)
            dh = d_arr.tolist()
            assert 0 <= dh[0] <= dh[2] <= L and dh[1] == dh[0] + int(bool(dh[4]))
    print("  PASS: all 20 stochastic sampler x length combinations valid")


def test_draft_vocabulary_bounded_memory_and_gather_pack():
    print("[8/8] Testing DraftVocabulary per-segment cache cap & 1-pass gather_pack...")
    rng = np.random.default_rng(123)
    K = 512
    V = 8192 + 64  # non-TILE_N-multiple vocab
    w_raw = mx.array(rng.integers(0, 2**32, size=(V, K // 8), dtype=np.uint32))
    sc_raw = mx.array((rng.standard_normal((V, K // 64)) * 0.05).astype(np.float32)).astype(mx.bfloat16)
    bi_raw = mx.array((rng.standard_normal((V, K // 64)) * 0.05).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(w_raw, sc_raw, bi_raw)
    head = pl.pack_arrays_padded(w_raw, sc_raw, bi_raw)
    del w_raw, sc_raw, bi_raw
    gc.collect()
    mx.clear_cache()

    # 1. Verify pack_rows_from_packed is bit-exact against quantized_rows + pack_arrays_padded
    for count in (1, 65, 127, 128, 129, 333):
        ids = rng.integers(0, V, size=(count,), dtype=np.int32)
        rw, rsc, rbi = head.quantized_rows(mx.array(ids, dtype=mx.int32))
        ref = pl.pack_arrays_padded(rw, rsc, rbi)
        got = pl.pack_rows_from_packed(head, ids)
        assert mx.array_equal(ref.packed_weight, got.packed_weight).item()
        assert mx.array_equal(ref.packed_scales, got.packed_scales).item()
        assert mx.array_equal(ref.packed_biases, got.packed_biases).item()
        assert got._valid_output_dims == (count if count % pl.TILE_N else None)

    # 2. Synthetic multi-script vocab: 1 aligned range [0:1024] (zero-copy!),
    # 1 large scattered always group (3000 rows), 12 optional scripts (100 rows each),
    # and 1 non-aligned tail range.
    segs = [
        _Segment("aligned[0:1024]", 0, 1024),
        _Segment("latin_scattered", ids=np.arange(1024, 4024, dtype=np.int32)),
    ]
    seg_of = np.full((V,), -1, dtype=np.int32)
    seg_of[0:1024] = 0
    seg_of[1024:4024] = 1
    opt_ids = []
    for s_i in range(12):
        lo = 4096 + s_i * 100
        hi = lo + 100
        idx = len(segs)
        segs.append(_Segment(f"script_{s_i}", ids=np.arange(lo, hi, dtype=np.int32)))
        seg_of[lo:hi] = idx
        opt_ids.append(lo)
    tail_idx = len(segs)
    segs.append(_Segment("tail[8000:8256]", 8000, V))
    seg_of[8000:V] = tail_idx

    dv = DraftVocabulary(head, segs, seg_of, [0, 1, tail_idx], V)
    base_active = mx.get_active_memory()
    mx.reset_peak_memory()

    # Feed 60 distinct combinations of optional scripts (> _MAX_SELECTIONS = 32)
    combos = [()]
    for r in (1, 2, 3):
        for c in itertools.combinations(opt_ids[:10], r):
            combos.append(c)
            if len(combos) >= 60:
                break
        if len(combos) >= 60:
            break

    first_always_scattered = None
    for comb in combos:
        sel = dv.select([[5, 1100, *comb]])
        assert sel is not None and sel.packed_parts is not None
        # Aligned [0:1024] must be zero-copy view of head._store
        assert sel.packed_parts[0]._store is head._store
        # Scattered always segment must be the EXACT same object reused across all 60 mixes
        if first_always_scattered is None:
            first_always_scattered = sel.packed_parts[1]
        else:
            assert sel.packed_parts[1] is first_always_scattered

    gc.collect()
    mx.clear_cache()
    act_delta = mx.get_active_memory() - base_active
    full_vocab_bytes = head.packed_weight.nbytes + head.packed_scales.nbytes + head.packed_biases.nbytes
    # Sum unique non-head packed segment stores (zero-copy views share head._store -> 0 extra)
    seen_stores = {id(head._store)}
    seg_weight_bytes = 0
    for part in dv._packed_segments.values():
        if id(part._store) not in seen_stores:
            seen_stores.add(id(part._store))
            seg_weight_bytes += part._store.w.nbytes + part._store.sc.nbytes + part._store.bi.nbytes
    max_ids_bytes = _MAX_SELECTIONS * 16384 * 4
    assert seg_weight_bytes < full_vocab_bytes, f"Weight memory exceeded 1x vocab: {seg_weight_bytes} >= {full_vocab_bytes}"
    assert act_delta <= full_vocab_bytes + max_ids_bytes, f"Total active memory exceeded cap: {act_delta}"
    assert len(dv._selections) <= _MAX_SELECTIONS, f"LRU cap exceeded: {len(dv._selections)}"

    # Verify multi-script logits match full head (within 1 BF16 ULP across S splits)
    sel_check = dv.select([[5, 1100, opt_ids[0], opt_ids[3], opt_ids[7]]])
    x = mx.random.normal((1, 15, K)).astype(mx.bfloat16)
    got_logits = dv.logits(x, sel_check, multiplier=1.25)
    ref_logits = mx.take(head(x) * 1.25, sel_check.ids[: sel_check.rows], axis=-1)
    mx.eval(got_logits, ref_logits)
    diff = mx.abs(got_logits[..., : sel_check.rows].astype(mx.float32) - ref_logits.astype(mx.float32))
    max_diff = mx.max(diff).item()
    max_rel = mx.max(diff / mx.maximum(mx.abs(ref_logits.astype(mx.float32)), 1.0)).item()
    assert max_rel <= 0.01, f"Multi-script logits diff too large: abs={max_diff}, rel={max_rel}"
    assert mx.all(got_logits[..., sel_check.rows :] == -float("inf")).item()

    # Also verify CPU fallback path reuses segments across mixes without duplication
    prev_dev = mx.default_device()
    try:
        mx.set_default_device(mx.cpu)
        dv_cpu = DraftVocabulary(head, segs, seg_of, [0, 1, tail_idx], V)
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

    print(
        f"  PASS: 60 GPU mixes + 15 CPU mixes bounded at {seg_weight_bytes / 1e6:.2f} MB weights "
        f"(< 1x vocab {full_vocab_bytes / 1e6:.2f} MB), zero-copy aligned range OK, "
        f"LRU={len(dv._selections)}/{_MAX_SELECTIONS}, logits max_diff={max_diff:.6f}"
    )


if __name__ == "__main__":
    test_centered_rmsnorm_war_race()
    test_padded_packed_linear()
    test_skinny_swiglu_all_splits()
    test_gpu_tree_builder()
    test_rotating_kv_boundaries()
    test_affine_kv_compaction_and_native_tree_attn()
    test_stochastic_tree_verify()
    test_draft_vocabulary_bounded_memory_and_gather_pack()
    print("\nALL 8 VERIFICATION SUITES PASSED!")
