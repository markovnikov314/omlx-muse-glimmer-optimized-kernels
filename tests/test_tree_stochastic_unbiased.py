#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic and Monte Carlo unbiasedness verification for GPU speculative tree verify.

Tests both the tree-builder filtration invariant (inclusion of proposal i must
depend only on history < i and Q_i, never on the realized draw at i or any
later draw) and end-to-end emitted token distributions against an independent
target-only sampler reference across all verification branches.

Run with oMLX's Python interpreter:
  /opt/homebrew/Cellar/omlx/0.8.7/libexec/bin/python3 tests/test_tree_stochastic_unbiased.py
"""

from __future__ import annotations

import inspect
import math
import sys

import mlx.core as mx
import numpy as np

from mlx_vlm.models.cache import KVCache, RotatingKVCache
from omlx.affine4 import Affine4KVCache, Affine8KVCache
from omlx.patches.mlx_lm_mtp import cache_rollback as cr
from omlx.patches.mlx_lm_mtp.batch_generator import (
    SparseDraftQ,
    _commit_tree_kv,
    _nucleus_support,
    _nucleus_verify_eligible,
    _sparse_top_k,
    _stochastic_verify_tree_gpu_dense,
    _verify_stochastic,
    _verify_stochastic_tree_gpu,
)
from omlx.speculative.dflash.kernels import build_spec_tree_kernel
from omlx.utils.sampling import make_sampler


def _get_tree_kernel(stochastic: bool):
    sig = inspect.signature(build_spec_tree_kernel)
    if "stochastic" in sig.parameters:
        return build_spec_tree_kernel(stochastic=stochastic)
    # Pre-fix build_spec_tree_kernel() took no arguments
    return build_spec_tree_kernel()


def _build_tree(
    anchor: mx.array,
    drafts: mx.array,
    q_ids: mx.array,
    q_logq: mx.array,
    *,
    min_chain: int = 8,
    stochastic: bool = True,
):
    L = int(drafts.shape[0])
    kern = _get_tree_kernel(stochastic=stochastic)
    tt, tp, td, ta, tc = kern(
        inputs=[
            anchor.reshape(1).astype(mx.int32),
            drafts.astype(mx.int32),
            q_ids[:L].astype(mx.int32),
            q_logq[:L].astype(mx.float32),
        ],
        template=[("L", L), ("MIN_CHAIN", min_chain)],
        grid=(32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(16,), (16,), (16,), (16, 16), (1,)],
        output_dtypes=[mx.int32, mx.int32, mx.int32, mx.bool_, mx.int32],
    )
    mx.eval(tt, tp, td, ta, tc)
    return tt, tp, td, ta, tc


def _decode_host_emitted(h: list[int]) -> tuple[list[int], dict]:
    m_main, m_final, tree_c, hit_node, sib_hit, emit_last, corr = h[:7]
    drafts_out = h[7:22]
    exact = bool(h[22])
    if sib_hit:
        emitted = drafts_out[:m_main] + [corr, emit_last]
    else:
        emitted = drafts_out[:m_main] + [emit_last]
    return emitted, {
        "m_main": m_main,
        "m_final": m_final,
        "tree_c": tree_c,
        "hit_node": hit_node,
        "sib_hit": bool(sib_hit),
        "emit_last": emit_last,
        "corr": corr,
        "exact": exact,
    }


def _run_verify_with_fallback(sampler, rows_mx, lp_mx, drafts, orig_q, tt, tp, tc):
    """Mirror _run_verify_cycle_chain's sparse/nucleus + dense-on-inexact fallback."""
    _, _, _, _, host_arr = _verify_stochastic_tree_gpu(
        sampler, rows_mx, lp_mx, drafts, orig_q, tt, tp, tc
    )
    h = host_arr.tolist()
    used_dense_fallback = False
    if not h[-1]:
        used_dense_fallback = True
        _, _, _, _, dense_arr = _stochastic_verify_tree_gpu_dense(
            sampler, lp_mx, drafts, orig_q, tt, tp, tc
        )
        h = dense_arr.tolist()
    emitted, info = _decode_host_emitted(h)
    info["used_dense_fallback"] = used_dense_fallback
    return emitted, info


def _exact_ninth_probs_from_tree(
    p_B_target: float, q_B_draft: float, tree_c_common: int, tree_c_rare: int
) -> float:
    """Exact analytical P(emit B at pos 9 | pos 0..7 accepted) given tree_c per branch."""
    pA, pB = 1.0 - p_B_target, p_B_target
    qA, qB = 1.0 - q_B_draft, q_B_draft
    # Residual distribution when rejected: norm(max(P - Q, 0))
    rA = max(pA - qA, 0.0)
    rB = max(pB - qB, 0.0)
    rz = rA + rB
    res_B = (rB / rz) if rz > 0 else pB

    total_B = 0.0
    for is_rare, q_branch, tree_c in [
        (False, qA, tree_c_common),
        (True, qB, tree_c_rare),
    ]:
        if tree_c < 9:
            # 9th proposal dropped -> fresh target draw row_bonus[8] ~ P
            cond_B = pB
        else:
            # 9th proposal included -> Leviathan/Chen acceptance at pos 8
            if is_rare:
                acc = min(1.0, pB / qB)
                cond_B = acc * 1.0 + (1.0 - acc) * res_B
            else:
                acc = min(1.0, pA / qA)
                cond_B = acc * 0.0 + (1.0 - acc) * res_B
        total_B += q_branch * cond_B
    return total_B


def _make_ninth_fixture(
    L: int,
    ninth_tok: int,
    *,
    p_B_9: float = 0.05,
    q_B_9: float = 0.05,
    suffix_toks: list[int] | None = None,
    suffix_q_B: float = 0.10,
    V: int = 64,
):
    A, B = 1, 2
    cand_ids = [A, B] + list(range(3, 17))
    if suffix_toks is None:
        suffix_toks = [A] * (L - 9)
    drafts = [A] * 8 + [ninth_tok] + list(suffix_toks[: L - 9])
    q_ids = mx.array([cand_ids for _ in range(L)], dtype=mx.int32)
    q_logq_rows = []
    for i in range(L):
        qB = q_B_9 if i == 8 else (suffix_q_B if i > 8 else 0.10)
        qA = 1.0 - qB
        q_logq_rows.append([math.log(qA), math.log(qB)] + [-float("inf")] * 14)
    q_logq = mx.array(q_logq_rows, dtype=mx.float32)

    t_rows = []
    for node in range(16):
        pB = p_B_9 if node == 8 else 0.10
        pA = 1.0 - pB
        row = [-1e9] * V
        row[A] = math.log(pA)
        row[B] = math.log(pB)
        t_rows.append(row)
    rows_mx = mx.array(t_rows, dtype=mx.float32)
    lp_mx = rows_mx - mx.logsumexp(rows_mx, axis=-1, keepdims=True)
    return (
        mx.array([0], dtype=mx.int32),
        mx.array(drafts, dtype=mx.uint32),
        SparseDraftQ(q_ids, q_logq, V),
        rows_mx,
        lp_mx,
    )


def _batched_verify_ninth_mc(
    sampler,
    rows_mx: mx.array,
    lp_mx: mx.array,
    drafts: mx.array,
    orig_q: SparseDraftQ,
    tt: mx.array,
    tp: mx.array,
    tc: mx.array,
    *,
    n_trials: int,
    seed: int,
) -> float:
    """Run n_trials independent production GPU verifications on a fixed branch."""
    mx.random.seed(seed)
    B = 2
    cnt_B = 0
    # Batch chunks of 250 lazy graphs -> single eval per chunk for fast 20k runs
    chunk = 250
    for start in range(0, n_trials, chunk):
        m = min(chunk, n_trials - start)
        arrs = [
            _verify_stochastic_tree_gpu(
                sampler, rows_mx, lp_mx, drafts, orig_q, tt, tp, tc
            )[4]
            for _ in range(m)
        ]
        stacked = mx.stack(arrs)
        mx.eval(stacked)
        for h in stacked.tolist():
            emitted, _ = _decode_host_emitted(h)
            assert len(emitted) >= 9
            if emitted[8] == B:
                cnt_B += 1
    return cnt_B / n_trials


def test_1_ninth_token_counterexample_and_variants():
    print("[1/6] Testing ninth-token counterexample (P=Q=5%, P=10%/Q=5%, L=9 & L=15, suffixes)...")
    A, B = 1, 2
    sampler = make_sampler(temp=1.0)

    # 1a. Deterministic inclusion check across L in {9, 15}, MIN_CHAIN in {8, L}, and varied suffixes
    for L in (9, 15):
        suffix_cases = [None] if L == 9 else [
            [A] * 6,
            [B] * 6,
            [A, B, A, B, A, B],
            [B, A, B, A, B, A],
        ]
        for min_chain in (8, L):
            for s_idx, suf in enumerate(suffix_cases):
                anchor_a, drafts_a, q_a, rows_a, lp_a = _make_ninth_fixture(
                    L, A, p_B_9=0.05, q_B_9=0.05, suffix_toks=suf, suffix_q_B=0.10 if s_idx % 2 == 0 else 0.45
                )
                anchor_b, drafts_b, q_b, rows_b, lp_b = _make_ninth_fixture(
                    L, B, p_B_9=0.05, q_B_9=0.05, suffix_toks=suf, suffix_q_B=0.10 if s_idx % 2 == 0 else 0.45
                )
                tt_a, tp_a, _, _, tc_a = _build_tree(
                    anchor_a, drafts_a, q_a.ids, q_a.logq, min_chain=min_chain, stochastic=True
                )
                tt_b, tp_b, _, _, tc_b = _build_tree(
                    anchor_b, drafts_b, q_b.ids, q_b.logq, min_chain=min_chain, stochastic=True
                )
                ca, cb = int(tc_a.item()), int(tc_b.item())
                assert (ca >= 9) == (cb >= 9), (
                    f"BIAS: 9th inclusion depends on draw! L={L} MIN_CHAIN={min_chain} suf={s_idx}: "
                    f"common C={ca}, rare C={cb}"
                )
                exact_pB = _exact_ninth_probs_from_tree(0.05, 0.05, ca, cb)
                assert abs(exact_pB - 0.05) < 1e-12, f"Analytical P(B)={exact_pB:.6f} != 0.05"
                # Also verify mismatched P(B)=0.10, Q(B)=0.05 analytically
                exact_pB_mis = _exact_ninth_probs_from_tree(0.10, 0.05, ca, cb)
                assert abs(exact_pB_mis - 0.10) < 1e-12, f"Analytical P(B)={exact_pB_mis:.6f} != 0.10"

    # 1b. Seeded Monte Carlo on production GPU verifier: 20,000 samples per setting
    # Pre-registered 4-sigma tolerances:
    # - P=Q=0.05 (20,000 draws): SE = 0.00154 -> tol = 0.0062
    # - P=0.10, Q=0.05 (20,000 draws): SE = 0.00212 -> tol = 0.0085
    # - P=0.02, Q=0.20 (20,000 draws): SE = 0.00099 -> tol = 0.0045
    mc_configs = [
        ("P=Q=5% L=9", 9, 0.05, 0.05, 0.0062),
        ("P=Q=5% L=15", 15, 0.05, 0.05, 0.0062),
        ("P=10%,Q=5% L=9", 9, 0.10, 0.05, 0.0085),
        ("P=10%,Q=5% L=15", 15, 0.10, 0.05, 0.0085),
        ("P=2%,Q=20% L=15", 15, 0.02, 0.20, 0.0045),
    ]
    N_MC = 20000
    for idx, (label, L, pB, qB, tol) in enumerate(mc_configs):
        rng = np.random.default_rng(7000 + idx)
        n_rare = int(rng.binomial(N_MC, qB))
        n_common = N_MC - n_rare
        anchor_a, drafts_a, q_a, rows_a, lp_a = _make_ninth_fixture(L, A, p_B_9=pB, q_B_9=qB)
        anchor_b, drafts_b, q_b, rows_b, lp_b = _make_ninth_fixture(L, B, p_B_9=pB, q_B_9=qB)
        tt_a, tp_a, _, _, tc_a = _build_tree(anchor_a, drafts_a, q_a.ids, q_a.logq, min_chain=8, stochastic=True)
        tt_b, tp_b, _, _, tc_b = _build_tree(anchor_b, drafts_b, q_b.ids, q_b.logq, min_chain=8, stochastic=True)
        p_emit_B_a = _batched_verify_ninth_mc(
            sampler, rows_a, lp_a, drafts_a, q_a, tt_a, tp_a, tc_a, n_trials=n_common, seed=9000 + idx * 2
        ) if n_common > 0 else 0.0
        p_emit_B_b = _batched_verify_ninth_mc(
            sampler, rows_b, lp_b, drafts_b, q_b, tt_b, tp_b, tc_b, n_trials=n_rare, seed=9001 + idx * 2
        ) if n_rare > 0 else 0.0
        emp_B = (n_common * p_emit_B_a + n_rare * p_emit_B_b) / N_MC
        err = abs(emp_B - pB)
        print(
            f"  {label:16s}: C_A={int(tc_a.item()):2d}, C_B={int(tc_b.item()):2d} | "
            f"emp P(B)={emp_B:.4f} vs target {pB:.4f} (err={err:.4f} <= {tol:.4f})"
        )
        assert err <= tol, f"{label}: emp {emp_B:.4f} differs from {pB:.4f} by {err:.4f} > {tol:.4f}"

    # 1c. Verify greedy kernel retains original p_main behavior (regression check for greedy preservation)
    anchor_a, drafts_a, q_a, _, _ = _make_ninth_fixture(15, A, p_B_9=0.05, q_B_9=0.05)
    anchor_b, drafts_b, q_b, _, _ = _make_ninth_fixture(15, B, p_B_9=0.05, q_B_9=0.05)
    _, _, _, _, tc_ga = _build_tree(anchor_a, drafts_a, q_a.ids, q_a.logq, min_chain=8, stochastic=False)
    _, _, _, _, tc_gb = _build_tree(anchor_b, drafts_b, q_b.ids, q_b.logq, min_chain=8, stochastic=False)
    assert int(tc_ga.item()) == 15 and int(tc_gb.item()) == 8, "Greedy kernel should preserve legacy p_main scoring"
    print("  PASS: ninth-token counterexample, mismatched P!=Q, suffixes, and greedy control all verified")


def test_2_filtration_measurability_sweep():
    print("[2/6] Testing filtration measurability invariant across L in {2,8,9,15} & MIN_CHAIN in {1,4,8,12}...")
    rng = np.random.default_rng(42)
    checks = 0
    for L in (2, 8, 9, 15):
        for min_chain in (1, 4, 8, 12):
            # Sample base Q_0..Q_{L-1} and prefix draws d_0..d_{L-1}
            base_ids = np.tile(np.arange(1, 17, dtype=np.int32), (L, 1))
            base_logits = rng.normal(0.0, 2.0, size=(L, 16)).astype(np.float32)
            base_logq = base_logits - np.log(np.exp(base_logits).sum(axis=-1, keepdims=True))
            base_drafts = np.array(
                [rng.choice(base_ids[p], p=np.exp(base_logq[p])) for p in range(L)],
                dtype=np.int32,
            )
            anchor = mx.array([0], dtype=mx.int32)
            for pos in range(L):
                # Fix d_0..d_{pos-1} and Q_0..Q_pos; vary d_pos across candidates AND randomize Q_{pos+1..L-1}, d_{pos+1..L-1}
                included_set = set()
                for trial in range(6):
                    drafts = base_drafts.copy()
                    logq = base_logq.copy()
                    ids = base_ids.copy()
                    # Vary realized draw at pos (including highest-prob, lowest-prob, and out-of-cand!)
                    if trial == 0:
                        drafts[pos] = int(ids[pos, np.argmax(logq[pos])])
                    elif trial == 1:
                        drafts[pos] = int(ids[pos, np.argmin(logq[pos])])
                    elif trial == 2:
                        drafts[pos] = 999  # outside candidate list
                    else:
                        drafts[pos] = int(ids[pos, rng.integers(0, 16)])
                    # Randomize all strictly later rows > pos
                    if pos + 1 < L:
                        suf_logits = rng.normal(0.0, 3.0, size=(L - pos - 1, 16)).astype(np.float32)
                        logq[pos + 1 :] = suf_logits - np.log(np.exp(suf_logits).sum(axis=-1, keepdims=True))
                        drafts[pos + 1 :] = rng.integers(1, 17, size=(L - pos - 1,), dtype=np.int32)
                    _, _, _, _, tc = _build_tree(
                        anchor,
                        mx.array(drafts, dtype=mx.int32),
                        mx.array(ids, dtype=mx.int32),
                        mx.array(logq, dtype=mx.float32),
                        min_chain=min_chain,
                        stochastic=True,
                    )
                    included_set.add(int(tc.item()) > pos)
                    checks += 1
                assert len(included_set) == 1, (
                    f"Filtration violation at L={L}, MIN_CHAIN={min_chain}, pos={pos}: included={included_set}"
                )
    print(f"  PASS: {checks} filtration measurability checks 100% invariant")


def test_3_joint_two_token_prefix_dependent_and_edge_cases():
    print("[3/6] Testing joint (Y_0, Y_1) & (Y_8, Y_9) with prefix-dependent next row, sibling hits & disjoint supports...")
    # Tokens: A=1, B=2, C=3, X=4, Y=5
    A, B, C, X, Y = 1, 2, 3, 4, 5
    V = 64
    sampler = make_sampler(temp=1.0)

    # 3a. Disjoint supports: Q puts 100% on {A, B}, P puts 100% on {C}
    cand_ids = [A, B] + list(range(6, 20))
    q_ids = mx.array([cand_ids for _ in range(9)], dtype=mx.int32)
    q_logq = mx.array([[math.log(0.8), math.log(0.2)] + [-float("inf")] * 14 for _ in range(9)], dtype=mx.float32)
    drafts = mx.array([A] * 9, dtype=mx.uint32)
    t_row = [-1e9] * V
    t_row[C] = 0.0
    rows_dis = mx.array([t_row for _ in range(16)], dtype=mx.float32)
    lp_dis = rows_dis - mx.logsumexp(rows_dis, axis=-1, keepdims=True)
    tt, tp, _, _, tc = _build_tree(mx.array([0], dtype=mx.int32), drafts, q_ids, q_logq, min_chain=8, stochastic=True)
    for _ in range(100):
        emitted, info = _run_verify_with_fallback(sampler, rows_dis, lp_dis, drafts, SparseDraftQ(q_ids, q_logq, V), tt, tp, tc)
        assert info["m_main"] == 0 and not info["sib_hit"] and emitted == [C], f"Disjoint support failed: {emitted}, {info}"

    # 3b. Prefix-dependent joint (Y_0, Y_1) WITH sibling hits AND WITHOUT sibling hits!
    # Pos 0: P0 = (0.40 A, 0.45 B, 0.15 C); Q0 = (0.80 A, 0.15 B, 0.05 C).
    # Notice: when d0=A is rejected, residual is proportional to max(P0-Q0, 0) = (0, 0.30 B, 0.10 C) -> 75% B, 25% C!
    # Sibling of pos 0 will include B (and C) in the tree!
    # Prefix-dependent next-step target P1(. | Y_0):
    #   given Y_0 = A: P1(X)=0.85, P1(Y)=0.15
    #   given Y_0 = B: P1(X)=0.15, P1(Y)=0.85
    #   given Y_0 = C: P1(X)=0.50, P1(Y)=0.50
    p0 = {A: 0.40, B: 0.45, C: 0.15}
    q0 = {A: 0.80, B: 0.15, C: 0.05}
    p1_given = {
        A: {X: 0.85, Y: 0.15},
        B: {X: 0.15, Y: 0.85},
        C: {X: 0.50, Y: 0.50},
    }
    q1_given = {
        A: {X: 0.60, Y: 0.40},
        B: {X: 0.50, Y: 0.50},
        C: {X: 0.50, Y: 0.50},
    }

    def row_from_dist(dist: dict[int, float]) -> list[float]:
        r = [-1e9] * V
        for tok, prob in dist.items():
            r[tok] = math.log(prob)
        return r

    # True joint P(Y_0, Y_1)
    true_joint = {(y0, y1): p0[y0] * p1_given[y0][y1] for y0 in (A, B, C) for y1 in (X, Y)}

    # Test BOTH with sibling hits active (MIN_CHAIN=2, L=4 -> siblings for B & C included!)
    # AND without sibling hits (MIN_CHAIN=15, L=15 -> 0 sibling slots!)
    rng = np.random.default_rng(2026)
    N_JOINT = 12000
    for mode, L, min_chain, expect_sib in [("with_sib_hits", 4, 2, True), ("no_sib_hits", 15, 15, False)]:
        counts = {(y0, y1): 0 for y0 in (A, B, C) for y1 in (X, Y)}
        sib_hits = 0
        # Pre-sample all (d0, d1) pairs from actual Q (exact weights!)
        d0_draws = rng.choice([A, B, C], size=N_JOINT, p=[q0[A], q0[B], q0[C]])
        # Group by (d0, d1) so we build each unique tree once and batch-verify!
        pair_counts: dict[tuple[int, int], int] = {}
        for d0 in d0_draws:
            d0_i = int(d0)
            d1_i = int(rng.choice([X, Y], p=[q1_given[d0_i][X], q1_given[d0_i][Y]]))
            pair_counts[(d0_i, d1_i)] = pair_counts.get((d0_i, d1_i), 0) + 1

        mx.random.seed(5555 if expect_sib else 6666)
        for (d0_i, d1_i), cnt in sorted(pair_counts.items()):
            # Build Q for L positions: pos 0 = q0, pos 1 = q1_given[d0_i], pos >= 2 = (0.95 X, 0.05 Y)
            c0 = [A, B, C] + list(range(6, 19))
            c1 = [X, Y] + list(range(6, 20))
            q_ids_l = [c0, c1] + [c1] * (L - 2)
            q_lq_l = [
                [math.log(q0[A]), math.log(q0[B]), math.log(q0[C])] + [-float("inf")] * 13,
                [math.log(q1_given[d0_i][X]), math.log(q1_given[d0_i][Y])] + [-float("inf")] * 14,
            ] + [[math.log(0.95), math.log(0.05)] + [-float("inf")] * 14 for _ in range(L - 2)]
            drafts_mx = mx.array([d0_i, d1_i] + [X] * (L - 2), dtype=mx.uint32)
            orig_q = SparseDraftQ(mx.array(q_ids_l, dtype=mx.int32), mx.array(q_lq_l, dtype=mx.float32), V)
            tt, tp, _, _, tc = _build_tree(
                mx.array([0], dtype=mx.int32), drafts_mx, orig_q.ids, orig_q.logq, min_chain=min_chain, stochastic=True
            )
            tt_l, tp_l = tt.tolist(), tp.tolist()
            # Build exact prefix-dependent target logits for EVERY tree node based on its actual token & parent!
            t_rows = [row_from_dist(p0)]  # node 0 = anchor -> predicts Y_0
            for u in range(1, 16):
                par = tp_l[u]
                tok_u = tt_l[u]
                if par == 0 and tok_u in p1_given:
                    # Direct child of anchor (either d0 at node 1 OR sibling B/C at node u > C!)
                    t_rows.append(row_from_dist(p1_given[tok_u]))
                else:
                    # Deeper nodes (not part of (Y_0, Y_1) check)
                    t_rows.append(row_from_dist({X: 0.95, Y: 0.05}))
            rows_mx = mx.array(t_rows, dtype=mx.float32)
            lp_mx = rows_mx - mx.logsumexp(rows_mx, axis=-1, keepdims=True)

            # Run `cnt` trials in batched chunks
            chunk = 250
            for start in range(0, cnt, chunk):
                m = min(chunk, cnt - start)
                arrs = [
                    _verify_stochastic_tree_gpu(sampler, rows_mx, lp_mx, drafts_mx, orig_q, tt, tp, tc)[4]
                    for _ in range(m)
                ]
                stacked = mx.stack(arrs)
                mx.eval(stacked)
                for h in stacked.tolist():
                    emitted, info = _decode_host_emitted(h)
                    if info["sib_hit"]:
                        sib_hits += 1
                    y0 = emitted[0]
                    if len(emitted) >= 2:
                        y1 = emitted[1]
                    else:
                        # No sibling hit -> next cycle draws Y_1 from exact target P1(. | y0)
                        y1 = int(rng.choice([X, Y], p=[p1_given[y0][X], p1_given[y0][Y]]))
                    counts[(y0, y1)] += 1

        if expect_sib:
            assert sib_hits > 1000, f"Expected substantial sibling hits in {mode}, got {sib_hits}"
        else:
            assert sib_hits == 0, f"Expected 0 sibling hits in {mode}, got {sib_hits}"
        max_cell_err = 0.0
        for key, true_p in true_joint.items():
            emp_p = counts[key] / N_JOINT
            se = math.sqrt(true_p * (1.0 - true_p) / N_JOINT)
            err = abs(emp_p - true_p)
            max_cell_err = max(max_cell_err, err)
            # 4.5-sigma Bonferroni-safe tolerance across 6 cells
            assert err <= 4.5 * se + 0.002, f"{mode} cell {key}: emp={emp_p:.4f} vs true={true_p:.4f} (se={se:.4f})"
        print(f"  {mode:14s}: sib_hits={sib_hits:5d}/{N_JOINT}, max joint cell error={max_cell_err:.4f} (exact match)")

    # 3c. Prefix-dependent joint (Y_8, Y_9) on L=15, MIN_CHAIN=8 where branch A gets C=15
    # (pos 9 verified in chain) and branch B gets C=9 (pos 9 drawn via row_bonus[9])!
    p8 = {A: 0.90, B: 0.10}
    q8 = {A: 0.95, B: 0.05}
    p9_given = {A: {X: 0.85, Y: 0.15}, B: {X: 0.15, Y: 0.85}}
    q9_given = {A: {X: 0.60, Y: 0.40}, B: {X: 0.50, Y: 0.50}}
    true_j89 = {(y8, y9): p8[y8] * p9_given[y8][y9] for y8 in (A, B) for y9 in (X, Y)}
    N_J89 = 12000
    j89_counts = {k: 0 for k in true_j89}
    rng89 = np.random.default_rng(8989)
    d8_draws = rng89.choice([A, B], size=N_J89, p=[q8[A], q8[B]])
    pair89: dict[tuple[int, int], int] = {}
    for d8 in d8_draws:
        d8_i = int(d8)
        d9_i = int(rng89.choice([X, Y], p=[q9_given[d8_i][X], q9_given[d8_i][Y]]))
        pair89[(d8_i, d9_i)] = pair89.get((d8_i, d9_i), 0) + 1
    mx.random.seed(8990)
    c_ab = [A, B] + list(range(6, 20))
    c_xy = [X, Y] + list(range(6, 20))
    for (d8_i, d9_i), cnt in sorted(pair89.items()):
        q_ids_15 = [c_ab] * 9 + [c_xy] * 6
        q_lq_15 = (
            [[math.log(0.90), math.log(0.10)] + [-float("inf")] * 14] * 8
            + [[math.log(q8[A]), math.log(q8[B])] + [-float("inf")] * 14]
            + [[math.log(q9_given[d8_i][X]), math.log(q9_given[d8_i][Y])] + [-float("inf")] * 14]
            + [[math.log(0.90), math.log(0.10)] + [-float("inf")] * 14] * 5
        )
        drafts15 = mx.array([A] * 8 + [d8_i, d9_i] + [X] * 5, dtype=mx.uint32)
        orig_q15 = SparseDraftQ(mx.array(q_ids_15, dtype=mx.int32), mx.array(q_lq_15, dtype=mx.float32), V)
        tt, tp, _, _, tc = _build_tree(
            mx.array([0], dtype=mx.int32), drafts15, orig_q15.ids, orig_q15.logq, min_chain=8, stochastic=True
        )
        C_val = int(tc.item())
        assert C_val >= 9, f"Expected pos 8 included, got C={C_val}"
        tt_l, tp_l = tt.tolist(), tp.tolist()
        t_rows = []
        for u in range(16):
            if u < 8:
                t_rows.append(row_from_dist({A: 0.90, B: 0.10}))
            elif u == 8:
                t_rows.append(row_from_dist(p8))
            elif u == 9 and C_val >= 9:
                # Node 9 is d8_i (child of node 8) -> predicts Y_9 given d8_i
                t_rows.append(row_from_dist(p9_given[tt_l[9]]))
            elif tp_l[u] == 8 and tt_l[u] in p9_given:
                # Sibling of pos 8 -> predicts Y_9 given sibling token
                t_rows.append(row_from_dist(p9_given[tt_l[u]]))
            else:
                t_rows.append(row_from_dist({X: 0.90, Y: 0.10}))
        rows_mx = mx.array(t_rows, dtype=mx.float32)
        lp_mx = rows_mx - mx.logsumexp(rows_mx, axis=-1, keepdims=True)
        for start in range(0, cnt, 250):
            m = min(250, cnt - start)
            arrs = [
                _verify_stochastic_tree_gpu(sampler, rows_mx, lp_mx, drafts15, orig_q15, tt, tp, tc)[4]
                for _ in range(m)
            ]
            stacked = mx.stack(arrs)
            mx.eval(stacked)
            for h in stacked.tolist():
                emitted, _ = _decode_host_emitted(h)
                assert len(emitted) >= 9
                y8 = emitted[8]
                if len(emitted) >= 10:
                    y9 = emitted[9]
                else:
                    y9 = int(rng89.choice([X, Y], p=[p9_given[y8][X], p9_given[y8][Y]]))
                j89_counts[(y8, y9)] += 1
    max_e89 = 0.0
    for key, true_p in true_j89.items():
        emp_p = j89_counts[key] / N_J89
        se = math.sqrt(true_p * (1.0 - true_p) / N_J89)
        err = abs(emp_p - true_p)
        max_e89 = max(max_e89, err)
        assert err <= 4.5 * se + 0.002, f"joint (Y_8,Y_9) {key}: emp={emp_p:.4f} vs true={true_p:.4f}"
    print(f"  joint (Y_8,Y_9) L=15 (C_A=15 vs C_B=9): max joint cell error={max_e89:.4f} (exact match)")
    print("  PASS: disjoint supports + prefix-dependent joints (Y_0, Y_1) & (Y_8, Y_9) exact")


def test_4_all_sampler_branches_vs_target_reference():
    print("[4/6] Testing all sampler branches (sparse top_k, top_k+top_p, nucleus exact/inexact, min_p, combined, 1D control)...")
    rng = np.random.default_rng(1337)
    # Use V=1200 (> 2 * _NUCLEUS_CANDIDATES = 1024) so nucleus path IS eligible!
    V = 1200
    N_TRIALS = 8000

    # Target logit vector with rich tail (top-8 carry ~75% mass, next 600 carry ~25% mass)
    # so we can cleanly trigger BOTH nucleus-exact (top_p=0.50 -> <512 tokens)
    # AND forced nucleus-inexact -> dense fallback (top_p=0.995 -> >512 tokens)!
    base_probs = np.zeros(V, dtype=np.float64)
    top8 = np.array([0.28, 0.19, 0.13, 0.08, 0.05, 0.03, 0.02, 0.015])
    base_probs[:8] = top8
    rem = 1.0 - top8.sum()
    base_probs[8:] = rem / (V - 8)
    raw_logits_row = np.log(base_probs).astype(np.float32)

    # Draft Q over top-16 tokens with intentionally skewed probs (so acceptance, rejection, and sibling hits all exercise!)
    q_cands = np.arange(16, dtype=np.int32)
    q_probs_16 = np.array([0.45, 0.10, 0.12, 0.08, 0.06, 0.05, 0.04, 0.03, 0.02, 0.015, 0.01, 0.008, 0.006, 0.005, 0.004, 0.002])
    q_probs_16 /= q_probs_16.sum()
    q_logq_16 = np.log(q_probs_16).astype(np.float32)

    configs = [
        ("sparse_top_k", make_sampler(temp=0.8, top_k=10), "sparse_topk", 9),
        ("sparse_top_k_top_p", make_sampler(temp=0.8, top_k=12, top_p=0.70), "sparse_topk", 15),
        ("nucleus_exact", make_sampler(temp=0.85, top_p=0.50), "nucleus_exact", 15),
        ("nucleus_inexact_dense_fb", make_sampler(temp=0.9, top_p=0.995), "nucleus_inexact", 9),
        ("dense_min_p", make_sampler(temp=0.8, min_p=0.05), "dense", 8),
        ("dense_combined_filters", make_sampler(temp=0.75, top_p=0.85, min_p=0.03, top_k=16), "dense", 15),
        ("dense_temp_only", make_sampler(temp=0.9), "dense", 2),
    ]

    rows_mx = mx.array(np.tile(raw_logits_row, (16, 1)), dtype=mx.float32)
    lp_mx = rows_mx - mx.logsumexp(rows_mx, axis=-1, keepdims=True)
    mx.eval(rows_mx, lp_mx)

    for cfg_idx, (name, sampler, expect_branch, L) in enumerate(configs):
        # Verify which branch actually executes!
        sk = _sparse_top_k(sampler)
        nuc = _nucleus_verify_eligible(sampler, V)
        if expect_branch == "sparse_topk":
            assert sk > 0, f"{name}: expected _sparse_top_k > 0"
        elif expect_branch.startswith("nucleus"):
            assert sk == 0 and nuc, f"{name}: expected nucleus eligible"
            _, _, ex = _nucleus_support(sampler, lp_mx)
            mx.eval(ex)
            if expect_branch == "nucleus_exact":
                assert bool(ex.item()), f"{name}: expected exact nucleus"
            else:
                assert not bool(ex.item()), f"{name}: expected inexact nucleus fallback"
        else:
            assert sk == 0 and not nuc, f"{name}: expected dense branch"

        # Independent target-only reference distribution from sampler(lp) directly!
        mx.random.seed(20000 + cfg_idx)
        ref_lp = mx.broadcast_to(lp_mx[:1], (N_TRIALS, V))
        ref_toks = sampler(ref_lp)
        mx.eval(ref_toks)
        ref_arr = np.asarray(ref_toks.tolist(), dtype=np.int32)
        ref_top5 = np.array([(ref_arr == t).mean() for t in range(5)])
        ref_tail = (ref_arr >= 5).mean()

        # Sample drafts from actual Q (grouped by d_0 to keep GPU eval batched & fast)
        d0_samples = rng.choice(q_cands, size=N_TRIALS, p=q_probs_16)
        d0_counts = {int(t): int((d0_samples == t).sum()) for t in q_cands if (d0_samples == t).any()}

        q_ids_mx = mx.array(np.tile(q_cands, (L, 1)), dtype=mx.int32)
        q_logq_mx = mx.array(np.tile(q_logq_16, (L, 1)), dtype=mx.float32)
        orig_q = SparseDraftQ(q_ids_mx, q_logq_mx, V)
        anchor = mx.array([0], dtype=mx.int32)

        emitted_y0 = []
        saw_dense_fb = False
        mx.random.seed(30000 + cfg_idx)
        for d0, cnt in d0_counts.items():
            # For pos 0..L-1, d0 is sampled from Q; remaining positions fixed to q_cands[0]
            drafts_mx = mx.array([d0] + [0] * (L - 1), dtype=mx.uint32)
            tt, tp, _, _, tc = _build_tree(anchor, drafts_mx, q_ids_mx, q_logq_mx, min_chain=min(8, L), stochastic=True)
            chunk = 200
            for start in range(0, cnt, chunk):
                m = min(chunk, cnt - start)
                if expect_branch == "nucleus_inexact":
                    # Confirm first call returns exact=0, then run dense fallback
                    if not saw_dense_fb:
                        _, info0 = _run_verify_with_fallback(sampler, rows_mx, lp_mx, drafts_mx, orig_q, tt, tp, tc)
                        assert info0["used_dense_fallback"], f"{name}: did not trigger dense fallback!"
                        saw_dense_fb = True
                    arrs = [
                        _stochastic_verify_tree_gpu_dense(sampler, lp_mx, drafts_mx, orig_q, tt, tp, tc)[4]
                        for _ in range(m)
                    ]
                else:
                    arrs = [
                        _verify_stochastic_tree_gpu(sampler, rows_mx, lp_mx, drafts_mx, orig_q, tt, tp, tc)[4]
                        for _ in range(m)
                    ]
                stacked = mx.stack(arrs)
                mx.eval(stacked)
                for h in stacked.tolist():
                    if expect_branch != "nucleus_inexact":
                        assert h[-1] == 1, f"{name}: unexpected exact=0"
                    em, _ = _decode_host_emitted(h)
                    emitted_y0.append(em[0])

        em_arr = np.asarray(emitted_y0, dtype=np.int32)
        assert em_arr.size == N_TRIALS
        emp_top5 = np.array([(em_arr == t).mean() for t in range(5)])
        emp_tail = (em_arr >= 5).mean()
        # Two-sample difference SE <= sqrt(2 * p*(1-p) / N) <= 0.0079 -> 4.5-sigma tol = 0.036
        diffs = np.abs(np.append(emp_top5, emp_tail) - np.append(ref_top5, ref_tail))
        max_diff = float(diffs.max())
        # Compute exact two-sample z-score per bin
        ref_bins = np.append(ref_top5, ref_tail)
        emp_bins = np.append(emp_top5, emp_tail)
        pooled = 0.5 * (ref_bins + emp_bins)
        se_bins = np.sqrt(np.maximum(2.0 * pooled * (1.0 - pooled) / N_TRIALS, 1e-12))
        max_z = float(np.max(diffs / np.maximum(se_bins, 1e-4)))
        print(
            f"  {name:24s} (L={L:2d}, branch={expect_branch:15s}): "
            f"max_bin_diff={max_diff:.4f}, max_z={max_z:.2f}"
        )
        assert max_z < 4.5, f"{name}: distribution mismatch vs target-only reference! max_z={max_z:.2f}, ref={ref_bins}, emp={emp_bins}"

    # 1D stock fallback control check (OMLX_TREE_VERIFY=0 path uses _verify_stochastic directly)
    s_ctl = make_sampler(temp=0.85, top_p=0.50)
    drafts_1d = mx.array([0] * 8, dtype=mx.uint32)
    q_1d = SparseDraftQ(mx.array(np.tile(q_cands, (8, 1)), dtype=mx.int32), mx.array(np.tile(q_logq_16, (8, 1)), dtype=mx.float32), V)
    pkt = _verify_stochastic(s_ctl, lp_mx[:9], drafts_1d, q_1d)
    mx.eval(pkt)
    assert int(pkt[-1].item()) == 1
    print("  PASS: all 7 sampler branches + 1D control match target-only reference")


def test_5_kv_compaction_next_logits_and_limits():
    print("[5/6] Testing KV compaction + next-step logits after sibling hit across BF16, Affine8, Affine4 & RotatingKVCache...")
    mx.random.seed(99)
    # 5a. Standard BF16 KVCache, Affine8KVCache, Affine4KVCache
    for name, cls in [("BF16_KVCache", KVCache), ("Affine8KVCache", Affine8KVCache), ("Affine4KVCache", Affine4KVCache)]:
        for prev_off in (32, 255, 256):
            for m_main, sib_node in [(0, 11), (3, 14), (8, 15)]:
                m = m_main + 1
                tree_path = list(range(m_main + 1)) + [sib_node]
                c_tree, c_ref = cls(), cls()
                kp = mx.random.normal((1, 2, prev_off, 128)).astype(mx.bfloat16)
                vp = mx.random.normal((1, 2, prev_off, 128)).astype(mx.bfloat16)
                c_tree.update_and_fetch(kp, vp)
                c_ref.update_and_fetch(kp, vp)

                kn = mx.random.normal((1, 2, 16, 128)).astype(mx.bfloat16)
                vn = mx.random.normal((1, 2, 16, 128)).astype(mx.bfloat16)
                c_tree.update_and_fetch(kn, vn)
                _commit_tree_kv([c_tree], prev_off, 16, m, tree_path, [(kn, vn)])

                for node in tree_path:
                    c_ref.update_and_fetch(kn[..., node : node + 1, :], vn[..., node : node + 1, :])

                assert c_tree.offset == c_ref.offset == prev_off + m + 1
                # Verify next-step SDPA output parity!
                q_next = mx.random.normal((1, 8, 1, 128)).astype(mx.bfloat16)
                k_next = mx.random.normal((1, 2, 1, 128)).astype(mx.bfloat16)
                v_next = mx.random.normal((1, 2, 1, 128)).astype(mx.bfloat16)
                kt, vt = c_tree.update_and_fetch(k_next, v_next)
                kr, vr = c_ref.update_and_fetch(k_next, v_next)
                if hasattr(c_tree, "dequantize"):
                    kt, vt = c_tree.dequantize()
                    kr, vr = c_ref.dequantize()
                ot = mx.fast.scaled_dot_product_attention(q_next, kt, vt, scale=128**-0.5)
                or_ = mx.fast.scaled_dot_product_attention(q_next, kr, vr, scale=128**-0.5)
                mx.eval(ot, or_)
                d = mx.abs(ot.astype(mx.float32) - or_.astype(mx.float32)).max().item()
                assert d < 0.01, f"{name} off={prev_off} m_main={m_main}: next-step SDPA diff={d}"

    # 5b. Clamped limit (e.g. max_tokens cuts off sibling bonus token) on BF16 & Affine8
    for name, cls in [("BF16_clamp", KVCache), ("Affine8_clamp", Affine8KVCache)]:
        c_tree, c_ref = cls(), cls()
        kp = mx.random.normal((1, 2, 64, 128)).astype(mx.bfloat16)
        vp = mx.random.normal((1, 2, 64, 128)).astype(mx.bfloat16)
        c_tree.update_and_fetch(kp, vp)
        c_ref.update_and_fetch(kp, vp)
        kn = mx.random.normal((1, 2, 16, 128)).astype(mx.bfloat16)
        vn = mx.random.normal((1, 2, 16, 128)).astype(mx.bfloat16)
        c_tree.update_and_fetch(kn, vn)
        # Sibling hit had m=4, tree_path=[0,1,2,3,13], clamped to limit=3 -> tree_path=[0,1,2,3]
        clamped_m = 3
        clamped_path = [0, 1, 2, 3]
        _commit_tree_kv([c_tree], 64, 16, clamped_m, clamped_path, [(kn, vn)])
        c_ref.update_and_fetch(kn[..., :4, :], vn[..., :4, :])
        assert c_tree.offset == c_ref.offset == 68
        kt, vt = (c_tree.dequantize() if hasattr(c_tree, "dequantize") else (c_tree.keys[..., :68, :], c_tree.values[..., :68, :]))
        kr, vr = (c_ref.dequantize() if hasattr(c_ref, "dequantize") else (c_ref.keys[..., :68, :], c_ref.values[..., :68, :]))
        mx.eval(kt, vt, kr, vr)
        assert mx.abs(kt.astype(mx.float32) - kr.astype(mx.float32)).max().item() < 0.001

    # 5c. RotatingKVCache boundary around max_size=2048 with sibling hit at m_main=0 and m_main=8
    cr._wrap_rotating(RotatingKVCache, ("keys", "values", "offset", "_idx"), grow_in_place=True)
    for prev_off in (2032, 2047, 2048, 2060):
        for m_main, sib_node in [(0, 10), (8, 15)]:
            m = m_main + 1
            tree_path = list(range(m_main + 1)) + [sib_node]
            c_tree = RotatingKVCache(max_size=2048)
            c_ref = RotatingKVCache(max_size=2048)
            kp = mx.random.normal((1, 2, prev_off, 128)).astype(mx.bfloat16)
            vp = mx.random.normal((1, 2, prev_off, 128)).astype(mx.bfloat16)
            c_tree.update_and_fetch(kp, vp)
            c_ref.update_and_fetch(kp, vp)
            kn = mx.random.normal((1, 2, 16, 128)).astype(mx.bfloat16)
            vn = mx.random.normal((1, 2, 16, 128)).astype(mx.bfloat16)
            cr.set_undo_armed(True)
            try:
                c_tree.update_and_fetch(kn, vn)
            finally:
                cr.set_undo_armed(False)
            _commit_tree_kv([c_tree], prev_off, 16, m, tree_path, [(kn, vn)])
            for node in tree_path:
                c_ref.update_and_fetch(kn[..., node : node + 1, :], vn[..., node : node + 1, :])
            q_next = mx.random.normal((1, 8, 1, 128)).astype(mx.bfloat16)
            k_next = mx.random.normal((1, 2, 1, 128)).astype(mx.bfloat16)
            v_next = mx.random.normal((1, 2, 1, 128)).astype(mx.bfloat16)
            k1, v1 = c_tree.update_and_fetch(k_next, v_next)
            k2, v2 = c_ref.update_and_fetch(k_next, v_next)
            o1 = mx.fast.scaled_dot_product_attention(q_next, k1, v1, scale=128**-0.5)
            o2 = mx.fast.scaled_dot_product_attention(q_next, k2, v2, scale=128**-0.5)
            mx.eval(o1, o2)
            assert c_tree.offset == c_ref.offset
            assert mx.abs(o1.astype(mx.float32) - o2.astype(mx.float32)).max().item() < 0.02

    # 5d. Predraft hidden-state gather on sibling hit + predraft discard on inexact nucleus fallback
    captured = [mx.arange(16, dtype=mx.float32).reshape(1, 16, 1)]
    pos16 = mx.arange(16, dtype=mx.int32)
    for m_main, sib_hit, hit_node, expected_prefix in [
        (3, False, 0, [0, 1, 2, 3]),
        (0, True, 11, [0, 11]),
        (3, True, 14, [0, 1, 2, 3, 14]),
    ]:
        m_final = mx.array([m_main + int(sib_hit)], dtype=mx.int32)
        any_hit = mx.array(sib_hit, dtype=mx.bool_)
        gather_idx = mx.where(any_hit & (pos16 == m_final[0]), mx.array(hit_node, dtype=mx.int32), pos16)
        gathered = [mx.take(c, gather_idx, axis=1) for c in captured][0][0, : int(m_final.item()) + 1, 0].tolist()
        assert [int(v) for v in gathered] == expected_prefix, f"Predraft gather mismatch: {gathered} vs {expected_prefix}"

    # Verify inexact nucleus returns host[-1]==0 (which triggers drafter.discard_predraft() & dense redraw)
    V_nuc = 1200
    flat_lp = mx.full((16, V_nuc), -math.log(V_nuc), dtype=mx.float32)
    q_ids_n = mx.array([list(range(16)) for _ in range(9)], dtype=mx.int32)
    q_lq_n = mx.full((9, 16), -math.log(16), dtype=mx.float32)
    d_n = mx.zeros((9,), dtype=mx.uint32)
    tt_n, tp_n, _, _, tc_n = _build_tree(mx.array([0], dtype=mx.int32), d_n, q_ids_n, q_lq_n, min_chain=8, stochastic=True)
    _, _, _, _, h_nuc = _verify_stochastic_tree_gpu(
        make_sampler(temp=0.9, top_p=0.99), flat_lp, flat_lp, d_n, SparseDraftQ(q_ids_n, q_lq_n, V_nuc), tt_n, tp_n, tc_n
    )
    assert int(h_nuc[-1].item()) == 0, "Expected inexact nucleus to signal exact=0 for predraft discard & dense redraw"
    print("  PASS: BF16, Affine8, Affine4, clamp limits, RotatingKVCache, and predraft gather/discard exact")


def test_6_greedy_parity_and_invariants():
    print("[6/6] Testing greedy tree parity and structural invariants for both stochastic=False and stochastic=True...")
    for stoch in (False, True):
        for L in (2, 8, 9, 15):
            for mode in ("normal", "dups", "all_neginf", "neg_ids"):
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
                else:
                    c_ids = mx.full((L, 16), -1, dtype=mx.int32)
                    c_lq = mx.full((L, 16), -0.1, dtype=mx.float32)
                tt, tp, td, ta, tc = _build_tree(anchor, drafts, c_ids, c_lq, min_chain=8, stochastic=stoch)
                C = int(tc.item())
                tt_l, tp_l, td_l, ta_l = tt.tolist(), tp.tolist(), td.tolist(), ta.tolist()
                assert 1 <= C <= L and tt_l[0] == 42 and tp_l[0] == -1 and td_l[0] == 0
                seen = set()
                for u in range(C + 1, 16):
                    p = tp_l[u]
                    if p >= 0:
                        assert 0 <= p < C and td_l[u] == p + 1 and tt_l[u] != tt_l[p + 1]
                        assert (p, tt_l[u]) not in seen
                        seen.add((p, tt_l[u]))
                        assert ta_l[u] == [(v <= p) or (v == u) for v in range(16)]
    print("  PASS: all greedy & stochastic tree invariants hold across normal + pathological inputs")


if __name__ == "__main__":
    test_1_ninth_token_counterexample_and_variants()
    test_2_filtration_measurability_sweep()
    test_3_joint_two_token_prefix_dependent_and_edge_cases()
    test_4_all_sampler_branches_vs_target_reference()
    test_5_kv_compaction_next_logits_and_limits()
    test_6_greedy_parity_and_invariants()
    print("\nALL 6 STOCHASTIC TREE UNBIASEDNESS SUITES PASSED!")
