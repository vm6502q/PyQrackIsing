# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Daniel Strano and the Qrack contributors
#
# Drafted by (Anthropic) Claude.
#
# One CPU local search (single flips, double flips, Gray-code search and the
# "reheat" cascade) shared by the dense, sparse and streaming spin glass /
# MaxCut solvers.
#
# Everything is written in terms of single-flip gains: g_i, the change in cut
# value from flipping node i, is a sum over i's neighbours. Only that
# neighbour loop depends on how the graph is stored, so the kernels take all
# three representations' arguments
#
#     (A, data, rows, cols, G_func, nodes)
#
# with the unused ones passed as None, and the representation-specific
# helpers below are resolved by numba @overload at COMPILE time from which
# arguments are None: each representation gets its own specialised machine
# code (measured at parity with the former hand-written variants), and
# cache=True works.
#
#   dense      A = symmetric (n, n) weight matrix
#   sparse     data, rows, cols = symmetric CSR with sorted column indices
#   streaming  G_func = numba-jitted weight function, nodes = node labels
#
# Spin-glass energy gains are 2 g. All kernels return gains ("deltas")
# relative to the state they are given.

import time

import numpy as np
from numba import get_num_threads, njit, prange
from numba.core import types
from numba.extending import overload

from .maxcut_tfim_util import gray_code_next, gray_mutation


# ---------------------------------------------------------------------------
# Representation-specific helpers (compile-time dispatch)
# ---------------------------------------------------------------------------


def _is_none(t):
    return isinstance(t, (types.NoneType, types.Omitted)) or t is None


def row_range(i, A, rows, G_func, nodes):
    pass


def entry(k, i, A, data, cols, G_func, nodes):
    pass


def pair_weight(i, j, A, data, rows, cols, G_func, nodes):
    pass


def best_nonadjacent_pair(g, best_val, rows, cols, A, G_func):
    pass


@overload(row_range, inline="always")
def _row_range(i, A, rows, G_func, nodes):
    if not _is_none(G_func):
        return lambda i, A, rows, G_func, nodes: (0, len(nodes))
    if not _is_none(A):
        return lambda i, A, rows, G_func, nodes: (0, A.shape[0])
    return lambda i, A, rows, G_func, nodes: (rows[i], rows[i + 1])


@overload(entry, inline="always")
def _entry(k, i, A, data, cols, G_func, nodes):
    """(neighbour index j, weight w_ij) for the k-th entry of row i. Dense and
    streaming rows run over every j (including j == i, which callers skip)."""
    if not _is_none(G_func):
        return lambda k, i, A, data, cols, G_func, nodes: (k, np.float64(G_func(nodes[i], nodes[k])))
    if not _is_none(A):
        return lambda k, i, A, data, cols, G_func, nodes: (k, np.float64(A[i, k]))
    return lambda k, i, A, data, cols, G_func, nodes: (cols[k], np.float64(data[k]))


@overload(pair_weight, inline="always")
def _pair_weight(i, j, A, data, rows, cols, G_func, nodes):
    if not _is_none(G_func):
        return lambda i, j, A, data, rows, cols, G_func, nodes: np.float64(G_func(nodes[i], nodes[j]))
    if not _is_none(A):
        return lambda i, j, A, data, rows, cols, G_func, nodes: np.float64(A[i, j])

    def impl(i, j, A, data, rows, cols, G_func, nodes):
        lo = rows[i]
        hi = rows[i + 1] - 1
        while lo <= hi:
            mid = (lo + hi) >> 1
            c = cols[mid]
            if c == j:
                return np.float64(data[mid])
            if c < j:
                lo = mid + 1
            else:
                hi = mid - 1
        return 0.0

    return impl


@overload(best_nonadjacent_pair)
def _best_nonadjacent_pair(g, best_val, rows, cols, A, G_func):
    """Sparse only: the best pair NOT joined by an edge, whose gain is just
    g_i + g_j, found by walking the gains in descending order. Dense and
    streaming rows already cover every pair, so this is a no-op for them."""
    if not (_is_none(A) and _is_none(G_func)):
        return lambda g, best_val, rows, cols, A, G_func: (best_val, -1, -1)

    def impl(g, best_val, rows, cols, A, G_func):
        n = g.shape[0]
        order = np.argsort(-g)
        bi = -1
        bj = -1
        for a in range(n - 1):
            ia = order[a]
            if g[ia] + g[order[a + 1]] <= best_val:
                break
            for b in range(a + 1, n):
                ib = order[b]
                if g[ia] + g[ib] <= best_val:
                    break
                lo = rows[ia]
                hi = rows[ia + 1] - 1
                adjacent = False
                while lo <= hi:
                    mid = (lo + hi) >> 1
                    c = cols[mid]
                    if c == ib:
                        adjacent = True
                        break
                    if c < ib:
                        lo = mid + 1
                    else:
                        hi = mid - 1
                if not adjacent:
                    best_val = g[ia] + g[ib]
                    bi = ia
                    bj = ib
                    break
        return best_val, bi, bj

    return impl


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------


@njit(cache=True)
def flip_gain(i, state, A, data, rows, cols, G_func, nodes):
    """MaxCut gain of flipping node i in state."""
    b = state[i]
    acc = 0.0
    lo, hi = row_range(i, A, rows, G_func, nodes)
    for k in range(lo, hi):
        j, w = entry(k, i, A, data, cols, G_func, nodes)
        if j != i:
            acc += w if b == state[j] else -w
    return acc


@njit(parallel=True, cache=True)
def gains(state, A, data, rows, cols, G_func, nodes):
    n = state.shape[0]
    g = np.empty(n, dtype=np.float64)
    for i in prange(n):
        g[i] = flip_gain(i, state, A, data, rows, cols, G_func, nodes)
    return g


@njit(cache=True)
def best_single_flip(state, is_spin_glass, A, data, rows, cols, G_func, nodes):
    """(gain, new state) of the best single-node flip."""
    g = gains(state, A, data, rows, cols, G_func, nodes)
    i = np.argmax(g)
    out = state.copy()
    out[i] = not out[i]
    return (2.0 if is_spin_glass else 1.0) * g[i], out


@njit(parallel=True, cache=True)
def best_double_flip(state, is_spin_glass, A, data, rows, cols, G_func, nodes):
    """(gain, new state) of the best two-node flip, over ALL pairs.

    Flipping i and j gains g_i + g_j - 2 w_ij sigma_ij (sigma_ij = +1 if they
    are on the same side), since edge (i, j) itself is unchanged. Dense and
    streaming: O(n^2). Sparse: O(nnz + n log n), edges directly and
    non-adjacent pairs via the sorted gains.
    """
    n = state.shape[0]
    g = gains(state, A, data, rows, cols, G_func, nodes)
    row_best = np.full(n, -np.inf)
    row_j = np.zeros(n, dtype=np.int64)
    for i in prange(n):
        bi = state[i]
        gi = g[i]
        rb = -np.inf
        rj = -1
        lo, hi = row_range(i, A, rows, G_func, nodes)
        for k in range(lo, hi):
            j, w = entry(k, i, A, data, cols, G_func, nodes)
            if j <= i:
                continue
            val = gi + g[j] - (2.0 * w if bi == state[j] else -2.0 * w)
            if val > rb:
                rb = val
                rj = j
        row_best[i] = rb
        row_j[i] = rj

    b = np.argmax(row_best)
    best_val = row_best[b]
    best_i = b
    best_j = row_j[b]

    nv, ni, nj = best_nonadjacent_pair(g, best_val, rows, cols, A, G_func)
    if ni >= 0:
        best_val = nv
        best_i = ni
        best_j = nj

    out = state.copy()
    if best_j >= 0:
        out[best_i] = not out[best_i]
        out[best_j] = not out[best_j]
    else:
        best_val = 0.0  # no pair at all (edgeless sparse graph of < 2 nodes)

    return (2.0 if is_spin_glass else 1.0) * best_val, out


# Memory-bounded variants (dense and streaming rows, i.e. "complete"
# representations): no n-length float array is allocated. gain_block bounds
# how many nodes' gains are held at once; the exhaustive pair search then
# recomputes gains block by block, ~ n / (2 gain_block) extra O(n^2) passes.


@njit(parallel=True, cache=True)
def _gains_range(state, i0, i1, out, A, data, rows, cols, G_func, nodes):
    for q in prange(i1 - i0):
        out[q] = flip_gain(i0 + q, state, A, data, rows, cols, G_func, nodes)


@njit(parallel=True, cache=True)
def best_single_flip_blocked(state, is_spin_glass, A, data, rows, cols, G_func, nodes):
    """best_single_flip without the gain vector: O(threads) extra memory."""
    n = state.shape[0]
    T = max(1, min(get_num_threads(), n))
    per = (n + T - 1) // T
    bv = np.full(T, -np.inf)
    bi = np.zeros(T, dtype=np.int64)
    for t in prange(T):
        for i in range(t * per, min(n, (t + 1) * per)):
            gi = flip_gain(i, state, A, data, rows, cols, G_func, nodes)
            if gi > bv[t]:
                bv[t] = gi
                bi[t] = i
    b = np.argmax(bv)
    out = state.copy()
    out[bi[b]] = not out[bi[b]]
    return (2.0 if is_spin_glass else 1.0) * bv[b], out


@njit(parallel=True, cache=True)
def _pair_block(state, gI, gJ, I0, I1, J0, J1, row_best, row_j, A, data, rows, cols, G_func, nodes):
    for q in prange(I1 - I0):
        i = I0 + q
        bi = state[i]
        gi = gI[q]
        rb = -np.inf
        rj = -1
        for j in range(max(J0, i + 1), J1):
            w = pair_weight(i, j, A, data, rows, cols, G_func, nodes)
            val = gi + gJ[j - J0] - (2.0 * w if bi == state[j] else -2.0 * w)
            if val > rb:
                rb = val
                rj = j
        row_best[q] = rb
        row_j[q] = rj


@njit(cache=True)
def best_double_flip_blocked(state, is_spin_glass, gain_block, A, data, rows, cols, G_func, nodes):
    """best_double_flip over all pairs, holding at most 2 * gain_block gains
    (plus O(gain_block) row bests). Dense / streaming representations only."""
    n = state.shape[0]
    Bk = max(1, min(gain_block, n))
    gI = np.empty(Bk, dtype=np.float64)
    gJ = np.empty(Bk, dtype=np.float64)
    row_best = np.empty(Bk, dtype=np.float64)
    row_j = np.empty(Bk, dtype=np.int64)
    best_val = -np.inf
    best_i = -1
    best_j = -1
    for I0 in range(0, n, Bk):
        I1 = min(n, I0 + Bk)
        _gains_range(state, I0, I1, gI, A, data, rows, cols, G_func, nodes)
        for J0 in range(I0, n, Bk):
            J1 = min(n, J0 + Bk)
            if J0 == I0:
                gJ[: J1 - J0] = gI[: J1 - J0]
            else:
                _gains_range(state, J0, J1, gJ, A, data, rows, cols, G_func, nodes)
            _pair_block(state, gI, gJ, I0, I1, J0, J1, row_best, row_j, A, data, rows, cols, G_func, nodes)
            for q in range(I1 - I0):
                if row_best[q] > best_val:
                    best_val = row_best[q]
                    best_i = I0 + q
                    best_j = row_j[q]
    out = state.copy()
    if best_j >= 0:
        out[best_i] = not out[best_i]
        out[best_j] = not out[best_j]
    else:
        best_val = 0.0
    return (2.0 if is_spin_glass else 1.0) * best_val, out


@njit(parallel=True, cache=True)
def _gray_seed_deltas(state, s0, s1, block_size, is_spin_glass, A, data, rows, cols, G_func, nodes):
    """Gains of Gray-code seeds s0 .. s1-1 relative to state (no seeds kept)."""
    n = state.shape[0]
    scale = 2.0 if is_spin_glass else 1.0
    out = np.empty(s1 - s0, dtype=np.float64)
    for q in prange(s1 - s0):
        s = s0 + q
        seed = gray_mutation(s % block_size, state, (s // block_size) << 6)
        # apply the mutation one bit at a time, summing single-flip gains
        work = state.copy()
        d = 0.0
        for k in range(n):
            if seed[k] != state[k]:
                d += flip_gain(k, work, A, data, rows, cols, G_func, nodes)
                work[k] = not work[k]
        out[q] = scale * d
    return out


@njit(cache=True)
def pick_gray_seeds(state, thread_count, gray_seed_multiple, is_spin_glass, A, data, rows, cols, G_func, nodes):
    """Gray-code mutations of state (64-bit blocks); returns the best
    thread_count of them and their gains relative to state, best first.

    Seeds are scored in chunks keeping only a running top-thread_count, and
    the winners are regenerated from their indices, so memory is O(n) rather
    than the seed_count x n matrix (~ thread_count^2 n^2 / 64 bytes) of
    keeping every candidate.
    """
    n = state.shape[0]
    blocks = (n + 63) >> 6
    block_size = thread_count * gray_seed_multiple
    seed_count = block_size * blocks
    tc = min(thread_count, seed_count)
    chunk = max(4 * tc, 4096)

    top_idx = np.empty(0, dtype=np.int64)
    top_val = np.empty(0, dtype=np.float64)
    for s0 in range(0, seed_count, chunk):
        s1 = min(seed_count, s0 + chunk)
        d = _gray_seed_deltas(state, s0, s1, block_size, is_spin_glass, A, data, rows, cols, G_func, nodes)
        cand_idx = np.concatenate((top_idx, np.arange(s0, s1)))
        cand_val = np.concatenate((top_val, d))
        order = np.argsort(-cand_val, kind="mergesort")[:tc]  # stable: ties keep the lower index
        top_idx = cand_idx[order]
        top_val = cand_val[order]

    best_seeds = np.empty((tc, n), dtype=np.bool_)
    for i in range(tc):
        s = top_idx[i]
        best_seeds[i] = gray_mutation(s % block_size, state, (s // block_size) << 6)

    return best_seeds, top_val.copy()


@njit(parallel=True, cache=True)
def gray_optimization(iterators, deltas, gray_iterations, is_spin_glass, A, data, rows, cols, G_func, nodes):
    """Greedy Gray-code walk from each seed, keeping only improving flips.
    deltas[i] is seed i's gain relative to the solver's current best state,
    so the returned gain is relative to that state too."""
    thread_count = iterators.shape[0]
    n = iterators.shape[1]
    thread_iterations = (gray_iterations + thread_count - 1) // thread_count
    blocks = (n + 63) >> 6
    scale = 2.0 if is_spin_glass else 1.0
    totals = deltas.copy()

    for t in prange(thread_count):
        iterator = iterators[t]
        cur = totals[t]
        for curr_idx in range(thread_iterations):
            for block in range(blocks):
                flip_bit = gray_code_next(iterator, curr_idx, block << 6)
                if flip_bit < 0:
                    continue  # past the end of a partial last block
                # gain of the flip just made = -(gain of flipping it back)
                d = -scale * flip_gain(flip_bit, iterator, A, data, rows, cols, G_func, nodes)
                if d > 0.0:
                    cur += d
                else:
                    iterator[flip_bit] = not iterator[flip_bit]
        totals[t] = cur

    b = np.argmax(totals)
    return totals[b], iterators[b].copy()


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def local_search(
    best_theta,
    is_spin_glass,
    graph,
    gray_iterations,
    gray_seed_multiple,
    deadline=float("inf"),
    gpu_single=None,
    gpu_double=None,
    gpu_gray=None,
    gain_block=None,
):
    """
    The solvers' cascade: single flips, then double flips, then a Gray-code
    search, then one "reheat" (single and double flips from the Gray-code
    result even if it was worse), repeating while anything improves and the
    deadline has not passed.

    graph = (A, data, rows, cols, G_func, nodes) as described at the top.
    gpu_* are optional callables theta -> (gain, new theta) that replace the
    CPU kernels (gpu_gray may be None, e.g. above the GPU Gray node limit).
    gain_block (dense / streaming only): None keeps full n-length gain
    vectors; an int bounds the gains held at once (see *_blocked above).
    Returns the final state.
    """
    A, data, rows, cols, G_func, nodes = graph
    if gain_block is not None:
        if A is None and G_func is None:
            raise ValueError("gain_block applies to dense and streaming graphs only")
        gain_block = max(1, int(gain_block))

    def single(theta):
        if gpu_single is not None:
            return gpu_single(theta)
        if gain_block is not None:
            return best_single_flip_blocked(theta, is_spin_glass, A, data, rows, cols, G_func, nodes)
        return best_single_flip(theta, is_spin_glass, A, data, rows, cols, G_func, nodes)

    def double(theta):
        if gpu_double is not None:
            return gpu_double(theta)
        if gain_block is not None:
            return best_double_flip_blocked(theta, is_spin_glass, gain_block, A, data, rows, cols, G_func, nodes)
        return best_double_flip(theta, is_spin_glass, A, data, rows, cols, G_func, nodes)

    thread_count = gray_seed_multiple
    improved = True
    while improved and time.perf_counter() < deadline:
        improved = False

        energy, state = single(best_theta)
        if energy > 0.0:
            best_theta = state
            improved = True
            continue

        energy, state = double(best_theta)
        if energy > 0.0:
            best_theta = state
            improved = True
            continue

        if gpu_gray is not None:
            energy, state = gpu_gray(best_theta)
        else:
            seeds, seed_deltas = pick_gray_seeds(
                best_theta, thread_count, gray_seed_multiple, is_spin_glass, A, data, rows, cols, G_func, nodes
            )
            if seed_deltas[0] > 0.0:
                best_theta = seeds[0].copy()
                improved = True
                continue
            energy, state = gray_optimization(seeds, seed_deltas, gray_iterations, is_spin_glass, A, data, rows, cols, G_func, nodes)
        if energy > 0.0:
            best_theta = state
            improved = True
            continue

        # Post-reheat phase: continue from the Gray-code result even though it
        # is not better, and accept if the combined move improves.
        reheat_theta = state.copy()
        reheat_energy = energy

        energy, state = single(reheat_theta)
        if (energy + reheat_energy) > 0.0:
            best_theta = state
            improved = True
            continue

        if energy > 0.0:
            reheat_theta = state.copy()
            reheat_energy += energy

        energy, state = double(reheat_theta)
        if (energy + reheat_energy) > 0.0:
            best_theta = state
            improved = True

    return best_theta
