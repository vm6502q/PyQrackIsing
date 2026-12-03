# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Daniel Strano and the Qrack contributors
#
# Drafted by (Anthropic) Claude.
#
# Breakout Local Search (BLS) for MaxCut / spin glass refinement, after
#   U. Benlic and J.-K. Hao, "Breakout Local Search for the Max-Cut problem",
#   Engineering Applications of Artificial Intelligence 26(3), 1162-1173 (2013).
#
# BLS alternates steepest descent to a local optimum with an adaptive
# perturbation of L moves: L grows while the search keeps returning to the
# same local optimum, resets when it escapes, and jumps to L_max after T
# descents without improving the best solution. Each perturbation is, with
# probability P = max(exp(-omega / T), P0), "directed" (best non-tabu moves,
# with aspiration), else with probability Q "recency-based" (least recently
# flipped vertices), else random. Parameters default to the paper's:
# L0 = 0.01 n, L_max = 0.1 n, T = 1000, P0 = 0.8, Q = 0.5, tabu tenure drawn
# from [3, n / 10].
#
# Here it runs on the single-flip gain vector of local_search.py (O(degree)
# update per flip), on dense, sparse or streaming graphs, as several
# independent chains in parallel from the same warm start (one per CPU core
# by default). Maximising the cut and maximising the spin-glass energy
# (2 cut - total weight) are the same search, so one kernel serves both.

import math
import os
import time

import networkx as nx
import numpy as np
import scipy.sparse as sp
from numba import njit, prange

from .local_search import entry, gains, row_range
from .maxcut_tfim_util import (
    as_upper_csr,
    compute_cut,
    compute_cut_sparse,
    compute_cut_streaming,
    compute_energy,
    compute_energy_sparse,
    compute_energy_streaming,
    get_cut,
    int_to_bitstring,
    opencl_context,
    resolve_seed,
    rng_init,
    rng_uniform,
    symmetric_csr,
    to_scipy_sparse_upper_triangular,
)

_EPS = 1e-9


@njit(cache=True)
def _flip(v, state, g, A, data, rows, cols, G_func, nodes):
    """Flip v and update every neighbour's gain; returns the cut gain applied."""
    gv = g[v]
    state[v] = not state[v]
    g[v] = -gv
    sv = state[v]
    lo, hi = row_range(v, A, rows, G_func, nodes)
    for k in range(lo, hi):
        j, w = entry(k, v, A, data, cols, G_func, nodes)
        if j == v or w == 0.0:
            continue
        # the (j, v) relation just reversed
        if state[j] == sv:
            g[j] += 2.0 * w
        else:
            g[j] -= 2.0 * w
    return gv


@njit(cache=True)
def _rand_int(rng, m):
    rng, u = rng_uniform(rng)
    r = int(u * m)
    return rng, (m - 1 if r >= m else r)


@njit(parallel=True, cache=True)
def _bls_chunk(
    states, g, best_states, scal, last_flip, tabu_until, rng, cycles,
    L0, L_max, T, P0, Q, tenure_max,
    A, data, rows, cols, G_func, nodes,
):
    # scal[c] = [cur, best, prev, L, omega, iteration]
    chains = states.shape[0]
    n = states.shape[1]
    for c in prange(chains):
        state = states[c]
        gc = g[c]
        cur = scal[c, 0]
        best = scal[c, 1]
        prev = scal[c, 2]
        L = int(scal[c, 3])
        omega = int(scal[c, 4])
        it = int(scal[c, 5])
        r = rng[c]
        for _ in range(cycles):
            # steepest descent
            while True:
                v = np.argmax(gc)
                if gc[v] <= _EPS:
                    break
                cur += _flip(v, state, gc, A, data, rows, cols, G_func, nodes)
                last_flip[c, v] = it
                it += 1
            if cur > best + _EPS:
                best = cur
                best_states[c] = state
                omega = 0
            else:
                omega += 1
            # perturbation strength
            if omega > T:
                L = L_max
                omega = 0
            elif abs(cur - prev) <= _EPS:
                L = min(L + 1, L_max)
            else:
                L = L0
            prev = cur
            # perturbation type
            P = max(math.exp(-omega / T), P0)
            r, u = rng_uniform(r)
            if u < P:
                kind = 0  # directed (tabu)
            else:
                r, u = rng_uniform(r)
                kind = 1 if u < Q else 2  # recency-based, else random
            for _m in range(L):
                if kind == 0:
                    v = -1
                    bv = -np.inf
                    for x in range(n):
                        gx = gc[x]
                        if gx > bv and (tabu_until[c, x] <= it or cur + gx > best + _EPS):
                            bv = gx
                            v = x
                    if v < 0:
                        r, v = _rand_int(r, n)
                    r, t = _rand_int(r, max(1, tenure_max - 2))
                    tabu_until[c, v] = it + 3 + t
                elif kind == 1:
                    v = np.argmin(last_flip[c])
                else:
                    r, v = _rand_int(r, n)
                cur += _flip(v, state, gc, A, data, rows, cols, G_func, nodes)
                last_flip[c, v] = it
                it += 1
                if cur > best + _EPS:
                    best = cur
                    best_states[c] = state
                    omega = 0
        scal[c, 0] = cur
        scal[c, 1] = best
        scal[c, 2] = prev
        scal[c, 3] = L
        scal[c, 4] = omega
        scal[c, 5] = it
        rng[c] = r


def _bls(theta, graph, time_limit, cycles, chains, seed, L0, L_max, T, P0, Q, tenure_max):
    """Run BLS chains from theta; returns the best state found (bool array)."""
    A, data, rows, cols, G_func, nodes = graph
    n = theta.shape[0]
    if chains is None:
        chains = max(1, os.cpu_count() or 1)
    if (time_limit is None) and (cycles is None):
        time_limit = 10.0
    L0 = max(1, int(round(0.01 * n))) if L0 is None else max(1, int(L0))
    L_max = max(L0, int(round(0.1 * n))) if L_max is None else max(L0, int(L_max))
    tenure_max = max(3, n // 10) if tenure_max is None else max(3, int(tenure_max))

    g0 = gains(theta, A, data, rows, cols, G_func, nodes)
    states = np.tile(theta, (chains, 1))
    g = np.tile(g0, (chains, 1))
    best_states = states.copy()
    scal = np.zeros((chains, 6))
    scal[:, 3] = L0
    last_flip = np.zeros((chains, n), dtype=np.int64)
    tabu_until = np.zeros((chains, n), dtype=np.int64)
    base = resolve_seed(seed)
    rng = np.array([rng_init(base, 0, c) for c in range(chains)], dtype=np.uint64)

    deadline = float("inf") if time_limit is None else time.perf_counter() + time_limit
    remaining = float("inf") if cycles is None else int(cycles)
    chunk = 1
    while remaining > 0:
        k = int(min(chunk, remaining))
        t = time.perf_counter()
        _bls_chunk(states, g, best_states, scal, last_flip, tabu_until, rng, k,
                   L0, L_max, T, P0, Q, tenure_max, A, data, rows, cols, G_func, nodes)
        remaining -= k
        now = time.perf_counter()
        if now >= deadline:
            break
        # size the next chunk to ~0.2 s, so the deadline is honoured closely
        per = (now - t) / k
        chunk = max(1, min(chunk * 4, int(0.2 / per) if per > 0 else chunk * 4))
        if time_limit is not None:
            chunk = max(1, min(chunk, int((deadline - now) / per) if per > 0 else chunk))

    best_c = int(np.argmax(scal[:, 1]))
    if scal[best_c, 1] <= _EPS:
        return theta.copy()  # nothing better than the warm start
    return best_states[best_c].copy()


def _guess_to_theta(best_guess, n, seed):
    if best_guess is None:
        return np.random.default_rng(resolve_seed(seed)).random(n) < 0.5
    if isinstance(best_guess, str):
        return np.array([b == "1" for b in best_guess], dtype=np.bool_)
    if isinstance(best_guess, (int, np.integer)):
        return np.array([b == "1" for b in int_to_bitstring(int(best_guess), n)], dtype=np.bool_)
    return np.asarray(best_guess, dtype=np.bool_).copy()


def _result(theta, nodes, n, is_spin_glass, cut, energy):
    bitstring, l, r = get_cut(theta, nodes, n)
    min_energy = -energy if is_spin_glass else energy  # same convention as spin_glass_solver
    return bitstring, float(cut), (l, r), float(min_energy)


def bls_refine(
    G,
    best_guess=None,
    is_spin_glass=False,
    time_limit=None,
    cycles=None,
    chains=None,
    seed=None,
    L0=None,
    L_max=None,
    T=1000,
    P0=0.8,
    Q=0.5,
    tenure_max=None,
):
    """
    Breakout Local Search from a warm start.

    G : networkx.Graph, dense numpy adjacency matrix, or scipy sparse matrix
        (read as its strict upper triangle).
    best_guess : warm start (bit string, int, list/array of bools); None starts
        each solve from a random partition.
    time_limit : seconds (default 10 when neither time_limit nor cycles is given).
    cycles : descent + perturbation cycles per chain. Give cycles (and seed),
        not a time limit, for exactly reproducible results.
    chains : independent parallel chains (default os.cpu_count()).
    L0, L_max, T, P0, Q, tenure_max : BLS parameters (paper defaults).

    Returns (bitstring, cut_value, (partition_0, partition_1), energy), like
    spin_glass_solver.
    """
    if isinstance(G, nx.Graph):
        nodes = list(G.nodes())
        n = len(nodes)
        U = to_scipy_sparse_upper_triangular(G, nodes, n)
        dense = None
    elif sp.issparse(G):
        n = G.shape[0]
        nodes = list(range(n))
        U = as_upper_csr(G)
        dense = None
    else:
        dense = np.asarray(G, dtype=opencl_context.dtype)
        n = dense.shape[0]
        nodes = list(range(n))
        U = None

    theta = _guess_to_theta(best_guess, n, seed)
    if n < 2:
        return _result(theta, nodes, n, is_spin_glass, 0.0, 0.0)

    if U is not None:
        S = symmetric_csr(U)
        graph = (None, S.data, S.indptr, S.indices, None, None)
    else:
        graph = (dense, None, None, None, None, None)

    theta = _bls(theta, graph, time_limit, cycles, chains, seed, L0, L_max, T, P0, Q, tenure_max)

    if U is not None:
        cut = compute_cut_sparse(theta, U.data, U.indptr, U.indices, n)
        energy = compute_energy_sparse(theta, U.data, U.indptr, U.indices, n)
    else:
        cut = compute_cut(theta, dense, n)
        energy = compute_energy(theta, dense, n)
    return _result(theta, nodes, n, is_spin_glass, cut, energy)


def bls_refine_streaming(
    G_func,
    nodes,
    best_guess=None,
    is_spin_glass=False,
    time_limit=None,
    cycles=None,
    chains=None,
    seed=None,
    L0=None,
    L_max=None,
    T=1000,
    P0=0.8,
    Q=0.5,
    tenure_max=None,
):
    """bls_refine for a numba-jitted weight function G_func(u, v) over nodes
    (each flip costs O(n) weight evaluations)."""
    n = len(nodes)
    theta = _guess_to_theta(best_guess, n, seed)
    if n < 2:
        return _result(theta, nodes, n, is_spin_glass, 0.0, 0.0)
    theta = _bls(theta, (None, None, None, None, G_func, nodes), time_limit, cycles, chains, seed,
                 L0, L_max, T, P0, Q, tenure_max)
    cut = compute_cut_streaming(theta, G_func, nodes, n)
    energy = compute_energy_streaming(theta, G_func, nodes, n)
    return _result(theta, nodes, n, is_spin_glass, cut, energy)


def spin_glass_solver_bls(
    G,
    is_spin_glass=True,
    bls_time_limit=None,
    bls_cycles=None,
    chains=None,
    seed=None,
    **warm_start_kwargs,
):
    """
    Warm start, then Breakout Local Search.

    The warm start is spin_glass_solver_hybrid for a networkx.Graph,
    spin_glass_solver_sparse for a scipy matrix and spin_glass_solver for a
    dense array; warm_start_kwargs (quality, repulsion_base, time_limit, ...)
    go to it. bls_time_limit / bls_cycles bound the BLS phase (default 10 s).
    Returns (bitstring, cut_value, (partition_0, partition_1), energy).
    """
    from .spin_glass_solver import spin_glass_solver
    from .spin_glass_solver_hybrid import spin_glass_solver_hybrid
    from .spin_glass_solver_sparse import spin_glass_solver_sparse

    if isinstance(G, nx.Graph):
        warm = spin_glass_solver_hybrid(G, is_spin_glass=is_spin_glass, seed=seed, **warm_start_kwargs)
    elif sp.issparse(G):
        warm = spin_glass_solver_sparse(G, is_spin_glass=is_spin_glass, seed=seed, **warm_start_kwargs)
    else:
        warm = spin_glass_solver(G, is_spin_glass=is_spin_glass, seed=seed, **warm_start_kwargs)

    return bls_refine(
        G,
        best_guess=warm[0],
        is_spin_glass=is_spin_glass,
        time_limit=bls_time_limit,
        cycles=bls_cycles,
        chains=chains,
        seed=seed,
    )
