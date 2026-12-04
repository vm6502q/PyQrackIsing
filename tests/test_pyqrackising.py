# Regression and correctness tests for PyQrackIsing (CPU paths; no OpenCL needed).
# Run with:  python -m pytest -q tests
import itertools
import time

import networkx as nx
import numpy as np
import pytest
import scipy.sparse as sp
from numba import njit

from pyqrackising import (
    maxcut_tfim,
    maxcut_tfim_sparse,
    maxcut_tfim_streaming,
    qubo_to_ising,
    solve_ising,
    solve_qubo,
    spin_glass_solver,
    spin_glass_solver_sparse,
    spin_glass_solver_streaming,
)
from pyqrackising.maxcut_tfim_util import (
    as_upper_csr,
    compute_cut,
    compute_energy,
    pad_split4,
    symmetric_csr,
)
import importlib

# The package re-exports functions under their module names, so fetch modules explicitly.
mts = importlib.import_module("pyqrackising.maxcut_tfim_sparse")
ls = importlib.import_module("pyqrackising.local_search")


# --------------------------------------------------------------- fixtures

def unique_pair_graph(n=30):
    """No single flip of the all-zero state improves the cut; flipping (5, 6)
    gains 6, and every other pair gains at most 3."""
    G = np.zeros((n, n), np.float32)

    def w(i, j, v):
        G[i, j] = G[j, i] = v

    w(5, 6, -10)
    w(5, 20, 3)
    w(6, 21, 3)
    w(20, 22, -5)
    w(21, 23, -5)
    return G


def random_weighted(n, p, seed):
    rng = np.random.default_rng(seed)
    G = nx.gnp_random_graph(n, p, seed=seed)
    for u, v in G.edges():
        G[u][v]["weight"] = float(rng.choice([-2.0, -1.0, 1.0, 1.5, 3.0]))
    return G


_STREAM_G = unique_pair_graph()


@njit
def _stream_func(u, v):
    return _STREAM_G[u, v]


def cut_of(bits, G):
    th = np.array([b == "1" for b in bits])
    return float(compute_cut(th, G, len(th)))


# --------------------------------------------------------------- bug regressions

def graphs_for(G):
    """The same graph in all three local-search representations."""
    n = G.shape[0]
    S = symmetric_csr(as_upper_csr(sp.csr_matrix(G)))
    return {
        "dense": (G, None, None, None, None, None),
        "sparse": (None, S.data, S.indptr, S.indices, None, None),
        "streaming": (None, None, None, None, _stream_func, np.arange(n)),
    }


@pytest.mark.parametrize("rep", ["dense", "sparse", "streaming"])
def test_double_flip_finds_unique_improving_pair(rep):
    # (the former per-thread search kept each thread's LAST pair, not its best)
    G = unique_pair_graph()
    theta = np.zeros(G.shape[0], np.bool_)
    e, st = ls.best_double_flip(theta, False, *graphs_for(G)[rep])
    assert e == pytest.approx(6.0) and sorted(np.flatnonzero(st)) == [5, 6]


@pytest.mark.parametrize("rep", ["dense", "sparse", "streaming"])
def test_gray_optimization_reports_zero_at_local_optimum(rep):
    # (the former dense/streaming versions accumulated into np.empty)
    G = unique_pair_graph()
    theta = np.zeros(G.shape[0], np.bool_)
    for _ in range(5):
        junk = [np.full(k, 1234.5, np.float32) for k in (8, 16, 64)]  # dirty the allocator
        del junk
        e, _ = ls.gray_optimization(np.tile(theta, (8, 1)), np.zeros(8), 1024, False, *graphs_for(G)[rep])
        assert e == 0.0


@pytest.mark.parametrize("length,seg", [(31 * 31, (31 * 31 + 3) >> 2), (10, 3), (16, 4), (1, 1)])
def test_pad_split4_handles_any_length(length, seg):
    a = np.arange(length, dtype=np.float32) + 1
    parts = pad_split4(a, seg)
    assert len(parts) == 4 and all(p.shape == (seg,) for p in parts)
    flat = np.concatenate(parts)
    assert np.array_equal(flat[:length], a) and not flat[length:].any()


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_sparse_init_J_and_z_matches_elementwise_definition(seed):
    G = random_weighted(60, 0.1, seed)
    U = as_upper_csr(nx.to_scipy_sparse_array(G, weight="weight"))
    D = U.toarray()
    G_min = D.min()
    eps = mts.epsilon
    J_ref = np.empty(60)
    z_ref = np.empty(60, np.uint32)
    for r in range(60):
        vals = D[r] - G_min
        mask = vals > eps
        z_ref[r] = mask.sum()
        J_ref[r] = -vals[mask].sum() / z_ref[r] if z_ref[r] else 0.0
    J, z = mts.init_J_and_z(U, 5.0)
    assert np.array_equal(z, z_ref)
    assert np.allclose(J, J_ref)


def test_sparse_spin_glass_sampler_returns_value_of_returned_bits():
    G = random_weighted(48, 0.15, 3)
    U = as_upper_csr(nx.to_scipy_sparse_array(G, weight="weight"))
    bits, value, _ = maxcut_tfim_sparse(U, quality=3, is_spin_glass=True, is_maxcut_gpu=False, seed=1)
    if value > 0:
        assert value == pytest.approx(cut_of(bits, U.toarray() + U.toarray().T), rel=1e-5)


@pytest.mark.parametrize("solver", ["dense", "sparse", "streaming"])
def test_small_spin_glass_exact_path_finds_the_optimum(solver):
    # below heuristic_threshold the solvers brute-force; this used the reversed sign
    rng = np.random.default_rng(0)
    G = nx.random_regular_graph(3, 12, seed=1)
    for u, v in G.edges():
        G[u][v]["weight"] = float(rng.choice([-1, 1]))
    D = nx.to_numpy_array(G, dtype=np.float32)
    best = max(compute_energy(np.array(b, bool), D, 12) for b in itertools.product([0, 1], repeat=12))
    if solver == "dense":
        bits = spin_glass_solver(G, is_spin_glass=True, is_maxcut_gpu=False)[0]
    elif solver == "sparse":
        bits = spin_glass_solver_sparse(G, is_spin_glass=True, is_maxcut_gpu=False)[0]
    else:
        Dj = D.copy()

        @njit
        def f(u, v):
            return Dj[u, v]

        bits = spin_glass_solver_streaming(f, list(range(12)), is_spin_glass=True)[0]
    th = np.array([c == "1" for c in bits])
    assert compute_energy(th, D, 12) == pytest.approx(best)


def test_gray_helpers_stay_in_bounds_for_partial_last_block():
    # n = 70: the last 64-bit block holds only 6 bits. gray_code_next used to
    # flip index offset + log2(diff) >= n (an out-of-bounds write; it crashed
    # spin_glass_solver_hybrid on G22), and gray_mutation shifted by >= 64.
    from pyqrackising.maxcut_tfim_util import gray_code_next, gray_mutation
    state = np.zeros(70, np.bool_)
    assert gray_code_next(state, 63, 64) == -1 and not state.any()  # would flip bit 70
    assert gray_code_next(state, 0, 64) == 64 and state[64]
    rng = np.random.default_rng(0)
    seed_bits = rng.random(70) < 0.5
    for idx in (0, 1, 5, 2**40 + 3, 2**62 - 1):
        for offset in (0, 64):
            got = gray_mutation(idx, seed_bits, offset)
            ref = seed_bits.copy()
            g = idx ^ (idx >> 1)
            for i in range(64):
                j = 70 - offset - 1 - i
                if j < 0:
                    break
                ref[j] ^= bool((g >> i) & 1)
            assert np.array_equal(got, ref)


# --------------------------------------------------------------- gain-based sparse local search

@pytest.mark.parametrize("is_spin_glass", [False, True])
@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("rep", ["dense", "sparse"])
def test_local_search_kernels_match_brute_force(is_spin_glass, seed, rep):
    G = random_weighted(40, 0.12, seed)
    Dm = nx.to_numpy_array(G, weight="weight").astype(np.float32)
    graph = graphs_for(Dm)[rep] if rep != "streaming" else None
    n = 40
    theta = np.random.default_rng(seed).random(n) < 0.5
    value = (lambda t: compute_energy(t, Dm, n)) if is_spin_glass else (lambda t: compute_cut(t, Dm, n))
    v0 = value(theta)

    def flipped(*idx):
        t = theta.copy()
        for i in idx:
            t[i] = not t[i]
        return value(t)

    best1 = max(flipped(i) for i in range(n)) - v0
    best2 = max(flipped(i, j) for i in range(n) for j in range(i + 1, n)) - v0
    e1, st1 = ls.best_single_flip(theta, is_spin_glass, *graph)
    e2, st2 = ls.best_double_flip(theta, is_spin_glass, *graph)
    assert e1 == pytest.approx(best1, abs=1e-4) and value(st1) - v0 == pytest.approx(e1, abs=1e-4)
    assert e2 == pytest.approx(best2, abs=1e-4) and value(st2) - v0 == pytest.approx(e2, abs=1e-4)

    seeds, deltas = ls.pick_gray_seeds(theta, 4, 2, is_spin_glass, *graph)
    for sd, d in zip(seeds, deltas):
        assert value(sd) - v0 == pytest.approx(d, abs=1e-4)
    e3, st3 = ls.gray_optimization(seeds.copy(), deltas, 256, is_spin_glass, *graph)
    assert value(st3) - v0 == pytest.approx(e3, abs=1e-4)  # gain is relative to theta, not to the seed


# --------------------------------------------------------------- end to end

_E2E_D = nx.to_numpy_array(random_weighted(60, 0.1, 5), weight="weight")


@njit
def _e2e_func(u, v):
    return _E2E_D[u, v]


@pytest.mark.parametrize("is_spin_glass", [False, True])
@pytest.mark.parametrize("solver", ["dense", "sparse", "streaming"])
def test_solvers_report_values_of_returned_bitstrings(is_spin_glass, solver):
    G = random_weighted(60, 0.1, 5)
    D = _E2E_D
    if solver == "dense":
        out = spin_glass_solver(G, quality=3, is_maxcut_gpu=False, is_spin_glass=is_spin_glass, seed=3)
    elif solver == "sparse":
        out = spin_glass_solver_sparse(G, quality=3, is_maxcut_gpu=False, is_spin_glass=is_spin_glass, seed=3)
    else:
        out = spin_glass_solver_streaming(_e2e_func, list(range(60)), quality=3, is_spin_glass=is_spin_glass, seed=3)
    bits, cut, _, energy = out
    th = np.array([b == "1" for b in bits])
    assert cut == pytest.approx(compute_cut(th, D, 60), abs=1e-3)
    e = compute_energy(th, D, 60)
    assert energy == pytest.approx(-e if is_spin_glass else e, abs=1e-3)  # (MaxCut mode keeps its + sign)


def test_seed_makes_solves_reproducible():
    G = nx.random_regular_graph(3, 120, seed=7)
    for f in (maxcut_tfim, maxcut_tfim_sparse):
        a = f(G, quality=3, is_maxcut_gpu=False, seed=11)
        b = f(G, quality=3, is_maxcut_gpu=False, seed=11)
        assert a[0] == b[0] and a[1] == b[1]
    np.random.seed(5)
    a = maxcut_tfim(G, quality=3, is_maxcut_gpu=False)
    np.random.seed(5)
    b = maxcut_tfim(G, quality=3, is_maxcut_gpu=False)
    assert a[0] == b[0]
    a = spin_glass_solver_streaming(_stream_func, list(range(30)), quality=2, seed=2)
    b = spin_glass_solver_streaming(_stream_func, list(range(30)), quality=2, seed=2)
    assert a[0] == b[0]


def test_time_limit_is_respected():
    G = random_weighted(600, 0.05, 9)
    spin_glass_solver_sparse(G, quality=1, is_maxcut_gpu=False, seed=1, time_limit=0.01)  # JIT warm-up
    t = time.perf_counter()
    bits, cut, _, _ = spin_glass_solver_sparse(G, quality=4, is_maxcut_gpu=False, seed=1, time_limit=1.0)
    elapsed = time.perf_counter() - t
    assert len(bits) == 600
    assert elapsed < 6.0  # deadline is checked between rounds/steps, so allow one step of overrun


# --------------------------------------------------------------- QUBO / Ising

def brute(fn, n):
    best = None
    for xs in itertools.product([0, 1], repeat=n):
        v = fn(np.array(xs))
        best = v if best is None or v < best else best
    return best


@pytest.mark.parametrize("sparse", [False, True])
def test_qubo_to_ising_is_exact(sparse):
    rng = np.random.default_rng(0)
    Q = rng.normal(size=(8, 8))
    Qin = sp.csr_matrix(Q) if sparse else Q
    J, h, off = qubo_to_ising(Qin)
    Jd = J.toarray() if sp.issparse(J) else J
    for xs in itertools.product([0, 1], repeat=8):
        x = np.array(xs, float)
        s = 1 - 2 * x
        assert x @ Q @ x == pytest.approx(s @ Jd @ s + h @ s + off, abs=1e-9)


@pytest.mark.parametrize("sparse", [False, True])
def test_solve_qubo_and_ising_reach_brute_force_optimum_on_small_problems(sparse):
    rng = np.random.default_rng(1)
    n = 10
    Q = rng.normal(size=(n, n))
    x, val = solve_qubo(sp.csr_matrix(Q) if sparse else Q, seed=1)
    assert val == pytest.approx(x.astype(float) @ Q @ x.astype(float))
    assert val == pytest.approx(brute(lambda z: float(z @ Q @ z), n), abs=1e-6)

    J = np.triu(rng.normal(size=(n, n)), 1)
    h = rng.normal(size=n)
    spins, e = solve_ising(sp.csr_matrix(J) if sparse else J, h, seed=1)
    assert e == pytest.approx(float(spins @ J @ spins + h @ spins))
    ref = brute(lambda z: float((1 - 2 * z) @ J @ (1 - 2 * z) + h @ (1 - 2 * z)), n)
    assert e == pytest.approx(ref, abs=1e-6)


def test_solve_qubo_large_reports_exact_value():
    rng = np.random.default_rng(2)
    n = 60
    Q = sp.random(n, n, density=0.08, random_state=3, data_rvs=lambda k: rng.normal(size=k)).tocsr()
    x, val = solve_qubo(Q, quality=3, is_maxcut_gpu=False, seed=4)
    xf = x.astype(float)
    assert val == pytest.approx(float(xf @ (Q @ xf)))
    assert val <= 0.0  # x = 0 already achieves 0


# --------------------------------------------------------------- Breakout Local Search

from pyqrackising import bls_refine, bls_refine_streaming, spin_glass_solver_bls  # noqa: E402

_BLS_D = nx.to_numpy_array(random_weighted(18, 0.3, 11), weight="weight").astype(np.float32)


@njit
def _bls_func(u, v):
    return _BLS_D[u, v]


@pytest.mark.parametrize("is_spin_glass", [False, True])
@pytest.mark.parametrize("rep", ["dense", "sparse", "streaming"])
def test_bls_reaches_brute_force_optimum(is_spin_glass, rep):
    D = _BLS_D
    n = D.shape[0]
    f = compute_energy if is_spin_glass else compute_cut
    best = max(f(np.array(b, bool), D, n) for b in itertools.product([0, 1], repeat=n))
    if rep == "dense":
        out = bls_refine(D, is_spin_glass=is_spin_glass, cycles=300, chains=2, seed=1)
    elif rep == "sparse":
        out = bls_refine(sp.csr_matrix(D), is_spin_glass=is_spin_glass, cycles=300, chains=2, seed=1)
    else:
        out = bls_refine_streaming(_bls_func, list(range(n)), is_spin_glass=is_spin_glass, cycles=300, chains=2, seed=1)
    bits, cut, _, energy = out
    th = np.array([c == "1" for c in bits])
    assert f(th, D, n) == pytest.approx(best)
    assert cut == pytest.approx(compute_cut(th, D, n))
    e = compute_energy(th, D, n)
    assert energy == pytest.approx(-e if is_spin_glass else e)


def test_bls_reproducible_and_never_worse_than_warm_start():
    G = random_weighted(300, 0.03, 4)
    D = nx.to_numpy_array(G, weight="weight")
    warm = "".join("1" if b else "0" for b in np.random.default_rng(0).random(300) < 0.5)
    w_cut = compute_cut(np.array([c == "1" for c in warm]), D, 300)
    a = bls_refine(G, best_guess=warm, cycles=50, chains=3, seed=7)
    b = bls_refine(G, best_guess=warm, cycles=50, chains=3, seed=7)
    assert a[0] == b[0] and a[1] == b[1]
    assert a[1] >= w_cut
    assert a[1] == pytest.approx(compute_cut(np.array([c == "1" for c in a[0]]), D, 300))


def test_spin_glass_solver_bls_pipeline_and_time_limit():
    G = random_weighted(120, 0.05, 6)
    t = time.perf_counter()
    bits, cut, _, _ = spin_glass_solver_bls(G, is_spin_glass=False, bls_time_limit=1.0, quality=2, is_maxcut_gpu=False, seed=2)
    assert time.perf_counter() - t < 60
    D = nx.to_numpy_array(G, weight="weight")
    assert cut == pytest.approx(compute_cut(np.array([c == "1" for c in bits]), D, 120))


# --------------------------------------------------------------- memory-bounded local search

_LEAN_D = np.random.default_rng(21).normal(size=(37, 37))
_LEAN_D = np.triu(_LEAN_D * (np.random.default_rng(22).random((37, 37)) < 0.3), 1)
_LEAN_D = (_LEAN_D + _LEAN_D.T).astype(np.float64)


@njit
def _lean_func(u, v):
    return _LEAN_D[u, v]


@pytest.mark.parametrize("is_spin_glass", [False, True])
@pytest.mark.parametrize("block", [1, 7, 37, 1000])
@pytest.mark.parametrize("rep", ["dense", "streaming"])
def test_blocked_gain_kernels_match_cached_and_brute_force(is_spin_glass, block, rep):
    D = _LEAN_D
    n = D.shape[0]
    graph = (D, None, None, None, None, None) if rep == "dense" else (None, None, None, None, _lean_func, np.arange(n))
    theta = np.random.default_rng(block).random(n) < 0.5
    value = (lambda t: compute_energy(t, D, n)) if is_spin_glass else (lambda t: compute_cut(t, D, n))
    v0 = value(theta)
    e1, s1 = ls.best_single_flip(theta, is_spin_glass, *graph)
    b1, t1 = ls.best_single_flip_blocked(theta, is_spin_glass, *graph)
    e2, s2 = ls.best_double_flip(theta, is_spin_glass, *graph)
    b2, t2 = ls.best_double_flip_blocked(theta, is_spin_glass, block, *graph)
    best2 = max(value(np.where(np.isin(np.arange(n), [i, j]), ~theta, theta)) for i in range(n) for j in range(i + 1, n)) - v0
    assert b1 == pytest.approx(e1) and value(t1) - v0 == pytest.approx(b1, abs=1e-9)
    assert b2 == pytest.approx(e2) and b2 == pytest.approx(best2, abs=1e-9)
    assert value(t2) - v0 == pytest.approx(b2, abs=1e-9)


@pytest.mark.parametrize("n,tc,mult", [(70, 4, 2), (1100, 16, 16)])  # the second needs two chunks
def test_chunked_gray_seed_selection_matches_full_ranking(n, tc, mult):
    G = random_weighted(n, 6.0 / n, 3)
    S = symmetric_csr(as_upper_csr(nx.to_scipy_sparse_array(G, weight="weight")))
    graph = (None, S.data, S.indptr, S.indices, None, None)
    theta = np.random.default_rng(1).random(n) < 0.5
    seeds, deltas = ls.pick_gray_seeds(theta, tc, mult, False, *graph)
    block_size = tc * mult
    seed_count = block_size * ((n + 63) >> 6)
    all_d = ls._gray_seed_deltas(theta, 0, seed_count, block_size, False, *graph)
    assert np.allclose(deltas, np.sort(all_d)[::-1][:tc])
    D = nx.to_numpy_array(G, weight="weight")
    for sd, d in zip(seeds, deltas):
        assert compute_cut(sd, D, n) - compute_cut(theta, D, n) == pytest.approx(d, abs=1e-6)


def test_streaming_solver_gain_block_reproduces_cached_solve():
    nodes = list(range(_LEAN_D.shape[0] + 0))
    a = spin_glass_solver_streaming(_lean_func, nodes, quality=2, seed=4, is_spin_glass=True)
    b = spin_glass_solver_streaming(_lean_func, nodes, quality=2, seed=4, is_spin_glass=True, gain_block=5)
    assert a[0] == b[0] and a[3] == pytest.approx(b[3])
