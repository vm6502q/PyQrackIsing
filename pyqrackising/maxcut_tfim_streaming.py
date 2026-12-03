import networkx as nx
import numpy as np
from numba import njit, prange
import os
import time

from .maxcut_tfim_util import (
    compute_cut_streaming,
    compute_energy_streaming,
    compute_cut_diff_between_streaming,
    get_cut,
    get_cut_base,
    heuristic_threshold,
    init_thresholds,
    maxcut_hamming_cdf,
    opencl_context,
    bit_pick_u,
    resolve_seed,
    rng_init,
    rng_uniform,
    sample_mag_u,
)


epsilon = opencl_context.epsilon
dtype = opencl_context.dtype


@njit(cache=True)
def update_repulsion_choice(G_func, nodes, weights, n, node, repulsion_base):
    # Select node
    weights[node] = 0.0

    if abs(1.0 - repulsion_base) <= epsilon:
        return

    # Repulsion: penalize neighbors
    for nbr in range(n):
        if weights[nbr] == 0.0:
            continue
        weights[nbr] *= repulsion_base ** (-G_func(nodes[node], nodes[nbr]))


# Written by Elara (OpenAI custom GPT) and improved by Dan Strano
@njit(cache=True)
def local_repulsion_choice(G_func, nodes, repulsion_base, n, m, s, rng):
    """
    Pick m nodes out of n with repulsion bias:
    - High-degree nodes are already less likely
    - After choosing a node, its neighbors' probabilities are further reduced
    """

    # First bit:
    node = s % n
    if m == 1:
        used = np.zeros(n, dtype=np.bool_)
        used[node] = True
        return used

    weights = np.ones(n, dtype=np.float64)
    update_repulsion_choice(G_func, nodes, weights, n, node, repulsion_base)

    for _ in range(1, m - 1):
        rng, u = rng_uniform(rng)
        node = bit_pick_u(weights, n, u)
        update_repulsion_choice(G_func, nodes, weights, n, node, repulsion_base)

    rng, u = rng_uniform(rng)
    node = bit_pick_u(weights, n, u)
    weights[node] = 0.0

    return weights == 0.0


@njit(parallel=True, cache=True)
def sample_round(G_func, nodes, shot_segment, thread_count, thresholds, n, repulsion_base, base_seed, rnd, solutions, energies):
    for i in prange(thread_count):
        s_offset = i * shot_segment
        for j in range(shot_segment):
            s = s_offset + j
            rng = rng_init(base_seed, rnd, s)

            # First dimension: Hamming weight
            rng, u = rng_uniform(rng)
            m = sample_mag_u(thresholds, u)

            # Second dimension: permutation within Hamming weight
            sample = local_repulsion_choice(G_func, nodes, repulsion_base, n, m, s, rng)
            energy = compute_cut_diff_between_streaming(solutions[i], sample, G_func, nodes, n)

            if energy > 0.0:
                energies[i] += energy
                solutions[i] = sample


def sample_measurement(G_func, nodes, shots, thread_count, thresholds, n, repulsion_base, is_spin_glass, base_seed, deadline):
    # Rounds run from Python so a time limit can stop between them.
    shot_segment = (max(1, shots >> 1) + thread_count - 1) // thread_count
    shots = shot_segment * thread_count

    solutions = np.zeros((thread_count, n), dtype=np.bool_)
    best_solution = solutions[0].copy()
    if is_spin_glass:
        best_energy = compute_energy_streaming(best_solution, G_func, nodes, n)
        energies = np.full(thread_count, best_energy, dtype=dtype)
    else:
        best_energy = 0.0
        energies = np.zeros(thread_count, dtype=dtype)

    rnd = 0
    improved = True
    while improved and (rnd == 0 or time.perf_counter() < deadline):
        improved = False

        sample_round(G_func, nodes, shot_segment, thread_count, thresholds, n, repulsion_base, base_seed, rnd, solutions, energies)
        rnd += 1

        best_index = np.argmax(energies)
        energy = energies[best_index]

        if energy == float("inf"):
            best_indices = []
            for idx, e in enumerate(energies):
                if e == float("inf"):
                    best_indices.append(idx)
            best_index = best_indices[0]
            for idx in best_indices[1:]:
                e = compute_cut_diff_between_streaming(solutions[best_index], solutions[idx], G_func, nodes, n)
                if e > 0.0:
                    best_index = idx
                    improved = True
            best_solution = solutions[best_index].copy()

        if is_spin_glass:
            energy *= 2.0

        if energy > best_energy:
            best_energy = energy
            best_solution = solutions[best_index].copy()
            improved = True

    return best_solution, best_energy


@njit(parallel=True, cache=True)
def init_J_and_z(G_func, nodes, G_min, repulsion_base):
    n_qubits = len(nodes)
    degrees = np.empty(n_qubits, dtype=np.uint32)
    J_eff = np.empty(n_qubits, dtype=np.float64)
    for n in prange(n_qubits):
        degree = 0
        J = 0.0
        for m in range(n_qubits):
            val = G_func(nodes[n], nodes[m]) - G_min
            if val <= epsilon:
                continue
            degree += 1
            J += val
        if degree > 0:
            J = -J / degree
        degrees[n] = degree
        J_eff[n] = J

    return J_eff, degrees


@njit(cache=True)
def find_G_min(G_func, nodes, n_nodes):
    G_min = float("inf")
    for i in range(n_nodes):
        u = nodes[i]
        for j in range(i + 1, n_nodes):
            v = nodes[j]
            val = G_func(u, v)
            if val < G_min:
                G_min = val

    return G_min


@njit(cache=True)
def exact_maxcut(G_func, n):
    """Brute-force exact MAXCUT solver using Numba JIT."""
    max_cut = -1.0
    best_mask = 0

    # Enumerate all 2^n possible bitstrings
    for mask in range(1 << n):
        cut = 0.0
        for i in range(n):
            bi = (mask >> i) & 1
            for j in range(i + 1, n):
                if bi != ((mask >> j) & 1):
                    cut += G_func(i, j)
        if cut > max_cut:
            max_cut = cut
            best_mask = mask

    # Reconstruct best bitstring
    best_bits = np.zeros(n, dtype=np.bool_)
    for i in range(n):
        best_bits[i] = (best_mask >> i) & 1

    return best_bits, max_cut


@njit(cache=True)
def exact_spin_glass(G_func, n):
    """Brute-force exact spin-glass solver using Numba JIT."""
    max_cut = -1.0
    best_mask = 0

    # Enumerate all 2^n possible bitstrings
    for mask in range(1 << n):
        cut = 0.0
        for i in range(n):
            bi = (mask >> i) & 1
            for j in range(i + 1, n):
                val = G_func(i, j)
                cut += -val if bi == ((mask >> j) & 1) else val  # spin-glass energy: +w across the cut (was reversed)
        if cut > max_cut:
            max_cut = cut
            best_mask = mask

    # Reconstruct best bitstring
    best_bits = np.zeros(n, dtype=np.bool_)
    for i in range(n):
        best_bits[i] = (best_mask >> i) & 1

    return best_bits, max_cut


def maxcut_tfim_streaming(
    G_func,
    nodes,
    quality=None,
    shots=None,
    is_spin_glass=False,
    anneal_t=None,
    anneal_h=None,
    repulsion_base=None,
    seed=None,
    time_limit=None,
):
    """seed, time_limit: as for maxcut_tfim."""
    deadline = float("inf") if time_limit is None else time.perf_counter() + time_limit
    n_qubits = len(nodes)

    if n_qubits < heuristic_threshold:
        best_solution, best_value = exact_spin_glass(G_func, n_qubits) if is_spin_glass else exact_maxcut(G_func, n_qubits)
        bit_string, l, r = get_cut(best_solution, nodes, n_qubits)

        if best_value < 0.0:
            # Best cut is trivial partition, all/empty
            return "0" * n_qubits, 0.0, (nodes, [])

        return bit_string, best_value, (l, r)

    if quality is None:
        quality = 6

    if shots is None:
        # Number of measurement shots
        shots = n_qubits << quality

    if anneal_t is None:
        anneal_t = 8.0

    if anneal_h is None:
        anneal_h = 8.0

    if repulsion_base is None:
        repulsion_base = 5.0

    G_min = find_G_min(G_func, nodes, n_qubits)

    thread_count = os.cpu_count() ** 2

    J_eff, degrees = init_J_and_z(G_func, nodes, G_min, repulsion_base)
    cum_prob = maxcut_hamming_cdf(init_thresholds(n_qubits), n_qubits, J_eff, degrees, quality, anneal_t, anneal_h)

    degrees = None
    J_eff = None

    best_solution, best_value = sample_measurement(
        G_func, nodes, shots, thread_count, cum_prob, n_qubits, repulsion_base, is_spin_glass, resolve_seed(seed), deadline
    )

    bit_string, l, r = get_cut(best_solution, nodes, n_qubits)

    if best_value < 0.0:
        # Best cut is trivial partition, all/empty
        return "0" * n_qubits, 0.0, (nodes, [])

    return bit_string, best_value, (l, r)
