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
    GREEDY_PROFILE_PASSES,
    anneal_endpoint_cdf,
    field_weights,
    symmetrize_profile,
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


@njit(cache=True)
def weighted_degrees(G_func, nodes, n):
    d = np.zeros(n, dtype=np.float64)
    for i in range(n):
        acc = 0.0
        for j in range(n):
            if j != i:
                acc += G_func(nodes[i], nodes[j])
        d[i] = acc
    return d


@njit(cache=True)
def greedy_cut_profile(G_func, nodes, d, n, passes, base_seed):
    """
    Best cut found at every subset size |S| = 0 .. n (as in maxcut_tfim.greedy_cut_profile), with
    weights streamed from G_func: O(passes * n^2) calls.

    Authors: Claude (Anthropic) and D. Strano
    """
    scale = 0.0
    for i in range(n):
        scale += abs(d[i])
    scale = 0.5 * scale / n
    profile = np.full(n + 1, -np.inf, dtype=np.float64)
    profile[0] = 0.0
    gain = np.empty(n, dtype=np.float64)
    noise = np.zeros(n, dtype=np.float64)
    used = np.zeros(n, dtype=np.bool_)
    for p in range(passes):
        rng = rng_init(base_seed, 0x7FFFFFFF, p)
        for i in range(n):
            gain[i] = d[i]
            used[i] = False
            if p > 0:
                rng, u = rng_uniform(rng)
                noise[i] = u * scale
        cut = 0.0
        for m in range(1, n + 1):
            decay = 1.0 - m / n
            best_i = -1
            best_v = -np.inf
            for i in range(n):
                if not used[i]:
                    v = gain[i] + noise[i] * decay
                    if v > best_v:
                        best_v = v
                        best_i = i
            used[best_i] = True
            cut += gain[best_i]
            for i in range(n):
                if i != best_i:
                    gain[i] -= 2.0 * G_func(nodes[best_i], nodes[i])
            if cut > profile[m]:
                profile[m] = cut

    return symmetrize_profile(profile)


# Written by Elara (OpenAI custom GPT) and improved by Dan Strano
@njit(cache=True)
def local_repulsion_choice(G_func, nodes, F, repulsion_base, n, m, s, rng):
    """
    Pick m nodes out of n, Boltzmann in the exact marginal cut gain d_i - 2 w(i, S):
    - Initial weights F = repulsion_base ** (d_i / 2) (the local field; see field_weights)
    - After choosing a node, its neighbors' weights are multiplied by repulsion_base ** -w
    The cut is symmetric under complement, so only the smaller side (min(m, n - m)) is built.
    """
    if (n - m) < m:
        m = n - m

    # First bit:
    node = s % n
    if m == 1:
        used = np.zeros(n, dtype=np.bool_)
        used[node] = True
        return used

    weights = F.copy()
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
def sample_round(G_func, nodes, F, shot_segment, thread_count, thresholds, n, repulsion_base, base_seed, rnd, solutions, energies):
    for i in prange(thread_count):
        s_offset = i * shot_segment
        for j in range(shot_segment):
            s = s_offset + j
            rng = rng_init(base_seed, rnd, s)

            # First dimension: Hamming weight
            rng, u = rng_uniform(rng)
            m = sample_mag_u(thresholds, u) + 1  # CDF index i is Hamming weight i + 1

            # Second dimension: permutation within Hamming weight
            sample = local_repulsion_choice(G_func, nodes, F, repulsion_base, n, m, s, rng)
            energy = compute_cut_diff_between_streaming(solutions[i], sample, G_func, nodes, n)

            if energy > 0.0:
                energies[i] += energy
                solutions[i] = sample


def sample_measurement(G_func, nodes, F, shots, thread_count, thresholds, n, repulsion_base, is_spin_glass, base_seed, deadline):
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

        sample_round(G_func, nodes, F, shot_segment, thread_count, thresholds, n, repulsion_base, base_seed, rnd, solutions, energies)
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

    thread_count = os.cpu_count() ** 2

    base_seed = resolve_seed(seed)

    # Hamming weight: the end of the transverse-field anneal (paramagnet at h0 -> best-cut sector at h_end)
    nodes_arr = np.asarray(nodes)
    d = weighted_degrees(G_func, nodes_arr, n_qubits)
    cum_prob = anneal_endpoint_cdf(
        greedy_cut_profile(G_func, nodes_arr, d, n_qubits, GREEDY_PROFILE_PASSES, base_seed), n_qubits, quality, anneal_t, anneal_h
    )
    F = field_weights(d, repulsion_base)

    best_solution, best_value = sample_measurement(
        G_func, nodes, F, shots, thread_count, cum_prob, n_qubits, repulsion_base, is_spin_glass, base_seed, deadline
    )

    bit_string, l, r = get_cut(best_solution, nodes, n_qubits)

    if best_value < 0.0:
        # Best cut is trivial partition, all/empty
        return "0" * n_qubits, 0.0, (nodes, [])

    return bit_string, best_value, (l, r)
