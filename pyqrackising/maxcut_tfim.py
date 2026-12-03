import networkx as nx
import numpy as np
from numba import njit, prange
import os
import time

from .maxcut_tfim_util import (
    compute_cut,
    compute_energy,
    compute_cut_diff_between,
    convert_bool_to_uint,
    get_cut,
    get_cut_base,
    heuristic_threshold,
    init_thresholds,
    make_G_m_buf,
    make_theta_buf,
    maxcut_hamming_cdf,
    opencl_context,
    sample_mag,
    setup_opencl,
    bit_pick_u,
    repulsion_table,
    resolve_seed,
    rng_init,
    rng_uniform,
    sample_mag_u,
)

IS_OPENCL_AVAILABLE = True
try:
    import pyopencl as cl
except ImportError:
    IS_OPENCL_AVAILABLE = False


epsilon = opencl_context.epsilon
dtype = opencl_context.dtype


@njit(cache=True)
def update_repulsion_choice(G_m, R, use_table, weights, n, node, repulsion_base):
    # Select node
    weights[node] = 0.0

    if abs(1.0 - repulsion_base) <= epsilon:
        return

    # Repulsion: penalize neighbors (R = repulsion_base ** -G_m, precomputed when it fits)
    if use_table:
        weights *= R[node]
    else:
        weights *= repulsion_base ** (-G_m[node])


# Written by Elara (OpenAI custom GPT) and improved by Dan Strano
@njit(cache=True)
def local_repulsion_choice(G_m, R, use_table, repulsion_base, n, m, s, rng):
    """
    Pick m nodes out of n with repulsion bias:
    - High-degree nodes are already less likely
    - After choosing a node, its neighbors' probabilities are further reduced
    rng is this shot's counter-based generator state (see maxcut_tfim_util).
    """

    # First bit:
    node = s % n
    if m == 1:
        used = np.zeros(n, dtype=np.bool_)
        used[node] = True
        return used

    weights = np.ones(n, dtype=np.float64)
    update_repulsion_choice(G_m, R, use_table, weights, n, node, repulsion_base)

    for _ in range(1, m - 1):
        rng, u = rng_uniform(rng)
        node = bit_pick_u(weights, n, u)
        update_repulsion_choice(G_m, R, use_table, weights, n, node, repulsion_base)

    rng, u = rng_uniform(rng)
    node = bit_pick_u(weights, n, u)
    weights[node] = 0.0

    return weights == 0.0


@njit(parallel=True, cache=True)
def sample_round(G_m, R, use_table, shot_segment, thread_count, thresholds, repulsion_base, base_seed, rnd, solutions, energies):
    n = len(G_m)
    for i in prange(thread_count):
        s_offset = i * shot_segment
        for j in range(shot_segment):
            s = s_offset + j
            rng = rng_init(base_seed, rnd, s)

            # First dimension: Hamming weight
            rng, u = rng_uniform(rng)
            m = sample_mag_u(thresholds, u)

            # Second dimension: permutation within Hamming weight
            sample = local_repulsion_choice(G_m, R, use_table, repulsion_base, n, m, s, rng)
            energy = compute_cut_diff_between(solutions[i], sample, G_m, n)

            if energy > 0.0:
                energies[i] += energy
                solutions[i] = sample


def sample_measurement(G_m, R, use_table, shots, thread_count, thresholds, repulsion_base, is_spin_glass, base_seed, deadline):
    # Rounds run from Python so a time limit can stop between them; each
    # round is the same parallel chain sweep as before.
    shot_segment = (max(1, shots >> 1) + thread_count - 1) // thread_count
    shots = shot_segment * thread_count
    n = len(G_m)

    solutions = np.zeros((thread_count, n), dtype=np.bool_)
    best_solution = solutions[0].copy()
    if is_spin_glass:
        best_energy = compute_energy(best_solution, G_m, n)
        energies = np.full(thread_count, best_energy, dtype=dtype)
    else:
        best_energy = 0.0
        energies = np.zeros(thread_count, dtype=dtype)

    rnd = 0
    improved = True
    while improved and (rnd == 0 or time.perf_counter() < deadline):
        improved = False

        sample_round(G_m, R, use_table, shot_segment, thread_count, thresholds, repulsion_base, base_seed, rnd, solutions, energies)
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
                e = compute_cut_diff_between(solutions[best_index], solutions[idx], G_m, n)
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
def shot_loop(G_m, R, use_table, thresholds, repulsion_base, n, shots, solutions, base_seed, rnd):
    for s in prange(shots):
        rng = rng_init(base_seed, rnd, s)
        # First dimension: Hamming weight
        rng, u = rng_uniform(rng)
        m = sample_mag_u(thresholds, u)
        # Second dimension: permutation within Hamming weight
        solutions[s] = local_repulsion_choice(G_m, R, use_table, repulsion_base, n, m, s, rng)


def sample_for_opencl(
    G_m,
    R,
    use_table,
    G_m_buf,
    shots,
    thresholds,
    repulsion_base,
    is_spin_glass,
    is_segmented,
    segment_size,
    theta_segment_size,
    base_seed,
    deadline,
):
    shots = ((max(1, shots >> 1) + 31) >> 5) << 5
    n = len(G_m)

    solutions = np.empty((shots, n), dtype=np.bool_)

    best_solution = np.zeros(n, dtype=np.bool_)
    best_energy = compute_energy(best_solution, G_m, n) if is_spin_glass else 0.0

    opencl_args = setup_opencl(
        shots,
        shots,
        np.array([n, shots, is_spin_glass, segment_size, theta_segment_size], dtype=np.int32),
    )

    rnd = 0
    improved = True
    while improved and (rnd == 0 or time.perf_counter() < deadline):
        improved = False
        shot_loop(G_m, R, use_table, thresholds, repulsion_base, n, shots, solutions, base_seed, rnd)
        rnd += 1
        solution, energy = run_cut_opencl(best_energy, solutions, G_m_buf, is_segmented, *opencl_args)
        if energy > best_energy:
            best_energy = energy
            best_solution = solution
            improved = True

    if is_spin_glass:
        best_energy = compute_cut(best_solution, G_m, n)

    return best_solution, float(best_energy)


@njit(parallel=True, cache=True)
def init_J_and_z(G_m, repulsion_base):
    G_min = G_m.min()
    n_qubits = len(G_m)
    degrees = np.empty(n_qubits, dtype=np.uint32)
    J_eff = np.empty(n_qubits, dtype=np.float64)
    for n in prange(n_qubits):
        degree = 0
        J = 0.0
        for m in range(n_qubits):
            val = G_m[n, m] - G_min
            if val <= epsilon:
                continue
            degree += 1
            J += val
        if degree > 0:
            J = -J / degree
        degrees[n] = degree
        J_eff[n] = J

    return J_eff, degrees


def run_cut_opencl(
    best_energy,
    samples,
    G_m_buf,
    is_segmented,
    local_size,
    global_size,
    args_buf,
    local_energy_buf,
    local_index_buf,
    max_energy_host,
    max_index_host,
    max_energy_buf,
    max_index_buf,
):
    queue = opencl_context.queue
    calculate_cut_kernel = opencl_context.calculate_cut_segmented_kernel if is_segmented else opencl_context.calculate_cut_kernel

    shots = samples.shape[0]
    n = samples.shape[1]

    # Buffers
    mf = cl.mem_flags
    theta_buf = make_theta_buf(convert_bool_to_uint(samples), is_segmented, shots, n)

    # Set kernel args
    if is_segmented:
        calculate_cut_kernel.set_args(
            G_m_buf[0],
            G_m_buf[1],
            G_m_buf[2],
            G_m_buf[3],
            theta_buf[0],
            theta_buf[1],
            theta_buf[2],
            theta_buf[3],
            args_buf,
            max_energy_buf,
            max_index_buf,
            local_energy_buf,
            local_index_buf,
        )
    else:
        calculate_cut_kernel.set_args(
            G_m_buf,
            theta_buf,
            args_buf,
            max_energy_buf,
            max_index_buf,
            local_energy_buf,
            local_index_buf,
        )

    cl.enqueue_nd_range_kernel(queue, calculate_cut_kernel, (global_size,), (local_size,))

    # Read results
    cl.enqueue_copy(queue, max_energy_host, max_energy_buf)
    queue.finish()

    # Queue read for results we might not need
    cl.enqueue_copy(queue, max_index_host, max_index_buf)

    # Find global minimum
    best_x = np.argmax(max_energy_host)
    energy = max_energy_host[best_x]

    if energy <= best_energy:
        # No improvement: we can exit early
        return samples[0].copy(), max_energy_host[0]

    # We need the best index
    queue.finish()

    return samples[max_index_host[best_x]].copy(), energy


@njit(cache=True)
def exact_maxcut(G):
    """Brute-force exact MAXCUT solver using Numba JIT."""
    n = G.shape[0]
    max_cut = -1.0
    best_mask = 0

    # Enumerate all 2^n possible bitstrings
    for mask in range(1 << n):
        cut = 0.0
        for i in range(n):
            bi = (mask >> i) & 1
            for j in range(i + 1, n):
                if bi != ((mask >> j) & 1):
                    cut += G[i, j]
        if cut > max_cut:
            max_cut = cut
            best_mask = mask

    # Reconstruct best bitstring
    best_bits = np.zeros(n, dtype=np.bool_)
    for i in range(n):
        best_bits[i] = (best_mask >> i) & 1

    return best_bits, max_cut


@njit(cache=True)
def exact_spin_glass(G):
    """Brute-force exact spin-glass solver using Numba JIT."""
    n = G.shape[0]
    max_cut = -1.0
    best_mask = 0

    # Enumerate all 2^n possible bitstrings
    for mask in range(1 << n):
        cut = 0.0
        for i in range(n):
            bi = (mask >> i) & 1
            for j in range(i + 1, n):
                val = G[i, j]
                cut += -val if bi == ((mask >> j) & 1) else val  # spin-glass energy: +w across the cut (was reversed)
        if cut > max_cut:
            max_cut = cut
            best_mask = mask

    # Reconstruct best bitstring
    best_bits = np.zeros(n, dtype=np.bool_)
    for i in range(n):
        best_bits[i] = (best_mask >> i) & 1

    return best_bits, max_cut


def maxcut_tfim(
    G,
    quality=None,
    shots=None,
    is_spin_glass=False,
    anneal_t=None,
    anneal_h=None,
    repulsion_base=None,
    is_maxcut_gpu=True,
    is_nested=False,
    seed=None,
    time_limit=None,
):
    """
    seed : int or None
        Makes the sampling reproducible (for a given CPU count on the CPU path,
        which sets the number of sampling chains). None draws a seed from
        NumPy's global generator, so np.random.seed() also works.
    time_limit : float or None
        Seconds. Sampling stops between rounds once it is exceeded and returns
        the best cut found so far (at least one round always runs).
    """
    deadline = float("inf") if time_limit is None else time.perf_counter() + time_limit
    nodes = None
    G_m = None
    if isinstance(G, nx.Graph):
        nodes = list(G.nodes())
        G_m = nx.to_numpy_array(G, weight="weight", nonedge=0.0, dtype=dtype)
    else:
        nodes = list(range(len(G)))
        G_m = G

    n_qubits = len(G_m)

    if n_qubits < heuristic_threshold:
        best_solution, best_value = exact_spin_glass(G_m) if is_spin_glass else exact_maxcut(G_m)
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

    J_eff, degrees = init_J_and_z(G_m, repulsion_base)
    cum_prob = maxcut_hamming_cdf(init_thresholds(n_qubits), n_qubits, J_eff, degrees, quality, anneal_t, anneal_h)

    degrees = None
    J_eff = None

    base_seed = resolve_seed(seed)
    R, use_table = repulsion_table(G_m, repulsion_base)

    if is_maxcut_gpu and opencl_context.IS_OPENCL_AVAILABLE:
        wgs = opencl_context.work_group_size
        segment_size = (G_m.shape[0] * G_m.shape[1] + 3) >> 2
        theta_segment_size = (((n_qubits + 31) >> 5) * (((shots + wgs - 1) // wgs) * wgs) + 3) >> 2
        is_segmented = ((G_m.nbytes << 1) > opencl_context.max_alloc) or ((theta_segment_size << 3) > opencl_context.max_alloc)
        G_m_buf = make_G_m_buf(G_m, is_segmented, segment_size)
        best_solution, best_value = sample_for_opencl(
            G_m,
            R,
            use_table,
            G_m_buf,
            shots,
            cum_prob,
            repulsion_base,
            is_spin_glass,
            is_segmented,
            segment_size,
            theta_segment_size,
            base_seed,
            deadline,
        )
    else:
        thread_count = os.cpu_count() ** 2
        best_solution, best_value = sample_measurement(
            G_m, R, use_table, shots, thread_count, cum_prob, repulsion_base, is_spin_glass, base_seed, deadline
        )

    bit_string, l, r = get_cut(best_solution, nodes, n_qubits)

    if best_value < 0.0:
        # Best cut is trivial partition, all/empty
        return "0" * n_qubits, 0.0, (nodes, [])

    return bit_string, best_value, (l, r)
