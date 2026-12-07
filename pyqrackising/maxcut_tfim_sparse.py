import networkx as nx
import numpy as np
from numba import njit, prange
import os
import time

from .maxcut_tfim_util import (
    binary_search,
    compute_cut_sparse,
    compute_energy_sparse,
    convert_bool_to_uint,
    get_cut,
    get_cut_base,
    heuristic_threshold_sparse,
    init_thresholds,
    make_G_m_csr_buf,
    make_theta_buf,
    maxcut_hamming_cdf,
    GREEDY_PROFILE_PASSES,
    anneal_endpoint_cdf,
    field_weights,
    symmetrize_profile,
    symmetric_csr,
    opencl_context,
    sample_mag,
    setup_opencl,
    bit_pick_u,
    as_upper_csr,
    resolve_seed,
    rng_init,
    rng_uniform,
    sample_mag_u,
    to_scipy_sparse_upper_triangular,
)

IS_OPENCL_AVAILABLE = True
try:
    import pyopencl as cl
except ImportError:
    IS_OPENCL_AVAILABLE = False


epsilon = opencl_context.epsilon
dtype = opencl_context.dtype


@njit(cache=True)
def update_repulsion_choice(G_data, G_rows, G_cols, R_data, weights, n, node, repulsion_base):
    # Select node
    weights[node] = 0.0

    if abs(1.0 - repulsion_base) <= epsilon:
        return

    # Repulsion: penalize neighbors
    for j in range(G_rows[node], G_rows[node + 1]):
        nbr = G_cols[j]
        if weights[nbr] == 0.0:
            continue
        weights[nbr] *= R_data[j]

    for nbr in range(node):
        if weights[nbr] == 0.0:
            continue
        start = G_rows[nbr]
        end = G_rows[nbr + 1]
        j = binary_search(G_cols[start:end], node) + start
        if j < end:
            weights[nbr] *= R_data[j]


@njit(cache=True)
def greedy_cut_profile(S_data, S_rows, S_cols, n, passes, base_seed):
    """
    Best cut found at every subset size |S| = 0 .. n (as in maxcut_tfim.greedy_cut_profile), on the
    symmetric CSR: O(passes * (n^2 + nnz)).

    Authors: Claude (Anthropic) and D. Strano
    """
    d = np.zeros(n, dtype=np.float64)
    for i in range(n):
        for j in range(S_rows[i], S_rows[i + 1]):
            d[i] += S_data[j]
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
            for j in range(S_rows[best_i], S_rows[best_i + 1]):
                gain[S_cols[j]] -= 2.0 * S_data[j]
            if cut > profile[m]:
                profile[m] = cut

    return symmetrize_profile(profile)


# Written by Elara (OpenAI custom GPT) and improved by Dan Strano
@njit(cache=True)
def local_repulsion_choice(G_data, G_rows, G_cols, R_data, F, repulsion_base, n, m, s, rng):
    """
    Pick m nodes out of n, Boltzmann in the exact marginal cut gain d_i - 2 w(i, S):
    - Initial weights F = repulsion_base ** (d_i / 2) (the local field; see field_weights)
    - After choosing a node, its neighbors' weights are multiplied by repulsion_base ** -w
    The cut is symmetric under complement, so only the smaller side (min(m, n - m)) is built.
    R_data = repulsion_base ** -G_data (precomputed per edge); rng is this
    shot's counter-based generator state.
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
    update_repulsion_choice(G_data, G_rows, G_cols, R_data, weights, n, node, repulsion_base)

    for _ in range(1, m - 1):
        rng, u = rng_uniform(rng)
        node = bit_pick_u(weights, n, u)
        update_repulsion_choice(G_data, G_rows, G_cols, R_data, weights, n, node, repulsion_base)

    rng, u = rng_uniform(rng)
    node = bit_pick_u(weights, n, u)
    weights[node] = 0.0

    return weights == 0.0


@njit(parallel=True, cache=True)
def sample_round(G_data, G_rows, G_cols, R_data, F, shot_segment, thread_count, thresholds, repulsion_base, is_spin_glass,
                 base_seed, rnd, solutions, energies):
    n = G_rows.shape[0] - 1
    for i in prange(thread_count):
        s_offset = i * shot_segment
        for j in range(shot_segment):
            s = s_offset + j
            rng = rng_init(base_seed, rnd, s)

            # First dimension: Hamming weight
            rng, u = rng_uniform(rng)
            m = sample_mag_u(thresholds, u) + 1  # CDF index i is Hamming weight i + 1

            # Second dimension: permutation within Hamming weight
            sample = local_repulsion_choice(G_data, G_rows, G_cols, R_data, F, repulsion_base, n, m, s, rng)
            if is_spin_glass:
                energy = compute_energy_sparse(sample, G_data, G_rows, G_cols, n)
            else:
                energy = compute_cut_sparse(sample, G_data, G_rows, G_cols, n)

            if energy > energies[i]:
                solutions[i], energies[i] = sample, energy


def sample_measurement(G_data, G_rows, G_cols, R_data, F, shots, thread_count, thresholds, repulsion_base, is_spin_glass,
                       base_seed, deadline):
    # Rounds run from Python so a time limit can stop between them.
    shot_segment = (max(1, shots >> 1) + thread_count - 1) // thread_count
    shots = shot_segment * thread_count
    n = G_rows.shape[0] - 1

    solutions = np.zeros((thread_count, n), dtype=np.bool_)
    energies = np.full(thread_count, np.finfo(dtype).min, dtype=dtype)

    best_solution = solutions[0].copy()
    best_energy = -float("inf")

    rnd = 0
    improved = True
    while improved and (rnd == 0 or time.perf_counter() < deadline):
        improved = False
        sample_round(G_data, G_rows, G_cols, R_data, F, shot_segment, thread_count, thresholds, repulsion_base, is_spin_glass,
                     base_seed, rnd, solutions, energies)
        rnd += 1

        best_index = np.argmax(energies)
        energy = energies[best_index]
        if energy > best_energy:
            best_energy = energy
            best_solution = solutions[best_index].copy()
            improved = True

    if is_spin_glass:
        # (was computed from the last sample drawn, not from the best solution)
        best_energy = compute_cut_sparse(best_solution, G_data, G_rows, G_cols, n)

    return best_solution, best_energy


@njit(parallel=True, cache=True)
def shot_loop(G_data, G_rows, G_cols, R_data, F, thresholds, repulsion_base, n, shots, solutions, base_seed, rnd):
    for s in prange(shots):
        rng = rng_init(base_seed, rnd, s)
        # First dimension: Hamming weight (CDF index i is weight i + 1)
        rng, u = rng_uniform(rng)
        m = sample_mag_u(thresholds, u) + 1
        # Second dimension: permutation within Hamming weight
        solutions[s] = local_repulsion_choice(G_data, G_rows, G_cols, R_data, F, repulsion_base, n, m, s, rng)


def sample_for_opencl(
    G_data,
    G_rows,
    G_cols,
    R_data,
    F,
    G_data_buf,
    G_rows_buf,
    G_cols_buf,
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
    n = G_rows.shape[0] - 1

    solutions = np.empty((shots, n), dtype=np.bool_)

    best_solution = np.zeros(n, dtype=np.bool_)
    best_energy = compute_energy_sparse(best_solution, G_data, G_rows, G_cols, n) if is_spin_glass else 0.0

    opencl_args = setup_opencl(
        shots,
        shots,
        np.array([n, shots, is_spin_glass, segment_size, theta_segment_size], dtype=np.int32),
    )

    rnd = 0
    improved = True
    while improved and (rnd == 0 or time.perf_counter() < deadline):
        improved = False
        shot_loop(G_data, G_rows, G_cols, R_data, F, thresholds, repulsion_base, n, shots, solutions, base_seed, rnd)
        rnd += 1
        solution, energy = run_cut_opencl(best_energy, solutions, G_data_buf, G_rows_buf, G_cols_buf, is_segmented, *opencl_args)
        if energy > best_energy:
            best_energy = energy
            best_solution = solution
            improved = True

    if is_spin_glass:
        best_energy = compute_cut_sparse(best_solution, G_data, G_rows, G_cols, n)

    return best_solution, float(best_energy)


def init_J_and_z(G_m, repulsion_base):
    """Same result as the former element-by-element Python loop over all n^2
    (row, column) pairs, computed from the stored entries in O(nnz + n):
    every implicit zero contributes val = -G_min."""
    G_min = float(G_m.min())
    n_qubits = G_m.shape[0]
    return _init_J_and_z_csr(np.asarray(G_m.data, dtype=np.float64), G_m.indptr, n_qubits, G_min)


@njit(cache=True)
def _init_J_and_z_csr(G_data, G_rows, n_qubits, G_min):
    degrees = np.empty(n_qubits, dtype=np.uint32)
    J_eff = np.empty(n_qubits, dtype=np.float64)
    zero_val = -G_min
    for n in range(n_qubits):
        degree = 0
        J = 0.0
        stored = G_rows[n + 1] - G_rows[n]
        for k in range(G_rows[n], G_rows[n + 1]):
            val = G_data[k] - G_min
            if val <= epsilon:
                continue
            degree += 1
            J += val
        if zero_val > epsilon:
            implicit = n_qubits - stored
            degree += implicit
            J += implicit * zero_val
        if degree > 0:
            J = -J / degree
        degrees[n] = degree
        J_eff[n] = J

    return J_eff, degrees


def run_cut_opencl(
    best_energy,
    samples,
    G_data_buf,
    G_rows_buf,
    G_cols_buf,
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
    calculate_cut_kernel = opencl_context.calculate_cut_sparse_segmented_kernel if is_segmented else opencl_context.calculate_cut_sparse_kernel

    shots = samples.shape[0]
    n = samples.shape[1]

    # Buffers
    mf = cl.mem_flags
    theta_buf = make_theta_buf(convert_bool_to_uint(samples), is_segmented, shots, n)

    # Set kernel args
    if is_segmented:
        calculate_cut_kernel.set_args(
            G_data_buf[0],
            G_data_buf[1],
            G_data_buf[2],
            G_data_buf[3],
            G_rows_buf,
            G_cols_buf,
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
            G_data_buf,
            G_rows_buf,
            G_cols_buf,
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
def exact_maxcut(G_data, G_rows, G_cols):
    """Brute-force exact MAXCUT solver using Numba JIT."""
    n = G_rows.shape[0] - 1
    max_cut = -1.0
    best_mask = 0

    # Enumerate all 2^n possible bitstrings
    for mask in range(1 << n):
        cut = 0.0
        for i in range(n):
            bi = (mask >> i) & 1
            for j in range(i + 1, n):
                if bi != ((mask >> j) & 1):
                    u, v = (i, j) if i < j else (j, i)
                    start = G_rows[u]
                    end = G_rows[u + 1]
                    k = binary_search(G_cols[start:end], v) + start
                    if k < end:
                        cut += G_data[k]
        if cut > max_cut:
            max_cut = cut
            best_mask = mask

    # Reconstruct best bitstring
    best_bits = np.zeros(n, dtype=np.bool_)
    for i in range(n):
        best_bits[i] = (best_mask >> i) & 1

    return best_bits, max_cut


@njit(cache=True)
def exact_spin_glass(G_data, G_rows, G_cols):
    """Brute-force exact spin-glass solver using Numba JIT."""
    n = G_rows.shape[0] - 1
    max_cut = -1.0
    best_mask = 0

    # Enumerate all 2^n possible bitstrings
    for mask in range(1 << n):
        cut = 0.0
        for i in range(n):
            bi = (mask >> i) & 1
            for j in range(i + 1, n):
                u, v = (i, j) if i < j else (j, i)
                start = G_rows[u]
                end = G_rows[u + 1]
                k = binary_search(G_cols[start:end], v) + start
                if k < end:
                    val = G_data[k]
                    cut += -val if bi == ((mask >> j) & 1) else val  # spin-glass energy: +w across the cut (was reversed)
        if cut > max_cut:
            max_cut = cut
            best_mask = mask

    # Reconstruct best bitstring
    best_bits = np.zeros(n, dtype=np.bool_)
    for i in range(n):
        best_bits[i] = (best_mask >> i) & 1

    return best_bits, max_cut


def maxcut_tfim_sparse(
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
    seed, time_limit: as for maxcut_tfim. A scipy input matrix is read as its
    strict upper triangle (a full symmetric matrix gives the same graph).
    """
    deadline = float("inf") if time_limit is None else time.perf_counter() + time_limit
    nodes = None
    n_qubits = 0
    G_m = None
    if isinstance(G, nx.Graph):
        nodes = list(G.nodes())
        n_qubits = len(nodes)
        G_m = to_scipy_sparse_upper_triangular(G, nodes, n_qubits)
    else:
        n_qubits = G.shape[0]
        nodes = list(range(n_qubits))
        G_m = as_upper_csr(G)

    if n_qubits < heuristic_threshold_sparse:
        best_solution, best_value = (
            exact_spin_glass(G_m.data, G_m.indptr, G_m.indices) if is_spin_glass else exact_maxcut(G_m.data, G_m.indptr, G_m.indices)
        )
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

    n_qubits = G_m.shape[0]

    base_seed = resolve_seed(seed)

    # Hamming weight: the end of the transverse-field anneal (paramagnet at h0 -> best-cut sector at h_end)
    G_sym = symmetric_csr(G_m)
    cum_prob = anneal_endpoint_cdf(
        greedy_cut_profile(G_sym.data, G_sym.indptr, G_sym.indices, n_qubits, GREEDY_PROFILE_PASSES, base_seed),
        n_qubits, quality, anneal_t, anneal_h,
    )
    F = field_weights(np.asarray(G_sym.sum(axis=1), dtype=np.float64).ravel(), repulsion_base)
    G_sym = None

    R_data = np.power(np.float64(repulsion_base), -np.asarray(G_m.data, dtype=np.float64))

    if is_maxcut_gpu and opencl_context.IS_OPENCL_AVAILABLE:
        wgs = opencl_context.work_group_size
        segment_size = (G_m.data.shape[0] + 3) >> 2
        theta_segment_size = (((n_qubits + 31) >> 5) * (((shots + wgs - 1) // wgs) * wgs) + 3) >> 2
        is_segmented = (G_m.data.nbytes << 1) > opencl_context.max_alloc or ((theta_segment_size << 3) > opencl_context.max_alloc)
        G_data_buf, G_rows_buf, G_cols_buf = make_G_m_csr_buf(G_m, is_segmented, segment_size)
        best_solution, best_value = sample_for_opencl(
            G_m.data,
            G_m.indptr,
            G_m.indices,
            R_data,
            F,
            G_data_buf,
            G_rows_buf,
            G_cols_buf,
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
            G_m.data,
            G_m.indptr,
            G_m.indices,
            R_data,
            F,
            shots,
            thread_count,
            cum_prob,
            repulsion_base,
            is_spin_glass,
            base_seed,
            deadline,
        )

    bit_string, l, r = get_cut(best_solution, nodes, n_qubits)

    if best_value < 0.0:
        # Best cut is trivial partition, all/empty
        return "0" * n_qubits, 0.0, (nodes, [])

    return bit_string, best_value, (l, r)
