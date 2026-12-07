from .maxcut_tfim_util import binary_search, opencl_context, to_scipy_sparse_upper_triangular
from .tsp import (
    tsp_symmetric,
    tsp_symmetric_sparse,
    tsp_symmetric_streaming,
    tsp_symmetric_sparse_decomposed,
    tsp_symmetric_streaming_decomposed,
)
from .spin_glass_solver import spin_glass_solver
from .spin_glass_solver_sparse import spin_glass_solver_sparse
from .spin_glass_solver_streaming import spin_glass_solver_streaming
import networkx as nx
import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=True)
def tsp_to_maxcut_bipartition(tsp_path, weights):
    n = len(tsp_path)
    best_cut_value = -float("inf")
    best_partition_A = None
    best_partition_B = None
    direction = 0

    for offset in [-1, 0, 1]:
        mid = n // 2 + offset
        A = tsp_path[:mid]
        B = tsp_path[mid:]
        cut_value = 0.0
        for i in prange(len(A)):
            u = A[i]
            for v in B:
                cut_value += weights[u, v]
        if cut_value > best_cut_value:
            best_cut_value = cut_value
            best_partition_A = A
            best_partition_B = B
            direction = offset

    if direction == 0:
        return best_partition_A, best_partition_B, best_cut_value

    improved = True
    best_offset = direction
    while improved:
        improved = False
        offset = best_offset + direction
        mid = n // 2 + offset
        A = tsp_path[:mid]
        B = tsp_path[mid:]
        cut_value = 0.0
        for i in prange(len(A)):
            u = A[i]
            for v in B:
                cut_value += weights[u, v]
        if cut_value > best_cut_value:
            best_cut_value = cut_value
            best_partition_A = A
            best_partition_B = B
            best_offset = offset
            improved = True

    return best_partition_A, best_partition_B, best_cut_value


# Cut extraction from a path, exact over a whole family of cuts rather than a hill-climb from the middle:
#   dense: every contiguous segment of the path vs. the rest (O(n^2) with row prefix sums);
#   sparse / streaming: every split point of the path (O(nnz) / O(n^2) weight evaluations).
# Both families contain the middle splits tried before. Incremental identity, adding city v to side A:
#   cut(A + v) = cut(A) + d(v) - 2 w(v, A), with d(v) the weighted degree.
#
# Authors: Claude (Anthropic) and D. Strano


@njit(cache=True)
def best_segment_dense(tsp_path, weights):
    n = len(tsp_path)
    p = np.empty(n, dtype=np.int64)
    for i in range(n):
        p[i] = tsp_path[i]
    if n < 2:
        return [x for x in p], [x for x in p[:0]], 0.0
    # P[a, k] = sum of weights from p[a] to p[0 .. k-1]
    P = np.zeros((n, n + 1))
    for a in range(n):
        for k in range(n):
            P[a, k + 1] = P[a, k] + weights[p[a], p[k]]
    best = -np.inf
    bi = 0
    bm = 1
    for i in range(n):
        cut = 0.0
        for m in range(1, n - i + 1):
            if (i == 0) and (m == n):
                break
            v = i + m - 1
            cut += P[v, n] - 2.0 * (P[v, v] - P[v, i])
            if cut > best:
                best = cut
                bi = i
                bm = m
    A = [x for x in p[bi : bi + bm]]
    B = [x for x in p[:bi]] + [x for x in p[bi + bm :]]
    return A, B, best


@njit(cache=True)
def best_split_sparse(tsp_path, S_data, S_rows, S_cols):
    # S: symmetric CSR (both triangles); cities are row indices
    n = len(tsp_path)
    N = len(S_rows) - 1
    pos = np.full(N, -1, dtype=np.int64)
    for i in range(n):
        pos[tsp_path[i]] = i
    best = -np.inf
    bk = 1
    cut = 0.0
    for k in range(n - 1):
        v = tsp_path[k]
        d = 0.0
        wA = 0.0
        for e in range(S_rows[v], S_rows[v + 1]):
            u = S_cols[e]
            if u == v:
                continue
            d += S_data[e]
            if (pos[u] >= 0) and (pos[u] < k):
                wA += S_data[e]
        cut += d - 2.0 * wA
        if cut > best:
            best = cut
            bk = k + 1
    return [x for x in tsp_path[:bk]], [x for x in tsp_path[bk:]], best


@njit(parallel=True, cache=True)
def best_split_streaming(tsp_path, G_func):
    n = len(tsp_path)
    d = np.zeros(n)
    wA = np.zeros(n)
    for k in prange(n):
        v = tsp_path[k]
        s = 0.0
        a = 0.0
        for j in range(n):
            if j == k:
                continue
            w = G_func(v, tsp_path[j])
            s += w
            if j < k:
                a += w
        d[k] = s
        wA[k] = a
    best = -np.inf
    bk = 1
    cut = 0.0
    for k in range(n - 1):
        cut += d[k] - 2.0 * wA[k]
        if cut > best:
            best = cut
            bk = k + 1
    return [x for x in tsp_path[:bk]], [x for x in tsp_path[bk:]], best



@njit(cache=True)
def get_cut(bitstring, nodes):
    solution = list(bitstring)
    l, r = [], []
    for i in range(len(solution)):
        if solution[i] == "1":
            r.append(nodes[i])
        else:
            l.append(nodes[i])

    return l, r


@njit(cache=True)
def get_bitstring(partition, nodes):
    bitstring = ""
    for node in nodes:
        bitstring += "0" if node in partition[0] else "1"

    return bitstring


@njit(parallel=True, cache=True)
def early_exit(G_m, partition, nodes):
    n_qubits = len(nodes)
    bitstring = get_bitstring(partition, nodes)
    theta_bits = [(b == "1") for b in list(bitstring)]
    energy = 0
    for u in prange(n_qubits):
        for v in range(u + 1, n_qubits):
            val = G_m[nodes[u], nodes[v]]
            energy += val if theta_bits[u] == theta_bits[v] else -val

    return bitstring, energy


def tsp_maxcut(G, k_neighbors=20, is_optimized=False, is_parallel=True, **kwargs):
    dtype = opencl_context.dtype
    G_m = None
    if isinstance(G, nx.Graph):
        nodes = list(G.nodes())
        n_qubits = len(nodes)
        G_m = nx.to_numpy_array(G, weight="weight", nonedge=0.0, dtype=dtype)
    else:
        n_qubits = len(G)
        nodes = list(range(n_qubits))
        G_m = G

    path, _ = tsp_symmetric(G_m, is_cyclic=False, monte_carlo=True, k_neighbors=k_neighbors, is_parallel=is_parallel)
    l, r, cut_value = best_segment_dense(path, G_m)

    if not is_optimized:
        bitstring, energy = early_exit(G_m, (l, r), list(range(n_qubits)))

        return bitstring, cut_value, ([nodes[x] for x in l], [nodes[x] for x in r]), energy

    bitint = 0
    for b in l:
        bitint |= 1 << b

    bitstring, cut_value, cut, energy = spin_glass_solver(G_m, best_guess=bitint, **kwargs)
    l, r = get_cut(bitstring, list(range(n_qubits)))

    return bitstring, cut_value, ([nodes[x] for x in l], [nodes[x] for x in r]), energy


@njit(parallel=True, cache=True)
def tsp_to_maxcut_bipartition_sparse(tsp_path, G_data, G_rows, G_cols):
    n = len(tsp_path)
    best_cut_value = -float("inf")
    best_partition_A = None
    best_partition_B = None
    direction = 0

    for offset in [-1, 0, 1]:
        mid = n // 2 + offset
        A = tsp_path[:mid]
        B = tsp_path[mid:]
        cut_value = 0.0
        for i in prange(len(A)):
            u = A[i]
            for v in B:
                low, high = (u, v) if u < v else (v, u)
                start = G_rows[low]
                end = G_rows[low + 1]
                i = binary_search(G_cols[start:end], high) + start
                if i < end:
                    cut_value += G_data[i]
        if cut_value > best_cut_value:
            best_cut_value = cut_value
            best_partition_A = A
            best_partition_B = B
            direction = offset

    if direction == 0:
        return best_partition_A, best_partition_B, best_cut_value

    improved = True
    best_offset = direction
    while improved:
        improved = False
        offset = best_offset + direction
        mid = n // 2 + offset
        A = tsp_path[:mid]
        B = tsp_path[mid:]
        cut_value = 0.0
        for i in prange(len(A)):
            u = A[i]
            for v in B:
                low, high = (u, v) if u < v else (v, u)
                start = G_rows[low]
                end = G_rows[low + 1]
                i = binary_search(G_cols[start:end], high) + start
                if i < end:
                    cut_value += G_data[i]
        if cut_value > best_cut_value:
            best_cut_value = cut_value
            best_partition_A = A
            best_partition_B = B
            best_offset = offset
            improved = True

    return best_partition_A, best_partition_B, best_cut_value


@njit(parallel=True, cache=True)
def early_exit_sparse(G_data, G_rows, G_cols, partition, nodes):
    n_qubits = len(nodes)
    bitstring = get_bitstring(partition, nodes)
    theta_bits = [(b == "1") for b in list(bitstring)]
    energy = 0
    for u in prange(n_qubits):
        for v in range(u + 1, n_qubits):
            start = G_rows[u]
            end = G_rows[u + 1]
            i = binary_search(G_cols[start:end], v) + start
            if i < end:
                val = G_data[i]
                energy += val if theta_bits[u] == theta_bits[v] else -val

    return bitstring, energy


def tsp_maxcut_sparse(G, k_neighbors=20, is_optimized=False, is_parallel=True, **kwargs):
    dtype = opencl_context.dtype
    G_m = None
    if isinstance(G, nx.Graph):
        nodes = list(G.nodes())
        n_qubits = len(nodes)
        G_m = to_scipy_sparse_upper_triangular(G, nodes, n_qubits, dtype)
    else:
        n_qubits = G.shape[0]
        nodes = list(range(n_qubits))
        G_m = G

    path, _ = tsp_symmetric_sparse_decomposed(G_m, k_neighbors=k_neighbors, is_parallel=is_parallel)
    S = (G_m + G_m.T).tocsr()
    S.sort_indices()
    l, r, cut_value = best_split_sparse(
        np.array(path, dtype=np.int64), S.data.astype(np.float64), S.indptr.astype(np.int64), S.indices.astype(np.int64)
    )

    if not is_optimized:
        bitstring, energy = early_exit_sparse(G_m.data, G_m.indptr, G_m.indices, (l, r), list(range(n_qubits)))

        return bitstring, cut_value, ([nodes[x] for x in l], [nodes[x] for x in r]), energy

    bitint = 0
    for b in l:
        bitint |= 1 << b

    bitstring, cut_value, cut, energy = spin_glass_solver_sparse(G_m, best_guess=bitint, **kwargs)
    l, r = get_cut(bitstring, list(range(n_qubits)))

    return bitstring, cut_value, ([nodes[x] for x in l], [nodes[x] for x in r]), energy


@njit(parallel=True, cache=True)
def tsp_to_maxcut_bipartition_streaming(tsp_path, G_func):
    n = len(tsp_path)
    best_cut_value = -float("inf")
    best_partition_A = None
    best_partition_B = None
    direction = 0

    for offset in [-1, 0, 1]:
        mid = n // 2 + offset
        A = tsp_path[:mid]
        B = tsp_path[mid:]
        cut_value = 0.0
        for i in prange(len(A)):
            u = A[i]
            for v in B:
                cut_value += G_func(u, v)
        if cut_value > best_cut_value:
            best_cut_value = cut_value
            best_partition_A = A
            best_partition_B = B
            direction = offset

    if direction == 0:
        return best_partition_A, best_partition_B, best_cut_value

    improved = True
    best_offset = direction
    while improved:
        improved = False
        offset = best_offset + direction
        mid = n // 2 + offset
        A = tsp_path[:mid]
        B = tsp_path[mid:]
        cut_value = 0.0
        for i in prange(len(A)):
            u = A[i]
            for v in B:
                cut_value += G_func(u, v)
        if cut_value > best_cut_value:
            best_cut_value = cut_value
            best_partition_A = A
            best_partition_B = B
            best_offset = offset
            improved = True

    return best_partition_A, best_partition_B, best_cut_value


@njit(parallel=True, cache=True)
def early_exit_streaming(G_func, partition, nodes):
    n_qubits = len(nodes)
    bitstring = get_bitstring(partition, nodes)
    theta_bits = [(b == "1") for b in list(bitstring)]
    energy = 0
    for u in prange(n_qubits):
        for v in range(u + 1, n_qubits):
            val = G_func(nodes[u], nodes[v])
            energy += val if theta_bits[u] == theta_bits[v] else -val

    return bitstring, energy


def tsp_maxcut_streaming(G_func, nodes, k_neighbors=20, is_optimized=False, is_parallel=True, **kwargs):
    n_qubits = len(nodes)
    path, _ = tsp_symmetric_streaming_decomposed(G_func, nodes, k_neighbors=k_neighbors, is_parallel=is_parallel)
    l, r, cut_value = best_split_streaming(np.array(path, dtype=np.int64), G_func)

    if not is_optimized:
        bitstring, energy = early_exit_streaming(G_func, (l, r), nodes)

        return bitstring, cut_value, (l, r), energy  # the path holds node labels already

    index_of = {nd: i for i, nd in enumerate(nodes)}
    bitint = 0
    for b in l:
        bitint |= 1 << index_of[b]

    bitstring, cut_value, cut, energy = spin_glass_solver_streaming(G_func, nodes, best_guess=bitint, **kwargs)
    l, r = get_cut(bitstring, nodes)  # node labels already

    return bitstring, cut_value, (l, r), energy
