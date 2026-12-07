from .maxcut_tfim_util import binary_search, opencl_context, to_scipy_sparse_upper_triangular
from .spin_glass_solver import spin_glass_solver
from .breakout_local_search import bls_refine, bls_refine_streaming
from concurrent.futures import ProcessPoolExecutor
import itertools
import networkx as nx
from numba import njit, prange, types
from numba.extending import overload
import numpy as np
import os
from scipy.sparse import lil_matrix


n_threads = os.cpu_count()
max_parallel_level = np.log2(n_threads)


@njit(cache=True)
def tour_positions(path):
    """pos[node] = index of node in path (first occurrence: a closed tour repeats its start at the end)."""
    n = len(path)
    max_node = 0
    for i in range(n):
        if path[i] > max_node:
            max_node = path[i]
    pos = np.full(max_node + 1, -1, dtype=np.int64)
    for i in range(n - 1, -1, -1):
        pos[path[i]] = i
    return pos


# two_opt() and targeted_three_opt() written by Elara (OpenAI ChatGPT instance)
@njit(cache=True)
def path_length(path, G_m):
    tot_len = 0.0
    for i in range(len(path) - 1):
        tot_len += G_m[path[i], path[i + 1]]

    return tot_len


@njit(cache=True)
def one_way_two_opt(best_path, G):
    improved = True
    best_dist = path_length(best_path, G)
    path_len = len(best_path)

    while improved:
        improved = False
        for i in range(1, path_len - 1):
            for j in range(i + 2, path_len):
                new_path = best_path[:]
                new_path[i:j] = best_path[j - 1 : i - 1 : -1]
                new_dist = path_length(new_path, G)
                if new_dist < best_dist:
                    best_path, best_dist = new_path, new_dist
                    improved = True

    return best_path, best_dist


@njit(parallel=True, cache=True)
def one_way_two_opt_parallel(best_path, G):
    improved = True
    best_dist = path_length(best_path, G)
    paths = [best_path] * n_threads
    dists = [best_dist] * n_threads
    path_len = len(best_path)

    while improved:
        improved = False
        for i in range(1, path_len - 1):
            for j in range(i + 2, path_len, n_threads):
                max_k = min(n_threads, path_len - j)
                for k in prange(max_k):
                    l = j + k
                    new_path = best_path[:]
                    new_path[i:l] = best_path[l - 1 : i - 1 : -1]
                    dists[k] = path_length(new_path, G)
                    paths[k] = new_path
                for k in range(max_k):
                    if dists[k] < best_dist:
                        best_path, best_dist, improved = paths[k], dists[k], True

    return best_path, best_dist


@njit(cache=True)
def anchored_two_opt(best_path, G):
    improved = True
    best_dist = path_length(best_path, G)
    path_len = len(best_path)

    while improved:
        improved = False
        for i in range(2, path_len - 1):
            for j in range(i + 2, path_len):
                new_path = best_path[:]
                new_path[i:j] = best_path[j - 1 : i - 1 : -1]
                new_dist = path_length(new_path, G)
                if new_dist < best_dist:
                    best_path, best_dist = new_path, new_dist
                    improved = True

    return best_path, best_dist


@njit(parallel=True, cache=True)
def anchored_two_opt_parallel(best_path, G):
    improved = True
    best_dist = path_length(best_path, G)
    paths = [best_path] * n_threads
    dists = [best_dist] * n_threads
    path_len = len(best_path)

    while improved:
        improved = False
        for i in range(2, path_len - 1):
            for j in range(i + 2, path_len, n_threads):
                max_k = min(n_threads, path_len - j)
                for k in prange(max_k):
                    l = j + k
                    new_path = best_path[:]
                    new_path[i:l] = best_path[l - 1 : i - 1 : -1]
                    dists[k] = path_length(new_path, G)
                    paths[k] = new_path
                for k in range(max_k):
                    if dists[k] < best_dist:
                        best_path, best_dist, improved = paths[k], dists[k], True

    return best_path, best_dist


@njit(cache=True)
def two_opt(best_path, G):
    improved = True
    best_dist = path_length(best_path, G)
    path_len = len(best_path)

    while improved:
        improved = False
        for i in range(1, path_len - 2):
            for j in range(i + 2, path_len - 1):
                new_path = best_path[:]
                new_path[i:j] = best_path[j - 1 : i - 1 : -1]  # reverse segment
                new_dist = path_length(new_path, G)
                if new_dist < best_dist:
                    best_path, best_dist = new_path, new_dist
                    improved = True

    return best_path, best_dist


@njit(parallel=True, cache=True)
def two_opt_parallel(best_path, G):
    improved = True
    best_dist = path_length(best_path, G)
    paths = [best_path] * n_threads
    dists = [best_dist] * n_threads
    path_len = len(best_path)

    while improved:
        improved = False
        for i in range(1, path_len - 2):
            for j in range(i + 2, path_len - 1, n_threads):
                max_k = min(n_threads, path_len - (j + 1))
                for k in prange(max_k):
                    l = j + k
                    new_path = best_path[:]
                    new_path[i:l] = best_path[l - 1 : i - 1 : -1]
                    dists[k] = path_length(new_path, G)
                    paths[k] = new_path
                for k in range(max_k):
                    if dists[k] < best_dist:
                        best_path, best_dist, improved = paths[k], dists[k], True

    return best_path, best_dist


@njit(cache=True)
def targeted_three_opt(path, W, neighbor_lists, k_neighbors=20):
    """
    Lin-Kernighan style 3-opt heuristic for TSP improvement.

    path: list of node indices (tour)
    W: adjacency matrix (numpy array)
    k_neighbors: restrict 3-opt to nearest neighbors for efficiency
    """

    n = len(path)
    best_path = path[:]
    best_dist = path_length(best_path, W)
    improved = True

    while improved:
        improved = False
        # neighbor_lists holds node ids; the moves below index tour positions
        pos = tour_positions(path)
        for i in range(n - 5):
            for j_node in neighbor_lists[path[i]]:
                j = pos[j_node]
                if j <= i or j >= n - 3:
                    continue
                for k_node in neighbor_lists[path[j]]:
                    k = pos[k_node]
                    if k <= j or k >= n - 1:
                        continue

                    # 7 unique cases (same as brute force, but restricted)
                    new_path = best_path[: i + 1] + best_path[i + 1 : j + 1][::-1] + best_path[j + 1 :]
                    dist = path_length(new_path, W)
                    if dist < best_dist:
                        best_path, best_dist, improved = new_path, dist, True
                        break

                    new_path = best_path[: j + 1] + best_path[j + 1 : k + 1][::-1] + best_path[k + 1 :]
                    dist = path_length(new_path, W)
                    if dist < best_dist:
                        best_path, best_dist, improved = new_path, dist, True
                        break

                    new_path = best_path[: i + 1] + best_path[i + 1 : j + 1][::-1] + best_path[j + 1 : k + 1][::-1] + best_path[k + 1 :]
                    dist = path_length(new_path, W)
                    if dist < best_dist:
                        best_path, best_dist, improved = new_path, dist, True
                        break

                    new_path = best_path[: i + 1] + best_path[j + 1 : k + 1] + best_path[i + 1 : j + 1] + best_path[k + 1 :]
                    dist = path_length(new_path, W)
                    if dist < best_dist:
                        best_path, best_dist, improved = new_path, dist, True
                        break

                    new_path = best_path[: i + 1] + best_path[j + 1 : k + 1][::-1] + best_path[i + 1 : j + 1][::-1] + best_path[k + 1 :]
                    dist = path_length(new_path, W)
                    if dist < best_dist:
                        best_path, best_dist, improved = new_path, dist, True
                        break

                    new_path = best_path[: i + 1] + best_path[j + 1 : k + 1] + best_path[i + 1 : j + 1][::-1] + best_path[k + 1 :]
                    dist = path_length(new_path, W)
                    if dist < best_dist:
                        best_path, best_dist, improved = new_path, dist, True
                        break

                    new_path = best_path[: i + 1] + best_path[j + 1 : k + 1][::-1] + best_path[i + 1 : j + 1] + best_path[k + 1 :]
                    dist = path_length(new_path, W)
                    if dist < best_dist:
                        best_path, best_dist, improved = new_path, dist, True
                        break

                if improved:
                    break

            if improved:
                break

        path = best_path[:]

    return best_path, best_dist


@njit(parallel=True, cache=True)
def targeted_three_opt_parallel(path, W, neighbor_lists, k_neighbors=20):
    n = len(path)
    best_path = path[:]
    best_dist = path_length(best_path, W)
    paths = [best_path] * 7
    dists = [best_dist] * 7
    improved = True

    while improved:
        improved = False
        # neighbor_lists holds node ids; the moves below index tour positions
        pos = tour_positions(path)
        for i in range(n - 5):
            for _j in range(k_neighbors):
                j = pos[neighbor_lists[path[i], _j]]
                if j <= i or j >= n - 3:
                    continue
                for _k in range(k_neighbors):
                    k = pos[neighbor_lists[path[j], _k]]
                    if k <= j or k >= n - 1:
                        continue

                    # 7 unique cases (same as brute force, but restricted)
                    for l in prange(7):
                        match l:
                            case 0:
                                new_path = best_path[: i + 1] + best_path[i + 1 : j + 1][::-1] + best_path[j + 1 :]
                            case 1:
                                new_path = best_path[: j + 1] + best_path[j + 1 : k + 1][::-1] + best_path[k + 1 :]
                            case 2:
                                new_path = best_path[: i + 1] + best_path[i + 1 : j + 1][::-1] + best_path[j + 1 : k + 1][::-1] + best_path[k + 1 :]
                            case 3:
                                new_path = best_path[: i + 1] + best_path[j + 1 : k + 1] + best_path[i + 1 : j + 1] + best_path[k + 1 :]
                            case 4:
                                new_path = best_path[: i + 1] + best_path[j + 1 : k + 1][::-1] + best_path[i + 1 : j + 1][::-1] + best_path[k + 1 :]
                            case 5:
                                new_path = best_path[: i + 1] + best_path[j + 1 : k + 1] + best_path[i + 1 : j + 1][::-1] + best_path[k + 1 :]
                            case _:
                                new_path = best_path[: i + 1] + best_path[j + 1 : k + 1][::-1] + best_path[i + 1 : j + 1] + best_path[k + 1 :]

                        dists[l] = path_length(new_path, W)
                        paths[l] = new_path

                    for l in range(7):
                        if dists[l] < best_dist:
                            best_path, best_dist, improved = paths[l], dists[l], True

                    if improved:
                        break

                if improved:
                    break

            if improved:
                break

        path = best_path[:]

    return best_path, best_dist


# --- Symmetric local search with O(1) move evaluation -------------------------------------------
#
# For a symmetric TSP every 2-opt, 3-opt and Or-opt move changes only the 2-3 edges at its cut points
# (a reversed segment keeps its interior edge weights), so each candidate is scored in O(1) instead of
# copying the tour and recomputing its length in O(n). Tours are int64 arrays. fix_first / fix_last keep
# the first / last position in place (a closed tour stores its start at both ends and fixes both;
# a start or end node is fixed the same way). Accepted moves must improve by more than eps.
#
# Authors: Claude (Anthropic) and D. Strano


@njit(cache=True)
def _sym_two_opt(p, G, fix_first, fix_last, eps):
    n = len(p)
    i_min = 1 if fix_first else 0
    j_max = (n - 1) if fix_last else n
    improved_any = False
    improved = True
    while improved:
        improved = False
        for i in range(i_min, j_max - 1):
            for j in range(i + 2, j_max + 1):
                # reverse p[i:j]: edges (p[i-1], p[i]) and (p[j-1], p[j]) become (p[i-1], p[j-1]), (p[i], p[j])
                b = p[i]
                c = p[j - 1]
                delta = 0.0
                if i > 0:
                    a = p[i - 1]
                    delta += G[a, c] - G[a, b]
                if j < n:
                    d = p[j]
                    delta += G[b, d] - G[c, d]
                if delta < -eps:
                    lo = i
                    hi = j - 1
                    while lo < hi:
                        t = p[lo]
                        p[lo] = p[hi]
                        p[hi] = t
                        lo += 1
                        hi -= 1
                    improved = True
                    improved_any = True
    return improved_any


@njit(cache=True)
def _sym_or_opt(p, G, eps):
    # Move a run of 1-3 interior cities between two other adjacent cities, optionally reversed.
    n = len(p)
    improved_any = False
    improved = True
    while improved:
        improved = False
        for L in range(1, 4):
            i = 1
            while i + L <= n - 1:
                a = p[i - 1]
                st = p[i]
                en = p[i + L - 1]
                f = p[i + L]
                gain = G[a, st] + G[en, f] - G[a, f]
                best = -eps
                best_k = -1
                best_rev = False
                for k in range(1, n):
                    if (k >= i) and (k <= i + L):
                        continue
                    u = p[k - 1]
                    v = p[k]
                    d0 = G[u, st] + G[en, v] - G[u, v] - gain
                    if d0 < best:
                        best = d0
                        best_k = k
                        best_rev = False
                    d1 = G[u, en] + G[st, v] - G[u, v] - gain
                    if d1 < best:
                        best = d1
                        best_k = k
                        best_rev = True
                if best_k < 0:
                    i += 1
                    continue
                seg = p[i : i + L].copy()
                if best_rev:
                    seg = seg[::-1].copy()
                rest = np.concatenate((p[:i], p[i + L :]))
                at = best_k if best_k < i else best_k - L
                p[:] = np.concatenate((rest[:at], seg, rest[at:]))
                improved = True
                improved_any = True
    return improved_any


@njit(cache=True)
def _sym_three_opt(p, G, neighbor_lists, k_neighbors, eps):
    # Cut edges (A, B) = (p[i], p[i+1]), (C, D) = (p[j], p[j+1]), (E, F) = (p[k], p[k+1]), i < j < k,
    # with C among A's nearest neighbours and E among B's; try the 7 reconnections of the segments
    # S1 = p[i+1 .. j], S2 = p[j+1 .. k] (the same 7 cases as targeted_three_opt).
    n = len(p)
    improved_any = False
    improved = True
    while improved:
        improved = False
        pos = tour_positions(p)
        for i in range(n - 3):
            A = p[i]
            B = p[i + 1]
            for t in range(k_neighbors):
                j = pos[neighbor_lists[A, t]]
                if (j <= i + 1) or (j >= n - 2):
                    continue
                C = p[j]
                D = p[j + 1]
                for u in range(k_neighbors):
                    k = pos[neighbor_lists[B, u]]
                    if (k <= j) or (k >= n - 1):
                        continue
                    E = p[k]
                    F = p[k + 1]
                    base = G[A, B] + G[C, D] + G[E, F]
                    cand = np.empty(7)
                    cand[0] = G[A, C] + G[B, D] + G[E, F]  # S1 reversed
                    cand[1] = G[A, B] + G[C, E] + G[D, F]  # S2 reversed
                    cand[2] = G[A, C] + G[B, E] + G[D, F]  # both reversed
                    cand[3] = G[A, D] + G[E, B] + G[C, F]  # S2 S1
                    cand[4] = G[A, E] + G[D, C] + G[B, F]  # S2' S1'
                    cand[5] = G[A, D] + G[E, C] + G[B, F]  # S2 S1'
                    cand[6] = G[A, E] + G[D, B] + G[C, F]  # S2' S1
                    best_c = -1
                    best_d = -eps
                    for c in range(7):
                        if cand[c] - base < best_d:
                            best_d = cand[c] - base
                            best_c = c
                    if best_c < 0:
                        continue
                    S1 = p[i + 1 : j + 1].copy()
                    S2 = p[j + 1 : k + 1].copy()
                    if best_c == 0:
                        mid = np.concatenate((S1[::-1], S2))
                    elif best_c == 1:
                        mid = np.concatenate((S1, S2[::-1]))
                    elif best_c == 2:
                        mid = np.concatenate((S1[::-1], S2[::-1]))
                    elif best_c == 3:
                        mid = np.concatenate((S2, S1))
                    elif best_c == 4:
                        mid = np.concatenate((S2[::-1], S1[::-1]))
                    elif best_c == 5:
                        mid = np.concatenate((S2, S1[::-1]))
                    else:
                        mid = np.concatenate((S2[::-1], S1))
                    p[i + 1 : k + 1] = mid
                    improved = True
                    improved_any = True
                    break
                if improved:
                    break
            if improved:
                break
    return improved_any


@njit(cache=True)
def local_search_symmetric(path, G, neighbor_lists, k_neighbors, fix_first, fix_last):
    """
    2-opt, Or-opt and (k_neighbors > 0) neighbour-list 3-opt, each move scored in O(1), repeated until
    none improves. path: list or array of node indices. Returns (path as list, length).

    Authors: Claude (Anthropic) and D. Strano
    """
    p = np.empty(len(path), dtype=np.int64)
    for i in range(len(path)):
        p[i] = path[i]
    n = len(p)
    if n < 4:
        return [x for x in p], path_length(p, G)
    scale = 0.0
    for i in range(n - 1):
        scale += abs(G[p[i], p[i + 1]])
    eps = 1e-12 * (scale / (n - 1) + 1.0)
    while True:
        _sym_two_opt(p, G, fix_first, fix_last, eps)
        moved = _sym_or_opt(p, G, eps)
        if k_neighbors > 0:
            moved = _sym_three_opt(p, G, neighbor_lists, k_neighbors, eps) or moved
        if not moved:
            break
    return [x for x in p], path_length(p, G)


# Distance access shared by the dense, sparse and streaming solvers: numba resolves _w(G, a, b) at compile
# time to G[a, b] (dense array), a CSR lookup (G = (data, indptr, indices) of the upper triangle, absent
# entries weighing 0, as in the sparse solvers), or G(a, b) (a numba-jitted weight function).
#
# Authors: Claude (Anthropic) and D. Strano


def _w(G, a, b):
    pass


@overload(_w)
def _w_overload(G, a, b):
    if isinstance(G, types.Array):
        return lambda G, a, b: G[a, b]
    if isinstance(G, types.BaseTuple):
        def _csr(G, a, b):
            if a == b:
                return 0.0
            lo = a if a < b else b
            hi = b if a < b else a
            start = G[1][lo]
            end = G[1][lo + 1]
            i = np.searchsorted(G[2][start:end], hi) + start
            if (i < end) and (G[2][i] == hi):
                return float(G[0][i])
            return 0.0
        return _csr
    return lambda G, a, b: G(a, b)


@njit(cache=True)
def _path_len(p, G):
    t = 0.0
    for i in range(len(p) - 1):
        t += _w(G, p[i], p[i + 1])
    return t


# Iterated local search (Lourenco, Martin & Stuetzle; double-bridge kick of Martin, Otto & Felten), with
# neighbour-list 2-opt and Or-opt driven by a don't-look queue (Bentley; Johnson & McGeoch), so that after
# a kick only the cities whose edges changed are re-examined.
#
# Path conventions are those of local_search_symmetric: a closed tour stores its start at both ends
# (fix_first = fix_last = True); otherwise fix_first / fix_last pin the path's first / last city.
#
# Authors: Claude (Anthropic) and D. Strano


@njit(cache=True)
def _ils_rev_delta(p, G, l, r):
    # Length change from reversing p[l..r] (inclusive).
    n = len(p)
    d = 0.0
    if l > 0:
        d += _w(G, p[l - 1], p[r]) - _w(G, p[l - 1], p[l])
    if r < n - 1:
        d += _w(G, p[l], p[r + 1]) - _w(G, p[r], p[r + 1])
    return d


@njit(cache=True)
def _ils_push(node, queue, in_q, q_tail):
    if not in_q[node]:
        in_q[node] = True
        queue[q_tail % len(queue)] = node
        q_tail += 1
    return q_tail


@njit(cache=True)
def _ils_local_search(p, pos, G, nl, K, lo_min, hi_max, is_dup, queue, in_q, q_head, q_tail, eps, lohi):
    # Process the don't-look queue until empty. Returns the total length change (<= 0), and widens
    # [lohi[0], lohi[1]] to cover every position it changed.
    # lo_min..hi_max is the range of positions that may move. is_dup: p[0] == p[n-1] (closed tour).
    n = len(p)
    total = 0.0
    while q_head < q_tail:
        a = queue[q_head % len(queue)]
        q_head += 1
        in_q[a] = False

        n_ia = 1
        ia0 = pos[a]
        ia1 = -1
        if is_dup and (a == p[0]):
            n_ia = 2
            ia0 = 0
            ia1 = n - 1

        improved = False
        # ---- 2-opt: make c a neighbour of a ----
        for ii in range(n_ia):
            i = ia0 if ii == 0 else ia1
            for orient in range(2):
                # orient 0: replace edge (a, succ); orient 1: replace edge (pred, a)
                if orient == 0:
                    has_b = i < n - 1
                    b = p[i + 1] if has_b else -1
                else:
                    has_b = i > 0
                    b = p[i - 1] if has_b else -1
                g_ab = _w(G, a, b) if has_b else np.inf
                for t in range(K):
                    c = nl[a, t]
                    if c == a:
                        continue
                    if _w(G, a, c) >= g_ab:
                        break
                    n_jc = 1
                    jc0 = pos[c]
                    if jc0 < 0:
                        continue  # c is not on this path (sub-path search with global neighbour lists)
                    if is_dup and (c == p[0]):
                        n_jc = 2
                        jc0 = 0
                    for jj in range(n_jc):
                        j = jc0 if jj == 0 else n - 1
                        if orient == 0:
                            if j > i + 1:
                                l = i + 1
                                r = j
                            elif j < i:
                                l = j + 1
                                r = i
                            else:
                                continue
                        else:
                            if j < i - 1:
                                l = j
                                r = i - 1
                            elif j > i:
                                l = i
                                r = j - 1
                            else:
                                continue
                        if (l >= r) or (l < lo_min) or (r > hi_max):
                            continue
                        d = _ils_rev_delta(p, G, l, r)
                        if d < -eps:
                            if l > 0:
                                q_tail = _ils_push(p[l - 1], queue, in_q, q_tail)
                            if r < n - 1:
                                q_tail = _ils_push(p[r + 1], queue, in_q, q_tail)
                            q_tail = _ils_push(p[l], queue, in_q, q_tail)
                            q_tail = _ils_push(p[r], queue, in_q, q_tail)
                            lo = l
                            hi = r
                            while lo < hi:
                                tmp = p[lo]
                                p[lo] = p[hi]
                                p[hi] = tmp
                                lo += 1
                                hi -= 1
                            for x in range(l, r + 1):
                                pos[p[x]] = x
                            lohi[0] = min(lohi[0], l)
                            lohi[1] = max(lohi[1], r)
                            total += d
                            improved = True
                            break
                    if improved:
                        break
                if improved:
                    break
            if improved:
                break
        if improved:
            q_tail = _ils_push(a, queue, in_q, q_tail)
            continue

        # ---- Or-opt: move a run of 1-3 interior cities that starts or ends at a ----
        if is_dup and (a == p[0]):
            continue
        ia = pos[a]
        best_d = -eps
        best_s = -1
        best_e = -1
        best_k = -1
        best_rev = False
        for L in range(1, 4):
            for side in range(2):
                if side == 0:
                    s = ia
                    e = ia + L - 1
                else:
                    if L == 1:
                        continue
                    s = ia - L + 1
                    e = ia
                if (s < 1) or (e > n - 2):
                    continue
                st = p[s]
                en = p[e]
                prv = p[s - 1]
                nxt = p[e + 1]
                gain = _w(G, prv, st) + _w(G, en, nxt) - _w(G, prv, nxt)
                if gain <= eps:
                    continue
                for end_sel in range(2):
                    x = st if end_sel == 0 else en
                    for t in range(K):
                        c = nl[x, t]
                        if c == x:
                            continue
                        n_jc = 1
                        jc0 = pos[c]
                        if jc0 < 0:
                            continue
                        if is_dup and (c == p[0]):
                            n_jc = 2
                            jc0 = 0
                        for jj in range(n_jc):
                            j = jc0 if jj == 0 else n - 1
                            if (j >= s) and (j <= e):
                                continue
                            for side_c in range(2):
                                # side_c 0: insert between c and its successor; 1: between predecessor and c
                                if side_c == 0:
                                    if j + 1 > n - 1:
                                        continue
                                    k = j + 1
                                else:
                                    if j < 1:
                                        continue
                                    k = j
                                if (k >= s) and (k <= e + 1):
                                    continue
                                u = p[k - 1]
                                v = p[k]
                                d_fwd = _w(G, u, st) + _w(G, en, v) - _w(G, u, v) - gain
                                d_rev = _w(G, u, en) + _w(G, st, v) - _w(G, u, v) - gain
                                if d_fwd < best_d:
                                    best_d = d_fwd
                                    best_s = s
                                    best_e = e
                                    best_k = k
                                    best_rev = False
                                if d_rev < best_d:
                                    best_d = d_rev
                                    best_s = s
                                    best_e = e
                                    best_k = k
                                    best_rev = True
        if best_s < 0:
            continue
        s = best_s
        e = best_e
        k = best_k
        L = e - s + 1
        q_tail = _ils_push(p[s - 1], queue, in_q, q_tail)
        q_tail = _ils_push(p[e + 1], queue, in_q, q_tail)
        q_tail = _ils_push(p[s], queue, in_q, q_tail)
        q_tail = _ils_push(p[e], queue, in_q, q_tail)
        q_tail = _ils_push(p[k - 1], queue, in_q, q_tail)
        q_tail = _ils_push(p[k], queue, in_q, q_tail)
        seg = p[s : e + 1].copy()
        if best_rev:
            seg = seg[::-1].copy()
        if k < s:
            # shift p[k .. s-1] right by L, place segment at k
            for x in range(s - 1, k - 1, -1):
                p[x + L] = p[x]
            for x in range(L):
                p[k + x] = seg[x]
            lo = k
            hi = e
        else:
            # k > e + 1: shift p[e+1 .. k-1] left by L, place segment ending at k-1
            for x in range(e + 1, k):
                p[x - L] = p[x]
            for x in range(L):
                p[k - L + x] = seg[x]
            lo = s
            hi = k - 1
        for x in range(lo, hi + 1):
            pos[p[x]] = x
        lohi[0] = min(lohi[0], lo)
        lohi[1] = max(lohi[1], hi)
        total += best_d
    return total


@njit(cache=True)
def iterated_local_search_symmetric(path, G, neighbor_lists, n_kicks, fix_first, fix_last, max_segment, focus):
    """
    Iterated local search: from the current best path, apply a double-bridge kick (a 4-opt move that 2-opt
    and 3-opt cannot undo in one step), re-optimise with neighbour-list 2-opt and Or-opt driven by a
    don't-look queue, and keep the result when it is no longer than the best. n_kicks kicks are tried
    (n_kicks = 0: only the initial neighbour-list local search).
    The kick keeps p[0] and p[n-1] in place, so fixed ends and a closed tour's duplicated start are respected.
    max_segment bounds the lengths of the two kicked segments (a local kick); <= 0 means unbounded.
    focus: cities (int64 array; empty for none) near which every kick is placed, e.g. the cities along the
    cut between two stitched halves, where the joined tour is most likely suboptimal.

    Authors: Claude (Anthropic) and D. Strano
    """
    n = len(path)
    best = np.empty(n, dtype=np.int64)
    for i in range(n):
        best[i] = path[i]
    if n < 4:
        return [x for x in best], _path_len(best, G)

    is_dup = best[0] == best[n - 1]
    lo_min = 1 if fix_first else 0
    hi_max = (n - 2) if fix_last else (n - 1)
    K = neighbor_lists.shape[1]

    # City index space: one neighbour-list row per city (the path may be a sub-path of a larger instance;
    # neighbours off the path are skipped).
    n_city = neighbor_lists.shape[0]

    scale = 0.0
    for i in range(n - 1):
        scale += abs(_w(G, best[i], best[i + 1]))
    eps = 1e-12 * (scale / (n - 1) + 1.0)

    queue = np.empty(n_city + 1, dtype=np.int64)
    in_q = np.zeros(n_city, dtype=np.bool_)
    lohi = np.empty(2, dtype=np.int64)

    # Bring the starting path to a local optimum of these neighbourhoods.
    pos = np.full(n_city, -1, dtype=np.int64)
    for i in range(n - 1, -1, -1):
        pos[best[i]] = i
    q_tail = 0
    for i in range(n):
        q_tail = _ils_push(best[i], queue, in_q, q_tail)
    lohi[0] = n
    lohi[1] = -1
    _ils_local_search(best, pos, G, neighbor_lists, K, lo_min, hi_max, is_dup, queue, in_q, 0, q_tail, eps, lohi)

    p = best.copy()
    # Cut points 1 <= i < j < k <= n-1 keep p[0] (in A) and p[n-1] (in D) where they are.
    span = n - 1
    seg_max = max_segment if max_segment > 0 else n
    n_focus = len(focus)
    for _ in range(n_kicks):
        if n_focus > 0:
            # first cut a short way before a focus city's position
            i = pos[focus[np.random.randint(0, n_focus)]] - np.random.randint(0, seg_max)
            if i < 1:
                i = 1
            elif i > span - 2:
                i = span - 2
        else:
            i = 1 + np.random.randint(0, span - 2)
        lb = min(seg_max, span - i - 1)
        j = i + 1 + np.random.randint(0, lb)
        lc = min(seg_max, span - j)
        k = j + 1 + np.random.randint(0, lc)
        # Positions i..k-1 move: they must lie in the movable range.
        if (i < lo_min) or (k - 1 > hi_max):
            continue
        d = _w(G, p[i - 1], p[j]) + _w(G, p[k - 1], p[i]) + _w(G, p[j - 1], p[k])
        d -= _w(G, p[i - 1], p[i]) + _w(G, p[j - 1], p[j]) + _w(G, p[k - 1], p[k])
        q_tail = 0
        for x in (p[i - 1], p[i], p[j - 1], p[j], p[k - 1], p[k]):
            q_tail = _ils_push(x, queue, in_q, q_tail)
        B = p[i:j].copy()
        C = p[j:k].copy()
        lc_ = k - j
        for x in range(lc_):
            p[i + x] = C[x]
        for x in range(j - i):
            p[i + lc_ + x] = B[x]
        for x in range(i, k):
            pos[p[x]] = x
        lohi[0] = i
        lohi[1] = k - 1
        d += _ils_local_search(p, pos, G, neighbor_lists, K, lo_min, hi_max, is_dup, queue, in_q, 0, q_tail, eps, lohi)
        lo = lohi[0]
        hi = lohi[1]
        if d <= eps:
            # Accept (no longer than the best): copy the changed range into best.
            for x in range(lo, hi + 1):
                best[x] = p[x]
        else:
            # Reject: restore the changed range from best.
            for x in range(lo, hi + 1):
                p[x] = best[x]
                pos[p[x]] = x

    return [x for x in best], _path_len(best, G)


@njit(cache=True)
def init_G_a_b(G_m, a, b):
    n_a_nodes = len(a)
    n_b_nodes = len(b)
    G_a = np.zeros((n_a_nodes, n_a_nodes), dtype=np.float64)
    G_b = np.zeros((n_b_nodes, n_b_nodes), dtype=np.float64)
    for i in range(n_a_nodes):
        for j in range(n_a_nodes):
            if i == j:
                continue
            G_a[i, j] = G_m[a[i], a[j]]
    for i in range(n_b_nodes):
        for j in range(n_b_nodes):
            if i == j:
                continue
            G_b[i, j] = G_m[b[i], b[j]]

    return G_a, G_b


@njit(cache=True)
def stitch_singlet(G_m, singlet, bulk):
    best_path = bulk.copy()
    best_weight = G_m[singlet, bulk[0]]
    weight = G_m[singlet, bulk[-1]]
    if weight < best_weight:
        best_weight = weight
        best_path += [singlet]
    else:
        best_path = [singlet] + best_path

    for i in range(1, len(bulk)):
        weight = G_m[singlet, bulk[i - 1]] + G_m[singlet, bulk[i]] - G_m[bulk[i - 1], bulk[i]]
        if weight < best_weight:
            best_weight = weight
            best_path = bulk.copy()
            best_path.insert(i, singlet)

    return best_path


@njit(cache=True)
def stitch_symmetric(G_m, path_a, path_b):
    if len(path_a) == 1:
        return stitch_singlet(G_m, path_a[0], path_b)

    if len(path_b) == 1:
        return stitch_singlet(G_m, path_b[0], path_a)

    terminals_a = [path_a[0], path_a[-1]]
    terminals_b = [path_b[0], path_b[-1]]

    best_connect = G_m[terminals_a[1], terminals_b[0]]
    best_path = path_b.copy()
    weight = G_m[terminals_a[0], terminals_b[1]]
    if weight < best_connect:
        best_connect = weight
        best_path += path_a
    else:
        best_path = path_a + best_path

    for _ in range(2):
        for _ in range(2):
            for i in range(1, len(path_b)):
                weight = G_m[terminals_a[0], path_b[i - 1]] + G_m[terminals_a[1], path_b[i]] - G_m[path_b[i - 1], path_b[i]]
                if weight < best_connect:
                    best_connect = weight
                    best_path = path_b.copy()
                    best_path[i:i] = path_a
            path_a.reverse()
            terminals_a.reverse()
        path_a, path_b = path_b, path_a
        terminals_a, terminals_b = terminals_b, terminals_a

    return best_path


@njit(cache=True)
def stitch_asymmetric(G_m, path_a, path_b):
    if len(path_a) == 1:
        return stitch_singlet(G_m, path_a[0], path_b)

    if len(path_b) == 1:
        return stitch_singlet(G_m, path_b[0], path_a)

    terminals_a = [path_a[0], path_a[-1]]
    terminals_b = [path_b[0], path_b[-1]]

    best_connect = G_m[terminals_a[1], terminals_b[0]]
    best_path = path_b.copy()
    weight = G_m[terminals_a[0], terminals_b[1]]
    if weight < best_connect:
        best_connect = weight
        best_path += path_a
    else:
        best_path = path_a + best_path

    for _ in range(2):
        for _ in range(2):
            path_weight = path_length(path_a, G_m) + path_length(path_b, G_m)
            best_weight = best_connect + path_weight
            for i in range(1, len(path_b)):
                weight = G_m[terminals_a[0], path_b[i - 1]] + G_m[terminals_a[1], path_b[i]] - G_m[path_b[i - 1], path_b[i]]
                if (weight + path_weight) < best_weight:
                    best_weight = weight + path_weight
                    best_path = path_b.copy()
                    best_path[i:i] = path_a
            path_a.reverse()
            terminals_a.reverse()
        path_a, path_b = path_b, path_a
        terminals_a, terminals_b = terminals_b, terminals_a

    return best_path


@njit(cache=True)
def restitch(G_m, path, is_sym):
    l = len(path)
    mid = ((l + 1) if (l & 1) and (np.random.random() < 0.5) else l) >> 1

    if mid < 4:
        return path

    path_a = restitch(G_m, path[:mid], is_sym)
    path_b = restitch(G_m, path[mid:], is_sym)

    if is_sym:
        return stitch_symmetric(G_m, path_a, path_b)

    return stitch_asymmetric(G_m, path_a, path_b)


@njit(cache=True)
def monte_carlo_driver(n_nodes):
    a, b = [], []
    for i in range(n_nodes):
        if np.random.random() < 0.5:
            a.append(i)
        else:
            b.append(i)

    return a, b


@njit(cache=True)
def monte_carlo_loop(n_nodes):
    a, b = monte_carlo_driver(n_nodes)
    while (len(a) == 0) or (len(b) == 0):
        a, b = monte_carlo_driver(n_nodes)

    return a, b


# Elara suggested replacing base-case handling with her brute-force solver
@njit(cache=True)
def tsp_bruteforce_inplace(G_m, is_cyclic, start=-1, end=-1):
    """
    Exact brute force for small n, enumerating permutations in place (Heap's algorithm) rather than taking a
    Python list of permutation tuples, which numba must type-check element by element on every call.
    Cyclic: city 0 is fixed first (rotations are equivalent); returns the closed tour [0, ..., 0], and
    start / end are ignored. Open path: start / end (>= 0) pin the first / last city.
    Valid for asymmetric G_m too (each permutation is scored in its own direction).

    Authors: Claude (Anthropic) and D. Strano
    """
    n = G_m.shape[0]
    head = 0 if is_cyclic else start
    tail = -1 if is_cyclic else end
    m = n - (1 if head >= 0 else 0) - (1 if (tail >= 0 and tail != head) else 0)
    a = np.empty(m, dtype=np.int64)
    k = 0
    for x in range(n):
        if (x != head) and (x != tail):
            a[k] = x
            k += 1
    c = np.zeros(m, dtype=np.int64)
    best = a.copy()
    best_weight = np.inf
    first = True
    i = 0
    while True:
        if first:
            first = False
        else:
            # advance to the next permutation
            while i < m:
                if c[i] < i:
                    if i & 1:
                        t = a[c[i]]
                        a[c[i]] = a[i]
                        a[i] = t
                    else:
                        t = a[0]
                        a[0] = a[i]
                        a[i] = t
                    c[i] += 1
                    i = 0
                    break
                c[i] = 0
                i += 1
            if i >= m:
                break
        w = 0.0
        for k in range(m - 1):
            w += G_m[a[k], a[k + 1]]
        if m > 0:
            if head >= 0:
                w += G_m[head, a[0]]
            if is_cyclic:
                w += G_m[a[m - 1], 0]
            elif tail >= 0:
                w += G_m[a[m - 1], tail]
        elif (head >= 0) and (tail >= 0):
            w += G_m[head, tail]
        if w < best_weight:
            best_weight = w
            best[:] = a
    path = [int(x) for x in best]
    if head >= 0:
        path = [head] + path
    if is_cyclic:
        path = path + [0]
    elif tail >= 0:
        path = path + [tail]
    return path, best_weight


@njit(cache=True)
def tsp_bruteforce_cyclic(G_m, perms):
    """
    Brute-force TSP solver for small n.
    G_m : numpy.ndarray (2D adjacency/weight matrix)
    is_cyclic : bool (default=True) – whether to close the tour

    Returns:
        (best_path, best_weight)
    """
    n = len(G_m)
    best_weight = float("inf")
    best_path = None

    # Must fix node 0 at start to remove rotational symmetry in cyclic case!

    max_i = len(perms[0]) - 1

    for perm in perms:
        path = [0] + list(perm)
        weight = 0.0
        for i in range(max_i):
            weight += G_m[path[i], path[i + 1]]
        weight += G_m[path[-1], path[0]]

        if weight < best_weight:
            best_weight = weight
            best_path = path

    best_path = best_path + [best_path[0]]

    return best_path, best_weight


@njit(cache=True)
def tsp_bruteforce_acyclic(G_m, perms):
    """
    Brute-force TSP solver for small n.
    G_m : numpy.ndarray (2D adjacency/weight matrix)
    is_cyclic : bool (default=True) – whether to close the tour

    Returns:
        (best_path, best_weight)
    """
    n = len(G_m)
    best_weight = float("inf")
    best_path = None

    # Must fix node 0 at start to remove rotational symmetry in cyclic case!

    max_i = len(perms[0]) - 1

    for path in perms:
        weight = 0.0
        for i in range(max_i):
            weight += G_m[path[i], path[i + 1]]

        if weight < best_weight:
            best_weight = weight
            best_path = path

    best_path = list(best_path)

    return best_path, best_weight


@njit(cache=True)
def tsp_symmetric_brute_force_driver(G_m, n_nodes, nodes, is_cyclic):
    if n_nodes == 3:
        if is_cyclic:
            weight_0 = G_m[0, 1] + G_m[1, 2] + G_m[2, 0]
            weight_1 = G_m[0, 2] + G_m[2, 1] + G_m[1, 0]

            if weight_0 >= weight_1:
                return (nodes + [nodes[0]], weight_0)

            nodes.reverse()

            return ([nodes[2]] + nodes, weight_1)

        w_012 = G_m[0, 1] + G_m[1, 2]
        w_021 = G_m[0, 1] + G_m[0, 2]
        w_120 = G_m[0, 2] + G_m[1, 2]

        if w_012 <= w_021 and w_012 <= w_120:  # shortest of the three paths
            return (nodes, w_012)

        if w_021 <= w_012 and w_021 <= w_120:
            return ([nodes[1], nodes[0], nodes[2]], w_021)

        return ([nodes[0], nodes[2], nodes[1]], w_120)

    if n_nodes == 2:
        if is_cyclic:
            return (nodes + [nodes[0]], 2 * G_m[0, 1])

        return (nodes, G_m[0, 1])

    return (nodes, 0)


def nearest_neighbor_lists(G_m, k_neighbors):
    """k nearest neighbours of every node by row weight, nearest first (ties: lower index first)."""
    G = np.asarray(G_m)
    k = min(k_neighbors, G.shape[1])
    idx = np.argpartition(G, k - 1, axis=1)[:, :k] if k < G.shape[1] else np.tile(np.arange(G.shape[1]), (G.shape[0], 1))
    order = np.argsort(np.take_along_axis(G, idx, axis=1), axis=1, kind="stable")
    out = np.take_along_axis(idx, order, axis=1)
    if k < k_neighbors:
        out = np.concatenate((out, np.repeat(out[:, -1:], k_neighbors - k, axis=1)), axis=1)
    return out.tolist()


def default_ils_kicks(n_nodes):
    """Default iterated-local-search budget: kicks scale with the number of cities. ils_kicks=0 disables it."""
    return 100 * n_nodes


@njit(cache=True)
def tsp_symmetric_driver(
    G_m,
    is_cyclic,
    is_top_level,
    start_node,
    end_node,
    k_neighbors,
    nodes,
    sol_a,
    sol_b,
    a,
    b,
    c,
    neighbor_lists,
    is_parallel,
    ils_kicks,
):
    path_a = [a[x] for x in sol_a[0]]
    path_b = [b[x] for x in sol_b[0]]

    if start_node is None:
        best_path = stitch_symmetric(G_m, path_a, path_b)
    else:
        best_path = path_a + path_b
        best_weight = G_m[path_a[0], path_b[0]]
        weight = G_m[path_a[0], path_b[-1]]
        if weight < best_weight:
            path_b.reverse()
            best_path = path_a + path_b
            best_weight = weight

    if not c is None:
        best_path.append(c)

    if start_node is None:
        best_path = restitch(G_m, best_path, True)
    else:
        # Re-stitch only the interior: the start node (and end node, if any) must stay in place.
        n_tail = 0 if c is None else 1
        middle = best_path[1 : len(best_path) - n_tail]
        if len(middle) > 0:
            middle = restitch(G_m, middle, True)
        best_path = best_path[:1] + middle + best_path[len(best_path) - n_tail :]

    if is_top_level:
        # Closed tour: start stored at both ends, both fixed. End node given: both ends fixed. Start node
        # only: first position fixed. Open path with free ends: neither fixed.
        if is_cyclic:
            best_path += [best_path[0]]
        fix_first = is_cyclic or (start_node is not None) or (end_node is not None)
        fix_last = is_cyclic or (end_node is not None)
        if (ils_kicks > 0) and (k_neighbors > 0):
            # Iterated local search subsumes the full-sweep local search (which costs O(n^2) per sweep).
            best_path, _ = iterated_local_search_symmetric(
                best_path, G_m, neighbor_lists, ils_kicks, fix_first, fix_last, 50, np.empty(0, dtype=np.int64)
            )
        else:
            best_path, _ = local_search_symmetric(best_path, G_m, neighbor_lists, k_neighbors, fix_first, fix_last)

    best_weight = path_length(best_path, G_m)

    return [nodes[x] for x in best_path], best_weight


def tsp_symmetric_header(
    G_m,
    nodes,
    quality,
    shots,
    anneal_t,
    anneal_h,
    repulsion_base,
    start_node,
    end_node,
    monte_carlo,
    is_cyclic,
    n_nodes,
    multi_start,
):
    if is_cyclic:
        start_node = None
        end_node = None

    is_reversed = False
    if (start_node is None) and not (end_node is None):
        # Solve from the end node, then reverse (same length for a symmetric matrix).
        is_reversed = True
        start_node = end_node
        end_node = None

    a, b, c = [], [], []
    if (start_node is None) and (end_node is None):
        if monte_carlo:
            a, b = monte_carlo_loop(n_nodes)
        else:
            best_cut = -float("inf")
            for _ in range(multi_start):
                bits = ([], [])
                while (len(bits[0]) == 0) or (len(bits[1]) == 0):
                    _, cut_value, bits, _ = spin_glass_solver(
                        G_m,
                        is_spin_glass=False,
                        quality=quality,
                        shots=shots,
                        anneal_t=anneal_t,
                        anneal_h=anneal_h,
                        repulsion_base=repulsion_base,
                    )
                if cut_value > best_cut:
                    best_cut = cut_value
                    a, b = bits
    else:
        is_cyclic = False
        a.append(nodes.index(start_node))
        b = list(range(n_nodes))
        b.remove(a[0])
        if end_node is not None:
            c.append(nodes.index(end_node))
            b.remove(c[0])

    G_a, G_b = init_G_a_b(G_m, a, b)

    return a, b, c, G_a, G_b, is_cyclic, start_node, end_node, is_reversed


def tsp_symmetric(
    G,
    start_node=None,
    end_node=None,
    quality=None,
    shots=None,
    anneal_t=None,
    anneal_h=None,
    repulsion_base=None,
    monte_carlo=True,
    k_neighbors=20,
    is_cyclic=True,
    multi_start=1,
    is_top_level=True,
    is_parallel=False,
    parallel_level=0,
    ils_kicks=None,
):
    dtype = opencl_context.dtype
    nodes = None
    n_nodes = 0
    G_m = None
    if isinstance(G, nx.Graph):
        nodes = list(G.nodes())
        n_nodes = len(nodes)
        G_m = nx.to_numpy_array(G, weight="weight", nonedge=0.0, dtype=dtype)
    else:
        n_nodes = len(G)
        nodes = list(range(n_nodes))
        G_m = G

    if is_top_level:
        # The symmetric local searches score moves in O(1) assuming G[a, b] == G[b, a]; on an asymmetric
        # matrix a "strictly improving" move sequence can cycle forever. Rounding-level asymmetry is fine.
        G_arr = np.asarray(G_m)
        if (not np.array_equal(G_arr, G_arr.T)) and (
            float(np.max(np.abs(G_arr - G_arr.T))) > 1e-9 * float(np.max(np.abs(G_arr))) + 1e-300
        ):
            raise ValueError("tsp_symmetric() requires a symmetric weight matrix; use tsp_asymmetric() instead.")

    if n_nodes < 7:
        pinned = (not is_cyclic) and ((start_node is not None) or (end_node is not None))
        if (n_nodes > 3) or (pinned and n_nodes > 1):
            s_i = -1 if (is_cyclic or start_node is None) else nodes.index(start_node)
            e_i = -1 if (is_cyclic or end_node is None) else nodes.index(end_node)
            best_path, best_weight = tsp_bruteforce_inplace(G_m, is_cyclic, s_i, e_i)

            return [nodes[x] for x in best_path], best_weight

        return tsp_symmetric_brute_force_driver(G_m, n_nodes, nodes, is_cyclic)

    # (The header's is_cyclic, start_node and end_node are the effective ones: a start or end node makes the
    # path open, and an end node alone is solved as a start node and reversed.)
    a, b, c, G_a, G_b, is_cyclic, start_node, end_node, is_reversed = tsp_symmetric_header(
        G_m,
        nodes,
        quality,
        shots,
        anneal_t,
        anneal_h,
        repulsion_base,
        start_node,
        end_node,
        monte_carlo,
        is_cyclic,
        n_nodes,
        multi_start,
    )

    if monte_carlo and is_parallel and (parallel_level < max_parallel_level) and (len(a) > 3) and (len(b) > 3):
        with ProcessPoolExecutor(max_workers=1) as executor:
            f = executor.submit(
                tsp_symmetric,
                G_a,
                None,
                None,
                quality,
                shots,
                anneal_t,
                anneal_h,
                repulsion_base,
                True,
                0,
                False,
                multi_start,
                False,
                True,
                parallel_level + 1,
            )
            sol_b = tsp_symmetric(
                G_b,
                None,
                None,
                quality,
                shots,
                anneal_t,
                anneal_h,
                repulsion_base,
                True,
                0,
                False,
                multi_start,
                False,
                True,
                parallel_level + 1,
            )
            sol_a = f.result()
    else:
        sol_a = tsp_symmetric(
            G_a,
            quality=quality,
            shots=shots,
            anneal_t=anneal_t,
            anneal_h=anneal_h,
            repulsion_base=repulsion_base,
            monte_carlo=monte_carlo,
            is_cyclic=False,
            is_top_level=False,
            k_neighbors=0,
            multi_start=multi_start,
            is_parallel=False,
        )
        sol_b = tsp_symmetric(
            G_b,
            quality=quality,
            shots=shots,
            anneal_t=anneal_t,
            anneal_h=anneal_h,
            repulsion_base=repulsion_base,
            monte_carlo=monte_carlo,
            is_cyclic=False,
            is_top_level=False,
            k_neighbors=0,
            multi_start=multi_start,
            is_parallel=False,
        )

    neighbor_lists = [[0]]
    if k_neighbors > 0:
        # Precompute nearest neighbors for each node (vectorized: O(n^2), not n^2 Python iterations)
        neighbor_lists = nearest_neighbor_lists(G_m, k_neighbors)

    best_path, best_weight = tsp_symmetric_driver(
        G_m,
        is_cyclic,
        is_top_level,
        start_node,
        end_node,
        k_neighbors,
        nodes,
        sol_a,
        sol_b,
        a,
        b,
        c[0] if len(c) else None,
        np.array(neighbor_lists),
        is_parallel,
        (default_ils_kicks(n_nodes) if ils_kicks is None else int(ils_kicks)) if is_top_level else 0,
    )

    if is_reversed:
        best_path = best_path[::-1]

    return best_path, best_weight


# Decomposition solver: recursive MaxCut bipartition (D. Strano's design) as the scaling backbone.
#
# MaxCut on the distance weights puts far-apart cities on opposite sides, so each half is spatially compact
# (measured: ~97-99% of each city's 10 nearest neighbours land on its own side). Each half is solved
# independently (in parallel, down to leaves solved by tsp_symmetric), then the two closed tours are joined
# by stitch_cycles and repaired by iterated local search whose kicks are all placed along the cut: two joined
# tours cross the cut only at the stitch, where an optimal tour crosses it many times, so the cut is where
# the joined tour is suboptimal.
#
# Authors: Claude (Anthropic) and D. Strano


@njit(cache=True)
def stitch_cycles(G, ca, cb, nl):
    """
    Join two closed tours (int64 arrays, start not repeated) into one closed tour by opening one edge of
    each and connecting the four freed ends crosswise. This generalises stitch_symmetric (which opens one
    edge of B and connects A's fixed path ends into it) by choosing which edge of A to open as well.
    Candidate pairs come from neighbour lists (cities of one tour near cities of the other), so the search
    is O((|A| + |B|) k). Returns the merged tour (start not repeated).

    Authors: Claude (Anthropic) and D. Strano
    """
    N = nl.shape[0]
    side = np.full(N, -1, dtype=np.int64)
    pos = np.full(N, -1, dtype=np.int64)
    for i in range(len(ca)):
        side[ca[i]] = 0
        pos[ca[i]] = i
    for i in range(len(cb)):
        side[cb[i]] = 1
        pos[cb[i]] = i
    K = nl.shape[1]
    best = np.inf
    bu = -1
    bv = -1
    bx = -1
    by = -1
    bcross = False
    bw = 0
    for which in range(2):
        X = ca if which == 0 else cb
        Y = cb if which == 0 else ca
        other = 1 - which
        n_x = len(X)
        n_y = len(Y)
        for i in range(n_x):
            u = X[i]
            v = X[(i + 1) % n_x]  # X-edge (u, v)
            for e in range(2):
                src = u if e == 0 else v
                for t in range(K):
                    x = nl[src, t]
                    if side[x] != other:
                        continue
                    j = pos[x]
                    for f in range(2):
                        # Y-edge (x0, y0), y0 following x0
                        if f == 0:
                            x0 = x
                            y0 = Y[(j + 1) % n_y]
                        else:
                            x0 = Y[(j - 1 + n_y) % n_y]
                            y0 = x
                        if x0 == y0:
                            continue
                        base = _w(G, u, v) + _w(G, x0, y0)
                        d0 = _w(G, u, x0) + _w(G, v, y0) - base  # parallel: (u, x0), (v, y0)
                        d1 = _w(G, u, y0) + _w(G, v, x0) - base  # crossed: (u, y0), (v, x0)
                        if d0 < best:
                            best = d0
                            bu, bv, bx, by = u, v, x0, y0
                            bcross = False
                            bw = which
                        if d1 < best:
                            best = d1
                            bu, bv, bx, by = u, v, x0, y0
                            bcross = True
                            bw = which
    X = ca if bw == 0 else cb
    Y = cb if bw == 0 else ca
    n_x = len(X)
    n_y = len(Y)
    out = np.empty(n_x + n_y, dtype=np.int64)
    if bu < 0:
        # no candidate pair (e.g. a 1-city tour with no neighbours listed): concatenate
        out[:n_x] = X
        out[n_x:] = Y
        return out
    # X opened at (u, v): v -> ... -> u
    iv = pos[bv]
    for k in range(n_x):
        out[k] = X[(iv + k) % n_x]
    if not bcross:
        # u -> x0, backwards x0 -> ... -> y0, then y0 -> v closes
        ix = pos[bx]
        for k in range(n_y):
            out[n_x + k] = Y[(ix - k + n_y) % n_y]
    else:
        # u -> y0, forwards y0 -> ... -> x0, then x0 -> v closes
        iy = pos[by]
        for k in range(n_y):
            out[n_x + k] = Y[(iy + k) % n_y]
    return out


def _cut_cities(nl, a, b, n, depth):
    """Cities with one of their `depth` nearest neighbours on the other side of the cut (a, b)."""
    side_a = np.zeros(n, dtype=np.bool_)
    side_a[a] = True
    near = nl[:, :depth]
    cross = side_a[near] != side_a[:, None]
    return np.nonzero(cross.any(axis=1))[0].astype(np.int64)


_mp_context = None


def _process_context():
    """
    Worker processes start from a forkserver, never by fork() from this process: once numba's OpenMP
    threading layer is running here (any parallel kernel, e.g. in BLS), fork() is unsafe and aborts.
    """
    global _mp_context
    if _mp_context is None:
        import multiprocessing

        try:
            _mp_context = multiprocessing.get_context("forkserver")
            _mp_context.set_forkserver_preload(["pyqrackising.tsp"])
        except ValueError:
            _mp_context = multiprocessing.get_context("spawn")
    return _mp_context


def _decomposed_cycle(G_m, leaf_size, k_neighbors, ils_kicks_per_city, cut_kicks_per_city, cut_depth, seed,
                      is_parallel, parallel_level):
    """Closed tour (start not repeated, local indices) of the cities of G_m."""
    n = G_m.shape[0]
    if n <= leaf_size:
        if n == 1:
            return [0]
        path, _ = tsp_symmetric(G_m, ils_kicks=ils_kicks_per_city * n, k_neighbors=k_neighbors)
        return [int(x) for x in path[:-1]]

    rng = np.random.default_rng(seed)
    _, _, (a, b), _ = bls_refine(G_m, cycles=1, chains=1, seed=int(rng.integers(1 << 31)))
    a = list(a)
    b = list(b)
    if (len(a) == 0) or (len(b) == 0):
        mask = rng.random(n) < 0.5
        a = list(np.nonzero(mask)[0])
        b = list(np.nonzero(~mask)[0])
    G_a, G_b = init_G_a_b(G_m, a, b)
    args_a = (G_a, leaf_size, k_neighbors, ils_kicks_per_city, cut_kicks_per_city, cut_depth,
              int(rng.integers(1 << 31)), is_parallel, parallel_level + 1)
    args_b = (G_b, leaf_size, k_neighbors, ils_kicks_per_city, cut_kicks_per_city, cut_depth,
              int(rng.integers(1 << 31)), is_parallel, parallel_level + 1)
    if is_parallel and (parallel_level < max_parallel_level):
        with ProcessPoolExecutor(max_workers=1, mp_context=_process_context()) as executor:
            f = executor.submit(_decomposed_cycle, *args_a)
            cb = _decomposed_cycle(*args_b)
            ca = f.result()
    else:
        ca = _decomposed_cycle(*args_a)
        cb = _decomposed_cycle(*args_b)

    nl = np.array(nearest_neighbor_lists(G_m, k_neighbors), dtype=np.int64)
    c = stitch_cycles(G_m, np.array([a[x] for x in ca], dtype=np.int64), np.array([b[x] for x in cb], dtype=np.int64), nl)
    focus = _cut_cities(nl, np.array(a, dtype=np.int64), np.array(b, dtype=np.int64), n, cut_depth)
    tour = [int(x) for x in c] + [int(c[0])]
    tour, _ = iterated_local_search_symmetric(tour, G_m, nl, cut_kicks_per_city * len(focus), True, True, 50, focus)
    return tour[:-1]


def tsp_symmetric_decomposed(
    G,
    leaf_size=1024,
    k_neighbors=20,
    ils_kicks_per_city=100,
    cut_kicks_per_city=100,
    cut_depth=5,
    seed=None,
    is_parallel=True,
):
    """
    Closed-tour symmetric TSP by recursive MaxCut bipartition (Breakout Local Search on the distance
    weights) down to leaves of at most leaf_size cities, each solved by tsp_symmetric; the two halves at
    each level are solved in parallel (is_parallel), joined by stitch_cycles, and repaired by iterated
    local search with every kick placed along the cut (cut_kicks_per_city kicks per city that has one of
    its cut_depth nearest neighbours across the cut).

    G: networkx.Graph or dense symmetric numpy matrix. Returns (closed tour, length) like tsp_symmetric.
    (Open paths and fixed start / end nodes: use tsp_symmetric.)

    Authors: Claude (Anthropic) and D. Strano
    """
    if isinstance(G, nx.Graph):
        nodes = list(G.nodes())
        G_m = nx.to_numpy_array(G, weight="weight", nonedge=0.0, dtype=np.float64)
    else:
        G_m = np.asarray(G, dtype=np.float64)
        nodes = list(range(G_m.shape[0]))
    n = G_m.shape[0]
    if n <= leaf_size:
        path, w = tsp_symmetric(G_m, ils_kicks=ils_kicks_per_city * n, k_neighbors=k_neighbors)
        return [nodes[x] for x in path], w
    if (not np.array_equal(G_m, G_m.T)) and (
        float(np.max(np.abs(G_m - G_m.T))) > 1e-9 * float(np.max(np.abs(G_m))) + 1e-300
    ):
        raise ValueError("tsp_symmetric_decomposed() requires a symmetric weight matrix.")
    leaf_size = max(8, int(leaf_size))
    c = _decomposed_cycle(G_m, leaf_size, k_neighbors, ils_kicks_per_city, cut_kicks_per_city, cut_depth, seed,
                          is_parallel, 0)
    tour = c + [c[0]]
    return [nodes[x] for x in tour], path_length(np.array(tour, dtype=np.int64), G_m)


# Sparse and streaming versions of the decomposition solver. They work on global city ids throughout:
# neighbour lists are computed once (O(n^2) weight evaluations, the same order as Breakout Local Search on
# a complete graph, in O(n k) memory), leaves are materialised as small dense matrices and solved by
# tsp_symmetric, and stitch_cycles / the cut-focused iterated local search read weights through _w.
# Sparse semantics are those of tsp_symmetric_sparse: an absent entry weighs 0.
#
# Authors: Claude (Anthropic) and D. Strano


@njit(parallel=True, cache=True)
def _nearest_neighbor_lists_generic(G, cities, N, k):
    """k nearest cities (by weight) of every city in `cities`; rows of other ids are unused."""
    m = len(cities)
    kk = min(k, m - 1)
    out = np.zeros((N, k), dtype=np.int64)
    for r in prange(m):
        a = cities[r]
        bw = np.full(kk, np.inf)
        bi = np.zeros(kk, dtype=np.int64)
        for s in range(m):
            b = cities[s]
            if b == a:
                continue
            w = _w(G, a, b)
            if w < bw[kk - 1]:
                t = kk - 1
                while (t > 0) and (bw[t - 1] > w):
                    bw[t] = bw[t - 1]
                    bi[t] = bi[t - 1]
                    t -= 1
                bw[t] = w
                bi[t] = b
        for t in range(k):
            out[a, t] = bi[t] if t < kk else bi[kk - 1]
    return out


@njit(cache=True)
def _dense_block(G, idx):
    m = len(idx)
    out = np.zeros((m, m))
    for i in range(m):
        for j in range(i + 1, m):
            w = _w(G, idx[i], idx[j])
            out[i, j] = w
            out[j, i] = w
    return out


def _cut_cities_generic(nl, a, b, depth):
    side = np.zeros(nl.shape[0], dtype=np.int8)
    side[a] = 1
    side[b] = 2
    cities = np.concatenate((a, b))
    near = side[nl[cities, :depth]]
    own = side[cities][:, None]
    return cities[((near != own) & (near != 0)).any(axis=1)].astype(np.int64)


def _decomposed_generic(G, S, idx, nl, leaf_size, ils_kicks_per_city, cut_kicks_per_city, cut_depth, seed,
                        is_parallel, parallel_level):
    """
    Closed tour (start not repeated, global city ids) through the cities idx (int64 array).
    G: weight access for _w (CSR tuple or jitted function); S: symmetric scipy CSR (sparse) or None
    (streaming), used for the Breakout Local Search bipartition.
    """
    n = len(idx)
    if n <= leaf_size:
        if n == 1:
            return [int(idx[0])]
        path, _ = tsp_symmetric(_dense_block(G, idx), ils_kicks=ils_kicks_per_city * n)
        return [int(idx[x]) for x in path[:-1]]

    rng = np.random.default_rng(seed)
    bseed = int(rng.integers(1 << 31))
    if S is not None:
        _, _, (a, b), _ = bls_refine(S[idx][:, idx], cycles=1, chains=1, seed=bseed)
        a = idx[np.array(a, dtype=np.int64)] if len(a) else np.empty(0, dtype=np.int64)
        b = idx[np.array(b, dtype=np.int64)] if len(b) else np.empty(0, dtype=np.int64)
    else:
        _, _, (a, b), _ = bls_refine_streaming(G, [int(x) for x in idx], cycles=1, chains=1, seed=bseed)
        a = np.array(a, dtype=np.int64)
        b = np.array(b, dtype=np.int64)
    if (len(a) == 0) or (len(b) == 0):
        mask = rng.random(n) < 0.5
        a = idx[mask]
        b = idx[~mask]

    args_a = (G, S, a, nl, leaf_size, ils_kicks_per_city, cut_kicks_per_city, cut_depth, int(rng.integers(1 << 31)),
              is_parallel, parallel_level + 1)
    args_b = (G, S, b, nl, leaf_size, ils_kicks_per_city, cut_kicks_per_city, cut_depth, int(rng.integers(1 << 31)),
              is_parallel, parallel_level + 1)
    if is_parallel and (parallel_level < max_parallel_level):
        with ProcessPoolExecutor(max_workers=1, mp_context=_process_context()) as executor:
            f = executor.submit(_decomposed_generic, *args_a)
            cb = _decomposed_generic(*args_b)
            ca = f.result()
    else:
        ca = _decomposed_generic(*args_a)
        cb = _decomposed_generic(*args_b)

    c = stitch_cycles(G, np.array(ca, dtype=np.int64), np.array(cb, dtype=np.int64), nl)
    focus = _cut_cities_generic(nl, a, b, cut_depth)
    tour = [int(x) for x in c] + [int(c[0])]
    tour, _ = iterated_local_search_symmetric(tour, G, nl, cut_kicks_per_city * len(focus), True, True, 50, focus)
    return tour[:-1]


def _finish_decomposed(G, c, nl, is_cyclic):
    """Closed tour -> (closed tour or open path, length). Open: drop the heaviest edge, then local search."""
    if is_cyclic:
        tour = c + [c[0]]
        return tour, _path_len(np.array(tour, dtype=np.int64), G)
    n = len(c)
    wmax = -np.inf
    cut = 0
    for i in range(n):
        w = _w_py(G, c[i], c[(i + 1) % n])
        if w > wmax:
            wmax = w
            cut = i
    path = c[cut + 1:] + c[:cut + 1]
    path, w = iterated_local_search_symmetric(path, G, nl, 0, False, False, 50, np.empty(0, dtype=np.int64))
    return path, w


@njit(cache=True)
def _w_jit(G, a, b):
    return _w(G, a, b)


def _w_py(G, a, b):
    return _w_jit(G, a, b)


def _decomposed_entry(G, S, cities, leaf_size, k_neighbors, ils_kicks_per_city, cut_kicks_per_city, cut_depth,
                      is_cyclic, seed, is_parallel):
    cities = np.asarray(cities, dtype=np.int64)
    N = int(cities.max()) + 1
    nl = _nearest_neighbor_lists_generic(G, cities, N, k_neighbors)
    c = _decomposed_generic(G, S, cities, nl, max(8, int(leaf_size)), ils_kicks_per_city, cut_kicks_per_city,
                            cut_depth, seed, is_parallel, 0)
    return _finish_decomposed(G, c, nl, is_cyclic)


def tsp_symmetric_sparse_decomposed(
    G,
    leaf_size=1024,
    k_neighbors=20,
    ils_kicks_per_city=100,
    cut_kicks_per_city=100,
    cut_depth=5,
    is_cyclic=False,
    seed=None,
    is_parallel=True,
):
    """
    tsp_symmetric_decomposed for a sparse weight matrix (scipy sparse, read as its upper triangle, absent
    entries weighing 0 as in tsp_symmetric_sparse; or a networkx.Graph). Memory O(nnz + n k + leaf_size^2).
    is_cyclic=False (default, like tsp_symmetric_sparse) returns an open path. Returns (path, length).

    Authors: Claude (Anthropic) and D. Strano
    """
    if isinstance(G, nx.Graph):
        nodes = list(G.nodes())
        U = to_scipy_sparse_upper_triangular(G, nodes, len(nodes), np.float64)
    else:
        nodes = list(range(G.shape[0]))
        U = sp_upper(G)
    U = U.tocsr().astype(np.float64)
    U.sum_duplicates()
    U.sort_indices()
    S = (U + U.T).tocsr()
    Gt = (U.data, U.indptr.astype(np.int64), U.indices.astype(np.int64))
    path, w = _decomposed_entry(Gt, S, np.arange(len(nodes)), leaf_size, k_neighbors, ils_kicks_per_city,
                                cut_kicks_per_city, cut_depth, is_cyclic, seed, is_parallel)
    return [nodes[x] for x in path], w


def tsp_symmetric_streaming_decomposed(
    G_func,
    nodes,
    leaf_size=1024,
    k_neighbors=20,
    ils_kicks_per_city=100,
    cut_kicks_per_city=100,
    cut_depth=5,
    is_cyclic=False,
    seed=None,
    is_parallel=True,
):
    """
    tsp_symmetric_decomposed for a numba-jitted symmetric weight function G_func(u, v) over nodes
    (non-negative ints), never materialising the n x n matrix: memory O(n k + leaf_size^2).
    is_cyclic=False (default, like tsp_symmetric_streaming) returns an open path. Returns (path, length).

    Authors: Claude (Anthropic) and D. Strano
    """
    return _decomposed_entry(G_func, None, np.asarray(nodes, dtype=np.int64), leaf_size, k_neighbors,
                             ils_kicks_per_city, cut_kicks_per_city, cut_depth, is_cyclic, seed, is_parallel)


def sp_upper(G):
    """Upper triangle (with the diagonal dropped) of a scipy sparse matrix given as either triangle or both."""
    import scipy.sparse as _sp

    G = _sp.csr_matrix(G)
    U = _sp.triu(G, k=1)
    L = _sp.tril(G, k=-1)
    if L.nnz and not U.nnz:
        U = L.T
    return U.tocsr()


@njit(cache=True)
def tsp_asymmetric_brute_force_driver(G_m, n_nodes, nodes, is_cyclic):
    if n_nodes == 2:
        weight = G_m[0, 1]
        if G_m[1, 0] < weight:
            weight = G_m[1, 0]
            nodes.reverse()

        if is_cyclic:
            return (nodes + [nodes[0]], G_m[0, 1] + G_m[1, 0])

        return (nodes, weight)

    return (nodes, 0)


@njit(cache=True)
def tsp_asymmetric_driver(
    G_m,
    is_reversed,
    is_cyclic,
    is_top_level,
    start_node,
    end_node,
    k_neighbors,
    nodes,
    sol_a,
    sol_b,
    a,
    b,
    c,
    neighbor_lists,
    is_parallel,
):
    path_a = [a[x] for x in sol_a[0]]
    path_b = [b[x] for x in sol_b[0]]

    if start_node is None:
        best_path = stitch_asymmetric(G_m, path_a, path_b)
    else:
        best_path = path_a + path_b

    if not c is None:
        best_path.append(c)

    if start_node is None:
        best_path = restitch(G_m, best_path, False)
    else:
        # Re-stitch only the interior: the start node (and end node, if any) must stay in place.
        n_tail = 0 if c is None else 1
        middle = best_path[1 : len(best_path) - n_tail]
        if len(middle) > 0:
            middle = restitch(G_m, middle, False)
        best_path = best_path[:1] + middle + best_path[len(best_path) - n_tail :]

    if is_top_level:
        if is_cyclic:
            best_path += [best_path[0]]
            final_path, best_weight = two_opt_parallel(best_path.copy(), G_m) if is_parallel else two_opt(best_path.copy(), G_m)
            best_path.reverse()
            path, weight = two_opt_parallel(best_path, G_m) if is_parallel else two_opt(best_path, G_m)
            if weight < best_weight:
                final_path, best_weight = path, weight
        elif not end_node is None:
            # Start and end fixed: the reversed path would swap them, so it is not a candidate.
            final_path, best_weight = two_opt_parallel(best_path.copy(), G_m) if is_parallel else two_opt(best_path.copy(), G_m)
        elif not start_node is None:
            # Start fixed: the reversed path would put it last, so it is not a candidate.
            final_path, best_weight = anchored_two_opt_parallel(best_path.copy(), G_m) if is_parallel else anchored_two_opt(best_path.copy(), G_m)
        else:
            final_path, best_weight = one_way_two_opt_parallel(best_path.copy(), G_m) if is_parallel else one_way_two_opt(best_path.copy(), G_m)
            best_path.reverse()
            path, weight = one_way_two_opt_parallel(best_path, G_m) if is_parallel else one_way_two_opt(best_path, G_m)
            if weight < best_weight:
                final_path, best_weight = path, weight

        if k_neighbors > 0:
            best_path = final_path
            final_path, best_weight = (
                targeted_three_opt_parallel(best_path.copy(), G_m, neighbor_lists, k_neighbors)
                if is_parallel
                else targeted_three_opt(best_path.copy(), G_m, neighbor_lists, k_neighbors)
            )
            if start_node is None:
                # (Reversal is only a valid candidate when no start node is fixed.)
                best_path.reverse()
                path, weight = (
                    targeted_three_opt_parallel(best_path, G_m, neighbor_lists, k_neighbors)
                    if is_parallel
                    else targeted_three_opt(best_path, G_m, neighbor_lists, k_neighbors)
                )
                if weight < best_weight:
                    final_path, best_weight = path, weight
    else:
        final_path = best_path

    best_weight = path_length(final_path, G_m)

    if is_reversed:
        final_path.reverse()

    return [nodes[x] for x in final_path], best_weight


def tsp_asymmetric_header(
    G_m,
    nodes,
    quality,
    shots,
    anneal_t,
    anneal_h,
    repulsion_base,
    start_node,
    end_node,
    monte_carlo,
    is_cyclic,
    n_nodes,
    multi_start,
):
    if is_cyclic:
        start_node = None
        end_node = None

    is_reversed = False
    if (start_node is None) and not (end_node is None):
        is_reversed = True
        start_node = end_node
        end_node = None
        G_m = G_m.T

    a, b, c = [], [], []
    if (start_node is None) and (end_node is None):
        if monte_carlo:
            a, b = monte_carlo_loop(n_nodes)
        else:
            best_cut = -float("inf")
            for _ in range(multi_start):
                bits = ([], [])
                while (len(bits[0]) == 0) or (len(bits[1]) == 0):
                    _, cut_value, bits, _ = spin_glass_solver(
                        (G_m + G_m.T) / 2,
                        is_spin_glass=False,
                        quality=quality,
                        shots=shots,
                        anneal_t=anneal_t,
                        anneal_h=anneal_h,
                        repulsion_base=repulsion_base,
                    )
                if cut_value > best_cut:
                    best_cut = cut_value
                    a, b = bits
    else:
        is_cyclic = False
        a.append(nodes.index(start_node))
        b = list(range(n_nodes))
        b.remove(a[0])
        if end_node is not None:
            c.append(nodes.index(end_node))
            b.remove(c[0])

    G_a, G_b = init_G_a_b(G_m, a, b)

    # G_m is transposed when an end node alone is solved as a start node (the driver reverses the result).
    return a, b, c, G_a, G_b, is_cyclic, is_reversed, G_m, start_node, end_node


def tsp_asymmetric(
    G,
    start_node=None,
    end_node=None,
    quality=None,
    shots=None,
    anneal_t=None,
    anneal_h=None,
    repulsion_base=None,
    monte_carlo=True,
    k_neighbors=20,
    is_cyclic=True,
    multi_start=1,
    is_top_level=True,
    is_parallel=False,
    parallel_level=0,
):
    dtype = opencl_context.dtype
    nodes = None
    n_nodes = 0
    G_m = None
    if isinstance(G, nx.Graph):
        nodes = list(G.nodes())
        n_nodes = len(nodes)
        G_m = nx.to_numpy_array(G, weight="weight", nonedge=0.0, dtype=dtype)
    else:
        n_nodes = len(G)
        nodes = list(range(n_nodes))
        G_m = G

    if n_nodes < 7:
        pinned = (not is_cyclic) and ((start_node is not None) or (end_node is not None))
        if (n_nodes > 2) or (pinned and n_nodes > 1):
            s_i = -1 if (is_cyclic or start_node is None) else nodes.index(start_node)
            e_i = -1 if (is_cyclic or end_node is None) else nodes.index(end_node)
            best_path, best_weight = tsp_bruteforce_inplace(G_m, is_cyclic, s_i, e_i)

            return [nodes[x] for x in best_path], best_weight

        return tsp_asymmetric_brute_force_driver(G_m, n_nodes, nodes, is_cyclic)

    a, b, c, G_a, G_b, is_cyclic, is_reversed, G_m, start_node, end_node = tsp_asymmetric_header(
        G_m,
        nodes,
        quality,
        shots,
        anneal_t,
        anneal_h,
        repulsion_base,
        start_node,
        end_node,
        monte_carlo,
        is_cyclic,
        n_nodes,
        multi_start,
    )

    if monte_carlo and is_parallel and (parallel_level < max_parallel_level) and (len(a) > 2) and (len(b) > 2):
        with ProcessPoolExecutor(max_workers=1) as executor:
            f = executor.submit(
                tsp_asymmetric,
                G_a,
                None,
                None,
                quality,
                shots,
                anneal_t,
                anneal_h,
                repulsion_base,
                True,
                0,
                False,
                multi_start,
                False,
                True,
                parallel_level + 1,
            )
            sol_b = tsp_asymmetric(
                G_b,
                None,
                None,
                quality,
                shots,
                anneal_t,
                anneal_h,
                repulsion_base,
                True,
                0,
                False,
                multi_start,
                False,
                True,
                parallel_level + 1,
            )
            sol_a = f.result()
    else:
        sol_a = tsp_asymmetric(
            G_a,
            quality=quality,
            shots=shots,
            anneal_t=anneal_t,
            anneal_h=anneal_h,
            repulsion_base=repulsion_base,
            monte_carlo=monte_carlo,
            is_cyclic=False,
            is_top_level=False,
            k_neighbors=0,
            multi_start=multi_start,
            is_parallel=False,
        )
        sol_b = tsp_asymmetric(
            G_b,
            quality=quality,
            shots=shots,
            anneal_t=anneal_t,
            anneal_h=anneal_h,
            repulsion_base=repulsion_base,
            monte_carlo=monte_carlo,
            is_cyclic=False,
            is_top_level=False,
            k_neighbors=0,
            multi_start=multi_start,
            is_parallel=False,
        )

    neighbor_lists = [[0]]
    if k_neighbors > 0:
        # Precompute nearest neighbors for each node (vectorized: O(n^2), not n^2 Python iterations)
        neighbor_lists = nearest_neighbor_lists(G_m, k_neighbors)

    return tsp_asymmetric_driver(
        G_m,
        is_reversed,
        is_cyclic,
        is_top_level,
        start_node,
        end_node,
        k_neighbors,
        nodes,
        sol_a,
        sol_b,
        a,
        b,
        c[0] if len(c) else None,
        np.array(neighbor_lists),
        is_parallel,
    )


@njit(cache=True)
def get_G_m(G_data, G_rows, G_cols, low, high):
    if high < low:
        low, high = high, low

    start = G_rows[low]
    end = G_rows[low + 1]

    i = binary_search(G_cols[start:end], high) + start
    if i < end:
        return G_data[i]

    return 0.0


@njit(cache=True)
def path_length_sparse(path, G_data, G_rows, G_cols):
    tot_len = 0.0
    for i in range(len(path) - 1):
        low, high = path[i], path[i + 1]
        if high < low:
            low, high = high, low

        start = G_rows[low]
        end = G_rows[low + 1]

        i = binary_search(G_cols[start:end], high) + start
        if i < end:
            tot_len += G_data[i]

    return tot_len


@njit(cache=True)
def one_way_two_opt_sparse(best_path, G_data, G_rows, G_cols):
    improved = True
    best_dist = path_length_sparse(best_path, G_data, G_rows, G_cols)
    path_len = len(best_path)

    while improved:
        improved = False
        for i in range(1, path_len - 1):
            for j in range(i + 2, path_len):
                new_path = best_path[:]
                new_path[i:j] = best_path[j - 1 : i - 1 : -1]
                new_dist = path_length_sparse(new_path, G_data, G_rows, G_cols)
                if new_dist < best_dist:
                    best_path, best_dist = new_path, new_dist
                    improved = True

    return best_path, best_dist


@njit(parallel=True, cache=True)
def one_way_two_opt_sparse_parallel(best_path, G_data, G_rows, G_cols):
    improved = True
    best_dist = path_length_sparse(best_path, G_data, G_rows, G_cols)
    paths = [best_path] * n_threads
    dists = [best_dist] * n_threads
    path_len = len(best_path)

    while improved:
        improved = False
        for i in range(1, path_len - 1):
            for j in range(i + 2, path_len, n_threads):
                max_k = min(n_threads, path_len - j)
                for k in prange(max_k):
                    l = j + k
                    new_path = best_path[:]
                    new_path[i:l] = best_path[l - 1 : i - 1 : -1]
                    dists[k] = path_length_sparse(new_path, G_data, G_rows, G_cols)
                    paths[k] = new_path
                for k in range(max_k):
                    if dists[k] < best_dist:
                        best_path, best_dist, improved = paths[k], dists[k], True

    return best_path, best_dist


@njit(cache=True)
def targeted_three_opt_sparse(path, G_data, G_rows, G_cols, neighbor_lists, k_neighbors=20):
    n = len(path)
    best_path = path[:]
    best_dist = path_length_sparse(best_path, G_data, G_rows, G_cols)
    improved = True

    while improved:
        improved = False
        # neighbor_lists holds node ids; the moves below index tour positions
        pos = tour_positions(path)
        for i in range(n - 5):
            for _j in range(k_neighbors):
                j = pos[neighbor_lists[path[i], _j]]
                if j <= i or j >= n - 3:
                    continue
                for _k in range(k_neighbors):
                    k = pos[neighbor_lists[path[j], _k]]
                    if k <= j or k >= n - 1:
                        continue

                    # 7 unique cases (same as brute force, but restricted)
                    new_path = best_path[: i + 1] + best_path[i + 1 : j + 1][::-1] + best_path[j + 1 :]
                    dist = path_length_sparse(new_path, G_data, G_rows, G_cols)
                    if dist < best_dist:
                        best_path, best_dist, improved = new_path, dist, True
                        break

                    new_path = best_path[: j + 1] + best_path[j + 1 : k + 1][::-1] + best_path[k + 1 :]
                    dist = path_length_sparse(new_path, G_data, G_rows, G_cols)
                    if dist < best_dist:
                        best_path, best_dist, improved = new_path, dist, True
                        break

                    new_path = best_path[: i + 1] + best_path[i + 1 : j + 1][::-1] + best_path[j + 1 : k + 1][::-1] + best_path[k + 1 :]
                    dist = path_length_sparse(new_path, G_data, G_rows, G_cols)
                    if dist < best_dist:
                        best_path, best_dist, improved = new_path, dist, True
                        break

                    new_path = best_path[: i + 1] + best_path[j + 1 : k + 1] + best_path[i + 1 : j + 1] + best_path[k + 1 :]
                    dist = path_length_sparse(new_path, G_data, G_rows, G_cols)
                    if dist < best_dist:
                        best_path, best_dist, improved = new_path, dist, True
                        break

                    new_path = best_path[: i + 1] + best_path[j + 1 : k + 1][::-1] + best_path[i + 1 : j + 1][::-1] + best_path[k + 1 :]
                    dist = path_length_sparse(new_path, G_data, G_rows, G_cols)
                    if dist < best_dist:
                        best_path, best_dist, improved = new_path, dist, True
                        break

                    new_path = best_path[: i + 1] + best_path[j + 1 : k + 1] + best_path[i + 1 : j + 1][::-1] + best_path[k + 1 :]
                    dist = path_length_sparse(new_path, G_data, G_rows, G_cols)
                    if dist < best_dist:
                        best_path, best_dist, improved = new_path, dist, True
                        break

                    new_path = best_path[: i + 1] + best_path[j + 1 : k + 1][::-1] + best_path[i + 1 : j + 1] + best_path[k + 1 :]
                    dist = path_length_sparse(new_path, G_data, G_rows, G_cols)
                    if dist < best_dist:
                        best_path, best_dist, improved = new_path, dist, True
                        break

                if improved:
                    break

            if improved:
                break

        path = best_path[:]

    return best_path, best_dist


@njit(parallel=True, cache=True)
def targeted_three_opt_sparse_parallel(path, G_data, G_rows, G_cols, neighbor_lists, k_neighbors=20):
    n = len(path)
    best_path = path[:]
    best_dist = path_length_sparse(best_path, G_data, G_rows, G_cols)
    paths = [best_path] * 7
    dists = [best_dist] * 7
    improved = True

    while improved:
        improved = False
        # neighbor_lists holds node ids; the moves below index tour positions
        pos = tour_positions(path)
        for i in range(n - 5):
            for _j in range(k_neighbors):
                j = pos[neighbor_lists[path[i], _j]]
                if j <= i or j >= n - 3:
                    continue
                for _k in range(k_neighbors):
                    k = pos[neighbor_lists[path[j], _k]]
                    if k <= j or k >= n - 1:
                        continue

                    # 7 unique cases (same as brute force, but restricted)
                    for l in prange(7):
                        match l:
                            case 0:
                                new_path = best_path[: i + 1] + best_path[i + 1 : j + 1][::-1] + best_path[j + 1 :]
                            case 1:
                                new_path = best_path[: j + 1] + best_path[j + 1 : k + 1][::-1] + best_path[k + 1 :]
                            case 2:
                                new_path = best_path[: i + 1] + best_path[i + 1 : j + 1][::-1] + best_path[j + 1 : k + 1][::-1] + best_path[k + 1 :]
                            case 3:
                                new_path = best_path[: i + 1] + best_path[j + 1 : k + 1] + best_path[i + 1 : j + 1] + best_path[k + 1 :]
                            case 4:
                                new_path = best_path[: i + 1] + best_path[j + 1 : k + 1][::-1] + best_path[i + 1 : j + 1][::-1] + best_path[k + 1 :]
                            case 5:
                                new_path = best_path[: i + 1] + best_path[j + 1 : k + 1] + best_path[i + 1 : j + 1][::-1] + best_path[k + 1 :]
                            case _:
                                new_path = best_path[: i + 1] + best_path[j + 1 : k + 1][::-1] + best_path[i + 1 : j + 1] + best_path[k + 1 :]

                        dists[l] = path_length_sparse(new_path, G_data, G_rows, G_cols)
                        paths[l] = new_path

                    for l in range(7):
                        if dists[l] < best_dist:
                            best_path, best_dist, improved = paths[l], dists[l], True

                    if improved:
                        break

                if improved:
                    break

            if improved:
                break

        path = best_path[:]

    return best_path, best_dist


@njit(cache=True)
def stitch_singlet_sparse(G_data, G_rows, G_cols, singlet, bulk):
    best_path = bulk.copy()
    best_weight = get_G_m(G_data, G_rows, G_cols, singlet, bulk[0])
    weight = get_G_m(G_data, G_rows, G_cols, singlet, bulk[-1])
    if weight < best_weight:
        best_weight = weight
        best_path += [singlet]
    else:
        best_path = [singlet] + best_path

    for i in range(1, len(bulk)):
        weight = (
            get_G_m(G_data, G_rows, G_cols, singlet, bulk[i - 1])
            + get_G_m(G_data, G_rows, G_cols, singlet, bulk[i])
            - get_G_m(G_data, G_rows, G_cols, bulk[i - 1], bulk[i])
        )
        if weight < best_weight:
            best_weight = weight
            best_path = bulk.copy()
            best_path.insert(i, singlet)

    return best_path


@njit(cache=True)
def stitch_sparse_symmetric(G_data, G_rows, G_cols, path_a, path_b):
    if len(path_a) == 1:
        return stitch_singlet_sparse(G_data, G_rows, G_cols, path_a[0], path_b)

    if len(path_b) == 1:
        return stitch_singlet_sparse(G_data, G_rows, G_cols, path_b[0], path_a)

    terminals_a = [path_a[0], path_a[-1]]
    terminals_b = [path_b[0], path_b[-1]]

    best_connect = get_G_m(G_data, G_rows, G_cols, terminals_a[1], terminals_b[0])
    best_path = path_b.copy()
    weight = get_G_m(G_data, G_rows, G_cols, terminals_a[0], terminals_b[1])
    if weight < best_connect:
        best_connect = weight
        best_path += path_a
    else:
        best_path = path_a + best_path

    for _ in range(2):
        for _ in range(2):
            for i in range(1, len(path_b)):
                weight = (
                    get_G_m(G_data, G_rows, G_cols, terminals_a[0], path_b[i - 1])
                    + get_G_m(G_data, G_rows, G_cols, terminals_a[1], path_b[i])
                    - get_G_m(G_data, G_rows, G_cols, path_b[i - 1], path_b[i])
                )
                if weight < best_connect:
                    best_connect = weight
                    best_path = path_b.copy()
                    best_path[i:i] = path_a
            path_a.reverse()
            terminals_a.reverse()
        path_a, path_b = path_b, path_a
        terminals_a, terminals_b = terminals_b, terminals_a

    return best_path


@njit(cache=True)
def restitch_sparse(G_data, G_rows, G_cols, path):
    l = len(path)
    mid = ((l + 1) if (l & 1) and (np.random.random() < 0.5) else l) >> 1

    if mid < 4:
        return path

    path_a = restitch_sparse(G_data, G_rows, G_cols, path[:mid])
    path_b = restitch_sparse(G_data, G_rows, G_cols, path[mid:])

    return stitch_sparse_symmetric(G_data, G_rows, G_cols, path_a, path_b)


@njit(cache=True)
def tsp_sparse_brute_force_driver(G_data, G_rows, G_cols, n_nodes, nodes):
    if n_nodes == 3:
        w_012 = get_G_m(G_data, G_rows, G_cols, 0, 1) + get_G_m(G_data, G_rows, G_cols, 1, 2)
        w_021 = get_G_m(G_data, G_rows, G_cols, 0, 1) + get_G_m(G_data, G_rows, G_cols, 0, 2)
        w_120 = get_G_m(G_data, G_rows, G_cols, 0, 2) + get_G_m(G_data, G_rows, G_cols, 1, 2)

        if w_012 <= w_021 and w_012 <= w_120:  # shortest of the three paths
            return (nodes, w_012)

        if w_021 <= w_012 and w_021 <= w_120:
            return ([nodes[1], nodes[0], nodes[2]], w_021)

        return ([nodes[0], nodes[2], nodes[1]], w_120)

    if n_nodes == 2:
        return (nodes, get_G_m(G_data, G_rows, G_cols, 0, 1))

    return (nodes, 0)


@njit(cache=True)
def tsp_sparse_bruteforce(G_data, G_rows, G_cols, perms):
    n = len(G_rows) - 1
    best_weight = float("inf")
    best_path = None

    # Must fix node 0 at start to remove rotational symmetry in cyclic case!

    max_i = len(perms[0]) - 1

    for path in perms:
        weight = 0.0
        for i in range(max_i):
            low, high = path[i], path[i + 1]
            if high < low:
                low, high = high, low

            start = G_rows[low]
            end = G_rows[low + 1]

            i = binary_search(G_cols[start:end], high) + start
            if i < end:
                weight += G_data[i]

        if weight < best_weight:
            best_weight = weight
            best_path = path

    best_path = list(best_path)

    return best_path, best_weight


def init_G_a_b_sparse(G_m, a, b, dtype):
    n_a_nodes = len(a)
    n_b_nodes = len(b)
    G_a = lil_matrix((n_a_nodes, n_a_nodes), dtype=opencl_context.dtype)
    G_b = lil_matrix((n_b_nodes, n_b_nodes), dtype=opencl_context.dtype)
    for i in range(n_a_nodes):
        for j in range(n_a_nodes):
            if i == j:
                continue
            weight = G_m[a[i], a[j]]
            if weight != 0.0:
                G_a[i, j] = weight
    for i in range(n_b_nodes):
        for j in range(n_b_nodes):
            if i == j:
                continue
            weight = G_m[b[i], b[j]]
            if weight != 0.0:
                G_b[i, j] = weight

    return G_a.tocsr(), G_b.tocsr()


@njit(cache=True)
def tsp_symmetric_sparse_driver(
    G_data,
    G_rows,
    G_cols,
    is_top_level,
    k_neighbors,
    nodes,
    sol_a,
    sol_b,
    a,
    b,
    neighbor_lists,
    is_parallel,
):
    path_a = [a[x] for x in sol_a[0]]
    path_b = [b[x] for x in sol_b[0]]

    best_path = stitch_sparse_symmetric(G_data, G_rows, G_cols, path_a, path_b)

    if is_top_level:
        if is_parallel:
            best_path, _ = one_way_two_opt_sparse_parallel(best_path, G_data, G_rows, G_cols)
        else:
            best_path, _ = one_way_two_opt_sparse(best_path, G_data, G_rows, G_cols)

        if k_neighbors > 0:
            if is_parallel:
                best_path, _ = targeted_three_opt_sparse_parallel(best_path, G_data, G_rows, G_cols, neighbor_lists, k_neighbors)
            else:
                best_path, _ = targeted_three_opt_sparse(best_path, G_data, G_rows, G_cols, neighbor_lists, k_neighbors)

    best_path = restitch_sparse(G_data, G_rows, G_cols, best_path)

    best_weight = path_length_sparse(best_path, G_data, G_rows, G_cols)

    return [nodes[x] for x in best_path], best_weight


def tsp_symmetric_sparse(G, k_neighbors=20, is_top_level=True, is_parallel=True, parallel_level=0):
    dtype = opencl_context.dtype
    nodes = None
    n_nodes = 0
    G_m = None
    if isinstance(G, nx.Graph):
        nodes = list(G.nodes())
        n_nodes = len(nodes)
        G_m = to_scipy_sparse_upper_triangular(G, nodes, n_nodes, dtype)
    else:
        n_nodes = G.shape[0]
        nodes = list(range(n_nodes))
        G_m = G

    if n_nodes < 7:
        if n_nodes > 3:
            best_path, best_weight = tsp_sparse_bruteforce(
                G_m.data,
                G_m.indptr,
                G_m.indices,
                list(itertools.permutations(list(range(n_nodes)))),
            )

            return [nodes[x] for x in best_path], best_weight

        return tsp_sparse_brute_force_driver(G_m.data, G_m.indptr, G_m.indices, n_nodes, nodes)

    a, b = monte_carlo_loop(n_nodes)

    G_a, G_b = init_G_a_b_sparse(G_m, a, b, dtype)

    if is_parallel and (parallel_level < max_parallel_level) and (len(a) > 3) and (len(b) > 3):
        with ProcessPoolExecutor(max_workers=1) as executor:
            f = executor.submit(tsp_symmetric_sparse, G_a, 0, False, True, parallel_level + 1)
            sol_b = tsp_symmetric_sparse(G_b, 0, False, True, parallel_level + 1)
            sol_a = f.result()
    else:
        sol_a = tsp_symmetric_sparse(G_a, is_top_level=False, k_neighbors=0, is_parallel=False)
        sol_b = tsp_symmetric_sparse(G_b, is_top_level=False, k_neighbors=0, is_parallel=False)

    neighbor_lists = [[0]]
    if k_neighbors > 0:
        # Precompute nearest neighbors for each node
        neighbor_lists = [([(float("inf"), 0)] * k_neighbors) for i in range(n_nodes)]

        for i in range(n_nodes):
            for j in range(n_nodes):
                val = G_m[i, j]
                if val < neighbor_lists[i][-1][0]:
                    neighbor_lists[i][-1] = (val, j)
                    neighbor_lists[i].sort(key=lambda x: x[0])

        for i in range(len(neighbor_lists)):
            neighbor_lists[i] = [x[1] for x in neighbor_lists[i]]

    return tsp_symmetric_sparse_driver(
        G_m.data,
        G_m.indptr,
        G_m.indices,
        is_top_level,
        k_neighbors,
        nodes,
        sol_a,
        sol_b,
        a,
        b,
        np.array(neighbor_lists),
        is_parallel,
    )


@njit(cache=True)
def path_length_streaming(path, G_func):
    tot_len = 0.0
    for i in range(len(path) - 1):
        tot_len += G_func(path[i], path[i + 1])

    return tot_len


@njit(cache=True)
def one_way_two_opt_streaming(best_path, G_func):
    improved = True
    best_dist = path_length_streaming(best_path, G_func)
    path_len = len(best_path)

    while improved:
        improved = False
        for i in range(1, path_len - 1):
            for j in range(i + 2, path_len):
                new_path = best_path[:]
                new_path[i:j] = best_path[j - 1 : i - 1 : -1]
                new_dist = path_length_streaming(new_path, G_func)
                if new_dist < best_dist:
                    best_path, best_dist, improved = new_path, new_dist, True

    return best_path, best_dist


@njit(parallel=True, cache=True)
def one_way_two_opt_streaming_parallel(best_path, G_func):
    improved = True
    best_dist = path_length_streaming(best_path, G_func)
    paths = [best_path] * n_threads
    dists = [best_dist] * n_threads
    path_len = len(best_path)

    while improved:
        improved = False
        for i in range(1, path_len - 1):
            for j in range(i + 2, path_len, n_threads):
                max_k = min(n_threads, path_len - j)
                for k in prange(max_k):
                    l = j + k
                    new_path = best_path[:]
                    new_path[i:l] = best_path[l - 1 : i - 1 : -1]
                    dists[k] = path_length_streaming(new_path, G_func)
                    paths[k] = new_path
                for k in range(max_k):
                    if dists[k] < best_dist:
                        best_path, best_dist, improved = paths[k], dists[k], True

    return best_path, best_dist


@njit(cache=True)
def targeted_three_opt_streaming(path, G_func, neighbor_lists, k_neighbors=20):
    n = len(path)
    best_path = path[:]
    best_dist = path_length_streaming(best_path, G_func)
    improved = True

    while improved:
        improved = False
        # neighbor_lists holds node ids; the moves below index tour positions
        pos = tour_positions(path)
        for i in range(n - 5):
            for _j in range(k_neighbors):
                j = pos[neighbor_lists[path[i], _j]]
                if j <= i or j >= n - 3:
                    continue
                for _k in range(k_neighbors):
                    k = pos[neighbor_lists[path[j], _k]]
                    if k <= j or k >= n - 1:
                        continue

                    # 7 unique cases (same as brute force, but restricted)
                    new_path = best_path[: i + 1] + best_path[i + 1 : j + 1][::-1] + best_path[j + 1 :]
                    dist = path_length_streaming(new_path, G_func)
                    if dist < best_dist:
                        best_path, best_dist, improved = new_path, dist, True
                        break

                    new_path = best_path[: j + 1] + best_path[j + 1 : k + 1][::-1] + best_path[k + 1 :]
                    dist = path_length_streaming(new_path, G_func)
                    if dist < best_dist:
                        best_path, best_dist, improved = new_path, dist, True
                        break

                    new_path = best_path[: i + 1] + best_path[i + 1 : j + 1][::-1] + best_path[j + 1 : k + 1][::-1] + best_path[k + 1 :]
                    dist = path_length_streaming(new_path, G_func)
                    if dist < best_dist:
                        best_path, best_dist, improved = new_path, dist, True
                        break

                    new_path = best_path[: i + 1] + best_path[j + 1 : k + 1] + best_path[i + 1 : j + 1] + best_path[k + 1 :]
                    dist = path_length_streaming(new_path, G_func)
                    if dist < best_dist:
                        best_path, best_dist, improved = new_path, dist, True
                        break

                    new_path = best_path[: i + 1] + best_path[j + 1 : k + 1][::-1] + best_path[i + 1 : j + 1][::-1] + best_path[k + 1 :]
                    dist = path_length_streaming(new_path, G_func)
                    if dist < best_dist:
                        best_path, best_dist, improved = new_path, dist, True
                        break

                    new_path = best_path[: i + 1] + best_path[j + 1 : k + 1] + best_path[i + 1 : j + 1][::-1] + best_path[k + 1 :]
                    dist = path_length_streaming(new_path, G_func)
                    if dist < best_dist:
                        best_path, best_dist, improved = new_path, dist, True
                        break

                    new_path = best_path[: i + 1] + best_path[j + 1 : k + 1][::-1] + best_path[i + 1 : j + 1] + best_path[k + 1 :]
                    dist = path_length_streaming(new_path, G_func)
                    if dist < best_dist:
                        best_path, best_dist, improved = new_path, dist, True
                        break

                if improved:
                    break

            if improved:
                break

        path = best_path[:]

    return best_path, best_dist


@njit(parallel=True, cache=True)
def targeted_three_opt_streaming_parallel(path, G_func, neighbor_lists, k_neighbors=20):
    n = len(path)
    best_path = path[:]
    best_dist = path_length_streaming(best_path, G_func)
    paths = [best_path] * 7
    dists = [best_dist] * 7
    improved = True

    while improved:
        improved = False
        # neighbor_lists holds node ids; the moves below index tour positions
        pos = tour_positions(path)
        for i in range(n - 5):
            for _j in range(k_neighbors):
                j = pos[neighbor_lists[path[i], _j]]
                if j <= i or j >= n - 3:
                    continue
                for _k in range(k_neighbors):
                    k = pos[neighbor_lists[path[j], _k]]
                    if k <= j or k >= n - 1:
                        continue

                    # 7 unique cases (same as brute force, but restricted)
                    for l in prange(7):
                        match l:
                            case 0:
                                new_path = best_path[: i + 1] + best_path[i + 1 : j + 1][::-1] + best_path[j + 1 :]
                            case 1:
                                new_path = best_path[: j + 1] + best_path[j + 1 : k + 1][::-1] + best_path[k + 1 :]
                            case 2:
                                new_path = best_path[: i + 1] + best_path[i + 1 : j + 1][::-1] + best_path[j + 1 : k + 1][::-1] + best_path[k + 1 :]
                            case 3:
                                new_path = best_path[: i + 1] + best_path[j + 1 : k + 1] + best_path[i + 1 : j + 1] + best_path[k + 1 :]
                            case 4:
                                new_path = best_path[: i + 1] + best_path[j + 1 : k + 1][::-1] + best_path[i + 1 : j + 1][::-1] + best_path[k + 1 :]
                            case 5:
                                new_path = best_path[: i + 1] + best_path[j + 1 : k + 1] + best_path[i + 1 : j + 1][::-1] + best_path[k + 1 :]
                            case _:
                                new_path = best_path[: i + 1] + best_path[j + 1 : k + 1][::-1] + best_path[i + 1 : j + 1] + best_path[k + 1 :]

                        dists[l] = path_length_streaming(new_path, G_func)
                        paths[l] = new_path

                    for l in range(7):
                        if dists[l] < best_dist:
                            best_path, best_dist, improved = paths[l], dists[l], True

                    if improved:
                        break

                if improved:
                    break

            if improved:
                break

        path = best_path[:]

    return best_path, best_dist


@njit(cache=True)
def stitch_singlet_streaming(G_func, singlet, bulk):
    best_path = bulk.copy()
    best_weight = G_func(singlet, bulk[0])
    weight = G_func(singlet, bulk[-1])
    if weight < best_weight:
        best_weight = weight
        best_path += [singlet]
    else:
        best_path = [singlet] + best_path

    for i in range(1, len(bulk)):
        weight = G_func(singlet, bulk[i - 1]) + G_func(singlet, bulk[i]) - G_func(bulk[i - 1], bulk[i])
        if weight < best_weight:
            best_weight = weight
            best_path = bulk.copy()
            best_path.insert(i, singlet)

    return best_path


@njit(cache=True)
def stitch_streaming_symmetric(G_func, path_a, path_b):
    if len(path_a) == 1:
        return stitch_singlet_streaming(G_func, path_a[0], path_b)

    if len(path_b) == 1:
        return stitch_singlet_streaming(G_func, path_b[0], path_a)

    terminals_a = [path_a[0], path_a[-1]]
    terminals_b = [path_b[0], path_b[-1]]

    best_connect = G_func(terminals_a[1], terminals_b[0])
    best_path = path_b.copy()
    weight = G_func(terminals_a[0], terminals_b[1])
    if weight < best_connect:
        best_connect = weight
        best_path += path_a
    else:
        best_path = path_a + best_path

    for _ in range(2):
        for _ in range(2):
            for i in range(1, len(path_b)):
                weight = G_func(terminals_a[0], path_b[i - 1]) + G_func(terminals_a[1], path_b[i]) - G_func(path_b[i - 1], path_b[i])
                if weight < best_connect:
                    best_connect = weight
                    best_path = path_b.copy()
                    best_path[i:i] = path_a
            path_a.reverse()
            terminals_a.reverse()
        path_a, path_b = path_b, path_a
        terminals_a, terminals_b = terminals_b, terminals_a

    return best_path


@njit(cache=True)
def restitch_streaming(G_func, path):
    l = len(path)
    mid = ((l + 1) if (l & 1) and (np.random.random() < 0.5) else l) >> 1

    if mid < 4:
        return path

    path_a = restitch_streaming(G_func, path[:mid])
    path_b = restitch_streaming(G_func, path[mid:])

    return stitch_streaming_symmetric(G_func, path_a, path_b)


@njit(cache=True)
def tsp_streaming_brute_force_driver(G_func, n_nodes, nodes):
    if n_nodes == 3:
        w_012 = G_func(0, 1) + G_func(1, 2)
        w_021 = G_func(0, 1) + G_func(0, 2)
        w_120 = G_func(0, 2) + G_func(1, 2)

        if w_012 <= w_021 and w_012 <= w_120:  # shortest of the three paths
            return (nodes, w_012)

        if w_021 <= w_012 and w_021 <= w_120:
            return ([nodes[1], nodes[0], nodes[2]], w_021)

        return ([nodes[0], nodes[2], nodes[1]], w_120)

    if n_nodes == 2:
        return (nodes, G_func(0, 1))

    return (nodes, 0)


@njit(cache=True)
def tsp_streaming_bruteforce(G_func, perms, n):
    best_weight = float("inf")
    best_path = None

    # Must fix node 0 at start to remove rotational symmetry in cyclic case!

    max_i = len(perms[0]) - 1

    for path in perms:
        weight = 0.0
        for i in range(max_i):
            weight += G_func(path[i], path[i + 1])

        if weight < best_weight:
            best_weight = weight
            best_path = path

    best_path = list(best_path)

    return best_path, best_weight


@njit(cache=True)
def tsp_symmetric_streaming_driver(G_func, is_top_level, k_neighbors, nodes, path_a, path_b, neighbor_lists, is_parallel):
    best_path = stitch_streaming_symmetric(G_func, path_a, path_b)

    if is_top_level:
        if is_parallel:
            best_path, _ = one_way_two_opt_streaming_parallel(best_path, G_func)
        else:
            best_path, _ = one_way_two_opt_streaming(best_path, G_func)

        if k_neighbors > 0:
            if is_parallel:
                best_path, _ = targeted_three_opt_streaming_parallel(best_path, G_func, neighbor_lists, k_neighbors)
            else:
                best_path, _ = targeted_three_opt_streaming(best_path, G_func, neighbor_lists, k_neighbors)

    best_path = restitch_streaming(G_func, best_path)

    best_weight = path_length_streaming(best_path, G_func)

    return [nodes[x] for x in best_path], best_weight


def tsp_symmetric_streaming(G_func, nodes, k_neighbors=20, is_top_level=True, is_parallel=True, parallel_level=0):
    dtype = opencl_context.dtype
    n_nodes = len(nodes)

    if n_nodes < 7:
        if n_nodes > 3:
            best_path, best_weight = tsp_streaming_bruteforce(G_func, list(itertools.permutations(nodes)), n_nodes)

            return best_path, best_weight

        return tsp_streaming_brute_force_driver(G_func, n_nodes, nodes)

    a, b = monte_carlo_loop(n_nodes)

    if is_parallel and (parallel_level < max_parallel_level) and (len(a) > 3) and (len(b) > 3):
        with ProcessPoolExecutor(max_workers=1) as executor:
            f = executor.submit(tsp_symmetric_streaming, G_func, a, 0, False, True, parallel_level + 1)
            sol_b = tsp_symmetric_streaming(G_func, b, 0, False, True, parallel_level + 1)
            sol_a = f.result()
    else:
        sol_a = tsp_symmetric_streaming(G_func, a, is_top_level=False, k_neighbors=0, is_parallel=False)
        sol_b = tsp_symmetric_streaming(G_func, b, is_top_level=False, k_neighbors=0, is_parallel=False)

    neighbor_lists = [[0]]
    if k_neighbors > 0:
        # Precompute nearest neighbors for each node
        neighbor_lists = [([(float("inf"), 0)] * k_neighbors) for i in range(n_nodes)]

        for i in nodes:
            for j in nodes:
                val = G_func(i, j)
                if val < neighbor_lists[i][-1][0]:
                    neighbor_lists[i][-1] = (val, j)
                    neighbor_lists[i].sort(key=lambda x: x[0])

        for i in range(len(neighbor_lists)):
            neighbor_lists[i] = [x[1] for x in neighbor_lists[i]]

    return tsp_symmetric_streaming_driver(
        G_func,
        is_top_level,
        k_neighbors,
        nodes,
        sol_a[0],
        sol_b[0],
        np.array(neighbor_lists),
        is_parallel,
    )
