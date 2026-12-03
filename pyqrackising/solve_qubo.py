# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Daniel Strano and the Qrack contributors
#
# Drafted by (Anthropic) Claude.
#
# QUBO and Ising front ends for the spin glass solvers.
#
# The spin glass solvers minimise  H(s) = sum_{i<j} w_ij s_i s_j  over
# s in {-1, +1}^n (couplings only). Local fields h_i are added exactly with
# one ancilla spin a coupled to every node: H'(s, s_a) = H(s) + sum_i h_i s_i s_a.
# H' is symmetric under a global flip, so any optimum can be flipped to
# s_a = +1, where H' = H + h.s. QUBOs map onto that Ising form with x = (1 - s)/2.

import numpy as np
import scipy.sparse as sp

from .spin_glass_solver import spin_glass_solver
from .spin_glass_solver_sparse import spin_glass_solver_sparse


def _ising_energy(J_upper, h, spins, offset=0.0):
    s = spins.astype(np.float64)
    if sp.issparse(J_upper):
        coupling = float(s @ (J_upper @ s))
    else:
        coupling = float(s @ J_upper @ s)
    return coupling + float(h @ s) + offset


def _upper(J):
    """Coefficient of s_i s_j (i < j) as a strict upper triangle: J_ij + J_ji."""
    if sp.issparse(J):
        J = sp.csr_matrix(J, dtype=np.float64)
        return sp.triu(J + J.T, k=1, format="csr")
    J = np.asarray(J, dtype=np.float64)
    return np.triu(J + J.T, k=1)


def solve_ising(J, h=None, offset=0.0, **solver_kwargs):
    """
    Approximately minimise  E(s) = sum_{i<j} J_ij s_i s_j + sum_i h_i s_i + offset
    over spins s_i in {-1, +1}.

    J : (n, n) array or scipy sparse matrix. Both triangles are summed, so pass
        couplings in either triangle (or symmetrically halved).
    h : (n,) local fields, or None.
    solver_kwargs : passed to spin_glass_solver (dense J) or
        spin_glass_solver_sparse (sparse J), e.g. quality, seed, time_limit.

    Returns (spins as an int8 array of +/-1, energy E(s) recomputed exactly in
    float64 from the inputs).
    """
    J_u = _upper(J)
    n = J_u.shape[0]
    h = np.zeros(n) if h is None else np.asarray(h, dtype=np.float64)
    if h.shape != (n,):
        raise ValueError("h must have shape (n,)")
    has_fields = bool(np.any(h != 0.0))
    is_sparse = sp.issparse(J_u)

    if n == 0:
        return np.zeros(0, dtype=np.int8), float(offset)

    # Coupling matrix seen by the solver (symmetric for dense, upper for sparse).
    if has_fields:
        if is_sparse:
            W = sp.bmat([[J_u, sp.csr_matrix(h.reshape(-1, 1))], [None, sp.csr_matrix((1, 1))]], format="csr")
        else:
            W = np.zeros((n + 1, n + 1))
            W[:n, :n] = J_u
            W[:n, n] = h
    else:
        W = J_u

    if is_sparse:
        bits, _, _, _ = spin_glass_solver_sparse(W, is_spin_glass=True, **solver_kwargs)
    else:
        W = W + W.T
        bits, _, _, _ = spin_glass_solver(W.astype(np.float32), is_spin_glass=True, **solver_kwargs)

    spins = np.array([1 if b == "0" else -1 for b in bits], dtype=np.int8)
    if has_fields:
        if spins[n] < 0:
            spins = -spins  # global flip symmetry: put the ancilla at +1
        spins = spins[:n]

    return spins, _ising_energy(J_u, h, spins, offset)


def qubo_to_ising(Q):
    """
    Exact conversion of  x^T Q x  (x in {0,1}^n) to  sum_{i<j} J_ij s_i s_j + h.s + offset
    with x = (1 - s) / 2. Returns (J_upper, h, offset); J_upper is dense or
    sparse to match Q.
    """
    if sp.issparse(Q):
        Q = sp.csr_matrix(Q, dtype=np.float64)
        d = Q.diagonal()
        Qs = (Q + Q.T) * 0.5
        Qs = Qs - sp.diags(Qs.diagonal())
        row = np.asarray(Qs.sum(axis=1)).ravel()
        J_upper = sp.triu(Qs, k=1, format="csr") * 0.5
        total_off = Qs.sum() * 0.5
    else:
        Q = np.asarray(Q, dtype=np.float64)
        d = np.diag(Q).copy()
        Qs = (Q + Q.T) * 0.5
        np.fill_diagonal(Qs, 0.0)
        row = Qs.sum(axis=1)
        J_upper = np.triu(Qs, k=1) * 0.5
        total_off = Qs.sum() * 0.5
    # x_i x_j = (1 - s_i - s_j + s_i s_j) / 4 ; pair (i<j) coefficient in x^T Q x is 2 Qs_ij
    h = -0.5 * d - 0.5 * row
    offset = 0.5 * float(d.sum()) + 0.5 * float(total_off)
    return J_upper, h, offset


def solve_qubo(Q, **solver_kwargs):
    """
    Approximately minimise  x^T Q x  over x in {0, 1}^n.

    Q : (n, n) array or scipy sparse matrix (need not be symmetric; the
        diagonal holds the linear terms).
    solver_kwargs : as for solve_ising (quality, seed, time_limit, ...).

    Returns (x as a bool array, x^T Q x recomputed exactly in float64).
    """
    J_upper, h, offset = qubo_to_ising(Q)
    spins, _ = solve_ising(J_upper, h, offset, **solver_kwargs)
    x = spins < 0  # s = 1 - 2x
    xf = x.astype(np.float64)
    value = float(xf @ (Q @ xf)) if sp.issparse(Q) else float(xf @ np.asarray(Q, dtype=np.float64) @ xf)
    return x, value
