# TSPLIB benchmark: PyQrackIsing vs. mathematically-proven optimal tours.
#
# Data source: the canonical TSPLIB symmetric-TSP mirror at
#   https://github.com/mastqe/tsplib
# which hosts the original .tsp instance files from Heidelberg's TSPLIB95
# (http://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/) along with a
# `solutions` file of known-optimal tour lengths, all proven optimal via
# Concorde (see TSPLIB FAQ).
#
# Edge-weight types handled, each exactly as specified in the TSPLIB95 documentation
# (Reinelt, "TSPLIB 95", section 2), so that tour lengths are comparable with the
# published optima:
#   - EUC_2D:   Euclidean distance rounded to the nearest integer (nint)
#   - CEIL_2D:  Euclidean distance rounded up
#   - ATT:      the "pseudo-Euclidean" distance used by att48/att532
#   - GEO:      geographical (great-circle) distance on the idealized sphere, coordinates
#               given as DDD.MM (degrees.minutes), e.g. burma14, ulysses16, gr96
#   - EXPLICIT: a given distance matrix (e.g. bayg29, gr17, gr24), in any of the
#               FULL_MATRIX, {UPPER,LOWER}[_DIAG]_{ROW,COL} formats
# Anything else is skipped with a message rather than guessed at.
#
# Note on EUC_2D: the published optima are for nint-rounded distances. Unrounded
# Euclidean distances give tour lengths that are not directly comparable with them.
#
# Baselines for context: greedy nearest neighbour, and Christofides (networkx) up to
# CHRISTOFIDES_MAX_N cities. Christofides' 3/2 guarantee needs the triangle inequality,
# which the TSPLIB metric types satisfy (GEO and EXPLICIT instances usually, not provably).
#
# Script created by Anthropic Claude;
# PyQrackIsing is by Daniel Strano, with LLM assistance where and as credited.

import math
import os
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor

import networkx as nx
import numpy as np
import pandas as pd
from pyqrackising import tsp_symmetric

TSPLIB_RAW_BASE = "https://raw.githubusercontent.com/mastqe/tsplib/master"
# Optional: a local directory holding the same files (<name>.tsp and `solutions`), used instead of fetching.
TSPLIB_LOCAL_DIR = os.environ.get("TSPLIB_LOCAL_DIR")
OUTPUT_CSV = os.environ.get("TSP_OUTPUT_CSV", "pyqrackising_tsplib_results.csv")
CHRISTOFIDES_MAX_N = int(os.environ.get("CHRISTOFIDES_MAX_N", "1000"))

# A representative spread of well-known instances, small to large, including
# non-Euclidean ones (GEO: burma14, ulysses16; EXPLICIT: gr17, gr24, bayg29).
DEFAULT_INSTANCES = [
    "burma14", "ulysses16", "gr17", "gr24", "bayg29",
    "berlin52", "att48", "eil51", "eil76", "st70", "eil101", "ch130", "ch150",
    "att532", "a280",
]


def fetch_text(name):
    if TSPLIB_LOCAL_DIR:
        with open(os.path.join(TSPLIB_LOCAL_DIR, name), encoding="utf-8") as f:
            return f.read()
    with urllib.request.urlopen(f"{TSPLIB_RAW_BASE}/{name}", timeout=30) as resp:
        return resp.read().decode("utf-8")


def fetch_solutions():
    """Parse the canonical 'solutions' file into {instance_name: known_optimal_length}."""
    raw = fetch_text("solutions")
    solutions = {}
    for line in raw.splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue
        name, value = line.split(":", 1)
        name = name.strip()
        value = value.strip().split()[0]  # drop trailing annotations like "(CEIL_2D)"
        try:
            solutions[name] = float(value)
        except ValueError:
            continue
    return solutions


COORD_TYPES = ("EUC_2D", "CEIL_2D", "ATT", "GEO")
SUPPORTED_TYPES = COORD_TYPES + ("EXPLICIT",)


def parse_tsp_file(raw_text):
    """
    TSPLIB .tsp parser for the edge-weight types listed at the top of this file.
    Returns a dict with keys: type, dimension, coords ({node_id: (x, y)}) and, for
    EXPLICIT, format and weights (flat list of numbers).
    Raises ValueError for unsupported formats so callers can skip cleanly.
    """
    spec = {}
    coords = {}
    weights = []
    section = None

    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("EOF"):
            break
        head = stripped.split(":", 1)[0].strip()
        if head.endswith("_SECTION"):
            section = head
            continue
        if section is None or not (stripped[0].isdigit() or stripped[0] in "-+."):
            # specification line ("KEY : value"); also ends any data section
            if ":" in stripped:
                spec[head] = stripped.split(":", 1)[1].strip()
            section = None
            continue
        if section == "NODE_COORD_SECTION":
            parts = stripped.split()
            coords[int(parts[0])] = (float(parts[1]), float(parts[2]))
        elif section == "EDGE_WEIGHT_SECTION":
            weights.extend(float(x) for x in stripped.split())
        # other sections (DISPLAY_DATA_SECTION, FIXED_EDGES_SECTION, ...) are ignored

    ewt = spec.get("EDGE_WEIGHT_TYPE")
    if ewt not in SUPPORTED_TYPES:
        raise ValueError(
            f"Unsupported EDGE_WEIGHT_TYPE={ewt!r}; supported: {', '.join(SUPPORTED_TYPES)}."
        )
    if spec.get("TYPE", "TSP") != "TSP":
        raise ValueError(f"Unsupported TYPE={spec.get('TYPE')!r}; this script handles symmetric TSP only.")
    dimension = int(spec["DIMENSION"])
    out = {"type": ewt, "dimension": dimension, "coords": coords}
    if ewt == "EXPLICIT":
        out["format"] = spec.get("EDGE_WEIGHT_FORMAT", "")
        out["weights"] = weights
        if not weights:
            raise ValueError("EXPLICIT instance with no EDGE_WEIGHT_SECTION.")
    elif len(coords) != dimension:
        raise ValueError(f"NODE_COORD_SECTION has {len(coords)} nodes, DIMENSION says {dimension}.")
    return out


def nint(x):
    return int(x + 0.5)


def att_distance(p1, p2):
    """TSPLIB ATT pseudo-Euclidean distance (used by att48, att532, etc.)."""
    xd = p1[0] - p2[0]
    yd = p1[1] - p2[1]
    rij = math.sqrt((xd * xd + yd * yd) / 10.0)
    tij = nint(rij)
    return tij + 1 if tij < rij else tij


def geo_radians(c):
    """TSPLIB GEO: coordinate DDD.MM (degrees.minutes) to radians, with PI = 3.141592 as in the spec."""
    PI = 3.141592
    deg = int(c)  # truncation toward zero, as the reference (C) implementation does
    minutes = c - deg
    return PI * (deg + 5.0 * minutes / 3.0) / 180.0


def geo_distance(p1, p2):
    """TSPLIB GEO distance in km on the idealized sphere (RRR = 6378.388), truncated to an integer."""
    RRR = 6378.388
    lat_i, lon_i = geo_radians(p1[0]), geo_radians(p1[1])
    lat_j, lon_j = geo_radians(p2[0]), geo_radians(p2[1])
    q1 = math.cos(lon_i - lon_j)
    q2 = math.cos(lat_i - lat_j)
    q3 = math.cos(lat_i + lat_j)
    return int(RRR * math.acos(0.5 * ((1.0 + q1) * q2 - (1.0 - q1) * q3)) + 1.0)


def explicit_matrix(fmt, n, w):
    """
    Build the full symmetric matrix from an EXPLICIT edge-weight section.
    For a symmetric matrix, a column-wise upper triangle reads like a row-wise lower one, and vice versa.
    """
    fmt = {
        "UPPER_COL": "LOWER_ROW",
        "LOWER_COL": "UPPER_ROW",
        "UPPER_DIAG_COL": "LOWER_DIAG_ROW",
        "LOWER_DIAG_COL": "UPPER_DIAG_ROW",
    }.get(fmt, fmt)
    D = np.zeros((n, n), dtype=np.float64)
    it = iter(w)
    try:
        if fmt == "FULL_MATRIX":
            for i in range(n):
                for j in range(n):
                    D[i, j] = next(it)
        elif fmt == "UPPER_ROW":
            for i in range(n):
                for j in range(i + 1, n):
                    D[i, j] = D[j, i] = next(it)
        elif fmt == "UPPER_DIAG_ROW":
            for i in range(n):
                for j in range(i, n):
                    D[i, j] = D[j, i] = next(it)
        elif fmt == "LOWER_ROW":
            for i in range(n):
                for j in range(i):
                    D[i, j] = D[j, i] = next(it)
        elif fmt == "LOWER_DIAG_ROW":
            for i in range(n):
                for j in range(i + 1):
                    D[i, j] = D[j, i] = next(it)
        else:
            raise ValueError(f"Unsupported EDGE_WEIGHT_FORMAT={fmt!r}.")
    except StopIteration:
        raise ValueError(f"EDGE_WEIGHT_SECTION too short for {fmt} with DIMENSION {n}.")
    if fmt == "FULL_MATRIX" and not np.allclose(D, D.T):
        raise ValueError("FULL_MATRIX is not symmetric; this script handles symmetric TSP only.")
    np.fill_diagonal(D, 0.0)
    return D


def build_distance_matrix(inst):
    ewt = inst["type"]
    n = inst["dimension"]
    if ewt == "EXPLICIT":
        return explicit_matrix(inst["format"], n, inst["weights"])

    coords = inst["coords"]
    pts = np.array([coords[i] for i in sorted(coords.keys())], dtype=np.float64)

    if ewt in ("EUC_2D", "CEIL_2D"):
        diff = pts[:, None, :] - pts[None, :, :]
        d = np.sqrt((diff ** 2).sum(-1))
        dist = np.floor(d + 0.5) if ewt == "EUC_2D" else np.ceil(d)
    else:
        f = att_distance if ewt == "ATT" else geo_distance
        dist = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            for j in range(i + 1, n):
                dist[i, j] = dist[j, i] = f(pts[i], pts[j])
    np.fill_diagonal(dist, 0.0)
    return dist


def nearest_neighbor_tour(dist_matrix):
    """Cheap, standard baseline: greedy nearest-neighbor heuristic, starting at city 0."""
    n = dist_matrix.shape[0]
    unvisited = set(range(1, n))
    tour = [0]
    current = 0
    while unvisited:
        nxt = min(unvisited, key=lambda j: dist_matrix[current, j])
        tour.append(nxt)
        unvisited.remove(nxt)
        current = nxt
    length = sum(dist_matrix[tour[i], tour[(i + 1) % n]] for i in range(n))
    return tour, length


def christofides_tour(dist_matrix):
    """Christofides (networkx). Returns (closed tour, length)."""
    # Build the complete graph explicitly: from_numpy_array() drops zero-weight edges, and
    # integer-rounded TSPLIB distances can be 0 (coincident cities, e.g. in a280).
    n = dist_matrix.shape[0]
    G = nx.Graph()
    G.add_weighted_edges_from(
        (i, j, float(dist_matrix[i, j])) for i in range(n) for j in range(i + 1, n)
    )
    tour = nx.approximation.christofides(G)
    length = sum(dist_matrix[tour[i], tour[i + 1]] for i in range(len(tour) - 1))
    return tour, length


def closed_tour_length(dist_matrix, path):
    """Length of a closed tour, and whether it visits every city exactly once (start repeated at the end)."""
    n = dist_matrix.shape[0]
    p = list(path)
    if len(p) == n + 1 and p[0] == p[-1]:
        p = p[:-1]
    valid = len(p) == n and sorted(p) == list(range(n))
    length = sum(dist_matrix[p[i], p[(i + 1) % len(p)]] for i in range(len(p)))
    return length, valid


def _single_solve(dist_matrix):
    """One independent top-level solve. Module-level so it's picklable for ProcessPoolExecutor."""
    return tsp_symmetric(dist_matrix, monte_carlo=True, is_cyclic=True)


def best_of_n_solve(dist_matrix, n_runs=8, n_workers=None):
    """
    Run tsp_symmetric n_runs independent times and keep the best result.
    This is just calling the function repeatedly at the top level and taking the
    minimum -- tsp_symmetric has real run-to-run stochasticity, so this is a genuine,
    non-placebo lever, not a no-op.

    Runs in parallel across n_workers processes when more than one CPU is available
    (defaults to os.cpu_count()).
    """
    if n_workers is None:
        n_workers = os.cpu_count() or 1
    n_workers = max(1, min(n_workers, n_runs))

    best_path, best_weight = None, float("inf")

    if n_workers == 1:
        for _ in range(n_runs):
            path, weight = _single_solve(dist_matrix)
            if weight < best_weight:
                best_path, best_weight = path, weight
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            futures = [executor.submit(_single_solve, dist_matrix) for _ in range(n_runs)]
            for f in futures:
                path, weight = f.result()
                if weight < best_weight:
                    best_path, best_weight = path, weight

    return best_path, best_weight


def run_instance(name, known_solutions, n_runs=8, n_workers=None):
    inst = parse_tsp_file(fetch_text(f"{name}.tsp"))  # raises ValueError -> caller skips
    n = inst["dimension"]
    dist_matrix = build_distance_matrix(inst)

    known_best = known_solutions.get(name)
    if known_best is None:
        raise ValueError(f"No known-optimal length found in solutions file for {name!r}.")

    t0 = time.perf_counter()
    path, weight = best_of_n_solve(dist_matrix, n_runs=n_runs, n_workers=n_workers)
    elapsed = time.perf_counter() - t0

    # Independent check of the returned tour, against the matrix built here.
    check_length, valid = closed_tour_length(dist_matrix, path)
    if not valid:
        raise RuntimeError(f"{name}: PyQrackIsing returned an invalid tour.")
    if abs(check_length - weight) > 1e-6 * max(1.0, check_length):
        raise RuntimeError(f"{name}: reported length {weight} != recomputed {check_length}.")

    _, nn_length = nearest_neighbor_tour(dist_matrix)

    ch_length, ch_seconds = float("nan"), float("nan")
    if n <= CHRISTOFIDES_MAX_N:
        t0 = time.perf_counter()
        _, ch_length = christofides_tour(dist_matrix)
        ch_seconds = time.perf_counter() - t0

    def ratio(x):
        return x / known_best if known_best > 0 else float("nan")

    return {
        "instance": name,
        "num_cities": n,
        "edge_weight_type": inst["type"],
        "known_best_length": known_best,
        "pyqrackising_length": check_length,
        "ratio_to_known_best": ratio(check_length),  # 1.0 = matched the proven optimum
        "christofides_length": ch_length,
        "christofides_ratio_to_known_best": ratio(ch_length),
        "christofides_seconds": ch_seconds,
        "nearest_neighbor_length": nn_length,
        "nearest_neighbor_ratio_to_known_best": ratio(nn_length),  # cheap baseline, for context only
        "seconds": elapsed,
        "path": path,
    }


def main(instance_names=None, n_runs=8, n_workers=None):
    if instance_names is None:
        instance_names = DEFAULT_INSTANCES

    known_solutions = fetch_solutions()

    # Exclude numba JIT compilation from the first instance's timing.
    _w = np.random.rand(16, 16)
    tsp_symmetric(_w + _w.T)

    results = []
    for name in instance_names:
        try:
            res = run_instance(name, known_solutions, n_runs=n_runs, n_workers=n_workers)
            print(
                f"{res['instance']:>10s}  n={res['num_cities']:<5d}  "
                f"type={res['edge_weight_type']:<8s}  "
                f"known={res['known_best_length']:.0f}  "
                f"pyqrackising={res['pyqrackising_length']:.0f} (ratio={res['ratio_to_known_best']:.4f})  "
                f"christofides={res['christofides_length']:.0f} (ratio={res['christofides_ratio_to_known_best']:.4f})  "
                f"nearest_neighbor={res['nearest_neighbor_length']:.0f} (ratio={res['nearest_neighbor_ratio_to_known_best']:.4f})  "
                f"time={res['seconds']:.2f}s"
            )
            results.append(res)
        except ValueError as e:
            print(f"{name:>10s}  SKIPPED: {e}")
        except Exception as e:
            print(f"{name:>10s}  FAILED: {e}")

    out = pd.DataFrame(results)
    out.to_csv(OUTPUT_CSV, index=False)

    if len(out):
        print("\n--- summary ---")
        print(f"instances run:                  {len(out)}")
        print(f"PyQrackIsing mean ratio:         {out['ratio_to_known_best'].mean():.4f}")
        print(f"PyQrackIsing median ratio:       {out['ratio_to_known_best'].median():.4f}")
        print(f"PyQrackIsing worst ratio:        {out['ratio_to_known_best'].max():.4f}")
        print(f"PyQrackIsing optimal matches:    {(out['ratio_to_known_best'] <= 1.0 + 1e-12).sum()} / {len(out)}")
        print(f"Christofides mean ratio:         {out['christofides_ratio_to_known_best'].mean():.4f}  (baseline)")
        print(f"Nearest-neighbor mean ratio:     {out['nearest_neighbor_ratio_to_known_best'].mean():.4f}  (cheap baseline, for context)")
        print(f"Total PyQrackIsing wall time (s): {out['seconds'].sum():.2f}")
    print(f"\nFull results written to {OUTPUT_CSV}")
    return out


if __name__ == "__main__":
    main(n_runs=os.cpu_count())
