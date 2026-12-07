import math
import networkx as nx
import numpy as np
import os
import warnings
from numba import njit, prange
from scipy.sparse import lil_matrix, csr_matrix, triu


class OpenCLContext:
    """
    OpenCL state, initialised lazily: creating the context and building
    kernels.cl happens the first time a GPU code path reads a device
    attribute (IS_OPENCL_AVAILABLE, queue, a kernel, work_group_size, ...),
    not at import. dtype, epsilon and GRAY_NODE_LIMIT are static.

    The device is chosen non-interactively: set PYOPENCL_CTX (e.g. "0" or
    "0:1") to pick one; otherwise PyOpenCL's first device is used. If PyOpenCL
    is missing or no device initialises, IS_OPENCL_AVAILABLE is False, one
    warning is issued, and the solvers use their CPU paths.
    """

    GRAY_NODE_LIMIT = 131072

    def __init__(self, dtype, epsilon, kernel_src):
        self.dtype = dtype
        self.epsilon = epsilon
        self._kernel_src = kernel_src
        self._initialized = False

    def __getattr__(self, name):
        # Only reached for attributes not yet set, i.e. device state before init.
        if name.startswith("_") or self.__dict__.get("_initialized", True):
            raise AttributeError(name)
        self._initialize()
        return getattr(self, name)

    def _set_unavailable(self, reason):
        self.IS_OPENCL_AVAILABLE = False
        self.MAX_GPU_PROC_ELEM = None
        self.work_group_size = 32
        self.max_alloc = 0xFFFFFFFFFFFFFFFF
        self.ctx = None
        self.queue = None
        for k in _KERNEL_NAMES:
            setattr(self, k + "_kernel", None)
        warnings.warn(reason + " PyQrackIsing will use its CPU code paths.", RuntimeWarning, stacklevel=3)

    def _initialize(self):
        self._initialized = True
        if cl is None:
            self._set_unavailable(
                "PyOpenCL not installed. (If you have any OpenCL accelerator devices with available ICDs, "
                "you might want to optionally install pyopencl.)"
            )
            return
        try:
            ctx = cl.create_some_context(interactive=False)
            queue = cl.CommandQueue(ctx)
            program = cl.Program(ctx, self._kernel_src + open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels.cl")).read()).build()
        except Exception as ex:  # no platform/ICD, build failure, ...
            self._set_unavailable("OpenCL initialisation failed (" + type(ex).__name__ + ": " + str(ex).strip() + ").")
            return
        self.IS_OPENCL_AVAILABLE = True
        self.ctx = ctx
        self.queue = queue
        self.MAX_GPU_PROC_ELEM = int(
            os.getenv("PYQRACKISING_MAX_GPU_PROC_ELEM", str(ctx.devices[0].get_info(cl.device_info.MAX_COMPUTE_UNITS)))
        )
        for k in _KERNEL_NAMES:
            setattr(self, k + "_kernel", getattr(program, k))
        self.work_group_size = self.calculate_cut_kernel.get_work_group_info(
            cl.kernel_work_group_info.PREFERRED_WORK_GROUP_SIZE_MULTIPLE, ctx.devices[0]
        )
        self.max_alloc = ctx.devices[0].get_info(cl.device_info.MAX_MEM_ALLOC_SIZE)


_KERNEL_NAMES = (
    "calculate_cut",
    "calculate_cut_sparse",
    "calculate_cut_segmented",
    "calculate_cut_sparse_segmented",
    "single_bit_flips",
    "single_bit_flips_sparse",
    "single_bit_flips_segmented",
    "single_bit_flips_sparse_segmented",
    "double_bit_flips",
    "double_bit_flips_sparse",
    "double_bit_flips_segmented",
    "double_bit_flips_sparse_segmented",
    "gray",
    "gray_segmented",
    "gray_sparse",
    "gray_sparse_segmented",
)

dtype_bits = int(os.getenv("PYQRACKISING_FPPOW", "5"))
kernel_src = ""
if dtype_bits <= 4:
    dtype = np.float16
    epsilon = 2**-10
    kernel_src += "#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n"
    kernel_src += "#define FP16 1\n"
    kernel_src += "#define real1 half\n"
    kernel_src += "#define qint short\n"
    kernel_src += "#define EPSILON ((half)0.00097656f)\n"
    kernel_src += "#define ZERO_R1 ((half)0.0f)\n"
    kernel_src += "#define ONE_R1 ((half)1.0f)\n"
    kernel_src += "#define TWO_R1 ((half)2.0f)\n"
elif dtype_bits >= 6:
    dtype = np.float64
    epsilon = 2**-52
    kernel_src += "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n"
    kernel_src += "#define real1 double\n"
    kernel_src += "#define qint long\n"
    kernel_src += "#define EPSILON DBL_EPSILON\n"
    kernel_src += "#define ZERO_R1 0.0\n"
    kernel_src += "#define ONE_R1 1.0\n"
    kernel_src += "#define TWO_R1 2.0\n"
else:
    dtype = np.float32
    epsilon = 2**-23
    kernel_src += "#define real1 float\n"
    kernel_src += "#define qint int\n"
    kernel_src += "#define EPSILON FLT_EPSILON\n"
    kernel_src += "#define ZERO_R1 0.0f\n"
    kernel_src += "#define ONE_R1 1.0f\n"
    kernel_src += "#define TWO_R1 2.0f\n"

try:
    import pyopencl as cl

    warnings.simplefilter("ignore", cl.CompilerWarning)
except Exception:  # not installed, or a broken install: fall back to CPU paths
    cl = None

opencl_context = OpenCLContext(dtype, epsilon, kernel_src)
heuristic_threshold = 24
heuristic_threshold_sparse = 23


def setup_opencl(l, g, args_np, is_gray=False):
    ctx = opencl_context.ctx
    queue = opencl_context.queue
    dtype = opencl_context.dtype
    wgs = opencl_context.work_group_size

    # Buffers
    mf = cl.mem_flags
    args_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=args_np)

    # Group sizes
    local_size = min(wgs, l)
    max_global_size = (
        (opencl_context.MAX_GPU_PROC_ELEM + local_size - 1) // local_size
    ) * local_size  # corresponds to MAX_PROC_ELEM macro in OpenCL kernel program
    global_size = min(((g + local_size - 1) // local_size) * local_size, max_global_size)

    max_energy_host = np.empty(global_size // local_size, dtype=dtype)
    max_energy_buf = cl.Buffer(ctx, mf.WRITE_ONLY, max_energy_host.nbytes)

    if is_gray:
        max_theta_host = np.empty(((args_np[0] + 63) // 64) * (global_size // local_size), dtype=np.int64)
        max_theta_buf = cl.Buffer(ctx, mf.WRITE_ONLY, max_theta_host.nbytes)

        return (
            local_size,
            global_size,
            args_buf,
            max_energy_host,
            max_theta_host,
            max_energy_buf,
            max_theta_buf,
        )

    # Local memory allocation (1 float per work item)
    local_energy_buf = cl.LocalMemory(np.dtype(dtype).itemsize * local_size)
    local_index_buf = cl.LocalMemory(np.dtype(np.int32).itemsize * local_size)

    # Allocate max_energy and max_index result buffers per workgroup
    max_index_host = np.empty(global_size // local_size, dtype=np.int32)
    max_index_buf = cl.Buffer(ctx, mf.WRITE_ONLY, max_index_host.nbytes)

    return (
        local_size,
        global_size,
        args_buf,
        local_energy_buf,
        local_index_buf,
        max_energy_host,
        max_index_host,
        max_energy_buf,
        max_index_buf,
    )


def pad_split4(flat, segment_size):
    """Zero-pad a flat array to 4 * segment_size and split it into the four
    equal segments the *_segmented kernels index (flat_idx / segment_size)."""
    flat = np.ravel(flat)
    n_shape = segment_size << 2
    if flat.shape[0] > n_shape:
        raise ValueError("pad_split4: array longer than 4 * segment_size")
    if flat.shape[0] != n_shape:
        flat = np.concatenate((flat, np.zeros(n_shape - flat.shape[0], dtype=flat.dtype)))
    return [np.ascontiguousarray(seg) for seg in np.split(flat, 4)]


def make_G_m_buf(G_m, is_segmented, segment_size):
    mf = cl.mem_flags
    ctx = opencl_context.ctx
    if is_segmented:
        G_m_segments = pad_split4(G_m, segment_size)
        G_m_buf = [cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=seg) for seg in G_m_segments]
    else:
        G_m_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=G_m)

    return G_m_buf


def make_G_m_csr_buf(G_m, is_segmented, segment_size):
    mf = cl.mem_flags
    ctx = opencl_context.ctx
    G_rows_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=G_m.indptr)
    G_cols_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=G_m.indices)
    if is_segmented:
        G_data_segments = pad_split4(G_m.data, segment_size)
        G_data_buf = [cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=seg) for seg in G_data_segments]
    else:
        G_data_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=G_m.data)

    return G_data_buf, G_rows_buf, G_cols_buf


def make_theta_buf(theta, is_segmented, shots, n):
    mf = cl.mem_flags
    ctx = opencl_context.ctx
    if is_segmented:
        n_shape = (((shots + 3) >> 2) << 2) * ((n + 31) >> 5)
        theta = np.reshape(theta, (n_shape,))
        theta_segments = np.split(theta, 4)
        theta_buf = [cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=seg) for seg in theta_segments]
    else:
        theta_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=theta)

    return theta_buf


def make_best_theta_buf(theta):
    n = theta.shape[0]
    n32 = (n + 31) >> 5
    theta_np = np.zeros(n32, dtype=np.uint32)
    for i in range(n):
        if theta[i]:
            theta_np[(i >> 5)] |= 1 << (i & 31)

    mf = cl.mem_flags
    theta_buf = cl.Buffer(opencl_context.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=theta_np)

    return theta_buf


def make_best_theta_buf_64(theta):
    n = theta.shape[0]
    n64 = (n + 63) >> 6
    theta_np = np.zeros(n64, dtype=np.uint64)
    for i in range(n):
        if theta[i]:
            theta_np[(i >> 6)] |= 1 << (i & 63)

    mf = cl.mem_flags
    theta_buf = cl.Buffer(opencl_context.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=theta_np)

    return theta_buf


@njit(parallel=True, cache=True)
def convert_bool_to_uint(samples):
    shots = samples.shape[0]
    n = samples.shape[1]
    n32 = (n + 31) >> 5
    theta = np.zeros(shots * n32, dtype=np.uint32)
    for i in prange(shots):
        i_offset = i * n32
        for j in range(n):
            if samples[i, j]:
                theta[i_offset + (j >> 5)] |= 1 << (j & 31)

    return theta


@njit(cache=True)
def compute_energy(sample, G_m, n_qubits):
    result = np.repeat(sample, n_qubits).reshape(-1, n_qubits) ^ np.broadcast_to(sample, (n_qubits, n_qubits))
    result = (result << 1) - 1

    return (result * G_m).sum() / 2.0


@njit(cache=True)
def compute_cut(sample, G_m, n_qubits):
    result = np.repeat(sample, n_qubits).reshape(-1, n_qubits) ^ np.broadcast_to(sample, (n_qubits, n_qubits))

    return (result * G_m).sum() / 2.0


@njit(cache=True)
def compute_cut_diff(u, sample, G_m, n_qubits):
    return (G_m[u] * (((sample[u] ^ sample) << 1) - 1)).sum()


@njit(cache=True)
def compute_cut_diff_2(k, l, sample, G_m, n_qubits):
    k_x = ((sample[k] ^ sample) << 1) - 1
    l_x = ((sample[l] ^ sample) << 1) - 1
    k_x[l] = 0
    l_x[k] = 0

    return (G_m[k] * k_x).sum() + (G_m[l] * l_x).sum()


@njit(cache=True)
def compute_energy_sparse(sample, G_data, G_rows, G_cols, n_qubits):
    energy = 0.0
    for u in range(n_qubits):
        u_bit = sample[u]
        for col in range(G_rows[u], G_rows[u + 1]):
            val = G_data[col]
            energy += -val if u_bit == sample[G_cols[col]] else val

    return energy


@njit(cache=True)
def compute_cut_sparse(sample, G_data, G_rows, G_cols, n_qubits):
    cut = 0.0
    for u in range(n_qubits):
        u_bit = sample[u]
        for col in range(G_rows[u], G_rows[u + 1]):
            j = G_cols[col]
            if j > u and u_bit != sample[j]:
                cut += G_data[col]

    return cut


@njit(cache=True)
def compute_energy_streaming(sample, G_func, nodes, n_qubits):
    energy = 0.0
    for u in range(n_qubits):
        u_bit = sample[u]
        u_node = nodes[u]
        for v in range(u + 1, n_qubits):
            val = G_func(u_node, nodes[v])
            energy += -val if u_bit == sample[v] else val

    return energy


@njit(cache=True)
def compute_cut_streaming(sample, G_func, nodes, n_qubits):
    cut = 0.0
    for u in range(n_qubits):
        u_bit = sample[u]
        u_node = nodes[u]
        for v in range(u + 1, n_qubits):
            if u_bit != sample[v]:
                cut += G_func(u_node, nodes[v])

    return cut


@njit(cache=True)
def compute_cut_diff_streaming(u, sample, G_func, nodes, n_qubits):
    energy = 0.0
    u_bit = sample[u]
    u_node = nodes[u]
    for v in range(u):
        val = G_func(u_node, nodes[v])
        energy += -val if u_bit == sample[v] else val
    for v in range(u + 1, n_qubits):
        val = G_func(u_node, nodes[v])
        energy += -val if u_bit == sample[v] else val

    return energy


@njit(cache=True)
def compute_cut_diff_2_streaming(k, l, sample, G_func, nodes, n_qubits):
    if l < k:
        t = k
        k = l
        l = t
    energy = 0.0
    k_bit = sample[k]
    k_node = nodes[k]
    l_bit = sample[l]
    l_node = nodes[l]
    for v in range(k):
        val = G_func(k_node, nodes[v])
        energy += -val if k_bit == sample[v] else val
        val = G_func(l_node, nodes[v])
        energy += -val if l_bit == sample[v] else val
    for v in range(k + 1, l):
        val = G_func(k_node, nodes[v])
        energy += -val if k_bit == sample[v] else val
        val = G_func(l_node, nodes[v])
        energy += -val if l_bit == sample[v] else val
    for v in range(l + 1, n_qubits):
        val = G_func(k_node, nodes[v])
        energy += -val if k_bit == sample[v] else val
        val = G_func(l_node, nodes[v])
        energy += -val if l_bit == sample[v] else val

    return energy


@njit(cache=True)
def compute_cut_diff_between(o_theta, n_theta, G_m, n_qubits):
    energy = 0.0

    for i in range(n_qubits):
        G_i = G_m[i]
        o_i_bit = o_theta[i]
        n_i_bit = n_theta[i]
        for j in range(i + 1, n_qubits):
            o_diff = o_i_bit != o_theta[j]
            n_diff = n_i_bit != n_theta[j]

            if o_diff != n_diff:
                gij = G_i[j]
                energy += gij if n_diff else -gij

    return energy


@njit(cache=True)
def compute_cut_diff_between_streaming(o_theta, n_theta, G_func, nodes, n_qubits):
    energy = 0.0

    for i in range(n_qubits):
        o_i_bit = o_theta[i]
        n_i_bit = n_theta[i]
        for j in range(i + 1, n_qubits):
            o_diff = o_i_bit != o_theta[j]
            n_diff = n_i_bit != n_theta[j]

            if o_diff != n_diff:
                gij = G_func(nodes[i], nodes[j])
                energy += gij if n_diff else -gij

    return energy


@njit(cache=True)
def get_cut(solution, nodes, n):
    bit_string = ""
    l, r = [], []
    for i in range(n):
        if solution[i]:
            bit_string += "1"
            r.append(nodes[i])
        else:
            bit_string += "0"
            l.append(nodes[i])

    return bit_string, l, r


@njit(cache=True)
def get_cut_base(solution, n):
    l, r = [], []
    for i in range(n):
        if solution[i]:
            r.append(i)
        else:
            l.append(i)

    return l, r


# By Gemini (Google Search AI)
def int_to_bitstring(integer, length):
    return (bin(integer)[2:].zfill(length))[::-1]


@njit(cache=True)
def binary_search(l, t):
    left = 0
    right = len(l) - 1

    while left <= right:
        mid = (left + right) >> 1

        if l[mid] == t:
            return mid

        if l[mid] < t:
            left = mid + 1
        else:
            right = mid - 1

    return len(l)


# ---------------------------------------------------------------------------
# Reproducible random numbers
#
# Numba's np.random state is per thread and is NOT seeded by np.random.seed()
# called from Python, so solves were not reproducible. The samplers instead
# draw from a counter-based generator keyed by (base seed, round, shot index):
# results depend only on the seed (and, for the CPU samplers, on the chain
# count, which defaults from os.cpu_count()), never on thread scheduling.
# ---------------------------------------------------------------------------


def resolve_seed(seed):
    """Base seed for a solve. None draws one from NumPy's global generator,
    so np.random.seed(...) in Python now also makes runs repeatable."""
    if seed is None:
        return int(np.random.randint(0, 2**62))
    return int(seed) & ((1 << 62) - 1)


@njit(cache=True)
def rng_init(base_seed, rnd, s):
    x = np.uint64(base_seed) ^ (np.uint64(rnd) * np.uint64(0xD1B54A32D192ED03)) ^ (np.uint64(s) * np.uint64(0x9E3779B97F4A7C15))
    state, _ = rng_next(x)
    return state


@njit(cache=True)
def rng_next(state):
    """splitmix64: returns (new state, 64-bit output)."""
    state = state + np.uint64(0x9E3779B97F4A7C15)
    z = state
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return state, z ^ (z >> np.uint64(31))


@njit(cache=True)
def rng_uniform(state):
    """Returns (new state, uniform float64 in [0, 1))."""
    state, z = rng_next(state)
    return state, float(z >> np.uint64(11)) * (1.0 / 9007199254740992.0)


# Dense samplers multiply weights by repulsion_base ** -G_m[node] on every pick;
# precomputing that table once is ~6x faster. It costs one float32 n x n array
# (the size of G_m itself), so it is skipped above this many bytes.
REPULSION_TABLE_MAX_BYTES = int(os.getenv("PYQRACKISING_REPULSION_TABLE_MB", "2048")) << 20


def repulsion_table(G_m, repulsion_base):
    """(R, use_table) for the dense samplers; R is a 1x1 dummy when unused."""
    n = G_m.shape[0]
    if abs(1.0 - repulsion_base) <= epsilon or (n * n * 4) > REPULSION_TABLE_MAX_BYTES:
        return np.ones((1, 1), dtype=np.float32), False
    return np.power(np.float64(repulsion_base), -np.asarray(G_m, dtype=np.float64)).astype(np.float32), True


def as_upper_csr(G_m):
    """Strict upper triangle of a (scipy) adjacency matrix as sorted CSR in the
    solver dtype: the convention the sparse kernels and energy functions use.
    A full symmetric matrix and its upper triangle give the same graph."""
    U = triu(csr_matrix(G_m), k=1, format="csr").astype(dtype)
    U.eliminate_zeros()
    U.sort_indices()
    return U


def symmetric_csr(G_upper):
    """Both triangles of an upper-triangular CSR (for O(degree) neighbour loops
    in local_search)."""
    S = (G_upper + G_upper.T).tocsr().astype(np.float64)
    S.sort_indices()
    return S


def to_scipy_sparse_upper_triangular(G, nodes, n_nodes):
    lil = lil_matrix((n_nodes, n_nodes), dtype=dtype)
    for u in range(n_nodes):
        u_node = nodes[u]
        for v in range(u + 1, n_nodes):
            v_node = nodes[v]
            if G.has_edge(u_node, v_node):
                lil[u, v] = G[u_node][v_node].get("weight", 1.0)

    return lil.tocsr()


@njit(parallel=True, cache=True)
def init_theta(h_mult, n_qubits, J_eff, degrees):
    theta = np.empty(n_qubits, dtype=np.float64)
    h_mult = abs(h_mult)
    for q in prange(n_qubits):
        J = J_eff[q]
        z = degrees[q]
        zJ = z * J
        theta[q] = ((np.pi if J > 0 else -np.pi) / 2) if abs(zJ) < epsilon else np.arcsin(max(-1.0, min(1.0, h_mult / zJ)))

    return theta


@njit(cache=True)
def binomial_pmf(n, p):
    """[C(n, k) p^k (1 - p)^(n - k) for k = 0..n], computed in log space so it
    neither overflows (math.comb(n, k) exceeds float range from n ~ 1030) nor
    wraps (int64 binomials, from n ~ 60). Underflowing tails become 0."""
    out = np.zeros(n + 1, dtype=np.float64)
    if p <= 0.0:
        out[0] = 1.0
        return out
    if p >= 1.0:
        out[n] = 1.0
        return out
    lp = math.log(p)
    lq = math.log1p(-p)
    lgn = math.lgamma(n + 1.0)
    for k in range(n + 1):
        out[k] = math.exp(lgn - math.lgamma(k + 1.0) - math.lgamma(n - k + 1.0) + k * lp + (n - k) * lq)
    return out


def init_thresholds(n_qubits, theta=0.0):
    p = (1.0 - np.sin(theta)) / 2.0
    return binomial_pmf(int(n_qubits), float(p))


@njit(cache=True)
def _apply_time_envelope(bias, t, n_qubits):
    """
    Multiply bias[k] by exp(-|k - n/2| / max(t, epsilon)) for each k.

    This is the time-dependent Hamming weight envelope:
      - At small t: peaks sharply at half-filling k = n/2 (AFM sector).
      - At large t: envelope -> 1, recovering the original bias exactly.

    The differential effect is greatest at initialization (small t),
    which is where the ESD / adiabatic physics lives.

    alpha = 1.0 is hardcoded as the natural physical invariant.
    It is the least contrived value that produces the correct qualitative
    behaviour, and is left fixed rather than tuned empirically.

    Authors: Claude (Anthropic) and D. Strano
    """
    alpha = 1.0
    half = n_qubits / 2.0
    # Numba-safe floor of t for the epsilon guard
    t_eff = t if t > 1e-9 else 1e-9

    out = np.empty(n_qubits + 1, dtype=np.float64)
    tot = 0.0
    for k in range(n_qubits + 1):
        dist = k - half
        if dist < 0.0:
            dist = -dist
        envelope = math.exp(-alpha * dist / t_eff)
        val = bias[k] * envelope
        out[k] = val
        tot += val

    if tot <= 0.0:
        # Pathological underflow: collapse to half-filling delta
        for k in range(n_qubits + 1):
            out[k] = 0.0
        mid = n_qubits // 2
        out[mid] = 1.0
        return out

    for k in range(n_qubits + 1):
        out[k] /= tot

    return out


@njit(cache=True)
def probability_by_hamming_weight(J, h, z, theta, t, n_bias, omega=1.5 * np.pi):
    zJ = z * J
    theta_c = ((np.pi if J > 0 else -np.pi) / 2) if abs(zJ) < epsilon else np.arcsin(max(-1.0, min(1.0, h / zJ)))

    p = 2.0 ** (abs(J / h) - 1.0) * (1.0 + np.sin(theta - theta_c) * np.cos(omega * J * t + theta) / (1.0 + np.sqrt(t))) - 0.5

    # Geometric bias 2^(-p (q + 1) / n_bias), normalized below. Written relative to its largest term
    # (q = 0 for p >= 0, q = n_bias - 1 for p < 0), so it cannot underflow to all zeros (and then NaN)
    # when p is large, as it is late in an anneal where h -> 0 and 2^|J / h| grows without bound; the
    # normalized result is identical wherever the old running product did not underflow.
    bias = np.empty(n_bias, dtype=np.float64)
    if not np.isfinite(p):
        bias[:] = 0.0
        bias[0 if p > 0 else n_bias - 1] = 1.0
    else:
        slope = -p / n_bias
        top = 0.0 if slope <= 0.0 else slope * (n_bias - 1)
        for q in range(n_bias):
            bias[q] = 2.0 ** (slope * q - top)

    if J > 0.0:
        bias = bias[::-1]

    # Apply time-dependent envelope: maximum differential at small t,
    # recovers original distribution as t -> inf.
    return _apply_time_envelope(bias / bias.sum(), t, n_bias - 1)


@njit(cache=True)
def anneal_endpoint_cdf(cut_profile, n_qubits, quality, anneal_t, anneal_h):
    """
    Hamming-weight CDF at the end of a transverse-field anneal, over k = 1 .. n - 1 (index k - 1).

    H(t) = -h(t) sum X_i + H_cut, with h(t) falling linearly from h0 = anneal_h * anneal_t to
    h_end = h0 / 2^quality (the last finite-difference step). At h0 the state is the paramagnet,
    whose Hamming weight is Binomial(n, 1/2); as h -> h_end it settles into the classical
    ground-state sector, weighted by the best cut reachable at each Hamming weight. Endpoint:
        log P(k) = (h_end / h0) log Binomial(n, 1/2)(k) + (C(k) - max C) / h_end
    with C(k) the best cut found with |S| = k (cut_profile, symmetric under k -> n - k).

    Authors: Claude (Anthropic) and D. Strano
    """
    h0 = abs(anneal_h) * anneal_t
    h_end = h0 / (1 << quality)
    if h_end < epsilon:
        h_end = epsilon
    ratio = (h_end / h0) if h0 > epsilon else 0.0
    n_bias = n_qubits - 1
    lp = np.empty(n_bias, dtype=np.float64)
    c_max = -np.inf
    for k in range(1, n_qubits):
        if cut_profile[k] > c_max:
            c_max = cut_profile[k]
    lgn = math.lgamma(n_qubits + 1.0) - n_qubits * math.log(2.0)
    for k in range(1, n_qubits):
        log_binom = lgn - math.lgamma(k + 1.0) - math.lgamma(n_qubits - k + 1.0)
        lp[k - 1] = ratio * log_binom + (cut_profile[k] - c_max) / h_end
    lp -= lp.max()
    cum_prob = np.empty(n_bias, dtype=np.float64)
    tot = 0.0
    for i in range(n_bias):
        tot += math.exp(lp[i])
        cum_prob[i] = tot
    for i in range(n_bias):
        cum_prob[i] /= tot
    cum_prob[-1] = 1.0

    return cum_prob


@njit(cache=True)
def symmetrize_profile(cut_profile):
    """A cut equals the cut of its complement: C(k) = C(n - k)."""
    n = cut_profile.shape[0] - 1
    for k in range(n + 1):
        if cut_profile[n - k] > cut_profile[k]:
            cut_profile[k] = cut_profile[n - k]
    return cut_profile


GREEDY_PROFILE_PASSES = 8


@njit(cache=True)
def field_weights(weighted_degrees, repulsion_base):
    """
    Initial sampler weights from the local (longitudinal) field. At fixed |S|, cut(S) = sum_{i in S} d_i
    - 2 w(S, S) exactly, so adding node i changes the cut by d_i - 2 w(i, S). The sampler's repulsion
    multiplies by repulsion_base ** -w(i, j) per chosen neighbour j; starting from
    repulsion_base ** (d_i / 2) makes each pick Boltzmann in the exact marginal cut gain, with
    beta = ln(repulsion_base) / 2. (Shifted by max d so nothing overflows; constant on regular graphs.)

    Authors: Claude (Anthropic) and D. Strano
    """
    n = weighted_degrees.shape[0]
    out = np.ones(n, dtype=np.float64)
    if abs(1.0 - repulsion_base) <= epsilon:
        return out
    half_log_base = 0.5 * math.log(repulsion_base)
    d_max = weighted_degrees.max()
    for i in range(n):
        out[i] = math.exp(half_log_base * (weighted_degrees[i] - d_max))
        if out[i] < 1e-300:
            out[i] = 1e-300
    return out


@njit(cache=True)
def maxcut_hamming_cdf(hamming_prob, n_qubits, J_func, degrees, quality, tot_t, h_mult, omega=1.5 * np.pi):
    n_steps = 1 << quality
    delta_t = tot_t / n_steps
    n_bias = n_qubits + 1

    theta = init_theta(h_mult, n_qubits, J_func, degrees)

    for qc in range(n_qubits, n_steps * n_qubits):
        step = qc // n_qubits
        q = qc % n_qubits
        J_eff = J_func[q]
        if abs(J_eff) < epsilon:
            continue
        z = degrees[q]
        theta_eff = theta[q]
        t = step * delta_t
        tm1 = (step - 1) * delta_t
        h_t = h_mult * (tot_t - t)
        bias = probability_by_hamming_weight(J_eff, h_t, z, theta_eff, t, n_bias, omega)
        last_bias = probability_by_hamming_weight(J_eff, h_t, z, theta_eff, tm1, n_bias, omega)
        # Each qubit contributes 1/n of the change in the whole register's Hamming-weight distribution
        # (mean field). Summing full-register changes over all n qubits overcounted them n-fold, drove
        # entries far negative, and the uniform shift that followed made the result ~uniform in k.
        hamming_prob += (bias - last_bias) / n_qubits

    # Negative entries are model error, not probability: clip them (a uniform shift adds mass to every k).
    for k in range(n_bias):
        if hamming_prob[k] < 0.0:
            hamming_prob[k] = 0.0
    hamming_prob /= hamming_prob.sum() - (hamming_prob[0] + hamming_prob[-1])
    tot_prob = 0.0
    n_bias -= 2
    cum_prob = np.empty(n_bias, dtype=np.float64)
    for i in range(n_bias):
        tot_prob += hamming_prob[i + 1]
        cum_prob[i] = tot_prob
    cum_prob[-1] = 1.0

    return cum_prob


@njit(cache=True)
def sample_mag(cum_prob):
    return sample_mag_u(cum_prob, np.random.random())


@njit(cache=True)
def sample_mag_u(cum_prob, p):
    m = 0
    left = 0
    right = len(cum_prob) - 1
    while True:
        m = (left + right) >> 1

        if (cum_prob[m] >= p) and ((m == 0) or (cum_prob[m - 1] < p)):
            break

        if cum_prob[m] < p:
            left = m + 1
        else:
            right = m - 1

    return m


@njit(cache=True)
def bit_pick(weights, n):
    return bit_pick_u(weights, n, np.random.rand())


@njit(cache=True)
def bit_pick_u(weights, n, u):
    # Count available
    p = weights.sum()
    # Normalize & sample
    p *= u
    cum = 0.0
    node = 0
    for i in range(n):
        cum += weights[i]
        if p < cum:
            node = i
            break

    return node


@njit(cache=True)
def gray_code_next(state, curr_idx, offset):
    prev = curr_idx
    curr = curr_idx + 1
    prev = prev ^ (prev >> 1)
    curr = curr ^ (curr >> 1)
    diff = prev ^ curr
    flip_bit = int(np.log2(diff)) + offset
    if flip_bit >= state.shape[0]:
        # Past the end of a partial last block (n not a multiple of 64):
        # flip nothing. (This used to write out of bounds.)
        return -1
    state[flip_bit] = not state[flip_bit]

    return flip_bit


@njit(cache=True)
def gray_mutation(index, seed_bits, offset):
    """Apply Gray-code-indexed bit flips to a seed bitstring, within the
    64-bit block at offset (counted from the end of the bitstring)."""
    n = seed_bits.shape[0]
    gray = index ^ (index >> 1)
    bits = seed_bits.copy()
    # Only the block's 64 bits: shifting by >= 64 is undefined in LLVM, and a
    # negative index would wrap around to the other end of the array.
    for i in range(64):
        j = n - offset - 1 - i
        if j < 0:
            break
        bits[j] ^= (gray >> i) & 1

    return bits
