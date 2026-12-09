"""
LACEVApp Acceleration Backend (CUDA via CuPy + Multi-Core Numba CPU Fallback).

Provides mathematically equivalent, hardware-accelerated implementations of:
  - Batched Raw & FFT statistics
  - Batched Multitaper (DPSS) PSD statistics
  - Batched Welch PSD for Plant Electrome Spectral Bands (P0-P5)
  - Approximate Entropy (ApEn) and Sample Entropy (SampEn)
  - Detrended Fluctuation Analysis (DFA)
  - Rosenstein (Lyap_r) and Eckmann (Lyap_e) Lyapunov exponents
  - Batched Cluster Permutation Test (CPT) statistics

Automatically detects NVIDIA CUDA via CuPy and falls back seamlessly to
GIL-free Numba / vectorized NumPy on CPU if CUDA is unavailable or disabled.
"""

from __future__ import annotations

import ctypes
import functools
import logging
import os
import sys
import threading
from pathlib import Path
from typing import Optional

import numpy as np
from numba import njit
from scipy import signal
from scipy.fft import rfft, irfft, fft as scipy_fft
from scipy.signal import windows as scipy_windows

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# CUDA Runtime Detection (Safe, Lazy, Zero-Crash Fallback)
# ---------------------------------------------------------------------------

_CUDA_LOCK = threading.Lock()
_GPU_EXEC_LOCK = threading.Lock()
_CUDA_PROBED = False
_CUDA_AVAILABLE = False
_CUDA_DEVICE_NAME = "Unavailable"
_CUDA_VRAM_MB = 0
_CUDA_ERROR = ""
_CUDA_USER_ENABLED = True
_CP = None  # CuPy module reference if available


def _bootstrap_frozen_cuda_libs() -> None:
    """Ensures bundled NVIDIA CUDA shared libraries & headers are discoverable in PyInstaller builds."""
    meipass = getattr(sys, "_MEIPASS", None)
    if not meipass:
        return
    nvidia_root = Path(meipass) / "nvidia"
    if not nvidia_root.is_dir():
        return
    # Set CUDA_PATH to bundled cu13/cu12 root so cuda-pathfinder skips subprocess canary probing
    for root_cand in (nvidia_root / "cu13", nvidia_root / "cu12", nvidia_root / "cuda_runtime"):
        if root_cand.is_dir():
            os.environ["CUDA_PATH"] = str(root_cand)
            os.environ["CUDA_HOME"] = str(root_cand)
            break
    for sub in ("lib", "bin"):
        for lib_dir in sorted(nvidia_root.glob(f"*/{sub}")):
            if not lib_dir.is_dir():
                continue
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(str(lib_dir))
                except Exception:
                    pass
            # Preload CUDA runtime/NVRTC/cuFFT/cuBLAS/cuRAND .so files globally on Linux (2 passes for deps)
            if sys.platform.startswith("linux"):
                so_files = [p for p in sorted(lib_dir.glob("lib*.so*")) if p.is_file() and not p.is_symlink()]
                for _ in range(2):
                    remaining = []
                    for so_path in so_files:
                        try:
                            ctypes.CDLL(str(so_path), mode=ctypes.RTLD_GLOBAL)
                        except OSError:
                            remaining.append(so_path)
                    so_files = remaining
                    if not so_files:
                        break


def _probe_cuda() -> None:
    global _CUDA_PROBED, _CUDA_AVAILABLE, _CUDA_DEVICE_NAME, _CUDA_VRAM_MB, _CUDA_ERROR, _CP
    with _CUDA_LOCK:
        if _CUDA_PROBED:
            return
        _CUDA_PROBED = True
        try:
            _bootstrap_frozen_cuda_libs()
            import cupy as cp

            count = cp.cuda.runtime.getDeviceCount()
            if count <= 0:
                _CUDA_ERROR = "No CUDA device detected."
                return
            props = cp.cuda.runtime.getDeviceProperties(0)
            dev_name = props["name"].decode("utf-8", errors="replace") if isinstance(props["name"], bytes) else str(props["name"])
            vram_mb = int(props["totalGlobalMem"] // (1024 * 1024))

            # Verify cuFFT and NVRTC work end-to-end
            test_arr = cp.arange(32, dtype=cp.float64)
            _ = cp.fft.rfft(test_arr)
            test_kernel = cp.RawKernel(
                r"""
                extern "C" __global__ void _lacev_probe(const double* a, double* b, int n) {
                    int i = blockDim.x * blockIdx.x + threadIdx.x;
                    if (i < n) b[i] = a[i] * 2.0;
                }
                """,
                "_lacev_probe",
            )
            out_arr = cp.empty_like(test_arr)
            test_kernel((1,), (32,), (test_arr, out_arr, 32))
            cp.cuda.Stream.null.synchronize()

            _CP = cp
            _CUDA_AVAILABLE = True
            _CUDA_DEVICE_NAME = dev_name
            _CUDA_VRAM_MB = vram_mb
            _CUDA_ERROR = ""
            logger.info("CUDA backend initialized: %s (%d MB VRAM)", dev_name, vram_mb)
        except Exception as exc:
            _CP = None
            _CUDA_AVAILABLE = False
            _CUDA_DEVICE_NAME = "Unavailable"
            _CUDA_VRAM_MB = 0
            _CUDA_ERROR = str(exc)
            logger.info("CUDA unavailable; using multi-core CPU backend (%s)", exc)


def is_cuda_available() -> bool:
    _probe_cuda()
    return _CUDA_AVAILABLE


def set_cuda_enabled(enabled: bool) -> None:
    global _CUDA_USER_ENABLED
    _CUDA_USER_ENABLED = bool(enabled)


def is_cuda_enabled() -> bool:
    return _CUDA_USER_ENABLED and is_cuda_available()


def get_backend_info() -> dict:
    _probe_cuda()
    cpu_count = os.cpu_count() or 1
    active_cuda = _CUDA_AVAILABLE and _CUDA_USER_ENABLED
    return {
        "cuda_available": _CUDA_AVAILABLE,
        "cuda_enabled": active_cuda,
        "device_name": _CUDA_DEVICE_NAME,
        "vram_mb": _CUDA_VRAM_MB,
        "cpu_count": cpu_count,
        "backend": "CUDA" if active_cuda else "CPU",
        "error": _CUDA_ERROR,
    }


def release_gpu_memory() -> None:
    if _CUDA_AVAILABLE and _CP is not None:
        try:
            _CP.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Cached CUDA RawKernels (Compiled Once via NVRTC)
# ---------------------------------------------------------------------------

_KERNELS: dict = {}


def _get_kernels():
    if _KERNELS:
        return _KERNELS
    cp = _CP

    # 1. Exact Chebyshev ApEn + SampleEntropy single-pass kernel
    #    Each thread i computes row i counts for order m and m+1.
    _KERNELS["apen_sampen"] = cp.RawKernel(
        r"""
        extern "C" __global__
        void apen_sampen_kernel(
            const double* __restrict__ x,
            const int n,
            const int m,
            const double r,
            int* __restrict__ count1,
            int* __restrict__ count2,
            long long* __restrict__ b_row,
            long long* __restrict__ a_row
        ) {
            const int n1 = n - m + 1;
            const int n2 = n - m;
            const int i = blockDim.x * blockIdx.x + threadIdx.x;
            if (i >= n1) return;

            int c1 = 0;
            int c2 = 0;
            long long bi = 0;
            long long ai = 0;
            const bool i_in_n2 = (i < n2);

            for (int j = 0; j < n1; ++j) {
                bool match_m = true;
                for (int k = 0; k < m; ++k) {
                    double diff = fabs(x[i + k] - x[j + k]);
                    if (diff > r) {
                        match_m = false;
                        break;
                    }
                }
                if (match_m) {
                    c1 += 1;
                    if (i_in_n2 && j < n2) {
                        if (j != i) bi += 1;
                        double diff_next = fabs(x[i + m] - x[j + m]);
                        if (diff_next <= r) {
                            c2 += 1;
                            if (j != i) ai += 1;
                        }
                    }
                }
            }
            count1[i] = c1;
            if (i_in_n2) {
                count2[i] = c2;
                b_row[i] = bi;
                a_row[i] = ai;
            }
        }
        """,
        "apen_sampen_kernel",
    )

    # 2. Exact Rosenstein Lyapunov (lyap_r) nearest-neighbor & trajectory kernel
    #    O(1) extra memory per thread; zero O(N^2) matrix allocation.
    _KERNELS["lyap_r_nn"] = cp.RawKernel(
        r"""
        extern "C" __global__
        void lyap_r_nn_kernel(
            const double* __restrict__ x,
            const int ntraj,
            const int emb_dim,
            const int lag,
            const int min_tsep,
            const int traj_len,
            double* __restrict__ out_dists
        ) {
            const int i = blockDim.x * blockIdx.x + threadIdx.x;
            if (i >= ntraj) return;

            double best_d2 = 1e308;
            int best_j = -1;

            for (int j = 0; j < ntraj; ++j) {
                int dt = i - j;
                if (dt < 0) dt = -dt;
                if (dt <= min_tsep) continue;

                double d2 = 0.0;
                for (int d = 0; d < emb_dim; ++d) {
                    double diff = x[i + d * lag] - x[j + d * lag];
                    d2 += diff * diff;
                }
                if (d2 < best_d2) {
                    best_d2 = d2;
                    best_j = j;
                }
            }

            const int base = i * traj_len;
            if (best_j < 0) {
                for (int k = 0; k < traj_len; ++k) {
                    out_dists[base + k] = 0.0;
                }
                return;
            }

            for (int k = 0; k < traj_len; ++k) {
                double d2 = 0.0;
                const int ik = i + k;
                const int jk = best_j + k;
                for (int d = 0; d < emb_dim; ++d) {
                    double diff = x[ik + d * lag] - x[jk + d * lag];
                    d2 += diff * diff;
                }
                out_dists[base + k] = sqrt(d2);
            }
        }
        """,
        "lyap_r_nn_kernel",
    )

    # 3. Exact Eckmann Lyapunov (lyap_e) Chebyshev k-NN kernel (for min_nb <= 16)
    #    Finds the min_nb-th smallest Chebyshev distance r (with |i-j| > min_tsep)
    #    and returns all indices j with dist <= r (up to max_out).
    _KERNELS["lyap_e_knn"] = cp.RawKernel(
        r"""
        extern "C" __global__
        void lyap_e_knn_kernel(
            const double* __restrict__ x,
            const int n_orbit,
            const int emb_dim,
            const int min_nb,
            const int min_tsep,
            const int max_out,
            int* __restrict__ out_indices,
            int* __restrict__ out_counts
        ) {
            const int i = blockDim.x * blockIdx.x + threadIdx.x;
            if (i >= n_orbit) return;

            double top_d[16];
            for (int t = 0; t < min_nb; ++t) {
                top_d[t] = 1e308;
            }
            double max_top = 1e308;
            int max_pos = 0;

            for (int j = 0; j < n_orbit; ++j) {
                int dt = i - j;
                if (dt < 0) dt = -dt;
                if (dt <= min_tsep) continue;

                double cheb = 0.0;
                for (int d = 0; d < emb_dim; ++d) {
                    double diff = fabs(x[i + d] - x[j + d]);
                    if (diff > cheb) cheb = diff;
                }

                if (cheb < max_top) {
                    top_d[max_pos] = cheb;
                    max_top = top_d[0];
                    max_pos = 0;
                    for (int t = 1; t < min_nb; ++t) {
                        if (top_d[t] > max_top) {
                            max_top = top_d[t];
                            max_pos = t;
                        }
                    }
                }
            }

            const double r = max_top;
            const int base = i * max_out;
            if (r >= 1e307) {
                out_counts[i] = 0;
                return;
            }

            int cnt = 0;
            for (int j = 0; j < n_orbit; ++j) {
                int dt = i - j;
                if (dt < 0) dt = -dt;
                if (dt <= min_tsep) continue;

                double cheb = 0.0;
                for (int d = 0; d < emb_dim; ++d) {
                    double diff = fabs(x[i + d] - x[j + d]);
                    if (diff > cheb) cheb = diff;
                }
                if (cheb <= r) {
                    if (cnt < max_out) {
                        out_indices[base + cnt] = j;
                    }
                    cnt += 1;
                }
            }
            out_counts[i] = cnt;
        }
        """,
        "lyap_e_knn_kernel",
    )

    return _KERNELS


# ---------------------------------------------------------------------------
# Cached DPSS Tapers (Avoids Recomputing Eigenproblem Every Window)
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=64)
def get_cached_dpss(N: int, NW: float, K: int) -> tuple[np.ndarray, np.ndarray]:
    """Returns cached (tapers, taper_energies) for Multitaper PSD."""
    tapers = scipy_windows.dpss(N, NW, K, sym=False)
    if K == 1:
        tapers = tapers.reshape(1, N)
    tapers = np.ascontiguousarray(tapers, dtype=np.float64)
    energies = np.sum(tapers ** 2, axis=1)
    return tapers, energies


# ---------------------------------------------------------------------------
# Fast Numba CPU Kernels (GIL-free for Multi-Core Scaling & Fallback)
# ---------------------------------------------------------------------------

@njit(nogil=True, cache=True)
def _numba_apen_sampen(x: np.ndarray, m: int, r: float) -> tuple[float, float]:
    n = x.shape[0]
    n1 = n - m + 1
    n2 = n - m
    if n2 <= 1 or r <= 0.0:
        return np.nan, np.nan

    phi1_sum = 0.0
    phi2_sum = 0.0
    total_b = 0
    total_a = 0

    for i in range(n1):
        c1 = 0
        c2 = 0
        i_in_n2 = i < n2
        for j in range(n1):
            match_m = True
            for k in range(m):
                if abs(x[i + k] - x[j + k]) > r:
                    match_m = False
                    break
            if match_m:
                c1 += 1
                if i_in_n2 and j < n2:
                    if j != i:
                        total_b += 1
                    if abs(x[i + m] - x[j + m]) <= r:
                        c2 += 1
                        if j != i:
                            total_a += 1
        phi1_sum += np.log(c1 / n1)
        if i_in_n2:
            phi2_sum += np.log(c2 / n2)

    apen = (phi1_sum / n1) - (phi2_sum / n2)
    if total_b > 0 and total_a > 0:
        sampen = -np.log(total_a / total_b)
    else:
        sampen = np.nan
    return apen, sampen


@njit(nogil=True, cache=True)
def _numba_dfa_fluctuations(data: np.ndarray, nvals: np.ndarray) -> np.ndarray:
    """Exact match to nolds.dfa(..., overlap=True, order=1) fluctuation computation."""
    total_n = data.shape[0]
    mean_val = 0.0
    for i in range(total_n):
        mean_val += data[i]
    mean_val /= total_n

    walk = np.empty(total_n, dtype=np.float64)
    acc = 0.0
    for i in range(total_n):
        acc += data[i] - mean_val
        walk[i] = acc

    n_scales = nvals.shape[0]
    flucs_out = np.empty(n_scales, dtype=np.float64)

    for s_idx in range(n_scales):
        n = nvals[s_idx]
        step = n // 2
        if step < 1:
            step = 1
        # Exact range(0, len(walk) - n, n // 2) from nolds.dfa
        n_chunks = 0
        pos = 0
        limit = total_n - n
        while pos < limit:
            n_chunks += 1
            pos += step

        if n_chunks == 0:
            flucs_out[s_idx] = 0.0
            continue

        mean_x = 0.5 * (n - 1)
        # sum((x - mean_x)^2) for x = 0..n-1 = n*(n^2 - 1)/12
        var_x = n * (n * n - 1.0) / 12.0

        sum_ms = 0.0
        pos = 0
        for _ in range(n_chunks):
            sum_y = 0.0
            sum_xy = 0.0
            for k in range(n):
                yk = walk[pos + k]
                sum_y += yk
                sum_xy += k * yk
            mean_y = sum_y / n
            slope = (sum_xy - n * mean_x * mean_y) / var_x
            intercept = mean_y - slope * mean_x

            rss = 0.0
            for k in range(n):
                diff = walk[pos + k] - (intercept + slope * k)
                rss += diff * diff
            sum_ms += rss / n
            pos += step

        flucs_out[s_idx] = np.sqrt(sum_ms / n_chunks)

    return flucs_out


@njit(nogil=True, cache=True)
def _numba_lyap_r_div_traj(
    x: np.ndarray,
    emb_dim: int,
    lag: int,
    min_tsep: int,
    trajectory_len: int,
) -> np.ndarray:
    n = x.shape[0]
    m_orb = n - (emb_dim - 1) * lag
    ntraj = m_orb - trajectory_len + 1
    div_traj = np.empty(trajectory_len, dtype=np.float64)

    sum_log = np.zeros(trajectory_len, dtype=np.float64)
    cnt_nz = np.zeros(trajectory_len, dtype=np.int64)

    for i in range(ntraj):
        best_d2 = 1e308
        best_j = -1
        for j in range(ntraj):
            dt = i - j
            if dt < 0:
                dt = -dt
            if dt <= min_tsep:
                continue
            d2 = 0.0
            for d in range(emb_dim):
                diff = x[i + d * lag] - x[j + d * lag]
                d2 += diff * diff
            if d2 < best_d2:
                best_d2 = d2
                best_j = j

        if best_j >= 0:
            for k in range(trajectory_len):
                d2 = 0.0
                ik = i + k
                jk = best_j + k
                for d in range(emb_dim):
                    diff = x[ik + d * lag] - x[jk + d * lag]
                    d2 += diff * diff
                if d2 > 0.0:
                    sum_log[k] += 0.5 * np.log(d2)
                    cnt_nz[k] += 1

    for k in range(trajectory_len):
        if cnt_nz[k] > 0:
            div_traj[k] = sum_log[k] / cnt_nz[k]
        else:
            div_traj[k] = -np.inf
    return div_traj


@njit(nogil=True, cache=True)
def _numba_lyap_e_qr_loop(
    data: np.ndarray,
    nn_indices: np.ndarray,
    nn_counts: np.ndarray,
    emb_dim: int,
    matrix_dim: int,
    m_step: int,
) -> np.ndarray:
    """
    Exact Eckmann et al. QR decomposition sweep given precomputed neighbor lists.
    Uses Numba-compiled lstsq + QR on tiny (k x matrix_dim) matrices.
    """
    n_orbit = nn_counts.shape[0]
    old_Q = np.eye(matrix_dim, dtype=np.float64)
    lexp = np.zeros(matrix_dim, dtype=np.float64)
    lexp_counts = np.zeros(matrix_dim, dtype=np.float64)
    mat_T = np.zeros((matrix_dim, matrix_dim), dtype=np.float64)
    for r in range(matrix_dim - 1):
        mat_T[r, r + 1] = 1.0

    max_out = nn_indices.shape[1]

    for i in range(n_orbit):
        cnt = nn_counts[i]
        if cnt <= 0:
            continue
        use_cnt = cnt if cnt <= max_out else max_out

        mat_X = np.empty((use_cnt, matrix_dim), dtype=np.float64)
        vec_beta = np.empty(use_cnt, dtype=np.float64)

        for row in range(use_cnt):
            j = nn_indices[i, row]
            for col in range(matrix_dim):
                mat_X[row, col] = data[j + col * m_step] - data[i + col * m_step]
            vec_beta[row] = data[j + matrix_dim * m_step] - data[i + matrix_dim * m_step]

        a, _, _, _ = np.linalg.lstsq(mat_X, vec_beta, rcond=-1.0)
        for col in range(matrix_dim):
            mat_T[matrix_dim - 1, col] = a[col]

        prod = np.dot(mat_T, old_Q)
        mat_Q, mat_R = np.linalg.qr(prod)

        for d in range(matrix_dim):
            rd = mat_R[d, d]
            if rd < 0.0:
                for row in range(matrix_dim):
                    mat_Q[row, d] = -mat_Q[row, d]
                rd = -rd
            if rd > 0.0:
                lexp[d] += np.log(rd)
                lexp_counts[d] += 1.0

        old_Q = np.ascontiguousarray(mat_Q)

    for d in range(matrix_dim):
        if lexp_counts[d] > 0.0:
            lexp[d] = (lexp[d] / lexp_counts[d]) / m_step
        else:
            lexp[d] = np.inf
    return lexp


@njit(nogil=True, cache=True)
def _numba_mse_scales(x: np.ndarray, m: int, scales: np.ndarray) -> np.ndarray:
    """
    Computes Multiscale Sample Entropy (MSE) across coarse-grained scales tau
    using the global signal tolerance r = 0.2 * std(x) (Costa et al. formulation).
    """
    n = x.shape[0]
    n_sc = scales.shape[0]
    out = np.full(n_sc, np.nan, dtype=np.float64)
    if n < 32:
        return out

    mean_x = 0.0
    for i in range(n):
        mean_x += x[i]
    mean_x /= n
    var_x = 0.0
    for i in range(n):
        d = x[i] - mean_x
        var_x += d * d
    std_x = np.sqrt(var_x / n)
    r = 0.2 * std_x
    if r <= 0.0:
        return out

    for s_idx in range(n_sc):
        tau = scales[s_idx]
        if tau <= 1:
            _, se = _numba_apen_sampen(x, m, r)
            out[s_idx] = se
        else:
            cg_len = n // tau
            if cg_len < max(20, m + 5):
                continue
            cg = np.empty(cg_len, dtype=np.float64)
            for j in range(cg_len):
                acc = 0.0
                base = j * tau
                for k in range(tau):
                    acc += x[base + k]
                cg[j] = acc / tau
            _, se = _numba_apen_sampen(cg, m, r)
            out[s_idx] = se
    return out


def fast_multiscale_entropy(window: np.ndarray, order: int = 2) -> tuple[float, float]:
    """
    Computes Multiscale Sample Entropy summary across coarse-grained scales tau=[1,2,4,8]:
      - MSE_mean: mean SampEn across valid scales (global multiscale complexity)
      - MSE_slope: linear slope of SampEn vs log2(tau) (distinguishes 1/f structure from white noise)
    """
    x = np.ascontiguousarray(window, dtype=np.float64)
    scales = np.array([1, 2, 4, 8], dtype=np.int64)
    vals = _numba_mse_scales(x, max(2, min(int(order), 3)), scales)
    valid = np.isfinite(vals)
    if np.sum(valid) == 0:
        return np.nan, np.nan
    mse_mean = float(np.mean(vals[valid]))
    if np.sum(valid) >= 2:
        lx = np.log2(scales[valid].astype(np.float64))
        ly = vals[valid]
        slope = float(np.polyfit(lx, ly, 1)[0])
    else:
        slope = np.nan
    return mse_mean, slope


def fast_attractor_metrics(window: np.ndarray, emb_dim: int, lag: int) -> tuple[float, float]:
    """
    Computes phase-space attractor contraction metrics in reconstructed (m, tau) space:
      - Attractor_Radius: RMS Euclidean distance of orbit states from the centroid
      - Attractor_Volume_log: 0.5 * log10(det(Cov(orbit)) + 1e-18), log generalized phase-space volume
    Lower values indicate attractor contraction (constrained/entrained bioelectric state).
    """
    x = np.asarray(window, dtype=np.float64)
    m = max(2, min(int(emb_dim), 5))
    tau = max(1, int(lag))
    n_orb = x.size - (m - 1) * tau
    if n_orb < m + 4:
        return np.nan, np.nan

    idx = np.arange(n_orb)[:, None] + np.arange(m)[None, :] * tau
    orbit = x[idx]
    centered = orbit - np.mean(orbit, axis=0, keepdims=True)
    radius = float(np.sqrt(np.mean(np.sum(centered * centered, axis=1))))

    cov = np.cov(centered, rowvar=False)
    sign, logdet = np.linalg.slogdet(cov + np.eye(m) * 1e-18)
    if sign > 0 and np.isfinite(logdet):
        vol_log = float(0.5 * (logdet / np.log(10.0)))
    else:
        vol_log = np.nan
    return (radius if np.isfinite(radius) else np.nan), vol_log


@njit(nogil=True, cache=True)
def _numba_lyap_e_knn_cpu(
    x: np.ndarray,
    n_orbit: int,
    emb_dim: int,
    min_nb: int,
    min_tsep: int,
    max_out: int,
) -> tuple[np.ndarray, np.ndarray]:
    out_indices = np.zeros((n_orbit, max_out), dtype=np.int32)
    out_counts = np.zeros(n_orbit, dtype=np.int32)
    top_d = np.empty(16, dtype=np.float64)

    for i in range(n_orbit):
        for t in range(min_nb):
            top_d[t] = 1e308
        max_top = 1e308
        max_pos = 0

        for j in range(n_orbit):
            dt = i - j
            if dt < 0:
                dt = -dt
            if dt <= min_tsep:
                continue
            cheb = 0.0
            for d in range(emb_dim):
                diff = abs(x[i + d] - x[j + d])
                if diff > cheb:
                    cheb = diff
            if cheb < max_top:
                top_d[max_pos] = cheb
                max_top = top_d[0]
                max_pos = 0
                for t in range(1, min_nb):
                    if top_d[t] > max_top:
                        max_top = top_d[t]
                        max_pos = t

        r = max_top
        if r >= 1e307:
            continue

        cnt = 0
        for j in range(n_orbit):
            dt = i - j
            if dt < 0:
                dt = -dt
            if dt <= min_tsep:
                continue
            cheb = 0.0
            for d in range(emb_dim):
                diff = abs(x[i + d] - x[j + d])
                if diff > cheb:
                    cheb = diff
            if cheb <= r:
                if cnt < max_out:
                    out_indices[i, cnt] = j
                cnt += 1
        out_counts[i] = cnt

    return out_indices, out_counts


@njit(nogil=True, cache=True)
def fast_cluster_max_masses(stats_2d: np.ndarray, p_2d: np.ndarray, alpha_local: float) -> np.ndarray:
    """Computes maximum cluster mass per permutation row in compiled native code."""
    n_perm, n_pts = stats_2d.shape
    max_masses = np.zeros(n_perm, dtype=np.float64)
    for p in range(n_perm):
        best = 0.0
        cur = 0.0
        for t in range(n_pts):
            pv = p_2d[p, t]
            if not np.isnan(pv) and pv < alpha_local:
                sv = stats_2d[p, t]
                if not np.isnan(sv):
                    cur += abs(sv)
            else:
                if cur > best:
                    best = cur
                cur = 0.0
        if cur > best:
            best = cur
        max_masses[p] = best
    return max_masses


# ---------------------------------------------------------------------------
# High-Level Accelerated Feature Functions (CUDA with Seamless CPU Fallback)
# ---------------------------------------------------------------------------

def fast_estimate_delay_embedding(x: np.ndarray, max_lag: int = 100) -> int:
    """O(N log N) FFT-based autocorrelation delay embedding (exact match to ACF 1/e decay)."""
    n = len(x)
    if n < 10:
        return 1
    x_dem = x - np.mean(x)
    var = float(np.var(x_dem))
    if var == 0.0:
        return 1

    limit = min(n - 1, max_lag)
    # Exact unnormalized autocovariance via zero-padded FFT
    n_fft = 1 << int(np.ceil(np.log2(2 * n - 1)))
    fx = rfft(x_dem, n=n_fft)
    acov = irfft(fx * np.conj(fx), n=n_fft)[:limit]
    counts = np.arange(n, n - limit, -1, dtype=np.float64)
    acf = (acov / counts) / var

    threshold = 1.0 / np.e
    hits = np.flatnonzero(acf <= threshold)
    if hits.size > 0:
        return max(1, int(hits[0]))
    return 1


def fast_estimate_embedding_dimension(
    x: np.ndarray,
    tau: int,
    max_m: int = 5,
    r_tol: float = 15.0,
    a_tol: float = 2.0,
) -> int:
    """Vectorized False Nearest Neighbors (FNN) matching processing_logic.estimate_embedding_dimension."""
    n = len(x)
    if n < 50:
        return 3
    num_points = min(100, n - max_m * tau - 1)
    if num_points <= 5:
        return 3
    std_x = float(np.std(x))
    if std_x == 0.0:
        return 3

    indices = np.linspace(0, n - max_m * tau - 2, num_points, dtype=int)
    # Build full (num_points, max_m + 1) delay matrix once
    offsets = np.arange(max_m + 1, dtype=int) * tau
    full_vecs = x[indices[:, None] + offsets[None, :]]

    for m in range(2, max_m + 1):
        vm = full_vecs[:, :m]
        # Pairwise Euclidean distance matrix (num_points x num_points, at most 100x100)
        diff = vm[:, None, :] - vm[None, :, :]
        d_mat = np.sqrt(np.sum(diff * diff, axis=2))
        np.fill_diagonal(d_mat, np.inf)
        nearest_idx = np.argmin(d_mat, axis=1)
        d_m = d_mat[np.arange(num_points), nearest_idx]

        valid = d_m > 0.0
        if not np.any(valid):
            return m

        extra_diff = full_vecs[valid, m] - full_vecs[nearest_idx[valid], m]
        d_m_v = d_m[valid]
        d_m1_sq = d_m_v * d_m_v + extra_diff * extra_diff
        ratio_sq = (d_m1_sq - d_m_v * d_m_v) / (d_m_v * d_m_v)
        false_mask = (ratio_sq > r_tol * r_tol) | (np.sqrt(d_m1_sq) / std_x > a_tol)
        fnn_ratio = float(np.sum(false_mask)) / num_points
        if fnn_ratio < 0.10:
            return m
    return max_m


def fast_apen_sampen(window: np.ndarray, order: int, use_cuda: bool = True) -> tuple[float, float]:
    """Computes exact (ApEn, SampleEntropy) matching antropy.app_entropy and sample_entropy."""
    x = np.ascontiguousarray(window, dtype=np.float64)
    n = x.shape[0]
    m = int(order)
    if n <= m + 1:
        return np.nan, np.nan
    r = 0.2 * float(np.std(x, ddof=0))
    if r <= 0.0 or not np.isfinite(r):
        return np.nan, np.nan

    if use_cuda and is_cuda_enabled():
        try:
            with _GPU_EXEC_LOCK:
                cp = _CP
                kernel = _get_kernels()["apen_sampen"]
                n1 = n - m + 1
                n2 = n - m
                x_d = cp.asarray(x)
                c1_d = cp.empty(n1, dtype=cp.int32)
                c2_d = cp.empty(n2, dtype=cp.int32)
                b_d = cp.empty(n2, dtype=cp.int64)
                a_d = cp.empty(n2, dtype=cp.int64)

                threads = 256
                blocks = (n1 + threads - 1) // threads
                kernel((blocks,), (threads,), (x_d, n, m, float(r), c1_d, c2_d, b_d, a_d))

                phi0 = float(cp.mean(cp.log(c1_d.astype(cp.float64) / float(n1))))
                phi1 = float(cp.mean(cp.log(c2_d.astype(cp.float64) / float(n2))))
                apen = phi0 - phi1

                total_b = int(cp.sum(b_d))
                total_a = int(cp.sum(a_d))
            sampen = float(-np.log(total_a / total_b)) if (total_b > 0 and total_a > 0) else np.nan
            if not np.isfinite(apen):
                apen = np.nan
            if not np.isfinite(sampen):
                sampen = np.nan
            return apen, sampen
        except Exception as exc:
            logger.debug("CUDA ApEn/SampEn fallback to CPU: %s", exc)

    apen, sampen = _numba_apen_sampen(x, m, r)
    if not np.isfinite(apen):
        apen = np.nan
    if not np.isfinite(sampen):
        sampen = np.nan
    return float(apen), float(sampen)


def fast_dfa(window: np.ndarray, nvals: np.ndarray, use_cuda: bool = True) -> float:
    """Computes exact nolds.dfa(window, nvals=nvals, overlap=True, order=1, fit_exp='RANSAC')."""
    from nolds.measures import poly_fit

    x = np.ascontiguousarray(window, dtype=np.float64)
    nvals_arr = np.asarray(nvals, dtype=np.int64)
    if nvals_arr.size < 2 or x.size <= int(np.max(nvals_arr)):
        return np.nan

    fluctuations = _numba_dfa_fluctuations(x, nvals_arr)
    nonzero = fluctuations > 0.0
    if not np.any(nonzero):
        return np.nan
    poly = poly_fit(np.log(nvals_arr[nonzero]), np.log(fluctuations[nonzero]), 1, fit="RANSAC")
    val = float(poly[0])
    return val if np.isfinite(val) else np.nan


def fast_lyap_r(window: np.ndarray, emb_dim: int, lag: int, use_cuda: bool = True) -> float:
    """Computes exact nolds.lyap_r(window, emb_dim=m, lag=tau, fit='poly') accelerated on CUDA/Numba."""
    x = np.ascontiguousarray(window, dtype=np.float64)
    n = x.shape[0]
    trajectory_len = 20
    max_tsep_factor = 0.25

    # Exact min_tsep calculation from nolds.lyap_r
    f = np.fft.rfft(x, n * 2 - 1)
    freqs = np.fft.rfftfreq(n * 2 - 1)
    psd = np.abs(f) ** 2
    denom = float(np.sum(psd[1:]))
    if denom <= 0.0:
        return np.nan
    mf = float(np.sum(freqs[1:] * psd[1:]) / denom)
    if mf <= 0.0:
        min_tsep = int(max_tsep_factor * n)
    else:
        min_tsep = int(np.ceil(1.0 / mf))
        if min_tsep > max_tsep_factor * n:
            min_tsep = int(max_tsep_factor * n)

    m_orb = n - (emb_dim - 1) * lag
    ntraj = m_orb - trajectory_len + 1
    min_traj = min_tsep * 2 + 2
    if ntraj <= 0 or ntraj < min_traj:
        return np.nan

    if use_cuda and is_cuda_enabled():
        try:
            with _GPU_EXEC_LOCK:
                cp = _CP
                kernel = _get_kernels()["lyap_r_nn"]
                x_d = cp.asarray(x)
                out_d = cp.empty((ntraj, trajectory_len), dtype=cp.float64)
                threads = 256
                blocks = (ntraj + threads - 1) // threads
                kernel((blocks,), (threads,), (x_d, ntraj, int(emb_dim), int(lag), int(min_tsep), trajectory_len, out_d))

                # Mean of log(d_k) over nonzero distances per k
                nz_mask = out_d > 0.0
                counts = cp.sum(nz_mask, axis=0)
                log_d = cp.where(nz_mask, cp.log(cp.where(nz_mask, out_d, 1.0)), 0.0)
                sum_log = cp.sum(log_d, axis=0)
                counts_h = counts.get()
                sum_log_h = sum_log.get()
            div_traj = np.where(counts_h > 0, sum_log_h / np.maximum(counts_h, 1), -np.inf)
        except Exception as exc:
            logger.debug("CUDA lyap_r fallback to CPU: %s", exc)
            div_traj = _numba_lyap_r_div_traj(x, int(emb_dim), int(lag), int(min_tsep), trajectory_len)
    else:
        div_traj = _numba_lyap_r_div_traj(x, int(emb_dim), int(lag), int(min_tsep), trajectory_len)

    ks = np.arange(trajectory_len, dtype=np.float64)
    finite = np.isfinite(div_traj)
    ks_f = ks[finite]
    div_f = div_traj[finite]
    if ks_f.size < 2:
        return np.nan
    slope = float(np.polyfit(ks_f, div_f, 1)[0])
    return slope if np.isfinite(slope) else np.nan


def fast_lyap_e(window: np.ndarray, emb_dim: int, matrix_dim: int, use_cuda: bool = True) -> float:
    """
    Computes mean of positive exponents from exact nolds.lyap_e(window, emb_dim=m, matrix_dim=m).
    Accelerates Chebyshev k-NN search on CUDA (or Numba CPU) and QR sweep in Numba.
    """
    x = np.ascontiguousarray(window, dtype=np.float64)
    n = x.shape[0]
    if matrix_dim < 2 or (emb_dim - 1) % (matrix_dim - 1) != 0:
        return np.nan
    m_step = (emb_dim - 1) // (matrix_dim - 1)
    min_nb = min(2 * matrix_dim, matrix_dim + 4)
    min_tsep = 0

    n_orbit = (n - m_step) - emb_dim + 1
    if n_orbit < min_nb or n_orbit <= 1:
        return np.nan

    max_out = max(32, min_nb * 4)

    if use_cuda and is_cuda_enabled() and min_nb <= 16:
        try:
            with _GPU_EXEC_LOCK:
                cp = _CP
                kernel = _get_kernels()["lyap_e_knn"]
                x_d = cp.asarray(x)
                idx_d = cp.zeros((n_orbit, max_out), dtype=cp.int32)
                cnt_d = cp.zeros(n_orbit, dtype=cp.int32)
                threads = 256
                blocks = (n_orbit + threads - 1) // threads
                kernel((blocks,), (threads,), (x_d, n_orbit, int(emb_dim), int(min_nb), int(min_tsep), int(max_out), idx_d, cnt_d))
                nn_indices = idx_d.get()
                nn_counts = cnt_d.get()
        except Exception as exc:
            logger.debug("CUDA lyap_e k-NN fallback to CPU: %s", exc)
            nn_indices, nn_counts = _numba_lyap_e_knn_cpu(x, n_orbit, int(emb_dim), int(min_nb), int(min_tsep), int(max_out))
    else:
        nn_indices, nn_counts = _numba_lyap_e_knn_cpu(x, n_orbit, int(emb_dim), int(min_nb), int(min_tsep), int(max_out))

    lexp = _numba_lyap_e_qr_loop(x, nn_indices, nn_counts, int(emb_dim), int(matrix_dim), int(m_step))
    finite_pos = lexp[np.isfinite(lexp) & (lexp > 0.0)]
    return float(np.mean(finite_pos)) if finite_pos.size > 0 else 0.0


# ---------------------------------------------------------------------------
# Batched GPU / CPU Spectral Computations (All Windows of a File at Once)
# ---------------------------------------------------------------------------

def batch_raw_fft_multitaper_stats(
    windows_2d: np.ndarray,
    fs: float,
    NW: float = 4.0,
    K: Optional[int] = None,
    use_cuda: bool = True,
) -> dict[str, np.ndarray]:
    """
    Computes Raw_*, FFT_*, and Multitaper PSD_* statistics across all windows
    (num_windows, N) in batched GPU chunks (or vectorized CPU).
    """
    W = np.ascontiguousarray(windows_2d, dtype=np.float64)
    num_w, N = W.shape
    half_n = N // 2

    if K is None:
        K = int(2 * NW) - 1
    K = max(1, int(K))

    use_dpss = N >= 8
    if use_dpss:
        tapers, energies = get_cached_dpss(N, NW, K)
        n_fft = max(256, 2 ** (int(np.ceil(np.log2(N))) + 1))
        half_fft = n_fft // 2

    out = {
        "Raw_mean": np.empty(num_w, dtype=np.float64),
        "Raw_min": np.empty(num_w, dtype=np.float64),
        "Raw_max": np.empty(num_w, dtype=np.float64),
        "Raw_var": np.empty(num_w, dtype=np.float64),
        "FFT_mean": np.empty(num_w, dtype=np.float64),
        "FFT_min": np.empty(num_w, dtype=np.float64),
        "FFT_max": np.empty(num_w, dtype=np.float64),
        "FFT_var": np.empty(num_w, dtype=np.float64),
        "PSD_mean": np.empty(num_w, dtype=np.float64),
        "PSD_min": np.empty(num_w, dtype=np.float64),
        "PSD_max": np.empty(num_w, dtype=np.float64),
        "PSD_var": np.empty(num_w, dtype=np.float64),
    }

    if use_cuda and is_cuda_enabled() and use_dpss:
        try:
            cp = _CP
            tapers_d = cp.asarray(tapers)  # (K, N)
            norm_d = cp.asarray(fs * energies)[:, None]  # (K, 1)

            # Adaptive chunk size to stay well below ~256 MB VRAM per batch
            bytes_per_win = K * n_fft * 16 + N * 16
            chunk_size = max(1, min(num_w, int((192 * 1024 * 1024) // max(bytes_per_win, 1))))

            for start in range(0, num_w, chunk_size):
                end = min(num_w, start + chunk_size)
                w_d = cp.asarray(W[start:end])  # (B, N)

                # Raw stats
                out["Raw_mean"][start:end] = cp.mean(w_d, axis=1).get()
                out["Raw_min"][start:end] = cp.min(w_d, axis=1).get()
                out["Raw_max"][start:end] = cp.max(w_d, axis=1).get()
                out["Raw_var"][start:end] = cp.var(w_d, axis=1).get()

                # FFT amplitude stats (exact match to 2.0/N * |fft(w)[:N//2]|)
                yf = cp.fft.rfft(w_d, axis=1)[:, :half_n]
                fft_amp = (2.0 / N) * cp.abs(yf)
                out["FFT_mean"][start:end] = cp.mean(fft_amp, axis=1).get()
                out["FFT_min"][start:end] = cp.min(fft_amp, axis=1).get()
                out["FFT_max"][start:end] = cp.max(fft_amp, axis=1).get()
                out["FFT_var"][start:end] = cp.var(fft_amp, axis=1).get()

                # Batched Multitaper PSD: (B, K, N) -> rfft -> (B, K, n_fft//2 + 1)
                tapered = w_d[:, None, :] * tapers_d[None, :, :]
                mt_yf = cp.fft.rfft(tapered, n=n_fft, axis=2)[:, :, :half_fft]
                psd_all = (mt_yf.real * mt_yf.real + mt_yf.imag * mt_yf.imag) / norm_d[None, :, :]
                psd_mean_k = cp.mean(psd_all, axis=1)  # (B, half_fft)

                out["PSD_mean"][start:end] = cp.mean(psd_mean_k, axis=1).get()
                out["PSD_min"][start:end] = cp.min(psd_mean_k, axis=1).get()
                out["PSD_max"][start:end] = cp.max(psd_mean_k, axis=1).get()
                out["PSD_var"][start:end] = cp.var(psd_mean_k, axis=1).get()

                del w_d, yf, fft_amp, tapered, mt_yf, psd_all, psd_mean_k
            return out
        except Exception as exc:
            logger.debug("CUDA batch spectral stats fallback to CPU: %s", exc)

    # Vectorized CPU path
    out["Raw_mean"] = np.mean(W, axis=1)
    out["Raw_min"] = np.min(W, axis=1)
    out["Raw_max"] = np.max(W, axis=1)
    out["Raw_var"] = np.var(W, axis=1)

    yf_cpu = rfft(W, axis=1)[:, :half_n]
    fft_amp = (2.0 / N) * np.abs(yf_cpu)
    out["FFT_mean"] = np.mean(fft_amp, axis=1)
    out["FFT_min"] = np.min(fft_amp, axis=1)
    out["FFT_max"] = np.max(fft_amp, axis=1)
    out["FFT_var"] = np.var(fft_amp, axis=1)

    if use_dpss:
        norm = (fs * energies)[:, None]
        for idx in range(num_w):
            tapered = W[idx][None, :] * tapers
            mt_yf = rfft(tapered, n=n_fft, axis=1)[:, :half_fft]
            psd_k = (mt_yf.real ** 2 + mt_yf.imag ** 2) / norm
            psd = np.mean(psd_k, axis=0)
            out["PSD_mean"][idx] = np.mean(psd)
            out["PSD_min"][idx] = np.min(psd)
            out["PSD_max"][idx] = np.max(psd)
            out["PSD_var"][idx] = np.var(psd)
    else:
        for idx in range(num_w):
            _, psd = signal.periodogram(W[idx], fs)
            out["PSD_mean"][idx] = np.mean(psd)
            out["PSD_min"][idx] = np.min(psd)
            out["PSD_max"][idx] = np.max(psd)
            out["PSD_var"][idx] = np.var(psd)

    return out


def batch_welch_psd(
    segments_2d: np.ndarray,
    fs: float,
    nperseg: int,
    noverlap: int,
    nfft: Optional[int] = None,
    use_cuda: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Batched Hann-windowed linearly-detrended one-sided Welch PSD across
    all rows of segments_2d (num_windows, seg_len), matching scipy.signal.welch.
    Returns (freqs, psd_2d) with psd_2d shape (num_windows, nfft//2 + 1).
    """
    S = np.ascontiguousarray(segments_2d, dtype=np.float64)
    num_w, seg_len = S.shape
    nperseg = min(int(nperseg), seg_len)
    noverlap = min(int(noverlap), nperseg - 1) if nperseg > 1 else 0
    step = max(1, nperseg - noverlap)
    nfft_eff = max(nperseg, int(nfft)) if nfft is not None else nperseg

    starts = list(range(0, seg_len - nperseg + 1, step))
    if not starts:
        starts = [0]
    n_segs = len(starts)

    win = scipy_windows.hann(nperseg, sym=False).astype(np.float64)
    scale = 1.0 / (fs * float(np.sum(win ** 2)))
    freqs = np.fft.rfftfreq(nfft_eff, d=1.0 / fs)
    n_freqs = freqs.shape[0]
    two_sided_mask = np.ones(n_freqs, dtype=np.float64)
    if nfft_eff % 2 == 0:
        two_sided_mask[1:-1] = 2.0
    else:
        two_sided_mask[1:] = 2.0

    # Linear detrend basis: t centered at 0
    t = np.arange(nperseg, dtype=np.float64) - 0.5 * (nperseg - 1)
    t_norm = float(np.sum(t * t))

    if use_cuda and is_cuda_enabled():
        try:
            cp = _CP
            win_d = cp.asarray(win)
            t_d = cp.asarray(t)
            scale_vec_d = cp.asarray(scale * two_sided_mask)

            psd_out = np.empty((num_w, n_freqs), dtype=np.float64)
            bytes_per_win = n_segs * nfft_eff * 16 + n_freqs * 8
            chunk_size = max(1, min(num_w, int((192 * 1024 * 1024) // max(bytes_per_win, 1))))

            for w0 in range(0, num_w, chunk_size):
                w1 = min(num_w, w0 + chunk_size)
                s_d = cp.asarray(S[w0:w1])  # (B, seg_len)
                acc_psd = cp.zeros((w1 - w0, n_freqs), dtype=cp.float64)

                for st in starts:
                    seg = s_d[:, st:st + nperseg]  # (B, nperseg)
                    # Linear detrend
                    mean_y = cp.mean(seg, axis=1, keepdims=True)
                    if t_norm > 0.0:
                        slope = cp.sum((seg - mean_y) * t_d[None, :], axis=1, keepdims=True) / t_norm
                        seg_det = (seg - mean_y) - slope * t_d[None, :]
                    else:
                        seg_det = seg - mean_y
                    seg_win = seg_det * win_d[None, :]
                    yf = cp.fft.rfft(seg_win, n=nfft_eff, axis=1)
                    acc_psd += (yf.real * yf.real + yf.imag * yf.imag)

                acc_psd *= (scale_vec_d[None, :] / float(n_segs))
                psd_out[w0:w1] = acc_psd.get()
                del s_d, acc_psd
            return freqs, psd_out
        except Exception as exc:
            logger.debug("CUDA batch_welch_psd fallback to CPU: %s", exc)

    # Vectorized CPU path
    psd_out = np.zeros((num_w, n_freqs), dtype=np.float64)
    for st in starts:
        seg = S[:, st:st + nperseg]
        mean_y = np.mean(seg, axis=1, keepdims=True)
        if t_norm > 0.0:
            slope = np.sum((seg - mean_y) * t[None, :], axis=1, keepdims=True) / t_norm
            seg_det = (seg - mean_y) - slope * t[None, :]
        else:
            seg_det = seg - mean_y
        seg_win = seg_det * win[None, :]
        yf = rfft(seg_win, n=nfft_eff, axis=1)
        psd_out += (yf.real * yf.real + yf.imag * yf.imag)

    psd_out *= (scale * two_sided_mask[None, :]) / float(n_segs)
    return freqs, psd_out


# ---------------------------------------------------------------------------
# Batched GPU / CPU Cluster Permutation Test (CPT) Statistics
# ---------------------------------------------------------------------------

def batch_cpt_ttest_stats(
    combined: np.ndarray,
    n_g1: int,
    perm_indices: np.ndarray,
    min_replicates: int,
    use_cuda: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Vectorized batched Welch t-test across all permutations (n_perm, n_points).
    Returns (t_stats, df_vals) as float64 NumPy arrays of shape (n_perm, n_points).
    """
    n_perm = perm_indices.shape[0]
    n_pts = combined.shape[1]

    if use_cuda and is_cuda_enabled():
        try:
            cp = _CP
            comb_d = cp.asarray(combined, dtype=cp.float64)
            t_out = np.empty((n_perm, n_pts), dtype=np.float64)
            df_out = np.empty((n_perm, n_pts), dtype=np.float64)

            total_reps = combined.shape[0]
            bytes_per_perm = total_reps * n_pts * 8 * 4
            chunk = max(1, min(n_perm, int((128 * 1024 * 1024) // max(bytes_per_perm, 1))))

            for p0 in range(0, n_perm, chunk):
                p1 = min(n_perm, p0 + chunk)
                idx_d = cp.asarray(perm_indices[p0:p1])
                shuff = comb_d[idx_d]  # (B, total_reps, n_pts)
                g1 = shuff[:, :n_g1, :]
                g2 = shuff[:, n_g1:, :]

                valid1 = ~cp.isnan(g1)
                valid2 = ~cp.isnan(g2)
                n1 = cp.sum(valid1, axis=1)
                n2 = cp.sum(valid2, axis=1)

                n1_s = cp.maximum(n1, 1)
                n2_s = cp.maximum(n2, 1)
                m1 = cp.sum(cp.where(valid1, g1, 0.0), axis=1) / n1_s
                m2 = cp.sum(cp.where(valid2, g2, 0.0), axis=1) / n2_s

                d1 = cp.where(valid1, g1 - m1[:, None, :], 0.0)
                d2 = cp.where(valid2, g2 - m2[:, None, :], 0.0)
                v1 = cp.sum(d1 * d1, axis=1) / cp.maximum(n1 - 1, 1)
                v2 = cp.sum(d2 * d2, axis=1) / cp.maximum(n2 - 1, 1)

                se1 = v1 / n1_s
                se2 = v2 / n2_s
                pooled_se = cp.sqrt(se1 + se2)
                pooled_se = cp.where(pooled_se == 0.0, 1e-10, pooled_se)
                t_val = (m1 - m2) / pooled_se

                num = (se1 + se2) ** 2
                den = (se1 ** 2) / cp.maximum(n1 - 1, 1) + (se2 ** 2) / cp.maximum(n2 - 1, 1)
                den = cp.where(den == 0.0, 1e-10, den)
                df_val = cp.maximum(num / den, 1.0)

                mask = (n1 < min_replicates) | (n2 < min_replicates)
                t_val = cp.where(mask, cp.nan, t_val)
                df_val = cp.where(mask, 1.0, df_val)

                t_out[p0:p1] = t_val.get()
                df_out[p0:p1] = df_val.get()
                del idx_d, shuff, g1, g2, t_val, df_val
            return t_out, df_out
        except Exception as exc:
            logger.debug("CUDA batch CPT t-test fallback to CPU: %s", exc)

    # Vectorized CPU fallback in chunks
    t_out = np.empty((n_perm, n_pts), dtype=np.float64)
    df_out = np.empty((n_perm, n_pts), dtype=np.float64)
    chunk = 128
    for p0 in range(0, n_perm, chunk):
        p1 = min(n_perm, p0 + chunk)
        shuff = combined[perm_indices[p0:p1]]
        g1 = shuff[:, :n_g1, :]
        g2 = shuff[:, n_g1:, :]

        valid1 = ~np.isnan(g1)
        valid2 = ~np.isnan(g2)
        n1 = np.sum(valid1, axis=1)
        n2 = np.sum(valid2, axis=1)
        n1_s = np.maximum(n1, 1)
        n2_s = np.maximum(n2, 1)

        m1 = np.sum(np.where(valid1, g1, 0.0), axis=1) / n1_s
        m2 = np.sum(np.where(valid2, g2, 0.0), axis=1) / n2_s
        d1 = np.where(valid1, g1 - m1[:, None, :], 0.0)
        d2 = np.where(valid2, g2 - m2[:, None, :], 0.0)
        v1 = np.sum(d1 * d1, axis=1) / np.maximum(n1 - 1, 1)
        v2 = np.sum(d2 * d2, axis=1) / np.maximum(n2 - 1, 1)

        se1 = v1 / n1_s
        se2 = v2 / n2_s
        pooled_se = np.sqrt(se1 + se2)
        pooled_se = np.where(pooled_se == 0.0, 1e-10, pooled_se)
        t_val = (m1 - m2) / pooled_se

        num = (se1 + se2) ** 2
        den = (se1 ** 2) / np.maximum(n1 - 1, 1) + (se2 ** 2) / np.maximum(n2 - 1, 1)
        den = np.where(den == 0.0, 1e-10, den)
        df_val = np.maximum(num / den, 1.0)

        mask = (n1 < min_replicates) | (n2 < min_replicates)
        t_val[mask] = np.nan
        df_val[mask] = 1.0
        t_out[p0:p1] = t_val
        df_out[p0:p1] = df_val
    return t_out, df_out


def batch_cpt_anova_stats(
    combined: np.ndarray,
    group_sizes: list[int],
    perm_indices: np.ndarray,
    min_replicates: int,
    use_cuda: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Vectorized batched One-Way ANOVA across all permutations (n_perm, n_points).
    Returns (f_vals, df_within) as float64 NumPy arrays of shape (n_perm, n_points).
    """
    n_perm = perm_indices.shape[0]
    n_pts = combined.shape[1]
    k = len(group_sizes)
    df_between = k - 1

    slices = []
    pos = 0
    for sz in group_sizes:
        slices.append((pos, pos + sz))
        pos += sz

    if use_cuda and is_cuda_enabled():
        try:
            cp = _CP
            comb_d = cp.asarray(combined, dtype=cp.float64)
            f_out = np.empty((n_perm, n_pts), dtype=np.float64)
            dfw_out = np.empty((n_perm, n_pts), dtype=np.float64)

            total_reps = combined.shape[0]
            bytes_per_perm = total_reps * n_pts * 8 * 4
            chunk = max(1, min(n_perm, int((128 * 1024 * 1024) // max(bytes_per_perm, 1))))

            for p0 in range(0, n_perm, chunk):
                p1 = min(n_perm, p0 + chunk)
                B = p1 - p0
                idx_d = cp.asarray(perm_indices[p0:p1])
                shuff = comb_d[idx_d]

                n_g = cp.empty((k, B, n_pts), dtype=cp.float64)
                m_g = cp.empty((k, B, n_pts), dtype=cp.float64)
                v_g = cp.empty((k, B, n_pts), dtype=cp.float64)

                for gi, (s0, s1) in enumerate(slices):
                    g = shuff[:, s0:s1, :]
                    valid = ~cp.isnan(g)
                    ng = cp.sum(valid, axis=1)
                    ng_s = cp.maximum(ng, 1.0)
                    mg = cp.sum(cp.where(valid, g, 0.0), axis=1) / ng_s
                    dg = cp.where(valid, g - mg[:, None, :], 0.0)
                    vg = cp.sum(dg * dg, axis=1) / cp.maximum(ng - 1.0, 1.0)
                    n_g[gi] = ng
                    m_g[gi] = mg
                    v_g[gi] = vg

                total_n = cp.sum(n_g, axis=0)
                total_n_safe = cp.where(total_n == 0.0, 1.0, total_n)
                grand_mean = cp.sum(n_g * m_g, axis=0) / total_n_safe

                ss_between = cp.sum(n_g * ((m_g - grand_mean[None, :, :]) ** 2), axis=0)
                ms_between = ss_between / float(df_between)

                ss_within = cp.sum(cp.maximum(n_g - 1.0, 0.0) * v_g, axis=0)
                df_within = cp.sum(cp.maximum(n_g - 1.0, 0.0), axis=0)
                df_within_safe = cp.maximum(df_within, 1.0)
                ms_within = ss_within / df_within_safe
                ms_within = cp.where(ms_within == 0.0, 1e-10, ms_within)

                f_val = ms_between / ms_within
                insufficient = cp.any(n_g < min_replicates, axis=0)
                f_val = cp.where(insufficient, cp.nan, f_val)

                f_out[p0:p1] = f_val.get()
                dfw_out[p0:p1] = df_within_safe.get()
                del idx_d, shuff, n_g, m_g, v_g, f_val, df_within_safe
            return f_out, dfw_out
        except Exception as exc:
            logger.debug("CUDA batch CPT ANOVA fallback to CPU: %s", exc)

    # Vectorized CPU fallback
    f_out = np.empty((n_perm, n_pts), dtype=np.float64)
    dfw_out = np.empty((n_perm, n_pts), dtype=np.float64)
    chunk = 128
    for p0 in range(0, n_perm, chunk):
        p1 = min(n_perm, p0 + chunk)
        B = p1 - p0
        shuff = combined[perm_indices[p0:p1]]

        n_g = np.empty((k, B, n_pts), dtype=np.float64)
        m_g = np.empty((k, B, n_pts), dtype=np.float64)
        v_g = np.empty((k, B, n_pts), dtype=np.float64)

        for gi, (s0, s1) in enumerate(slices):
            g = shuff[:, s0:s1, :]
            valid = ~np.isnan(g)
            ng = np.sum(valid, axis=1)
            ng_s = np.maximum(ng, 1.0)
            mg = np.sum(np.where(valid, g, 0.0), axis=1) / ng_s
            dg = np.where(valid, g - mg[:, None, :], 0.0)
            vg = np.sum(dg * dg, axis=1) / np.maximum(ng - 1.0, 1.0)
            n_g[gi] = ng
            m_g[gi] = mg
            v_g[gi] = vg

        total_n = np.sum(n_g, axis=0)
        total_n_safe = np.where(total_n == 0.0, 1.0, total_n)
        grand_mean = np.sum(n_g * m_g, axis=0) / total_n_safe

        ss_between = np.sum(n_g * ((m_g - grand_mean[None, :, :]) ** 2), axis=0)
        ms_between = ss_between / float(df_between)

        ss_within = np.sum(np.maximum(n_g - 1.0, 0.0) * v_g, axis=0)
        df_within = np.sum(np.maximum(n_g - 1.0, 0.0), axis=0)
        df_within_safe = np.maximum(df_within, 1.0)
        ms_within = ss_within / df_within_safe
        ms_within = np.where(ms_within == 0.0, 1e-10, ms_within)

        f_val = ms_between / ms_within
        insufficient = np.any(n_g < min_replicates, axis=0)
        f_val[insufficient] = np.nan
        f_out[p0:p1] = f_val
        dfw_out[p0:p1] = df_within_safe
    return f_out, dfw_out
