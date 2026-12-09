import os
import glob
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import logging
import pandas as pd
import numpy as np
from scipy.signal import iirnotch, butter, filtfilt, sosfiltfilt, welch, coherence, decimate, periodogram
from scipy.fft import rfft
from scipy.optimize import curve_fit
from scipy import stats as scipy_stats
import antropy as ant
import nolds

import cuda_backend

# Configura o logger para salvar em arquivo
log_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
if not logger.handlers:
    logger.setLevel(logging.INFO)
    log_file_path = Path(__file__).parent / "lacevapp.log"
    file_handler = logging.FileHandler(log_file_path)
    file_handler.setFormatter(log_formatter)
    logger.addHandler(file_handler)

# --- Protocolo Espectral do Eletroma Vegetal LACEV v1.0 (Hz) ---
PLANT_BANDS = {
    'P0': (6.0e-5, 0.0012),  # Macro ultra-low (14 min - 4.6 h)
    'P1': (0.0012, 0.008),   # UltraSlow (2.1 - 14 min, slow hydraulic / VP drift)
    'P2': (0.008,  0.040),   # Slow_VP (25 s - 2.1 min, systemic VP core / early drought)
    'P3': (0.040,  0.150),   # Meso_AP (6.7 - 25 s, AP core / primary energy peak)
    'P4': (0.150,  0.800),   # Fast_Bio (1.25 - 6.7 s, fast bioelectric / knee transition)
    'P5': (0.800,  3.500),   # HighFreq (0.29 - 1.25 s, upper biological margin < 4.9 Hz alias)
}
PLANT_BAND_NAMES = tuple(PLANT_BANDS.keys())
APERIODIC_COLS = ('ap_offset', 'ap_beta_fixed', 'ap_beta_knee', 'ap_knee_hz', 'ap_tau_s')


# --- Funcoes de Processamento de Sinal ---

def apply_filters(signal, fs, notch_freq, lowcut=0.005, highcut=32, order=4):
    """Aplica filtros Notch e Butterworth a um sinal (Dinamico para Baixas Frequencias)."""
    try:
        nyquist = 0.5 * fs
        if notch_freq < nyquist:
            b, a = iirnotch(notch_freq, 30, fs)
            signal_notched = filtfilt(b, a, signal)
        else:
            signal_notched = np.asarray(signal, dtype=np.float64)

        safe_highcut = min(highcut, nyquist - 0.1)
        low = lowcut / nyquist
        high = safe_highcut / nyquist

        if low >= high or low <= 0.0:
            logger.warning("Frequencia de corte incompativel com Nyquist. Pulando Butterworth.")
            return signal_notched

        sos = butter(order, [low, high], btype='band', output='sos')
        signal_filtered = sosfiltfilt(sos, signal_notched)
        if not np.all(np.isfinite(signal_filtered)) or np.nanmax(np.abs(signal_filtered)) > 1e9:
            logger.warning("Instabilidade numerica detectada no Butterworth; retornando sinal apenas com Notch.")
            return signal_notched
        return signal_filtered
    except Exception as e:
        logger.error(f"Erro ao aplicar filtros: {e}")
        return signal


def _clean_for_spectral(x, spike_abs_v_thresh=5.0, spike_mad_mult=15.0):
    """Limpa NaNs/Infs e picos extremos de pacote serial sem distorcer baixas frequencias."""
    arr = np.asarray(x, dtype=np.float64).ravel()
    if arr.size < 8:
        return arr
    nan_mask = ~np.isfinite(arr)
    if np.all(nan_mask):
        return np.zeros_like(arr)
    valid = arr[~nan_mask]
    med = float(np.median(valid))
    mad = float(np.median(np.abs(valid - med))) + 1e-9
    spike_mask = (~nan_mask) & (np.abs(arr) > spike_abs_v_thresh) & (np.abs(arr - med) > spike_mad_mult * mad)
    bad = nan_mask | spike_mask
    if np.any(bad) and not np.all(bad):
        out = arr.copy()
        idx = np.arange(out.size)
        out[bad] = np.interp(idx[bad], idx[~bad], out[~bad])
        return out
    return arr.copy()


def _decimate_anti_aliased(x, fs, target_fs):
    """Decimacao IIR zero-phase em estagios evitando aliasing nas bandas vegetais P0-P5."""
    if fs <= 0.0 or target_fs <= 0.0:
        return x, fs
    q = int(round(fs / target_fs))
    if q <= 1 or len(x) < 32:
        return x, fs
    y = np.asarray(x, dtype=np.float64)
    fs_cur = float(fs)
    try:
        while q > 10 and len(y) > 64:
            y = decimate(y, 5, ftype="iir", zero_phase=True)
            fs_cur /= 5.0
            q = int(round(fs_cur / target_fs))
        if q > 1 and len(y) > max(24, 3 * q):
            y = decimate(y, q, ftype="iir", zero_phase=True)
            fs_cur /= float(q)
    except Exception as e:
        logger.debug(f"Decimacao anti-aliasing fallback sem decimar: {e}")
    return y, fs_cur


def _slice_centered_windows(arr, fs_arr, centers_s, seg_len):
    """Extrai segmentos centrados de tamanho fixo seg_len para cada janela."""
    n_total = len(arr)
    seg_len = max(8, min(int(seg_len), n_total))
    num_w = len(centers_s)
    out = np.empty((num_w, seg_len), dtype=np.float64)
    half = seg_len // 2
    max_start = n_total - seg_len
    for idx in range(num_w):
        c_idx = int(round(centers_s[idx] * fs_arr))
        s0 = c_idx - half
        if s0 < 0:
            s0 = 0
        elif s0 > max_start:
            s0 = max_start
        out[idx] = arr[s0:s0 + seg_len]
    return out


def _integrate_band_2d(freqs, psd_2d, f_low, f_high):
    """Integra PSD (num_windows, n_freqs) no intervalo [f_low, f_high] via regra do trapezio."""
    mask = (freqs >= f_low) & (freqs <= f_high)
    cnt = int(np.sum(mask))
    if cnt >= 2:
        vals = np.trapezoid(psd_2d[:, mask], freqs[mask], axis=1)
        return np.maximum(vals, 0.0)
    elif cnt == 1:
        vals = psd_2d[:, mask][:, 0] * (f_high - f_low)
        return np.maximum(vals, 0.0)
    return np.zeros(psd_2d.shape[0], dtype=np.float64)


def _interp_log_psd_1d(freqs, psd, target_freqs):
    valid = (freqs > 0) & (psd > 0) & np.isfinite(psd)
    if int(np.sum(valid)) < 4:
        return np.full(target_freqs.shape, np.nan, dtype=np.float64)
    out = np.interp(
        np.log10(target_freqs),
        np.log10(freqs[valid]),
        np.log10(psd[valid]),
        left=np.nan,
        right=np.nan,
    )
    return 10.0 ** out


def fit_aperiodic_knee_1d(freqs, psd):
    """
    Ajusta modelo aperiodico 1/f^beta fixo e com joelho Lorentziano no espaco log-log
    (Protocolo Espectral LACEV v1.0):
      Fixed: L_fixed(f) = offset - beta * log10(f)
      Knee:  L_knee(f)  = offset - log10(k + f^chi), f_knee = k^(1/chi), tau = 1/(2*pi*f_knee)
    """
    valid = (freqs > 0) & (psd > 0) & np.isfinite(psd)
    if int(np.sum(valid)) < 10:
        return {c: np.nan for c in APERIODIC_COLS}

    f_v = freqs[valid]
    lp = np.log10(psd[valid])
    lf = np.log10(f_v)

    slope, intercept, _, _, _ = scipy_stats.linregress(lf, lp)
    beta_fixed = float(-slope)

    def _knee_fn(f, off, k, chi):
        return off - np.log10(np.maximum(k, 1e-12) + np.power(f, chi))

    beta_knee = np.nan
    knee_hz = np.nan
    tau_s = np.nan
    try:
        popt, _ = curve_fit(
            _knee_fn, f_v, lp,
            p0=[float(intercept), 1e-3, max(0.3, min(3.0, beta_fixed))],
            bounds=([-25.0, 1e-12, 0.05], [25.0, 20.0, 4.5]),
            maxfev=1500,
        )
        beta_knee = float(popt[2])
        knee_hz = float(popt[1] ** (1.0 / popt[2]))
        tau_s = float(1.0 / (2.0 * np.pi * knee_hz)) if knee_hz > 1e-12 else np.nan
    except Exception:
        pass

    return {
        'ap_offset': float(intercept),
        'ap_beta_fixed': beta_fixed,
        'ap_beta_knee': beta_knee,
        'ap_knee_hz': knee_hz,
        'ap_tau_s': tau_s,
    }


def compute_file_plant_bandpowers(raw_signal, fs, notch_freq, num_windows, window_samples, use_cuda=True):
    """
    Calcula as bandas espectrais canonicas do Eletroma Vegetal LACEV v1.0 (P0-P5)
    e os descritores aperiodicos (1/f^beta + joelho Lorentziano: offset, beta, f_knee, tau)
    para todas as janelas de uma gravacao usando PSD Welch multiescala anti-aliased
    acelerado por CUDA (com fallback CPU vetorizado).
    """
    result = {f"Bandpower_{b}": np.full(num_windows, np.nan, dtype=np.float64) for b in PLANT_BAND_NAMES}
    for ac in APERIODIC_COLS:
        result[ac] = np.full(num_windows, np.nan, dtype=np.float64)

    if num_windows <= 0 or len(raw_signal) < 16 or fs <= 0.0:
        return result

    try:
        x_clean = _clean_for_spectral(raw_signal)
        nyquist = 0.5 * fs
        if notch_freq < nyquist and len(x_clean) > 24:
            try:
                b_n, a_n = iirnotch(notch_freq, 30, fs)
                x_notched = filtfilt(b_n, a_n, x_clean)
            except Exception:
                x_notched = x_clean
        else:
            x_notched = x_clean

        total_dur_s = len(x_notched) / float(fs)
        win_dur_s = window_samples / float(fs)
        centers_s = (np.arange(num_windows, dtype=np.float64) + 0.5) * win_dur_s

        # 1) Decimacao anti-aliasing para ~10 Hz (suprime aliasing > 5 Hz de rede)
        x_meso, fs_meso = _decimate_anti_aliased(x_notched, fs, target_fs=10.0)

        # Estagio Micro (P4: 0.150-0.800 Hz, P5: 0.800-3.500 Hz)
        micro_seg_len = max(16, min(len(x_meso), int(round(win_dur_s * fs_meso))))
        micro_segs = _slice_centered_windows(x_meso, fs_meso, centers_s, micro_seg_len)
        nperseg_micro = min(micro_seg_len, max(16, int(round(60.0 * fs_meso))))
        noverlap_micro = nperseg_micro // 2
        nfft_micro = max(nperseg_micro, int(round(fs_meso / 0.01)))
        f_micro, p_micro = cuda_backend.batch_welch_psd(
            micro_segs, fs=fs_meso, nperseg=nperseg_micro,
            noverlap=noverlap_micro, nfft=nfft_micro, use_cuda=use_cuda
        )
        result["Bandpower_P4"] = _integrate_band_2d(f_micro, p_micro, *PLANT_BANDS["P4"])
        result["Bandpower_P5"] = _integrate_band_2d(f_micro, p_micro, *PLANT_BANDS["P5"])
        del micro_segs

        # Estagio Meso (P1: 0.0012-0.008 Hz, P2: 0.008-0.040 Hz, P3: 0.040-0.150 Hz)
        meso_ctx_s = min(total_dur_s, max(win_dur_s, 900.0))
        meso_seg_len = max(16, min(len(x_meso), int(round(meso_ctx_s * fs_meso))))
        meso_segs = _slice_centered_windows(x_meso, fs_meso, centers_s, meso_seg_len)
        if meso_ctx_s <= 900.0:
            nperseg_meso = meso_seg_len
            noverlap_meso = 0
        else:
            seg_s = min(1800.0, max(600.0, meso_ctx_s / 4.0))
            nperseg_meso = min(meso_seg_len, max(16, int(round(seg_s * fs_meso))))
            noverlap_meso = nperseg_meso // 2
        nfft_meso = max(nperseg_meso, int(round(fs_meso / 0.0004)))
        f_meso, p_meso = cuda_backend.batch_welch_psd(
            meso_segs, fs=fs_meso, nperseg=nperseg_meso,
            noverlap=noverlap_meso, nfft=nfft_meso, use_cuda=use_cuda
        )
        result["Bandpower_P1"] = _integrate_band_2d(f_meso, p_meso, *PLANT_BANDS["P1"])
        result["Bandpower_P2"] = _integrate_band_2d(f_meso, p_meso, *PLANT_BANDS["P2"])
        result["Bandpower_P3"] = _integrate_band_2d(f_meso, p_meso, *PLANT_BANDS["P3"])
        del meso_segs

        # Descritores aperiodicos 1/f^beta + joelho Lorentziano na grade log [0.0012, 3.500 Hz]
        freqs_bio = np.logspace(np.log10(0.0012), np.log10(3.500), 90)
        lo_mask = freqs_bio <= 0.12
        for w_idx in range(num_windows):
            p_lo = _interp_log_psd_1d(f_meso, p_meso[w_idx], freqs_bio)
            p_hi = _interp_log_psd_1d(f_micro, p_micro[w_idx], freqs_bio)
            psd_bio = np.where(lo_mask, p_lo, p_hi)
            ap = fit_aperiodic_knee_1d(freqs_bio, psd_bio)
            for ac in APERIODIC_COLS:
                result[ac][w_idx] = ap[ac]

        del p_micro, p_meso

        # Estagio Macro (P0: 6.0e-5 - 0.0012 Hz, 14 min - 4.6 h)
        if len(x_meso) >= 128 and fs_meso > 0.4:
            x_mac, fs_mac = _decimate_anti_aliased(x_meso, fs_meso, target_fs=0.2)
        else:
            x_mac, fs_mac = x_meso, fs_meso

        macro_ctx_s = min(total_dur_s, 21600.0)
        macro_seg_len = max(16, min(len(x_mac), int(round(macro_ctx_s * fs_mac))))
        macro_segs = _slice_centered_windows(x_mac, fs_mac, centers_s, macro_seg_len)
        nperseg_mac = macro_seg_len
        noverlap_mac = 0
        nfft_mac = min(max(nperseg_mac, int(round(fs_mac / 2.0e-5))), 65536)
        f_mac, p_mac = cuda_backend.batch_welch_psd(
            macro_segs, fs=fs_mac, nperseg=nperseg_mac,
            noverlap=noverlap_mac, nfft=nfft_mac, use_cuda=use_cuda
        )
        result["Bandpower_P0"] = _integrate_band_2d(f_mac, p_mac, *PLANT_BANDS["P0"])
        del macro_segs, p_mac

    except Exception as e:
        logger.error(f"Erro no calculo multiescala de Bandpower P0-P5 / Aperiodico: {e}")
    return result


def compute_window_plant_bandpowers(window, fs, use_cuda=True):
    """Calculo standalone de P0-P5 + aperiodicos para uma unica janela."""
    w = np.asarray(window, dtype=np.float64).ravel()
    out = compute_file_plant_bandpowers(w, fs, notch_freq=1e9, num_windows=1, window_samples=len(w), use_cuda=use_cuda)
    return {k: float(v[0]) for k, v in out.items()}


def estimate_delay_embedding(x, max_lag=100):
    """Calcula o atraso de tempo (tau) usando o primeiro decaimento da ACF a 1/e (FFT O(N log N))."""
    return cuda_backend.fast_estimate_delay_embedding(np.asarray(x, dtype=np.float64), max_lag=max_lag)


def estimate_embedding_dimension(x, tau, max_m=5, r_tol=15.0, a_tol=2.0):
    """Determina a dimensao de imersao (m) usando False Nearest Neighbors (FNN) vetorizado."""
    return cuda_backend.fast_estimate_embedding_dimension(
        np.asarray(x, dtype=np.float64), tau=tau, max_m=max_m, r_tol=r_tol, a_tol=a_tol
    )


def multitaper_psd(x, fs, NW=4, K=None):
    """Calcula a Densidade Espectral de Potencia (PSD) via Multitaper (DPSS com cache LRU)."""
    N = len(x)
    if N < 8:
        return periodogram(x, fs)

    if K is None:
        K = int(2 * NW) - 1
    K = max(1, int(K))

    try:
        tapers, energies = cuda_backend.get_cached_dpss(N, float(NW), K)
        n_fft = max(256, 2 ** (int(np.ceil(np.log2(N))) + 1))
        half_fft = n_fft // 2

        tapered = np.asarray(x, dtype=np.float64)[None, :] * tapers
        yf = rfft(tapered, n=n_fft, axis=1)[:, :half_fft]
        psd_k = (yf.real ** 2 + yf.imag ** 2) / ((fs * energies)[:, None])
        psd = np.mean(psd_k, axis=0)
        freqs = np.fft.fftfreq(n_fft, 1.0 / fs)[:half_fft]
        return freqs, psd
    except Exception:
        return welch(x, fs=fs, nperseg=min(N, 256))


def calculate_features(window, fs, gui_log, use_cuda=True, precomputed_spectral=None):
    """Calcula o vetor completo de features (temporais, caos, MSE, atrator, espectrais P0-P5 e 1/f)."""
    features = {}
    win_arr = np.ascontiguousarray(window, dtype=np.float64)

    # 1. Estatisticas Basicas (Bruto)
    if precomputed_spectral is not None:
        features['Raw_mean'] = precomputed_spectral['Raw_mean']
        features['Raw_min'] = precomputed_spectral['Raw_min']
        features['Raw_max'] = precomputed_spectral['Raw_max']
        features['Raw_var'] = precomputed_spectral['Raw_var']
    else:
        try:
            features['Raw_mean'] = float(np.mean(win_arr))
            features['Raw_min'] = float(np.min(win_arr))
            features['Raw_max'] = float(np.max(win_arr))
            features['Raw_var'] = float(np.var(win_arr))
        except Exception as e:
            logger.error(f"Erro no calculo de Raw Stats: {e}")
            features['Raw_mean'] = features['Raw_min'] = features['Raw_max'] = features['Raw_var'] = np.nan

    # --- Calculo Dinamico de Hiperparametros Nao-Lineares ---
    try:
        tau = estimate_delay_embedding(win_arr)
        m = estimate_embedding_dimension(win_arr, tau)
    except Exception as e:
        logger.error(f"Erro na estimativa de tau/m: {e}")
        tau, m = 1, 3

    # 2. Entropias: ApEn, SampleEntropy e Multiscale Sample Entropy (MSE)
    try:
        apen_val, sampen_val = cuda_backend.fast_apen_sampen(win_arr, order=m, use_cuda=use_cuda)
        features['ApEn'] = np.nan if (np.isnan(apen_val) or np.isinf(apen_val)) else float(apen_val)
        features['SampleEntropy'] = np.nan if (np.isnan(sampen_val) or np.isinf(sampen_val)) else float(sampen_val)
    except Exception as e:
        logger.error(f"Erro no calculo acelerado de ApEn/SampEn (fallback antropy): {e}")
        try:
            apen_val = ant.app_entropy(win_arr, order=m, metric='chebyshev')
            features['ApEn'] = np.nan if (np.isnan(apen_val) or np.isinf(apen_val)) else float(apen_val)
        except Exception:
            features['ApEn'] = np.nan
        try:
            sampen_val = ant.sample_entropy(win_arr, order=m, metric='chebyshev')
            features['SampleEntropy'] = np.nan if (np.isnan(sampen_val) or np.isinf(sampen_val)) else float(sampen_val)
        except Exception:
            features['SampleEntropy'] = np.nan

    try:
        mse_mean, mse_slope = cuda_backend.fast_multiscale_entropy(win_arr, order=2)
        features['MSE_mean'] = mse_mean
        features['MSE_slope'] = mse_slope
    except Exception as e:
        logger.error(f"Erro no calculo de MSE: {e}")
        features['MSE_mean'] = features['MSE_slope'] = np.nan

    # 2b. Metricas de Contracao Atratora no Espaco de Fase (m, tau)
    try:
        att_rad, att_vol = cuda_backend.fast_attractor_metrics(win_arr, emb_dim=m, lag=tau)
        features['Attractor_Radius'] = att_rad
        features['Attractor_Volume_log'] = att_vol
    except Exception as e:
        logger.error(f"Erro no calculo de Attractor metrics: {e}")
        features['Attractor_Radius'] = features['Attractor_Volume_log'] = np.nan

    # 3. DFA com escalas de ajuste dinamicamente limitadas a [4, N/4]
    try:
        N = len(win_arr)
        min_n = 4
        max_n = max(5, N // 4)
        nvals = nolds.logarithmic_n(min_n, max_n, 1.2)
        features['DFA'] = cuda_backend.fast_dfa(win_arr, nvals=nvals, use_cuda=use_cuda)
    except Exception as e:
        logger.error(f"Erro no calculo de DFA: {e}")
        features['DFA'] = np.nan

    # 4. Lyapunov (Rosenstein & Eckmann acelerados por CUDA / Numba)
    try:
        features['Lyap_r'] = cuda_backend.fast_lyap_r(win_arr, emb_dim=m, lag=tau, use_cuda=use_cuda)
        features['Lyap_e'] = cuda_backend.fast_lyap_e(win_arr, emb_dim=m, matrix_dim=m, use_cuda=use_cuda)
    except Exception as e:
        logger.error(f"Erro no calculo acelerado de Lyapunov (fallback nolds): {e}")
        try:
            features['Lyap_r'] = float(nolds.lyap_r(win_arr, emb_dim=m, lag=tau, fit='poly'))
            lyap_e_vals = nolds.lyap_e(win_arr, emb_dim=m, matrix_dim=m)
            positive_lyap_e = lyap_e_vals[lyap_e_vals > 0]
            features['Lyap_e'] = float(np.mean(positive_lyap_e)) if len(positive_lyap_e) > 0 else 0.0
        except Exception as e2:
            logger.error(f"Erro no calculo de Lyapunov: {e2}")
            features['Lyap_r'] = features['Lyap_e'] = np.nan

    # 5. FFT amplitude spectrum + 6. Multitaper PSD + Bandpowers P0-P5 + Aperiodic 1/f
    if precomputed_spectral is not None:
        features['FFT_mean'] = precomputed_spectral['FFT_mean']
        features['FFT_min'] = precomputed_spectral['FFT_min']
        features['FFT_max'] = precomputed_spectral['FFT_max']
        features['FFT_var'] = precomputed_spectral['FFT_var']
        features['PSD_mean'] = precomputed_spectral['PSD_mean']
        features['PSD_min'] = precomputed_spectral['PSD_min']
        features['PSD_max'] = precomputed_spectral['PSD_max']
        features['PSD_var'] = precomputed_spectral['PSD_var']
        for bname in PLANT_BAND_NAMES:
            features[f'Bandpower_{bname}'] = precomputed_spectral[f'Bandpower_{bname}']
        for ac in APERIODIC_COLS:
            features[ac] = precomputed_spectral.get(ac, np.nan)
    else:
        try:
            n = len(win_arr)
            yf = rfft(win_arr)[:n // 2]
            fft_amp = (2.0 / n) * np.abs(yf)
            features['FFT_mean'] = float(np.mean(fft_amp))
            features['FFT_min'] = float(np.min(fft_amp))
            features['FFT_max'] = float(np.max(fft_amp))
            features['FFT_var'] = float(np.var(fft_amp))
        except Exception as e:
            logger.error(f"Erro no calculo de FFT: {e}")
            features['FFT_mean'] = features['FFT_min'] = features['FFT_max'] = features['FFT_var'] = np.nan

        try:
            _, psd = multitaper_psd(win_arr, fs)
            features['PSD_mean'] = float(np.mean(psd))
            features['PSD_min'] = float(np.min(psd))
            features['PSD_max'] = float(np.max(psd))
            features['PSD_var'] = float(np.var(psd))

            bp = compute_window_plant_bandpowers(win_arr, fs, use_cuda=use_cuda)
            features.update(bp)
        except Exception as e:
            logger.error(f"Erro no calculo de PSD/Bandpower P0-P5: {e}")
            features['PSD_mean'] = features['PSD_min'] = features['PSD_max'] = features['PSD_var'] = np.nan
            for bname in PLANT_BAND_NAMES:
                features[f'Bandpower_{bname}'] = np.nan
            for ac in APERIODIC_COLS:
                features[ac] = np.nan

    return features


# --- Classe Principal de Logica ---
class SignalProcessor:
    def __init__(
        self,
        base_path,
        total_time_minutes,
        window_minutes,
        baseline_minutes,
        notch_freq,
        topology,
        gui_log_callback,
        stop_event=None,
        use_cuda=True,
        auto_detect_fs=True,
    ):
        self.base_path = Path(base_path)
        self.total_time_minutes = total_time_minutes
        self.window_minutes = window_minutes
        self.baseline_minutes = baseline_minutes
        self.notch_freq = notch_freq
        self.topology = topology
        self.gui_log = gui_log_callback
        self.stop_event = stop_event
        self.use_cuda = bool(use_cuda)
        self.auto_detect_fs = bool(auto_detect_fs)
        self.paths = {
            "raw": self.base_path / "raw",
            "filtered": self.base_path / "filtered",
            "features": self.base_path / "features",
            "graphics": self.base_path / "graphics"
        }
        self._file_fs_map: dict[str, float] = {}

    def _log(self, message):
        self.gui_log(message)
        logger.info(message)

    def setup_directories(self):
        self._log("Setting up directories...")
        if not self.paths["raw"].is_dir():
            raise FileNotFoundError(f"Error: 'raw' subfolder not found in {self.base_path}")
        for path in self.paths.values():
            path.mkdir(exist_ok=True)
        self.classes = [d.name for d in self.paths["raw"].iterdir() if d.is_dir()]
        if not self.classes:
            raise ValueError("Error: No class subfolders found inside 'raw' directory.")
        self._log(f"Classes found: {', '.join(self.classes)}")
        for class_name in self.classes:
            (self.paths["filtered"] / class_name).mkdir(exist_ok=True)
            (self.paths["features"] / class_name).mkdir(exist_ok=True)
        return True

    def _read_signal_file(self, file_path):
        try:
            return pd.read_csv(file_path, header=0, engine='c', low_memory=False)
        except Exception:
            return pd.read_csv(file_path, header=0, engine='python')

    def _detect_fs_from_metadata_or_timestamps(self, class_name, file_path, df_raw, total_points):
        """
        Determina a taxa de amostragem (Hz) priorizando:
          1. Arquivo *_metadata.json gerado pelo Lacev-App-Cap (detected_fs_hz)
          2. Diferenca mediana dos timestamps validos da primeira coluna do CSV
          3. Fallback manual: total_points / (total_time_minutes * 60)
        """
        fallback_fs = total_points / (self.total_time_minutes * 60.0)
        if not self.auto_detect_fs:
            return fallback_fs, "manual"

        # 1. Tenta metadata JSON irmao (metadata/<class>/*_metadata.json)
        meta_dir = self.base_path / "metadata" / class_name
        if meta_dir.is_dir():
            stem = Path(file_path).stem
            for mf in sorted(meta_dir.glob("*_metadata.json")):
                run_prefix = mf.stem.replace("_metadata", "")
                if stem.startswith(run_prefix):
                    try:
                        mdata = json.loads(mf.read_text(encoding="utf-8"))
                        fs_m = float(mdata.get("detected_fs_hz", 0.0))
                        if 0.5 <= fs_m <= 10000.0:
                            return fs_m, f"metadata({mf.name})"
                    except Exception:
                        pass

        # 2. Tenta coluna de timestamp do CSV
        if len(df_raw.columns) >= 2:
            ts_raw = df_raw.iloc[:, 0].dropna()
            if len(ts_raw) >= 20:
                try:
                    num_ts = pd.to_numeric(ts_raw, errors='coerce').dropna().to_numpy(dtype=np.float64)
                    if num_ts.size >= 20:
                        # Se estiver em milissegundos (Unix ms > 1e11), converte para segundos
                        if float(num_ts[0]) > 1e11:
                            num_ts = num_ts / 1000.0
                        diffs = np.diff(num_ts)
                        pos_diffs = diffs[(diffs > 1e-5) & (diffs < 10.0)]
                        if pos_diffs.size >= 15:
                            med_dt = float(np.median(pos_diffs))
                            fs_est = 1.0 / med_dt
                            if 0.5 <= fs_est <= 10000.0:
                                return fs_est, "csv_timestamps"
                except Exception:
                    pass

        return fallback_fs, "manual_fallback"

    def run_tdsf_extraction(self, progress_callback, status_callback=None):
        try:
            if not self.setup_directories():
                return

            hw = cuda_backend.get_backend_info()
            active_cuda = self.use_cuda and hw["cuda_enabled"]
            n_workers = max(1, min(os.cpu_count() or 1, 12))
            if active_cuda:
                self._log(
                    f"Backend ativo: CUDA ({hw['device_name']}, {hw['vram_mb']} MB VRAM) "
                    f"+ {n_workers} threads CPU | Protocolo LACEV v1.0 (P0-P5 + 1/f + Delta-dB + MSE + Atrator)"
                )
            else:
                self._log(
                    f"Backend ativo: CPU Multi-Core ({n_workers} threads, Numba JIT) "
                    f"| Protocolo LACEV v1.0 (P0-P5 + 1/f + Delta-dB + MSE + Atrator)"
                )

            all_files = []
            for class_name in self.classes:
                files_csv = glob.glob(str(self.paths["raw"] / class_name / "*.csv"))
                files_txt = glob.glob(str(self.paths["raw"] / class_name / "*.txt"))
                all_files.extend([(class_name, f) for f in sorted(files_csv + files_txt)])

            total_files = len(all_files)
            if total_files == 0:
                self._log("Warning: No .csv or .txt files found.")
                return

            for i, (class_name, file_path) in enumerate(all_files):
                if self.stop_event and self.stop_event.is_set():
                    break

                filename = Path(file_path).name
                self._log(f"Processing ({i+1}/{total_files}): {filename} in class {class_name}")
                if status_callback:
                    status_callback(f"Arquivo {i+1}/{total_files}: {filename} (carregando...)")

                try:
                    df_raw = self._read_signal_file(file_path)
                except Exception as e:
                    self._log(f"Warning: Could not read {filename}. Skipping. Error: {e}")
                    continue

                # --- DETECCAO DE TIMESTAMP OTIMIZADA PARA UNIX EPOCH ---
                start_timestamp = None
                if len(df_raw.columns) >= 2:
                    time_col = df_raw.columns[0]
                    if not df_raw[time_col].dropna().empty:
                        first_valid = df_raw[time_col].dropna().iloc[0]
                        try:
                            if isinstance(first_valid, str):
                                parsed_time = pd.to_datetime(first_valid)
                            else:
                                unit = 'ms' if first_valid > 1e11 else 's'
                                parsed_time = pd.to_datetime(first_valid, unit=unit)

                            if pd.notnull(parsed_time):
                                start_timestamp = parsed_time
                        except Exception:
                            pass
                # ---------------------------------------------------------

                signal_column_name = df_raw.columns[1] if len(df_raw.columns) >= 2 else df_raw.columns[0]
                signal_series = pd.to_numeric(df_raw[signal_column_name], errors='coerce')
                raw_signal = signal_series.dropna().to_numpy(dtype=np.float64)

                total_points = len(raw_signal)
                if total_points == 0:
                    continue

                file_fs, fs_src = self._detect_fs_from_metadata_or_timestamps(class_name, file_path, df_raw, total_points)
                self._file_fs_map[f"{class_name}/{filename}"] = file_fs
                file_window_samples = int(self.window_minutes * 60.0 * file_fs)
                self._log(f"  - fs={file_fs:.3f} Hz ({fs_src}) | pts={total_points} | win={file_window_samples} pts")

                if file_window_samples < 100 or total_points < file_window_samples:
                    self._log("  - ERRO: Janela inviavel para TDAF. Minimo 100 pts. Pulando arquivo.")
                    continue

                if status_callback:
                    status_callback(f"Arquivo {i+1}/{total_files}: {filename} (filtragem, P0-P5 e 1/f...)")

                filtered_signal = apply_filters(raw_signal, file_fs, self.notch_freq)
                df_filtered = pd.DataFrame({signal_column_name: filtered_signal})

                num_windows = len(filtered_signal) // file_window_samples
                if num_windows <= 0:
                    continue

                trimmed = np.ascontiguousarray(
                    filtered_signal[:num_windows * file_window_samples], dtype=np.float64
                )
                windows_2d = trimmed.reshape(num_windows, file_window_samples)

                spectral_batch = cuda_backend.batch_raw_fft_multitaper_stats(
                    windows_2d, file_fs, use_cuda=active_cuda
                )
                bandpower_batch = compute_file_plant_bandpowers(
                    raw_signal, file_fs, self.notch_freq,
                    num_windows=num_windows,
                    window_samples=file_window_samples,
                    use_cuda=active_cuda,
                )

                if self.stop_event and self.stop_event.is_set():
                    break

                features_list = [None] * num_windows

                def _process_window(w_idx):
                    if self.stop_event and self.stop_event.is_set():
                        return w_idx, None
                    pre = {
                        'Raw_mean': float(spectral_batch['Raw_mean'][w_idx]),
                        'Raw_min': float(spectral_batch['Raw_min'][w_idx]),
                        'Raw_max': float(spectral_batch['Raw_max'][w_idx]),
                        'Raw_var': float(spectral_batch['Raw_var'][w_idx]),
                        'FFT_mean': float(spectral_batch['FFT_mean'][w_idx]),
                        'FFT_min': float(spectral_batch['FFT_min'][w_idx]),
                        'FFT_max': float(spectral_batch['FFT_max'][w_idx]),
                        'FFT_var': float(spectral_batch['FFT_var'][w_idx]),
                        'PSD_mean': float(spectral_batch['PSD_mean'][w_idx]),
                        'PSD_min': float(spectral_batch['PSD_min'][w_idx]),
                        'PSD_max': float(spectral_batch['PSD_max'][w_idx]),
                        'PSD_var': float(spectral_batch['PSD_var'][w_idx]),
                    }
                    for bname in PLANT_BAND_NAMES:
                        pre[f'Bandpower_{bname}'] = float(bandpower_batch[f'Bandpower_{bname}'][w_idx])
                    for ac in APERIODIC_COLS:
                        pre[ac] = float(bandpower_batch[ac][w_idx])

                    feats = calculate_features(
                        windows_2d[w_idx], file_fs, self._log,
                        use_cuda=active_cuda, precomputed_spectral=pre
                    )
                    feats['minute'] = (w_idx + 1) * self.window_minutes
                    if start_timestamp is not None:
                        window_time = start_timestamp + pd.Timedelta(minutes=(w_idx + 1) * self.window_minutes)
                        feats['timestamp'] = window_time.strftime('%Y-%m-%d %H:%M:%S')
                    return w_idx, feats

                completed_windows = 0
                update_step = max(1, num_windows // 50)

                if num_windows == 1 or n_workers == 1:
                    for w in range(num_windows):
                        if self.stop_event and self.stop_event.is_set():
                            break
                        w_idx, feats = _process_window(w)
                        features_list[w_idx] = feats
                        completed_windows += 1
                        if completed_windows % update_step == 0 or completed_windows == num_windows:
                            overall_pct = ((i + completed_windows / num_windows) / total_files) * 100.0
                            progress_callback(overall_pct)
                            if status_callback:
                                status_callback(
                                    f"Arquivo {i+1}/{total_files}: {filename} "
                                    f"- Janela {completed_windows}/{num_windows} ({overall_pct:.1f}%)"
                                )
                else:
                    with ThreadPoolExecutor(max_workers=n_workers) as executor:
                        futures = [executor.submit(_process_window, w) for w in range(num_windows)]
                        for fut in as_completed(futures):
                            if self.stop_event and self.stop_event.is_set():
                                for f_cancel in futures:
                                    f_cancel.cancel()
                                break
                            w_idx, feats = fut.result()
                            features_list[w_idx] = feats
                            completed_windows += 1
                            if completed_windows % update_step == 0 or completed_windows == num_windows:
                                overall_pct = ((i + completed_windows / num_windows) / total_files) * 100.0
                                progress_callback(overall_pct)
                                if status_callback:
                                    status_callback(
                                        f"Arquivo {i+1}/{total_files}: {filename} "
                                        f"- Janela {completed_windows}/{num_windows} ({overall_pct:.1f}%)"
                                    )

                if self.stop_event and self.stop_event.is_set():
                    break

                features_list = [f for f in features_list if f is not None]

                if not df_filtered.empty:
                    df_filtered.to_csv(self.paths["filtered"] / class_name / f"filtered_{filename}", index=False)

                # --- NORMALIZACAO INTRA-PLANTA: DELTA-dB (P0-P5) + Z-SCORE (BASELINE) ---
                if features_list:
                    df_features = pd.DataFrame(features_list)
                    baseline_data = df_features[df_features['minute'] <= self.baseline_minutes]

                    if not baseline_data.empty:
                        # 1) Delta-dB intra-planta para Bandpower P0-P5 (elimina variancia de impedancia 10-100x)
                        for bname in PLANT_BAND_NAMES:
                            bcol = f"Bandpower_{bname}"
                            if bcol in df_features.columns:
                                b_vals = np.maximum(pd.to_numeric(df_features[bcol], errors='coerce').to_numpy(dtype=np.float64), 1e-30)
                                log_p = np.log10(b_vals)
                                base_vals = np.maximum(pd.to_numeric(baseline_data[bcol], errors='coerce').to_numpy(dtype=np.float64), 1e-30)
                                base_log_mean = float(np.nanmean(np.log10(base_vals)))
                                if np.isfinite(base_log_mean):
                                    df_features[f"{bcol}_dB"] = 10.0 * (log_p - base_log_mean)
                                else:
                                    df_features[f"{bcol}_dB"] = 0.0

                        # 2) Z-Score escalar global baseado estritamente no periodo da baseline
                        base_num_cols = [
                            c for c in df_features.select_dtypes(include=[np.number]).columns
                            if c != 'minute' and not c.endswith('_dB')
                        ]
                        epsilon = 1e-8
                        for col in base_num_cols:
                            mu = baseline_data[col].mean()
                            sigma = baseline_data[col].std(ddof=1)
                            if pd.isna(mu):
                                mu = 0.0
                            if pd.isna(sigma) or sigma == 0:
                                sigma = 0.0
                            col_data = df_features[col].replace([np.inf, -np.inf], np.nan).fillna(0.0)
                            df_features[f"{col}_Z"] = (col_data - mu) / (sigma + epsilon)
                            df_features[f"{col}_Z"] = df_features[f"{col}_Z"].replace([np.inf, -np.inf], 0.0).fillna(0.0)

                    num_feat_cols = df_features.select_dtypes(include=[np.number]).columns
                    df_features[num_feat_cols] = df_features[num_feat_cols].replace([np.inf, -np.inf], np.nan)

                    output_features_path = self.paths["features"] / class_name / f"features_{Path(filename).stem}.csv"
                    self._log(f"Saving df_features shape {df_features.shape} to {output_features_path}")
                    df_features.to_csv(output_features_path, index=False)

                progress_callback((i + 1) / total_files * 100.0)

            if self.stop_event and self.stop_event.is_set():
                return

            # --- PROCESSAMENTO MULTI-CHANNEL (SINCRONIA ESPACIAL E COERENCIA P1-P5) ---
            if self.topology == "Multi-Channel":
                self._extract_multichannel_features()

            self._aggregate_class_features()
        except Exception as e:
            self._log(f"An unexpected error occurred: {e}")
            import traceback
            traceback.print_exc()
        finally:
            cuda_backend.release_gpu_memory()

    def _extract_multichannel_features(self):
        """Calcula sincronia espacial (Correlacao, Cross-Correlation com lag e Coerencia P1-P5) entre canais da mesma planta."""
        import itertools
        self._log("Iniciando calculo Multi-Channel (Sincronia e Coerencia Espectral P1-P5)...")

        for class_name in self.classes:
            filtered_dir = self.paths["filtered"] / class_name
            files = sorted(glob.glob(str(filtered_dir / "filtered_*.csv")))

            # Agrupa arquivos da mesma planta extraindo identificador do canal (C1, C2, ...)
            groups: dict[str, list[tuple[str, str]]] = {}
            parsed_entries: list[tuple[str, str, str, str]] = []
            for f in files:
                stem = Path(f).stem
                if stem.startswith("filtered_"):
                    stem = stem[len("filtered_"):]
                # 1) Padrao Lacev-App-Cap: <run>_<C1[_Label]>[_part001]_<YYYYMMDD_HHMMSS>
                m_cap = re.match(r"^(.*?)_(C\d+(?:_[A-Za-z][A-Za-z0-9-]*)?)(?:_(part\d+))?_(\d{8}_\d{6})$", stem, re.IGNORECASE)
                if m_cap:
                    part = f"_{m_cap.group(3)}" if m_cap.group(3) else ""
                    root_key = f"{m_cap.group(1)}{part}_{m_cap.group(4)}"
                    ch_tag = m_cap.group(2)
                    parsed_entries.append((root_key, m_cap.group(1), ch_tag, f))
                    continue
                # 2) Padrao generico: <prefix>_<C1[_label]>[_<suffix>]
                m_gen = re.match(r"^(.*?)_(C\d+)(?:_(.*))?$", stem, re.IGNORECASE)
                if m_gen:
                    prefix = m_gen.group(1)
                    ch_tag = m_gen.group(2)
                    suffix = m_gen.group(3) or ""
                    root_key = f"{prefix}_{suffix}" if suffix else prefix
                    parsed_entries.append((root_key, prefix, ch_tag, f))

            for root_key, _prefix, ch_tag, f in parsed_entries:
                groups.setdefault(root_key, []).append((ch_tag, f))

            # Fallback: se sufixos diferirem entre canais da mesma planta (ex: _Leaf vs _Stem ou _rep1 vs _rep2),
            # reagrupa solitarios pelo prefixo antes de _C\d+ desde que os canais (C1, C2...) sejam distintos
            singleton_by_prefix: dict[str, list[tuple[str, str, str]]] = {}
            for root_key, prefix, ch_tag, f in parsed_entries:
                if len(groups.get(root_key, [])) < 2:
                    singleton_by_prefix.setdefault(prefix, []).append((root_key, ch_tag, f))
            for prefix, items in singleton_by_prefix.items():
                distinct_chs = {re.match(r"^(C\d+)", ch, re.IGNORECASE).group(1).upper() for _, ch, _ in items}
                if len(items) >= 2 and len(distinct_chs) >= 2:
                    for rk, _, _ in items:
                        groups.pop(rk, None)
                    groups[prefix] = [(ch, f) for _, ch, f in items]

            class_sync_dfs = []
            for root_key, ch_entries in groups.items():
                if len(ch_entries) < 2:
                    continue
                self._log(f"  - Calculando sincronia espacial ({len(ch_entries)} canais) para: {root_key}")

                ch_signals: dict[str, np.ndarray] = {}
                est_fs = None
                for ch_tag, fpath in ch_entries:
                    try:
                        df_c = pd.read_csv(fpath)
                        arr = pd.to_numeric(df_c.iloc[:, 0], errors='coerce').dropna().to_numpy(dtype=np.float64)
                        if arr.size >= 100:
                            ch_signals[ch_tag] = arr
                            orig_name = Path(fpath).name.replace("filtered_", "", 1)
                            if est_fs is None:
                                est_fs = self._file_fs_map.get(f"{class_name}/{orig_name}")
                    except Exception:
                        continue

                if len(ch_signals) < 2:
                    continue

                min_len = min(a.size for a in ch_signals.values())
                if est_fs is None or est_fs <= 0:
                    est_fs = min_len / (self.total_time_minutes * 60.0)
                win_n = int(self.window_minutes * 60.0 * est_fs)
                if win_n < 64 or min_len < win_n:
                    continue

                num_w = min_len // win_n
                rows = []
                ch_keys = sorted(ch_signals.keys())
                for c1, c2 in itertools.combinations(ch_keys, 2):
                    s1 = ch_signals[c1][:num_w * win_n]
                    s2 = ch_signals[c2][:num_w * win_n]
                    max_lag_n = min(win_n // 4, int(round(10.0 * est_fs)))
                    for w in range(num_w):
                        x = s1[w * win_n:(w + 1) * win_n]
                        y = s2[w * win_n:(w + 1) * win_n]
                        xm = x - np.mean(x)
                        ym = y - np.mean(y)
                        sx = float(np.std(xm))
                        sy = float(np.std(ym))
                        if sx > 1e-12 and sy > 1e-12:
                            r0 = float(np.dot(xm, ym) / (win_n * sx * sy))
                            # Cross-correlation otimizada via FFT para lag de direcionalidade
                            nfft_xc = 1 << int(np.ceil(np.log2(2 * win_n - 1)))
                            xc = np.fft.irfft(rfft(xm, n=nfft_xc) * np.conj(rfft(ym, n=nfft_xc)), n=nfft_xc)
                            xc = xc / (win_n * sx * sy)
                            lags_pos = xc[:max_lag_n + 1]
                            lags_neg = xc[-max_lag_n:] if max_lag_n > 0 else np.empty(0)
                            all_xc = np.concatenate([lags_neg, lags_pos])
                            all_lags = np.arange(-max_lag_n, max_lag_n + 1)
                            best_i = int(np.argmax(np.abs(all_xc)))
                            max_xcorr = float(all_xc[best_i])
                            lag_s = float(all_lags[best_i] / est_fs)
                        else:
                            r0, max_xcorr, lag_s = np.nan, np.nan, np.nan

                        row = {
                            "minute": (w + 1) * self.window_minutes,
                            "plant_root": root_key,
                            "pair": f"{c1}_vs_{c2}",
                            "Sync_r": r0,
                            "Sync_max_xcorr": max_xcorr,
                            "Sync_lag_s": lag_s,
                        }
                        # Coerencia espectral por banda P1-P5
                        try:
                            nper = min(win_n, max(64, int(round(min(60.0, self.window_minutes * 30.0) * est_fs))))
                            fc, cxy = coherence(x, y, fs=est_fs, nperseg=nper)
                            for bname in ('P1', 'P2', 'P3', 'P4', 'P5'):
                                fl, fh = PLANT_BANDS[bname]
                                bmask = (fc >= fl) & (fc <= fh)
                                row[f"Coh_{bname}"] = float(np.nanmean(cxy[bmask])) if np.any(bmask) else np.nan
                        except Exception:
                            for bname in ('P1', 'P2', 'P3', 'P4', 'P5'):
                                row[f"Coh_{bname}"] = np.nan
                        rows.append(row)

                if rows:
                    df_sync = pd.DataFrame(rows)
                    out_p = self.paths["features"] / class_name / f"multichannel_synchrony_{Path(root_key).stem}.csv"
                    df_sync.to_csv(out_p, index=False)
                    class_sync_dfs.append(df_sync)

            if class_sync_dfs:
                df_all_sync = pd.concat(class_sync_dfs, ignore_index=True)
                out_cls = self.paths["features"] / f"multichannel_synchrony_{class_name}.csv"
                df_all_sync.to_csv(out_cls, index=False)
                self._log(f"Multi-Channel synchrony saved to: {out_cls}")

    def _aggregate_class_features(self):
        self._log("Aggregating all feature data per class...")
        for class_name in self.classes:
            class_feature_path = self.paths["features"] / class_name
            all_feature_files = glob.glob(str(class_feature_path / "features_*.csv"))
            if not all_feature_files:
                continue
            df_list = []
            for f in sorted(all_feature_files):
                df = pd.read_csv(f)
                df['source_file'] = Path(f).stem.replace('features_', '')
                df_list.append(df)

            if df_list:
                df_aggregated = pd.concat(df_list, ignore_index=True)
                numeric_agg_cols = df_aggregated.select_dtypes(include=[np.number]).columns
                df_aggregated[numeric_agg_cols] = df_aggregated[numeric_agg_cols].replace([np.inf, -np.inf], np.nan)
                output_path = self.paths["features"] / f"df_{class_name}.csv"
                df_aggregated.to_csv(output_path, index=False)
                self._log(f"Aggregated raw features saved to: {output_path}")
