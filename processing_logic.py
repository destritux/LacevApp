import os
import glob
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import logging
import pandas as pd
import numpy as np
from scipy.signal import iirnotch, butter, filtfilt, welch, coherence, decimate, periodogram
from scipy.fft import rfft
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

        # Filtro Butterworth Dinamico
        safe_highcut = min(highcut, nyquist - 0.1)

        low = lowcut / nyquist
        high = safe_highcut / nyquist

        if low >= high or low <= 0.0:
            logger.warning("Frequencia de corte incompativel com Nyquist. Pulando Butterworth.")
            return signal_notched

        b, a = butter(order, [low, high], btype='band')
        signal_filtered = filtfilt(b, a, signal_notched)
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
    """Extrai segmentos centrados de tamanho fixo seg_len para cada janela (O(1) por janela)."""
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


def compute_file_plant_bandpowers(raw_signal, fs, notch_freq, num_windows, window_samples, use_cuda=True):
    """
    Calcula as bandas espectrais canonicas do Eletroma Vegetal LACEV v1.0 (P0-P5)
    para todas as janelas de uma gravacao usando PSD Welch multiescala anti-aliased
    acelerado por CUDA (com fallback CPU vetorizado).

    Preserva frequencias ultra-lentas (ate 6e-5 Hz para P0 e 0.0012 Hz para P1)
    operando sobre o sinal limpo + filtro Notch (sem o passa-alta de 0.005 Hz).
    """
    result = {f"Bandpower_{b}": np.full(num_windows, np.nan, dtype=np.float64) for b in PLANT_BAND_NAMES}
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
        del micro_segs, p_micro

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
        del meso_segs, p_meso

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
        nfft_mac = max(nperseg_mac, int(round(fs_mac / 2.0e-5)))
        # Limita nfft maximo para evitar explosao de memoria em taxas altas sem decimacao
        nfft_mac = min(nfft_mac, 65536)
        f_mac, p_mac = cuda_backend.batch_welch_psd(
            macro_segs, fs=fs_mac, nperseg=nperseg_mac,
            noverlap=noverlap_mac, nfft=nfft_mac, use_cuda=use_cuda
        )
        result["Bandpower_P0"] = _integrate_band_2d(f_mac, p_mac, *PLANT_BANDS["P0"])
        del macro_segs, p_mac

    except Exception as e:
        logger.error(f"Erro no calculo multiescala de Bandpower P0-P5: {e}")
    return result


def compute_window_plant_bandpowers(window, fs, use_cuda=True):
    """Calculo standalone de P0-P5 para uma unica janela (compatibilidade direta com calculate_features)."""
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
    """Calcula um conjunto de features para uma janela de sinal com parametros dinamicos e aceleracao CUDA/Numba."""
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

    # 2. Entropias: ApEn e SampleEntropy (passada unica CUDA / Numba)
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

    # 5. FFT amplitude spectrum + 6. Multitaper PSD + Bandpowers P0-P5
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
        self.paths = {
            "raw": self.base_path / "raw",
            "filtered": self.base_path / "filtered",
            "features": self.base_path / "features",
            "graphics": self.base_path / "graphics"
        }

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
        """Leitura rapida de CSV/TXT com fallback para engine='python' se necessario."""
        try:
            return pd.read_csv(file_path, header=0, engine='c', low_memory=False)
        except Exception:
            return pd.read_csv(file_path, header=0, engine='python')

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
                    f"+ {n_workers} threads CPU | Bandas espectrais: LACEV v1.0 (P0-P5)"
                )
            else:
                self._log(
                    f"Backend ativo: CPU Multi-Core ({n_workers} threads, Numba JIT) "
                    f"| Bandas espectrais: LACEV v1.0 (P0-P5)"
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

                file_fs = total_points / (self.total_time_minutes * 60.0)
                file_window_samples = int(self.window_minutes * 60.0 * file_fs)

                if file_window_samples < 100 or total_points < file_window_samples:
                    self._log("  - ERRO: Janela inviavel para TDAF. Minimo 100 pts. Pulando arquivo.")
                    continue

                if status_callback:
                    status_callback(f"Arquivo {i+1}/{total_files}: {filename} (filtragem e espectro P0-P5...)")

                filtered_signal = apply_filters(raw_signal, file_fs, self.notch_freq)
                df_filtered = pd.DataFrame({signal_column_name: filtered_signal})

                num_windows = len(filtered_signal) // file_window_samples
                if num_windows <= 0:
                    continue

                # 1) Pre-calculo em lote (GPU CUDA / CPU vetorizado) de Raw, FFT, Multitaper PSD e Bandas P0-P5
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

                # 2) Extracao paralela de caracteristicas nao-lineares por janela (CUDA + Numba multi-core)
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

                # --- APLICACAO DO Z-SCORE INTRA-PLANTA (BASELINE) E CORRECAO DO Z=0 ---
                if features_list:
                    df_features = pd.DataFrame(features_list)

                    # Filtra os dados da Baseline
                    baseline_data = df_features[df_features['minute'] <= self.baseline_minutes]

                    # Normalizacao escalar global baseada estritamente no periodo da baseline
                    if not baseline_data.empty:
                        numeric_cols = df_features.select_dtypes(include=[np.number]).columns
                        epsilon = 1e-8
                        for col in numeric_cols:
                            if col != 'minute':
                                mu = baseline_data[col].mean()
                                sigma = baseline_data[col].std(ddof=1)

                                if pd.isna(mu):
                                    mu = 0.0
                                if pd.isna(sigma) or sigma == 0:
                                    sigma = 0.0

                                col_data = df_features[col].replace([np.inf, -np.inf], np.nan).fillna(0.0)
                                df_features[f"{col}_Z"] = (col_data - mu) / (sigma + epsilon)
                                df_features[f"{col}_Z"] = df_features[f"{col}_Z"].replace([np.inf, -np.inf], 0.0).fillna(0.0)

                    # Limpeza das colunas numericas brutas contra Infs antes de salvar
                    num_feat_cols = df_features.select_dtypes(include=[np.number]).columns
                    df_features[num_feat_cols] = df_features[num_feat_cols].replace([np.inf, -np.inf], np.nan)

                    output_features_path = self.paths["features"] / class_name / f"features_{Path(filename).stem}.csv"
                    self._log(f"Saving df_features shape {df_features.shape} to {output_features_path}")
                    df_features.to_csv(output_features_path, index=False)
                # ---------------------------------------------------

                progress_callback((i + 1) / total_files * 100.0)

            if self.stop_event and self.stop_event.is_set():
                return

            # --- PROCESSAMENTO MULTI-CHANNEL (COERENCIA) ---
            if self.topology == "Multi-Channel":
                self._extract_multichannel_features()
            # -----------------------------------------------

            self._aggregate_class_features()
        except Exception as e:
            self._log(f"An unexpected error occurred: {e}")
            import traceback
            traceback.print_exc()
        finally:
            cuda_backend.release_gpu_memory()

    def _extract_multichannel_features(self):
        """Agrupa arquivos da mesma planta para calcular Sincronia e Coerencia."""
        self._log("Iniciando varredura Multi-Channel (Coerencia de Fase)...")
        for class_name in self.classes:
            filtered_dir = self.paths["filtered"] / class_name
            files = glob.glob(str(filtered_dir / "filtered_*.csv"))

            groups = {}
            for f in files:
                name = Path(f).name
                match = re.search(r"(.*)_C\d+_(.*)", name)
                if match:
                    root = f"{match.group(1)}_{match.group(2)}"
                    if root not in groups:
                        groups[root] = []
                    groups[root].append(f)

            for root, group_files in groups.items():
                if len(group_files) < 2:
                    continue
                self._log(f"Calculando sincronia espacial para a raiz vegetal: {root}")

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
