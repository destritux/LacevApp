import itertools
import json
import glob
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.interpolate
import scipy.stats

import cuda_backend


def _clean_for_json(data):
    """Recursively replaces inf, -inf, and nan with None so output is 100% valid JSON (RFC 8259)."""
    if isinstance(data, float):
        if np.isnan(data) or np.isinf(data):
            return None
        return data
    elif isinstance(data, (np.floating, np.integer)):
        val = data.item()
        if isinstance(val, float) and (np.isnan(val) or np.isinf(val)):
            return None
        return val
    elif isinstance(data, np.bool_):
        return bool(data)
    elif isinstance(data, dict):
        return {k: _clean_for_json(v) for k, v in data.items()}
    elif isinstance(data, (list, tuple)):
        return [_clean_for_json(item) for item in data]
    return data


def _benjamini_hochberg(p_values):
    """Computes Benjamini-Hochberg FDR adjusted q-values preserving NaN positions."""
    p_arr = np.asarray(p_values, dtype=np.float64)
    q_arr = np.full_like(p_arr, np.nan)
    valid_idx = np.flatnonzero(np.isfinite(p_arr))
    m = valid_idx.size
    if m == 0:
        return q_arr
    p_valid = p_arr[valid_idx]
    order = np.argsort(p_valid)
    ranked_p = p_valid[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    q_sorted = ranked_p * (m / ranks)
    q_sorted = np.minimum.accumulate(q_sorted[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0.0, 1.0)
    q_valid = np.empty(m, dtype=np.float64)
    q_valid[order] = q_sorted
    q_arr[valid_idx] = q_valid
    return q_arr


def _subset_key(classes_subset):
    return "||".join(sorted(classes_subset))


class TimeSeriesClusterTest:
    def __init__(self, n_permutations=1000, alpha_local=0.05, min_replicates=3, use_cuda=True):
        self.n_permutations = n_permutations
        self.alpha_local = alpha_local
        self.min_replicates = min_replicates
        self.use_cuda = bool(use_cuda)

    def _fast_ttest_2groups(self, g1, g2):
        """Welch's independent t-test computed column-wise (vectorized)."""
        n1 = np.sum(~np.isnan(g1), axis=0)
        n2 = np.sum(~np.isnan(g2), axis=0)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            m1 = np.nanmean(g1, axis=0)
            m2 = np.nanmean(g2, axis=0)
            v1 = np.nanvar(g1, axis=0, ddof=1)
            v2 = np.nanvar(g2, axis=0, ddof=1)

        pooled_se = np.sqrt(v1 / np.maximum(n1, 1) + v2 / np.maximum(n2, 1))
        pooled_se = np.where(pooled_se == 0, 1e-10, pooled_se)

        t = (m1 - m2) / pooled_se

        num = (v1 / np.maximum(n1, 1) + v2 / np.maximum(n2, 1)) ** 2
        den = (v1 / np.maximum(n1, 1)) ** 2 / np.maximum(n1 - 1, 1) + (v2 / np.maximum(n2, 1)) ** 2 / np.maximum(n2 - 1, 1)
        den = np.where(den == 0, 1e-10, den)
        df = np.maximum(num / den, 1)

        p = 2 * (1 - scipy.stats.t.cdf(np.abs(t), df))

        mask = (n1 < self.min_replicates) | (n2 < self.min_replicates)
        t[mask] = np.nan
        p[mask] = np.nan
        return t, p

    def _fast_anova_multigroups(self, groups_list):
        """One-Way ANOVA computed column-wise across multiple group matrices (vectorized)."""
        k = len(groups_list)
        n_g = np.array([np.sum(~np.isnan(g), axis=0) for g in groups_list])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            m_g = np.array([np.nanmean(g, axis=0) for g in groups_list])
            v_g = np.array([np.nanvar(g, axis=0, ddof=1) for g in groups_list])

        total_n = np.sum(n_g, axis=0)
        total_n_safe = np.where(total_n == 0, 1, total_n)
        grand_mean = np.sum(n_g * m_g, axis=0) / total_n_safe

        ss_between = np.sum(n_g * (m_g - grand_mean) ** 2, axis=0)
        df_between = k - 1
        ms_between = ss_between / df_between

        ss_within = np.sum(np.maximum(n_g - 1, 0) * v_g, axis=0)
        df_within = np.sum(np.maximum(n_g - 1, 0), axis=0)
        df_within_safe = np.maximum(df_within, 1)
        ms_within = ss_within / df_within_safe
        ms_within = np.where(ms_within == 0, 1e-10, ms_within)

        f_vals = ms_between / ms_within
        p_vals = scipy.stats.f.sf(f_vals, df_between, df_within_safe)

        insufficient = np.any(n_g < self.min_replicates, axis=0)
        f_vals[insufficient] = np.nan
        p_vals[insufficient] = np.nan
        return f_vals, p_vals

    def find_clusters(self, stats, p_values):
        """Identifies contiguous significant clusters and computes their mass."""
        sig = (p_values < self.alpha_local) & (~np.isnan(p_values))
        clusters = []
        current_cluster = []

        for idx, is_sig in enumerate(sig):
            if is_sig:
                current_cluster.append(idx)
            else:
                if current_cluster:
                    clusters.append(current_cluster)
                    current_cluster = []
        if current_cluster:
            clusters.append(current_cluster)

        cluster_details = []
        for c in clusters:
            mass = np.nansum(np.abs(stats[c]))
            cluster_details.append({
                'indices': c,
                'start_idx': c[0],
                'end_idx': c[-1],
                'mass': mass
            })
        return cluster_details

    def run_permutation_test(self, groups_list, target_grid):
        """Runs the cluster permutation test for 2 or more groups (CUDA/CPU batched)."""
        if len(groups_list) == 2:
            stat_obs, p_obs = self._fast_ttest_2groups(groups_list[0], groups_list[1])
        else:
            stat_obs, p_obs = self._fast_anova_multigroups(groups_list)

        obs_clusters = self.find_clusters(stat_obs, p_obs)
        if not obs_clusters:
            return []

        combined = np.concatenate(groups_list, axis=0)
        group_sizes = [len(g) for g in groups_list]
        total_reps = combined.shape[0]

        np.random.seed(42)
        perm_indices = np.empty((self.n_permutations, total_reps), dtype=np.int32)
        for p_idx in range(self.n_permutations):
            perm_indices[p_idx] = np.random.permutation(total_reps)

        if len(groups_list) == 2:
            stats_mat, df_mat = cuda_backend.batch_cpt_ttest_stats(
                combined, group_sizes[0], perm_indices,
                min_replicates=self.min_replicates, use_cuda=self.use_cuda
            )
            p_mat = 2.0 * (1.0 - scipy.stats.t.cdf(np.abs(stats_mat), df_mat))
            p_mat[np.isnan(stats_mat)] = np.nan
        else:
            df_between = len(groups_list) - 1
            stats_mat, dfw_mat = cuda_backend.batch_cpt_anova_stats(
                combined, group_sizes, perm_indices,
                min_replicates=self.min_replicates, use_cuda=self.use_cuda
            )
            p_mat = scipy.stats.f.sf(stats_mat, df_between, dfw_mat)
            p_mat[np.isnan(stats_mat)] = np.nan

        null_masses = cuda_backend.fast_cluster_max_masses(stats_mat, p_mat, float(self.alpha_local))

        results = []
        for idx, c in enumerate(obs_clusters):
            p_corrected = np.sum(null_masses >= c['mass']) / self.n_permutations
            results.append({
                'Cluster_ID': idx + 1,
                'Start_Index': int(c['start_idx']),
                'End_Index': int(c['end_idx']),
                'Start_Minute': float(target_grid[c['start_idx']]),
                'End_Minute': float(target_grid[c['end_idx']]),
                'Observed_Mass': float(c['mass']),
                'p_corrected': float(p_corrected)
            })
        return results


def _export_tree_structure(decision_tree, feature_names, class_names):
    tree_ = decision_tree.tree_

    def recurse(node):
        if tree_.feature[node] != -2:
            name = feature_names[tree_.feature[node]]
            threshold = float(tree_.threshold[node])
            return {
                "is_leaf": False,
                "feature": name,
                "threshold": threshold,
                "left": recurse(tree_.children_left[node]),
                "right": recurse(tree_.children_right[node]),
                "samples": int(tree_.n_node_samples[node])
            }
        val = tree_.value[node][0]
        max_idx = int(np.argmax(val))
        return {
            "is_leaf": True,
            "class": str(class_names[max_idx]),
            "samples": int(tree_.n_node_samples[node]),
            "distribution": {str(c): float(v) for c, v in zip(class_names, val)}
        }

    return recurse(0)


def _evaluate_grouped_rf(X_df, y_series, groups_series, n_estimators=100):
    """
    Evaluates RandomForest using plant-level GroupShuffleSplit (preventing temporal leakage
    between adjacent windows of the same plant) and computes accuracy + ROC-AUC.
    Falls back cleanly to stratified split if fewer than 2 unique plants exist per class.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
    from sklearn.model_selection import GroupShuffleSplit, train_test_split

    cm_classes = sorted(list(y_series.unique()))
    cv_strategy = "plant_grouped"

    # Check if every class has at least 2 unique plants (source_file) for leak-free split
    can_group_split = False
    if groups_series is not None and not groups_series.isna().all():
        plants_per_class = y_series.groupby(y_series).apply(
            lambda s: groups_series.loc[s.index].nunique()
        )
        if len(plants_per_class) == len(cm_classes) and (plants_per_class >= 2).all():
            can_group_split = True

    X_train = X_test = y_train = y_test = None
    if can_group_split:
        # Stratified-by-class plant split: hold out ~30% (at least 1) of plants from EACH class
        rng = np.random.default_rng(42)
        test_mask = np.zeros(len(y_series), dtype=bool)
        for cls in cm_classes:
            cls_mask = (y_series == cls).to_numpy()
            cls_plants = np.unique(groups_series.to_numpy()[cls_mask])
            n_test_p = max(1, int(round(0.3 * len(cls_plants))))
            if n_test_p >= len(cls_plants):
                n_test_p = len(cls_plants) - 1
            chosen = rng.choice(cls_plants, size=n_test_p, replace=False)
            test_mask |= cls_mask & np.isin(groups_series.to_numpy(), chosen)
        if np.any(test_mask) and np.any(~test_mask):
            X_train, y_train = X_df.loc[~test_mask], y_series.loc[~test_mask]
            X_test, y_test = X_df.loc[test_mask], y_series.loc[test_mask]

    if X_train is None or len(y_train.unique()) < len(cm_classes) or len(y_test.unique()) < 2:
        cv_strategy = "window_stratified_fallback"
        class_counts = y_series.value_counts()
        can_strat = (class_counts >= 2).all() and len(y_series) >= 2 * len(class_counts)
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X_df, y_series, test_size=0.3, random_state=42,
                stratify=y_series if can_strat else None,
            )
        except Exception:
            cv_strategy = "in_sample_fallback"
            X_train, X_test, y_train, y_test = X_df, X_df, y_series, y_series

    rf_eval = RandomForestClassifier(n_estimators=n_estimators, max_depth=10, random_state=42, n_jobs=1)
    rf_eval.fit(X_train, y_train)
    y_pred = rf_eval.predict(X_test)
    cm = confusion_matrix(y_test, y_pred, labels=cm_classes)
    acc = float(accuracy_score(y_test, y_pred))

    roc_auc = None
    try:
        proba = rf_eval.predict_proba(X_test)
        rf_cls = list(rf_eval.classes_)
        if len(cm_classes) == 2 and len(rf_cls) == 2 and len(y_test.unique()) == 2:
            y_bin = (y_test == rf_cls[1]).astype(int)
            roc_auc = float(roc_auc_score(y_bin, proba[:, 1]))
        elif len(cm_classes) > 2 and len(rf_cls) == len(cm_classes) and len(y_test.unique()) == len(cm_classes):
            roc_auc = float(roc_auc_score(y_test, proba, multi_class="ovr", average="macro", labels=rf_cls))
    except Exception:
        roc_auc = None

    return {
        "classes": cm_classes,
        "matrix": cm.tolist(),
        "accuracy": acc,
        "roc_auc": roc_auc,
        "cv_strategy": cv_strategy,
    }


_MAX_SAFE_ABS = 1e12


def _sanitize_feature_matrix(df, cols, max_abs=_MAX_SAFE_ABS):
    """
    Limpa valores nao-finitos e overflow extremo (|x| > max_abs, ex.: artefatos de filtros antigos)
    para garantir estabilidade numerica em StandardScaler/PCA (float64) e RandomForest (float32).
    Retorna (X_clean_df, valid_cols).
    """
    present = [c for c in cols if c in df.columns]
    if not present:
        return pd.DataFrame(index=df.index), []
    sub = df[present].apply(pd.to_numeric, errors='coerce').astype(np.float64)
    arr = sub.to_numpy(copy=True)
    bad = (~np.isfinite(arr)) | (np.abs(arr) > max_abs)
    arr[bad] = np.nan
    sub = pd.DataFrame(arr, index=df.index, columns=present)

    valid_cols = [c for c in present if sub[c].notna().sum() >= 2]
    if not valid_cols:
        valid_cols = [c for c in present if sub[c].notna().sum() >= 1]
    if not valid_cols:
        return pd.DataFrame(index=df.index), []

    sub = sub[valid_cols]
    med = sub.median().fillna(0.0)
    sub = sub.fillna(med).fillna(0.0).clip(-max_abs, max_abs)
    return sub, valid_cols


def _compute_subset_ml_and_multivariate(sub_df, sub_classes, raw_cols, gui_log_callback):
    """Computes Correlation, 2D PCA, RF Importance, Plant-Grouped Confusion/ROC-AUC, Decision Tree, and Pairwise Accuracy for a class subset."""
    from sklearn.decomposition import PCA
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    X_clean, valid_cols = _sanitize_feature_matrix(sub_df, raw_cols)

    # 1. Correlation
    if not X_clean.empty and len(valid_cols) >= 2:
        corr_matrix = X_clean.corr(method='pearson').fillna(0.0)
        correlation_data = {"metrics": valid_cols, "values": corr_matrix.values.tolist()}
    else:
        correlation_data = {"metrics": valid_cols, "values": [[0.0] * len(valid_cols)] * len(valid_cols)}

    # 2. PCA (2 components)
    pca_data = {}
    try:
        if X_clean.empty or len(valid_cols) < 2 or len(X_clean) < 3:
            raise ValueError("Dados insuficientes apos sanitizacao para PCA 2D")
        scaled = StandardScaler().fit_transform(X_clean)
        scaled = np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0)
        coords = PCA(n_components=2).fit_transform(scaled)
        pca_df = pd.DataFrame({
            'TreatmentClass': sub_df['TreatmentClass'].values,
            'PC1': coords[:, 0],
            'PC2': coords[:, 1],
            'minute': sub_df['minute'].values if 'minute' in sub_df.columns else np.arange(len(sub_df)),
            'source_file': sub_df['source_file'].values if 'source_file' in sub_df.columns else 'unknown',
        })
        max_pts_per_class = 1500
        for c_name in sub_classes:
            c_pca = pca_df[pca_df['TreatmentClass'] == c_name][['PC1', 'PC2', 'minute', 'source_file']]
            if len(c_pca) > max_pts_per_class:
                idx_sample = np.linspace(0, len(c_pca) - 1, max_pts_per_class, dtype=int)
                c_pca = c_pca.iloc[idx_sample]
            c_pca = c_pca.replace([np.inf, -np.inf], np.nan)
            c_pca = c_pca.where(pd.notnull(c_pca), None)
            pca_data[c_name] = c_pca.to_dict(orient='records')
    except Exception as e_pca:
        gui_log_callback(f"Aviso no calculo do PCA ({sub_classes}): {e_pca}")
        for c_name in sub_classes:
            pca_data[c_name] = []

    # 3. RF Importance, Grouped CV Confusion/ROC-AUC, Decision Tree, Pairwise Matrix
    importance_data = []
    confusion_data = {"classes": [], "matrix": [], "accuracy": 0.0, "roc_auc": None, "cv_strategy": "none"}
    decision_tree_data = {}
    pairwise_acc_data = {"classes": [], "matrix": [], "roc_auc_matrix": []}
    highlight_html = ""

    try:
        if X_clean.empty or len(valid_cols) < 1:
            raise ValueError("Nenhuma feature numerica valida para Machine Learning")
        X_rf = X_clean.astype(np.float32)
        y_rf = sub_df['TreatmentClass']
        g_rf = sub_df['source_file'] if 'source_file' in sub_df.columns else None

        if len(y_rf.unique()) >= 2:
            rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=1)
            rf.fit(X_rf, y_rf)
            for col, imp in zip(valid_cols, rf.feature_importances_):
                importance_data.append({"feature": col, "importance": float(imp)})
            importance_data.sort(key=lambda x: x['importance'], reverse=True)

            confusion_data = _evaluate_grouped_rf(X_rf, y_rf, g_rf, n_estimators=100)

            try:
                dt = DecisionTreeClassifier(max_depth=10, random_state=42)
                dt.fit(X_rf, y_rf)
                decision_tree_data = _export_tree_structure(dt, list(X_rf.columns), list(dt.classes_))
            except Exception as e_dt:
                gui_log_callback(f"Aviso na arvore de decisao ({sub_classes}): {e_dt}")

            unique_classes = sorted(list(y_rf.unique()))
            m_sz = len(unique_classes)
            acc_matrix = [[1.0] * m_sz for _ in range(m_sz)]
            auc_matrix = [[1.0] * m_sz for _ in range(m_sz)]
            for i in range(m_sz):
                for j in range(i + 1, m_sz):
                    c1, c2 = unique_classes[i], unique_classes[j]
                    mask = y_rf.isin([c1, c2])
                    ev_pair = _evaluate_grouped_rf(
                        X_rf[mask], y_rf[mask],
                        g_rf[mask] if g_rf is not None else None,
                        n_estimators=50,
                    )
                    acc_matrix[i][j] = acc_matrix[j][i] = ev_pair["accuracy"]
                    auc_val = ev_pair["roc_auc"] if ev_pair["roc_auc"] is not None else ev_pair["accuracy"]
                    auc_matrix[i][j] = auc_matrix[j][i] = auc_val

            pairwise_acc_data = {
                "classes": unique_classes,
                "matrix": acc_matrix,
                "roc_auc_matrix": auc_matrix,
            }

            if m_sz >= 2:
                highest_acc = -1.0
                best_auc = None
                most_div_pair = ""
                for i in range(m_sz):
                    for j in range(i + 1, m_sz):
                        if acc_matrix[i][j] > highest_acc:
                            highest_acc = acc_matrix[i][j]
                            best_auc = auc_matrix[i][j]
                            most_div_pair = f"{unique_classes[i]} vs {unique_classes[j]}"
                if most_div_pair:
                    cv_lbl = "validacao agrupada por planta" if confusion_data.get("cv_strategy") == "plant_grouped" else "validacao estratificada"
                    auc_txt = f" (ROC-AUC = <b>{best_auc:.3f}</b>)" if best_auc is not None else ""
                    highlight_html = f"""
                    <div class="highlight-box">
                        <h3>Destaque de Divergencia Biologica (Machine Learning - {cv_lbl})</h3>
                        <p>O par de classes com <b>maior diferenca geral</b> e <b>{most_div_pair}</b>, apresentando acuracia binaria de <b>{highest_acc * 100:.1f}%</b>{auc_txt} no modelo Random Forest.</p>
                    </div>
                    """
        else:
            for col in raw_cols:
                importance_data.append({"feature": col, "importance": 1.0 / max(1, len(raw_cols))})
    except Exception as e_ml:
        gui_log_callback(f"Aviso no calculo de ML ({sub_classes}): {e_ml}")

    return {
        "correlation": correlation_data,
        "pca": pca_data,
        "importance": importance_data,
        "confusion_matrix": confusion_data,
        "decision_tree": decision_tree_data,
        "pairwise_accuracy": pairwise_acc_data,
        "highlight_html": highlight_html,
    }


def _get_metric_url(metric_name):
    base_name = metric_name.replace('_Z', '').replace('_dB', '')
    urls = {
        'Raw_mean': 'https://en.wikipedia.org/wiki/Mean',
        'Raw_min': 'https://en.wikipedia.org/wiki/Sample_maximum_and_minimum',
        'Raw_max': 'https://en.wikipedia.org/wiki/Sample_maximum_and_minimum',
        'Raw_var': 'https://en.wikipedia.org/wiki/Variance',
        'ApEn': 'https://en.wikipedia.org/wiki/Approximate_entropy',
        'SampleEntropy': 'https://en.wikipedia.org/wiki/Sample_entropy',
        'MSE_mean': 'https://en.wikipedia.org/wiki/Multiscale_entropy',
        'MSE_slope': 'https://en.wikipedia.org/wiki/Multiscale_entropy',
        'Attractor_Radius': 'https://en.wikipedia.org/wiki/Attractor',
        'Attractor_Volume_log': 'https://en.wikipedia.org/wiki/Phase_space',
        'DFA': 'https://en.wikipedia.org/wiki/Detrended_fluctuation_analysis',
        'Lyap_r': 'https://en.wikipedia.org/wiki/Lyapunov_exponent',
        'Lyap_e': 'https://en.wikipedia.org/wiki/Lyapunov_exponent',
        'FFT_mean': 'https://en.wikipedia.org/wiki/Fast_Fourier_transform',
        'FFT_min': 'https://en.wikipedia.org/wiki/Fast_Fourier_transform',
        'FFT_max': 'https://en.wikipedia.org/wiki/Fast_Fourier_transform',
        'FFT_var': 'https://en.wikipedia.org/wiki/Fast_Fourier_transform',
        'PSD_mean': 'https://en.wikipedia.org/wiki/Spectral_density',
        'PSD_min': 'https://en.wikipedia.org/wiki/Spectral_density',
        'PSD_max': 'https://en.wikipedia.org/wiki/Spectral_density',
        'PSD_var': 'https://en.wikipedia.org/wiki/Spectral_density',
        'Bandpower_P0': 'https://pubmed.ncbi.nlm.nih.gov/?term=plant+electrome+spectral+bands',
        'Bandpower_P1': 'https://pubmed.ncbi.nlm.nih.gov/?term=plant+electrome+variation+potential',
        'Bandpower_P2': 'https://pubmed.ncbi.nlm.nih.gov/?term=plant+electrome+variation+potential',
        'Bandpower_P3': 'https://pubmed.ncbi.nlm.nih.gov/?term=plant+action+potential+electrophysiology',
        'Bandpower_P4': 'https://pubmed.ncbi.nlm.nih.gov/?term=plant+electrome+bioelectrical+signaling',
        'Bandpower_P5': 'https://pubmed.ncbi.nlm.nih.gov/?term=plant+electrome+spectral+analysis',
        'ap_offset': 'https://pubmed.ncbi.nlm.nih.gov/?term=aperiodic+1/f+exponent+electrophysiology',
        'ap_beta_fixed': 'https://pubmed.ncbi.nlm.nih.gov/?term=aperiodic+1/f+exponent+electrophysiology',
        'ap_beta_knee': 'https://pubmed.ncbi.nlm.nih.gov/?term=aperiodic+knee+frequency+electrophysiology',
        'ap_knee_hz': 'https://pubmed.ncbi.nlm.nih.gov/?term=aperiodic+knee+frequency+electrophysiology',
        'ap_tau_s': 'https://pubmed.ncbi.nlm.nih.gov/?term=relaxation+timescale+electrophysiology',
        'Bandpower_ISO': 'https://pubmed.ncbi.nlm.nih.gov/?term=infra-slow+oscillations+plants',
        'Bandpower_Delta': 'https://en.wikipedia.org/wiki/Delta_wave',
        'Bandpower_Theta': 'https://en.wikipedia.org/wiki/Theta_wave',
        'Bandpower_Alpha': 'https://en.wikipedia.org/wiki/Alpha_wave',
        'Bandpower_Beta': 'https://en.wikipedia.org/wiki/Beta_wave',
    }
    return urls.get(base_name, 'https://en.wikipedia.org/wiki/Spectral_analysis')


def generate_html_report(base_path, experiment_description, gui_log_callback, use_cuda=True, stop_event=None, progress_callback=None):
    """
    Gera report_data.json consolidado com:
      - Resumos estatisticos estruturados + CSVs
      - Modelos Mistos Lineares (LMM com fallback OLS) + correcao FDR Benjamini-Hochberg
      - Validacao agrupada por planta (GroupCV) no Random Forest + ROC-AUC
      - Analises pre-calculadas por subconjunto de classes (CPT pareado e multi-classe,
        PCA, Correlacao, ML e Arvore de Decisao) para filtragem global instantanea no LACEVApp-stat.
    """
    base_path = Path(base_path)
    features_path = base_path / "features"
    results_path = base_path / "results"
    results_path.mkdir(exist_ok=True)

    gui_log_callback("Carregando dados processados...")
    class_files = sorted(glob.glob(str(features_path / "df_*.csv")))
    if not class_files:
        gui_log_callback("Erro: Nenhum ficheiro df_*.csv encontrado.")
        return

    all_data = {}
    master_df_list = []

    for f in class_files:
        class_name = Path(f).stem.replace('df_', '')
        df = pd.read_csv(f)
        drop_cols = [c for c in df.columns if c.lower().startswith("unnamed")
                     or c.lower() in ["classe", "nameclass", "date"]]
        df = df.drop(columns=drop_cols, errors="ignore")
        num_cols_df = df.select_dtypes(include=[np.number]).columns
        for _nc in num_cols_df:
            if _nc == 'minute':
                continue
            _arr = pd.to_numeric(df[_nc], errors='coerce').to_numpy(dtype=np.float64, copy=True)
            _bad = (~np.isfinite(_arr)) | (np.abs(_arr) > _MAX_SAFE_ABS)
            if np.any(_bad):
                _arr[_bad] = np.nan
            df[_nc] = _arr
        all_data[class_name] = df

        df_reg = df.copy()
        df_reg['TreatmentClass'] = class_name
        master_df_list.append(df_reg)

    classes = sorted(all_data.keys())
    master_df = pd.concat(master_df_list, ignore_index=True)

    gui_log_callback("Calculando estatisticas de resumo...")
    numeric_cols = list(all_data[classes[0]].select_dtypes(include='number').columns.drop('minute', errors='ignore'))

    summary_stats = {'Classe': []}
    for col in numeric_cols:
        summary_stats[col] = []

    summary_means_dict = {}
    for class_name in classes:
        df = all_data[class_name]
        summary_stats['Classe'].append(class_name)
        summary_means_dict[class_name] = {}
        for col in numeric_cols:
            m_val = float(df[col].mean()) if col in df.columns else np.nan
            summary_stats[col].append(m_val)
            summary_means_dict[class_name][col] = m_val

    summary_df = pd.DataFrame(summary_stats).set_index('Classe')

    pairs = list(itertools.combinations(classes, 2))
    comparison_rows = []
    for classA, classB in pairs:
        row_data = {'Par': f"{classB} vs {classA}"}
        for col in numeric_cols:
            valA = summary_df.loc[classA, col]
            valB = summary_df.loc[classB, col]
            if valA != 0 and not pd.isna(valA):
                row_data[col] = ((valB - valA) / valA) * 100.0
            else:
                row_data[col] = np.nan
        comparison_rows.append(row_data)

    comparison_df = pd.DataFrame(comparison_rows).set_index('Par') if comparison_rows else pd.DataFrame()
    summary_df_transposed = summary_df.T
    comparison_df_transposed = comparison_df.T if not comparison_df.empty else pd.DataFrame()

    summary_df_transposed.to_csv(results_path / "summary_stats.csv")
    if not comparison_df_transposed.empty:
        comparison_df_transposed.to_csv(results_path / "comparison_stats.csv")

    if progress_callback:
        progress_callback(12.0)

    # --- MODELO LINEAR DE EFEITOS MISTOS (LMM) COM FALLBACK OLS + FDR BENJAMINI-HOCHBERG ---
    ols_html = ""
    highlight_html = ""
    pairwise_stats_structured = []

    try:
        gui_log_callback("Processando Modelos Lineares de Efeitos Mistos (LMM/OLS) pareados com correcao FDR...")
        import statsmodels.formula.api as smf

        stat_cols = [c for c in numeric_cols if c.endswith('_Z') or c.endswith('_dB')]
        if len(classes) >= 2 and stat_cols:
            pairwise_results = []
            pair_summaries = []

            for classA, classB in pairs:
                if stop_event and stop_event.is_set():
                    break
                pair_df = master_df[master_df['TreatmentClass'].isin([classA, classB])].copy()
                pair_df['TreatmentClass'] = pd.Categorical(pair_df['TreatmentClass'], categories=[classA, classB], ordered=True)

                pair_rows_raw = []
                for z_col in stat_cols:
                    safe_col = z_col.replace('-', '_')
                    temp_df = pair_df.rename(columns={z_col: safe_col})
                    req_cols = [safe_col, 'TreatmentClass']
                    if 'source_file' in temp_df.columns:
                        req_cols.append('source_file')
                    temp_df = temp_df.dropna(subset=req_cols)

                    if len(temp_df['TreatmentClass'].unique()) < 2 or len(temp_df) < 4:
                        continue

                    formula = f"{safe_col} ~ C(TreatmentClass)"
                    term = f"C(TreatmentClass)[T.{classB}]"
                    p_value = np.nan
                    coef = np.nan
                    model_type = "OLS"

                    # Tenta LMM com efeito aleatorio por planta (source_file) quando ha >= 2 plantas por classe
                    use_lmm = False
                    if 'source_file' in temp_df.columns:
                        plants_per_grp = temp_df.groupby('TreatmentClass', observed=True)['source_file'].nunique()
                        if len(plants_per_grp) == 2 and (plants_per_grp >= 2).all():
                            use_lmm = True

                    if use_lmm:
                        try:
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore")
                                lmm = smf.mixedlm(formula, temp_df, groups=temp_df['source_file'])
                                lmm_res = lmm.fit(reml=True, method='lbfgs', maxiter=100)
                            if getattr(lmm_res, 'converged', False):
                                t_key = term if term in lmm_res.pvalues else next((k for k in lmm_res.pvalues.index if 'TreatmentClass' in k), None)
                                if t_key is not None and np.isfinite(lmm_res.pvalues[t_key]):
                                    p_value = float(lmm_res.pvalues[t_key])
                                    coef = float(lmm_res.params[t_key])
                                    model_type = "LMM"
                        except Exception:
                            pass

                    if model_type != "LMM":
                        try:
                            mdf = smf.ols(formula, temp_df).fit()
                            t_key = term if term in mdf.pvalues else next((k for k in mdf.pvalues.index if k != 'Intercept'), None)
                            if t_key is not None:
                                p_value = float(mdf.pvalues[t_key])
                                coef = float(mdf.params[t_key])
                                model_type = "OLS"
                        except Exception as e:
                            gui_log_callback(f"Aviso no calculo LMM/OLS de {z_col} ({classA} vs {classB}): {e}")

                    pair_rows_raw.append({
                        'Classe_A': classA,
                        'Classe_B': classB,
                        'Métrica Z-Score': z_col,
                        'Modelo': model_type,
                        'Efeito (Coef)': coef,
                        'P-Value': p_value,
                    })

                # Correcao FDR Benjamini-Hochberg por par
                q_vals = _benjamini_hochberg([r['P-Value'] for r in pair_rows_raw])
                accepted_count = 0
                rejected_count = 0
                for r, q_v in zip(pair_rows_raw, q_vals):
                    p_v = r['P-Value']
                    is_sig = (not pd.isna(p_v)) and (p_v < 0.05)
                    is_sig_fdr = (not pd.isna(q_v)) and (q_v < 0.05)
                    r['Q-Value (FDR)'] = float(q_v) if np.isfinite(q_v) else np.nan
                    r['Significativo?'] = "Sim" if is_sig else "Não"
                    r['Significativo FDR?'] = "Sim" if is_sig_fdr else "Não"
                    if is_sig:
                        accepted_count += 1
                    else:
                        rejected_count += 1
                    pairwise_results.append(r)
                    pairwise_stats_structured.append({
                        'classA': classA,
                        'classB': classB,
                        'metric': r['Métrica Z-Score'],
                        'model_type': r['Modelo'],
                        'coef': r['Efeito (Coef)'],
                        'p_value': p_v,
                        'q_fdr': r['Q-Value (FDR)'],
                        'significant': is_sig,
                        'significant_fdr': is_sig_fdr,
                    })

                pair_summaries.append({
                    'Par': f"{classA} vs {classB}",
                    'Classe_A': classA,
                    'Classe_B': classB,
                    'Características Significativas (Aceito)': accepted_count,
                    'Características Não Significativas (Rejeitado)': rejected_count,
                })

            pair_summaries_df = pd.DataFrame(pair_summaries).sort_values(
                by='Características Significativas (Aceito)', ascending=False
            )

            if not pair_summaries_df.empty:
                top_row = pair_summaries_df.iloc[0]
                highlight_html = f"""
                <div class="highlight-box">
                    <h3>Destaque de Divergencia Biologica</h3>
                    <p>O par de classes com <b>maior diferenca geral</b> e <b>{top_row['Par']}</b>, apresentando <b>{top_row['Características Significativas (Aceito)']}</b> caracteristicas normalizadas com diferenca significativa (p < 0.05).</p>
                </div>
                """

            pd.DataFrame(pairwise_results).to_csv(results_path / "pairwise_comparisons.csv", index=False)
            pair_summaries_df.to_csv(results_path / "pairwise_summary.csv", index=False)

            ols_html = "<h3>Resumo de Comparacao Pareada (LMM/OLS + FDR Benjamini-Hochberg)</h3>"
            ols_html += "<table><thead><tr><th>Par de Classes</th><th>Features Aceitas (p<0.05)</th><th>Features Rejeitadas</th></tr></thead><tbody>"
            for _, row in pair_summaries_df.iterrows():
                ols_html += f"<tr><td><b>{row['Par']}</b></td><td><span class='badge badge-success'>{row['Características Significativas (Aceito)']}</span></td><td><span class='badge badge-neutral'>{row['Características Não Significativas (Rejeitado)']}</span></td></tr>"
            ols_html += "</tbody></table>"

            ols_html += "<h3>Tabelas LMM/OLS Detalhadas por Par</h3>"
            for _, row_summary in pair_summaries_df.iterrows():
                p_name = row_summary['Par']
                cA, cB = row_summary['Classe_A'], row_summary['Classe_B']
                res_filtered = [r for r in pairwise_results if r['Classe_A'] == cA and r['Classe_B'] == cB]
                if not res_filtered:
                    continue
                table_rows = ""
                for r in res_filtered:
                    p_val = r['P-Value']
                    q_val = r['Q-Value (FDR)']
                    p_str = "" if pd.isna(p_val) else (f"{p_val:.4e}" if p_val < 0.0001 else f"{p_val:.4f}")
                    q_str = "" if pd.isna(q_val) else (f"{q_val:.4e}" if q_val < 0.0001 else f"{q_val:.4f}")
                    coef_str = "" if pd.isna(r['Efeito (Coef)']) else f"{r['Efeito (Coef)']:.4f}"
                    badge = "<span class='badge badge-success'>Sim</span>" if r['Significativo?'] == "Sim" else "<span class='badge badge-neutral'>Nao</span>"
                    url = _get_metric_url(r['Métrica Z-Score'])
                    metric_link = f"<a href='{url}' target='_blank' class='info-link'><b>{r['Métrica Z-Score']}</b> (info)</a>"
                    table_rows += f"<tr><td>{metric_link}</td><td>{r['Modelo']}</td><td>{coef_str}</td><td>{p_str}</td><td>{q_str}</td><td>{badge}</td></tr>"

                ols_html += f"""
                <details>
                    <summary>{p_name} — ({row_summary['Características Significativas (Aceito)']} features significativas)</summary>
                    <div class="details-content">
                        <p>Modelo ajustado: <code>Feature ~ C(TreatmentClass) + (1|Planta)</code> (LMM com fallback OLS) para <b>{cA}</b> vs <b>{cB}</b>.</p>
                        <table>
                            <thead><tr><th>Metrica</th><th>Modelo</th><th>Coeficiente</th><th>P-Value</th><th>Q-Value (FDR)</th><th>Sig. (p < 0.05)</th></tr></thead>
                            <tbody>{table_rows}</tbody>
                        </table>
                    </div>
                </details>
                """
        else:
            ols_html = "<p><i>Dados insuficientes ou colunas normalizadas nao encontradas.</i></p>"
    except ImportError:
        ols_html = "<p><i>Biblioteca 'statsmodels' nao instalada. Analise LMM/OLS ignorada.</i></p>"
    except Exception as e:
        ols_html = f"<p><i>Erro no calculo LMM/OLS: {e}</i></p>"

    if progress_callback:
        progress_callback(25.0)

    # --- ANALISES MULTIVARIADAS, ML E CPT POR SUBCONJUNTO DE CLASSES ---
    raw_cols = [c for c in numeric_cols if not c.endswith('_Z') and not c.endswith('_dB')]
    all_cols = list(numeric_cols)

    # 1. Series temporais por classe (agrupadas por minuto)
    time_series_data = {}
    for c_name, c_df in all_data.items():
        num_df = c_df.select_dtypes(include='number').copy()
        num_df[num_df.columns] = num_df[num_df.columns].replace([np.inf, -np.inf], np.nan)
        if 'minute' not in num_df.columns and 'minute' in c_df.columns:
            num_df['minute'] = c_df['minute']
        c_df_grouped = num_df.groupby('minute', as_index=False).mean().sort_values('minute')
        c_df_clean = c_df_grouped.replace([np.inf, -np.inf], np.nan)
        c_df_clean = c_df_clean.where(pd.notnull(c_df_clean), None)
        time_series_data[c_name] = c_df_clean.to_dict(orient='records')

    # 2. Boxplots por metrica e classe
    boxplot_data = {}
    for col in all_cols:
        boxplot_data[col] = {}
        for c_name, c_df in all_data.items():
            if col in c_df.columns:
                vals = c_df[col].dropna().values
                vals = vals[np.isfinite(vals)]
                if len(vals) > 0:
                    boxplot_data[col][c_name] = {
                        "min": float(np.min(vals)),
                        "q1": float(np.percentile(vals, 25)),
                        "median": float(np.median(vals)),
                        "q3": float(np.percentile(vals, 75)),
                        "max": float(np.max(vals)),
                    }
                    continue
            boxplot_data[col][c_name] = {"min": 0.0, "q1": 0.0, "median": 0.0, "q3": 0.0, "max": 0.0}

    # 3. Grade temporal comum e series por replica para CPT (interpoladas uma unica vez!)
    all_mins = []
    for c_df in all_data.values():
        if 'minute' in c_df.columns:
            all_mins.extend(c_df['minute'].dropna().unique())
    all_mins = sorted(list(set(all_mins)))
    if not all_mins:
        all_mins = list(range(100))
    target_grid = np.linspace(all_mins[0], all_mins[-1], 500) if len(all_mins) > 500 else np.array(all_mins)

    min_reps_across = 9999
    for c_df in all_data.values():
        if 'source_file' in c_df.columns:
            n_reps = len(c_df['source_file'].unique())
            if n_reps < min_reps_across:
                min_reps_across = n_reps
    min_reps = max(2, min(3, min_reps_across))

    # Pre-interpola todas as replicas (classe, col) uma unica vez
    resampled_by_col_class = {}
    for col in all_cols:
        resampled_by_col_class[col] = {}
        for c_name in classes:
            c_df = all_data[c_name]
            if 'source_file' not in c_df.columns or col not in c_df.columns:
                continue
            class_series = []
            for rep in c_df['source_file'].unique():
                rep_df = c_df[c_df['source_file'] == rep].sort_values('minute')
                x = rep_df['minute'].values
                y = rep_df[col].values
                mask = ~np.isnan(y) & ~np.isnan(x)
                if np.sum(mask) < 2:
                    continue
                f_interp = scipy.interpolate.interp1d(x[mask], y[mask], kind='linear', bounds_error=False, fill_value=np.nan)
                class_series.append(f_interp(target_grid))
            if len(class_series) >= min_reps:
                resampled_by_col_class[col][c_name] = np.array(class_series)

    # 4. Definir todos os subconjuntos de classes a pre-calcular
    #    - Ate 4 classes: TODOS os subconjuntos de tamanho >= 2 (pares, triplas e global)
    #    - 5+ classes: todos os pares (A vs B) + conjunto global completo
    subsets_to_compute = []
    if len(classes) >= 2:
        if len(classes) <= 4:
            for r in range(2, len(classes) + 1):
                for comb in itertools.combinations(classes, r):
                    subsets_to_compute.append(list(comb))
        else:
            for comb in itertools.combinations(classes, 2):
                subsets_to_compute.append(list(comb))
            subsets_to_compute.append(list(classes))

    cluster_test_obj = TimeSeriesClusterTest(
        n_permutations=1000, alpha_local=0.05, min_replicates=min_reps, use_cuda=use_cuda
    )

    subset_analyses = {}
    total_subs = max(1, len(subsets_to_compute))
    gui_log_callback(
        f"Processando analises (PCA, Correlacao, ML agrupado por planta e CPT) para {len(subsets_to_compute)} subconjunto(s) de classes..."
    )

    for sub_idx, sub_classes in enumerate(subsets_to_compute):
        if stop_event and stop_event.is_set():
            break
        skey = _subset_key(sub_classes)
        gui_log_callback(f"  - Subconjunto ({sub_idx + 1}/{total_subs}): {', '.join(sub_classes)}")

        sub_df = master_df[master_df['TreatmentClass'].isin(sub_classes)].copy()
        ml_mv = _compute_subset_ml_and_multivariate(sub_df, sub_classes, raw_cols, gui_log_callback)

        sub_cpt = {}
        for col in all_cols:
            if stop_event and stop_event.is_set():
                break
            groups_list = []
            valid_cls = []
            col_map = resampled_by_col_class.get(col, {})
            for c_name in sub_classes:
                if c_name in col_map:
                    groups_list.append(col_map[c_name])
                    valid_cls.append(c_name)
            if len(groups_list) >= 2:
                clusters = cluster_test_obj.run_permutation_test(groups_list, target_grid)
                passed = any(c['p_corrected'] < 0.05 for c in clusters)
                sub_cpt[col] = {
                    'feature': col,
                    'clusters': clusters,
                    'passed': passed,
                    'valid_classes': valid_cls,
                    'test_type': 'Welch t-test' if len(groups_list) == 2 else 'One-Way ANOVA',
                }

        subset_analyses[skey] = {
            "classes": sub_classes,
            "correlation": ml_mv["correlation"],
            "pca": ml_mv["pca"],
            "importance": ml_mv["importance"],
            "confusion_matrix": ml_mv["confusion_matrix"],
            "decision_tree": ml_mv["decision_tree"],
            "pairwise_accuracy": ml_mv["pairwise_accuracy"],
            "highlight_html": ml_mv["highlight_html"],
            "cluster_analysis": sub_cpt,
        }
        if progress_callback:
            progress_callback(28.0 + ((sub_idx + 1) / total_subs) * 65.0)

    # Seleciona a analise global para compatibilidade retroativa com campos de topo
    global_key = _subset_key(classes)
    global_sub = subset_analyses.get(global_key, {})
    if global_sub.get("highlight_html"):
        highlight_html = global_sub["highlight_html"]

    features_json_data = {
        "time_series": time_series_data,
        "correlation": global_sub.get("correlation", {"metrics": raw_cols, "values": []}),
        "pca": global_sub.get("pca", {}),
        "importance": global_sub.get("importance", []),
        "boxplot": boxplot_data,
        "confusion_matrix": global_sub.get("confusion_matrix", {}),
        "decision_tree": global_sub.get("decision_tree", {}),
        "pairwise_accuracy": global_sub.get("pairwise_accuracy", {}),
    }

    features_json_data = _clean_for_json(features_json_data)
    json_out_path = results_path / "features_data.json"
    with open(json_out_path, "w", encoding='utf-8') as jf:
        json.dump(features_json_data, jf, indent=2, allow_nan=False)
    gui_log_callback(f"Arquivo features_data.json salvo em: {json_out_path}")

    # Carrega eventos experimentais (Lacev-App-Cap metadata/<class>/*_events.csv) se existirem
    experiment_events = {}
    meta_root = base_path / "metadata"
    if meta_root.is_dir():
        for c_name in classes:
            ev_files = sorted((meta_root / c_name).glob("*_events.csv")) if (meta_root / c_name).is_dir() else []
            ev_list = []
            for ef in ev_files:
                try:
                    edf = pd.read_csv(ef)
                    ev_list.extend(edf.to_dict(orient='records'))
                except Exception:
                    pass
            if ev_list:
                experiment_events[c_name] = ev_list

    # Carrega resumo Multi-Channel se existir
    multichannel_summary = {}
    for c_name in classes:
        mc_path = features_path / f"multichannel_synchrony_{c_name}.csv"
        if mc_path.is_file():
            try:
                mc_df = pd.read_csv(mc_path)
                num_mc = mc_df.select_dtypes(include='number').drop(columns=['minute'], errors='ignore')
                multichannel_summary[c_name] = {
                    col: float(num_mc[col].mean()) for col in num_mc.columns
                }
            except Exception:
                pass

    # Interpretacoes padrao (compatibilidade retroativa)
    interpretations = []
    for col in summary_df.columns:
        try:
            best_class = summary_df[col].idxmax()
            max_val = summary_df[col].max()
            interpretations.append(
                f"O valor medio mais alto para a caracteristica <b>{col}</b> foi <b>{max_val:.4f}</b> para a classe <b>{best_class}</b>."
            )
        except Exception:
            pass

    interpretations_html = ""
    if interpretations:
        list_items = "".join([f"<li>{item}</li>" for item in interpretations])
        interpretations_html = f"""
        <div class="section interpretations">
            <h2>Interpretacao das Caracteristicas (Resumo Estatistico)</h2>
            <ul>{list_items}</ul>
        </div>
        """

    summary_table_html = summary_df_transposed.to_html(border=0, classes='table summary-table', float_format=lambda x: f"{x:.4f}")
    comparison_table_html = (
        comparison_df_transposed.to_html(border=0, classes='table comparison-table', float_format=lambda x: f"{x:.4f}")
        if not comparison_df_transposed.empty else ""
    )

    # Exporta matrizes compactas de replicas por metrica/classe para CPT exato em tempo real
    # no navegador para QUALQUER subconjunto arbitrario de classes (mesmo com 5+ ou 14+ classes)
    max_cpt_grid_pts = 160
    if len(target_grid) > max_cpt_grid_pts:
        cpt_idx = np.linspace(0, len(target_grid) - 1, max_cpt_grid_pts, dtype=int)
    else:
        cpt_idx = np.arange(len(target_grid), dtype=int)
    cpt_export_grid = [round(float(target_grid[i]), 3) for i in cpt_idx]
    cpt_export_series = {}
    for col, cls_map in resampled_by_col_class.items():
        if len(cls_map) < 2:
            continue
        col_out = {}
        for c_name, mat in cls_map.items():
            sub_mat = mat[:, cpt_idx]
            rows_clean = []
            for r_vec in sub_mat:
                rows_clean.append([
                    None if (not np.isfinite(v) or abs(float(v)) > _MAX_SAFE_ABS) else float(f"{float(v):.5g}")
                    for v in r_vec
                ])
            col_out[c_name] = rows_clean
        cpt_export_series[col] = col_out

    cpt_replicate_series = {
        "grid": cpt_export_grid,
        "min_replicates": int(min_reps),
        "series": cpt_export_series,
    }

    report_data = {
        "schema_version": "4.2",
        "classes": classes,
        "experiment_description": str(experiment_description),
        "highlight_html": highlight_html,
        "interpretations_html": interpretations_html,
        "summary_table_html": summary_table_html,
        "comparison_table_html": comparison_table_html,
        "ols_html": ols_html,
        "charts": features_json_data,
        "cluster_analysis": global_sub.get("cluster_analysis", {}),
        "subset_analyses": subset_analyses,
        "cpt_replicate_series": cpt_replicate_series,
        "summary_means": summary_means_dict,
        "pairwise_stats": pairwise_stats_structured,
        "experiment_events": experiment_events,
        "multichannel_synchrony": multichannel_summary,
    }

    report_data = _clean_for_json(report_data)
    report_json_path = results_path / "report_data.json"
    with open(report_json_path, "w", encoding='utf-8') as f:
        json.dump(report_data, f, indent=2, allow_nan=False)

    if progress_callback:
        progress_callback(100.0)
    gui_log_callback(f"Dados do relatorio salvos em: {report_json_path} ({len(subset_analyses)} subconjuntos de classes pre-calculados)")
    return report_json_path
