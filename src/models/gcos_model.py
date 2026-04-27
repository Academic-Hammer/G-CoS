"""
G-CoS: Gain-aware Cost-sensitive Satisfaction Estimator.

Model formula (Eq. 1 in the paper):
    S_hat = γ · (1 + G)^α / (1 + C)^β

    where C = T · (1 + k_E · E) + k_F · F          (Eq. 2)
      T = log(1 + t / τ_T)                          [Time Cost,        Eq. 3]
      E = log(1 + N_click + r_E · N_qr) / τ_E       [Effort Cost,      Eq. 4]
      F = Sigmoid(k_sig · (n_corr - τ_F))           [Frustration Cost, Eq. 5]
      G = LLM semantic score, normalised to [0, 1]  [Response Quality, Sec. 3]

Corresponds to Section 4 of the paper.
"""

import os
import json
import argparse
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import differential_evolution
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score, mean_squared_error, mean_absolute_error, f1_score

warnings.filterwarnings('ignore')

BASE = Path(__file__).resolve().parents[2]

# ============================================================================
# 1. Helper Functions
# ============================================================================

def safe_pearsonr(y_true, y_pred):
    if np.std(y_pred) < 1e-8 or np.std(y_true) < 1e-8:
        return 0.0
    try:
        r = float(pearsonr(np.asarray(y_true, dtype=float),
                          np.asarray(y_pred, dtype=float)).statistic) # type: ignore
    except Exception:
        return 0.0
    return r if np.isfinite(r) else 0.0


def safe_spearmanr(y_true, y_pred):
    if np.std(y_pred) < 1e-8 or np.std(y_true) < 1e-8:
        return 0.0
    try:
        r = float(np.asarray(spearmanr(y_true, y_pred)[0]).item())
        return r if np.isfinite(r) else 0.0
    except Exception:
        return 0.0


def classify(y_pred):
    """Convert continuous predictions to 1-5 scale."""
    y_cls = np.ones_like(y_pred, dtype=int)
    y_cls[y_pred >= 1.5] = 2
    y_cls[y_pred >= 2.5] = 3
    y_cls[y_pred >= 3.5] = 4
    y_cls[y_pred >= 4.5] = 5
    return y_cls


def compute_all_metrics(y_true, y_pred):
    """Compute all evaluation metrics."""
    y_pred = np.nan_to_num(y_pred, nan=3.0, posinf=5.0, neginf=1.0)
    y_pred_clipped = np.clip(y_pred, 1, 5)
    y_cls_pred = classify(y_pred_clipped)
    y_cls_true = y_true.astype(int)
    return {
        'pcc': safe_pearsonr(y_true, y_pred_clipped),
        'scc': safe_spearmanr(y_true, y_pred_clipped),
        'mse': mean_squared_error(y_true, y_pred_clipped),
        'mae': mean_absolute_error(y_true, y_pred_clipped),
        'acc': accuracy_score(y_cls_true, y_cls_pred),
        'f1_macro': f1_score(y_cls_true, y_cls_pred, average='macro', zero_division=0),
    }


def clip_to_percentile(arr, p=99):
    t = np.percentile(arr, p)
    return np.clip(arr, 0, t)


def to_serializable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_serializable(v) for v in obj]
    if isinstance(obj, (np.integer, np.floating)):
        return float(obj)
    if isinstance(obj, (str, int, float, bool, type(None))):
        return obj
    try:
        return float(obj)
    except Exception:
        return str(obj)


# ============================================================================
# 2. Data Loading
# ============================================================================

def load_data(data_path, semantic_path):
    """
    Load data and integrate G-Eval semantic scores
    
    Args:
        data_path: CSV data file path
        semantic_path: G-Eval score JSON file path
    
    Returns:
        Processed DataFrame
    """
    df = pd.read_csv(data_path)

    df = df[df['data_source'] == 'bingchat'].copy().reset_index(drop=True)
    print(f"Loaded {len(df)} BingChat samples")

    df['s_semantic'] = 0.5

    if os.path.exists(semantic_path):
        print(f"📊 Loading semantic scores from {semantic_path}")
        with open(semantic_path, 'r', encoding='utf-8') as f:
            results = json.load(f)

        if isinstance(results, list) and len(results) > 0:
            df_sem = pd.DataFrame(results)
            print(f"   Found {len(df_sem)} semantic scores")
            
            if 'geval_score' in df_sem.columns:
                print("   Using 'geval_score' field (G-Eval baseline)")
                df_sem['s_semantic'] = (pd.to_numeric(df_sem['geval_score'], errors='coerce') - 1.0) / 4.0
                
            elif 'geval' in df_sem.columns:
                print("   Using 'geval' field")
                df_sem['s_semantic'] = (pd.to_numeric(df_sem['geval'], errors='coerce') - 1.0) / 4.0
                
            elif 's_semantic' in df_sem.columns:
                print("   Using 's_semantic' field")
                df_sem['s_semantic'] = pd.to_numeric(df_sem['s_semantic'], errors='coerce')
                
            elif '综合得分' in df_sem.columns:
                print("   Using '综合得分' field (1-10 scale)")
                df_sem['s_semantic'] = (pd.to_numeric(df_sem['综合得分'], errors='coerce') - 1.0) / 9.0

            if 'index' in df_sem.columns:
                print("   Aligning by 'index' field")
                df_sem = df_sem[['index', 's_semantic']].dropna(subset=['s_semantic'])
                
                df['original_index'] = df.index
                df = df.merge(df_sem, left_on='original_index', right_on='index', how='left', suffixes=('', '_geval'))
                
                df['s_semantic'] = df['s_semantic_geval'].fillna(0.5)
                df.drop(columns=['index', 's_semantic_geval', 'original_index'], inplace=True, errors='ignore')
                
                matched = df['s_semantic'].ne(0.5).sum()
                print(f"   Matched {matched}/{len(df)} samples by index")
                
            else:
                print("   Using positional alignment (no 'index' field)")
                vals = df_sem['s_semantic'].fillna(0.5).tolist()
                padded = (vals[:len(df)] + [0.5] * len(df))[:len(df)]
                df['s_semantic'] = padded
            
            df['s_semantic'] = df['s_semantic'].clip(0, 1)
            
            print(f"\n   📈 Semantic Score Statistics:")
            print(f"      Mean:  {df['s_semantic'].mean():.4f}")
            print(f"      Std:   {df['s_semantic'].std():.4f}")
            print(f"      Range: [{df['s_semantic'].min():.3f}, {df['s_semantic'].max():.3f}]")
            print(f"      Default (0.5): {(df['s_semantic'] == 0.5).sum()}/{len(df)}")
    else:
        print(f"Warning: Semantic file not found: {semantic_path}")
        print(f"   Using default s_semantic = 0.5 for all samples")

    raw_dur = pd.to_numeric(df['total_duration'], errors='coerce').fillna(60000).values
    df['duration_sec'] = clip_to_percentile(raw_dur, 99) / 1000.0
    df['click_count'] = clip_to_percentile(
        pd.to_numeric(df['click_count'], errors='coerce').fillna(0).values, 99)
    df['query_reform_count'] = clip_to_percentile(
        pd.to_numeric(df['query_reform_count'], errors='coerce').fillna(0).values, 99)

    if 'frustration_weight' in df.columns:
        df['correction'] = pd.to_numeric(df['frustration_weight'], errors='coerce').fillna(0).values
    else:
        df['correction'] = 0.0

    def map_task_id(tid):
        if 1 <= tid <= 8:
            return 0
        if 9 <= tid <= 16:
            return 1
        if 17 <= tid <= 24:
            return 2
        return 2

    if 'task_id' in df.columns:
        df['task_code'] = df['task_id'].apply(map_task_id)
    else:
        TASK_MAP = {'FACTUAL': 0, 'MIS_FACTUAL': 1, 'EXPLORATORY': 2}
        df['task_code'] = df['task_type'].str.upper().map(TASK_MAP).fillna(2).astype(int)

    df['y_norm'] = (df['satisfaction'] - 1) / 4.0
    
    print(f"\nData loading complete!")
    return df


# ============================================================================
# 3. Model Classes
# ============================================================================
class AblationModelBase:
    def __init__(self, df: pd.DataFrame, name: str = 'Base'):
        self.name = name
        self.df = df
        self.param_names = []
        self.bounds = []

        self.y = df['satisfaction'].to_numpy(dtype=float)
        self.y_norm = df['y_norm'].to_numpy(dtype=float)
        self.dur = df['duration_sec'].to_numpy(dtype=float)
        self.hid = df['click_count'].to_numpy(dtype=float)
        self.ref = df['query_reform_count'].to_numpy(dtype=float)
        self.cor = df['correction'].to_numpy(dtype=float)
        self.sem = df['s_semantic'].to_numpy(dtype=float)
        self.task_codes = df['task_code'].to_numpy(dtype=int)

        self._build_bounds()

    def _build_bounds(self):
        raise NotImplementedError

    def _extract(self, p):
        return {n: p[i] for i, n in enumerate(self.param_names)}

    def compute_score(self, p, idx):
        raise NotImplementedError

    def optimize(self, train_idx, seed=2024):
        target = self.y[train_idx]

        def objective(params):
            try:
                p = self._extract(params)
                y_pred = self.compute_score(p, train_idx)
                if np.std(y_pred) < 1e-8:
                    return 1e6
                
                # Base loss
                pcc = float(safe_pearsonr(target, y_pred))
                mse = np.mean((target - y_pred) ** 2)
                return 0.6 * (1 - pcc) + 0.4 * (mse / 4.0)
            except Exception:
                return 1e6

        res = differential_evolution(
            objective,
            self.bounds,
            maxiter=500,
            popsize=25,
            seed=seed,
            polish=True,
            tol=1e-7,
            atol=1e-7, # type: ignore
        )
        return res.x

    def predict(self, p, idx):
        return self.compute_score(self._extract(p), idx)


class FullModel(AblationModelBase):
    """Full Model with all components (T_max removed: T = log(1 + t/tau_T))"""

    def _build_bounds(self):
        self.param_names = [
            'tau_T',
            'tau_E', 'w_reform', 'k_E',
            'w_F', 'k_sig', 'F_mid',
            'gamma', 'alpha', 'beta'
        ]
        self.bounds = [
            (10, 250),                          # tau_T: wider range for unnormalized T
            (0.5, 10.0), (0.0, 10.0), (0.0, 5.0),  # tau_E, w_reform, k_E
            (0.1, 6.0), (1.0, 50.0), (0.1, 2.0),  # w_F, k_sig, F_mid
            (1.0, 5.0), (0.1, 3.0), (0.1, 3.0)     # gamma, alpha, beta
        ]

    def compute_score(self, p, idx):
        T = np.log(1 + self.dur[idx] / p['tau_T'])

        E = np.log(1 + self.hid[idx] + p['w_reform'] * self.ref[idx]) / p['tau_E']

        Cost = T * (1 + p['k_E'] * E) + p['w_F'] * (1 / (1 + np.exp(-p['k_sig'] * (self.cor[idx] - p['F_mid']))))
        Gain = np.power(1 + self.sem[idx], p['alpha'])

        ratio = Gain / np.power(1 + Cost, p['beta'])
        return np.clip(p['gamma'] * ratio, 1, 5)


class Model_NoT(AblationModelBase):
    """w/o Time - Set T=1 (constant) to maintain formula structure"""

    def _build_bounds(self):
        self.param_names = [
            'tau_E', 'w_reform', 'k_E',
            'w_F', 'k_sig', 'F_mid',
            'gamma', 'alpha', 'beta'
        ]
        self.bounds = [
            (0.5, 10.0), (0.0, 10.0), (0.0, 5.0),
            (0.1, 10.0), (1.0, 50.0), (0.1, 2.0),
            (1.0, 6.0), (0.1, 3.0), (0.1, 3.0)
        ]

    def compute_score(self, p, idx):
        # T = 1 (constant, no temporal effect)
        E = np.log(1 + self.hid[idx] + p['w_reform'] * self.ref[idx]) / p['tau_E']
        F = 1 / (1 + np.exp(-p['k_sig'] * (self.cor[idx] - p['F_mid'])))

        # Cost = T * (1 + k_E * E) + w_F * F, with T=1
        Cost = 1 * (1 + p['k_E'] * E) + p['w_F'] * F  # = 1 + k_E*E + w_F*F
        Gain = np.power(1 + self.sem[idx], p['alpha'])

        ratio = Gain / np.power(1 + Cost, p['beta'])
        return np.clip(p['gamma'] * ratio, 1, 5)


class Model_NoE(AblationModelBase):
    """w/o Effort - Set E=0 (constant) to maintain formula structure"""

    def _build_bounds(self):
        self.param_names = [
            'tau_T',
            'w_F', 'k_sig', 'F_mid',
            'gamma', 'alpha', 'beta'
        ]
        self.bounds = [
            (10, 250),
            (0.1, 10.0), (1.0, 50.0), (0.1, 2.0),
            (1.0, 6.0), (0.1, 3.0), (0.1, 3.0)
        ]

    def compute_score(self, p, idx):
        T = np.log(1 + self.dur[idx] / p['tau_T'])
        # E = 0 (constant, no effort effect)
        F = 1 / (1 + np.exp(-p['k_sig'] * (self.cor[idx] - p['F_mid'])))

        # Cost = T * (1 + k_E * E) + w_F * F, with E=0
        Cost = T * (1 + 0) + p['w_F'] * F  # = T + w_F*F
        Gain = np.power(1 + self.sem[idx], p['alpha'])

        ratio = Gain / np.power(1 + Cost, p['beta'])
        return np.clip(p['gamma'] * ratio, 1, 5)


class Model_NoF(AblationModelBase):
    """w/o Frustration - Set F=0 (constant) to maintain formula structure"""

    def _build_bounds(self):
        self.param_names = [
            'tau_T',
            'tau_E', 'w_reform', 'k_E',
            'gamma', 'alpha', 'beta'
        ]
        self.bounds = [
            (10, 250),
            (0.5, 10.0), (0.0, 10.0), (0.0, 5.0),
            (1.0, 6.0), (0.1, 3.0), (0.1, 3.0)
        ]

    def compute_score(self, p, idx):
        T = np.log(1 + self.dur[idx] / p['tau_T'])
        E = np.log(1 + self.hid[idx] + p['w_reform'] * self.ref[idx]) / p['tau_E']
        # F = 0 (constant, no frustration effect)

        # Cost = T * (1 + k_E * E) + w_F * F, with F=0
        Cost = T * (1 + p['k_E'] * E) + 0  # = T * (1 + k_E*E)
        Gain = np.power(1 + self.sem[idx], p['alpha'])

        ratio = Gain / np.power(1 + Cost, p['beta'])
        return np.clip(p['gamma'] * ratio, 1, 5)


class Model_NoS(AblationModelBase):
    """w/o Semantic (Cost Only)"""

    def _build_bounds(self):
        self.param_names = [
            'tau_T',
            'tau_E', 'w_reform', 'k_E',
            'w_F', 'k_sig', 'F_mid',
            'gamma', 'beta'
        ]
        self.bounds = [
            (10, 250),
            (0.5, 10.0), (0.0, 10.0), (0.0, 5.0),
            (0.1, 10.0), (1.0, 50.0), (0.1, 2.0),
            (1.0, 6.0), (0.1, 3.0)
        ]

    def compute_score(self, p, idx):
        T = np.log(1 + self.dur[idx] / p['tau_T'])

        E = np.log(1 + self.hid[idx] + p['w_reform'] * self.ref[idx]) / p['tau_E']

        T_eff = T * (1 + p['k_E'] * E)
        F = 1 / (1 + np.exp(-p['k_sig'] * (self.cor[idx] - p['F_mid'])))

        Cost = T_eff + p['w_F'] * F
        ratio = 1.0 / np.power(1 + Cost, p['beta'])
        return np.clip(p['gamma'] * ratio, 1, 5)


class Model_NoGamma(AblationModelBase):
    """w/o Gamma: train on normalized [0,1], rescale to [1,5]"""

    def _build_bounds(self):
        self.param_names = [
            'tau_T',
            'tau_E', 'w_reform', 'k_E',
            'w_F', 'k_sig', 'F_mid',
            'alpha', 'beta'
        ]
        self.bounds = [
            (10, 250),
            (0.5, 10.0), (0.0, 10.0), (0.0, 5.0),
            (0.1, 10.0), (1.0, 50.0), (0.1, 2.0),
            (0.1, 3.0), (0.1, 3.0)
        ]

    def compute_score(self, p, idx):
        T = np.log(1 + self.dur[idx] / p['tau_T'])

        E = np.log(1 + self.hid[idx] + p['w_reform'] * self.ref[idx]) / p['tau_E']

        T_eff = T * (1 + p['k_E'] * E)
        F = 1 / (1 + np.exp(-p['k_sig'] * (self.cor[idx] - p['F_mid'])))

        Cost = T_eff + p['w_F'] * F
        Gain = np.power(1 + self.sem[idx], p['alpha'])

        ratio_norm = Gain / np.power(1 + Cost, p['beta'])
        return np.clip(1 + 4 * ratio_norm, 1, 5)


class Model_GainOnly(AblationModelBase):
    """Gain Only (no Cost)"""

    def _build_bounds(self):
        self.param_names = ['gamma', 'alpha']
        self.bounds = [(1.0, 6.0), (0.1, 3.0)]

    def compute_score(self, p, idx):
        Gain = np.power(1 + self.sem[idx], p['alpha'])
        return np.clip(p['gamma'] * Gain, 1, 5)


# ============================================================================
# 4. Cross-Validation
# ============================================================================

def run_cross_validation(model_class, df, n_folds=5, seed=2024):
    """Run K-fold cross-validation"""
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    
    fold_params = []
    fold_metrics = []
    
    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(df)):
        print(f"\n  Fold {fold_idx + 1}/{n_folds}...", end=" ")
        
        # Initialize model
        model = model_class(df)
        
        # Optimize on train set
        params = model.optimize(train_idx, seed=seed + fold_idx)
        fold_params.append(params)
        
        # Predict on test set
        y_pred = model.predict(params, test_idx)
        y_true = df.iloc[test_idx]['satisfaction'].values
        
        # Compute metrics
        metrics = compute_all_metrics(y_true, y_pred)
        fold_metrics.append(metrics)
        
        print(f"PCC={metrics['pcc']:.4f}, ACC={metrics['acc']:.4f}")
    
    # Aggregate results
    params_mean = np.mean(fold_params, axis=0).tolist()
    params_std = np.std(fold_params, axis=0).tolist()
    
    metrics_mean = {k: np.mean([m[k] for m in fold_metrics]) for k in fold_metrics[0]}
    metrics_std = {k: np.std([m[k] for m in fold_metrics]) for k in fold_metrics[0]}
    
    return {
        'params_mean': params_mean,
        'params_std': params_std,
        'metrics_mean': metrics_mean,
        'metrics_std': metrics_std,
        'fold_params': fold_params,
        'fold_metrics': fold_metrics
    }


# ============================================================================
# 5. Main Experiment
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='G-CoS with G-Eval Integration')
    parser.add_argument('--data', type=str,
        default=str(BASE / 'data' / 'behavior_sessions.csv'),
        help='Path to behavioral data CSV file')
    parser.add_argument('--semantic', type=str,
        default=str(BASE / 'data' / 'semantic_scores.json'),
        help='Path to semantic scores JSON file')
    parser.add_argument('--output', type=str, default=str(BASE / 'outputs'), help='Output directory')
    parser.add_argument('--folds', type=int, default=5, help='Number of CV folds')
    parser.add_argument('--seed', type=int, default=2024, help='Random seed')

    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    
    print("=" * 80)
    print("G-CoS - G-Eval Integration")
    print("=" * 80)
    print(f"\nData file: {args.data}")
    print(f"Semantic file: {args.semantic}")
    print(f"Output directory: {args.output}")
    print(f"CV folds: {args.folds}")
    
    # Load data
    print("\n" + "=" * 80)
    print("Loading Data")
    print("=" * 80)
    df = load_data(args.data, args.semantic)
    
    # Models to evaluate
    models = [
        ('G-CoS (Full)', FullModel),
        ('w/o Time', Model_NoT),
        ('w/o Effort', Model_NoE),
        ('w/o Frustration', Model_NoF),
        ('w/o Gain (G)', Model_NoS),
        ('w/o Baseline Satisfaction (γ)', Model_NoGamma),
        ('w/o Cost (C)', Model_GainOnly),
    ]
    
    # Run experiments
    results = {}
    
    print("\n" + "=" * 80)
    print("Running Cross-Validation")
    print("=" * 80)
    
    for model_name, model_class in models:
        print(f"\n🔹 {model_name}")
        
        cv_results = run_cross_validation(
            model_class, df, 
            n_folds=args.folds, 
            seed=args.seed
        )
        
        results[model_name] = cv_results
    
    # Print summary
    print("\n" + "=" * 80)
    print("Results Summary")
    print("=" * 80)
    
    print(f"\n{'Model':<25} {'PCC':>12} {'SCC':>12} {'MSE':>10} {'ACC':>12}")
    print("-" * 73)
    
    for model_name in results:
        metrics_mean = results[model_name]['metrics_mean']
        metrics_std = results[model_name]['metrics_std']

        print(f"{model_name:<25} "
              f"{metrics_mean['pcc']:>6.4f}±{metrics_std['pcc']:>4.4f}  "
              f"{metrics_mean['scc']:>6.4f}±{metrics_std['scc']:>4.4f}  "
              f"{metrics_mean['mse']:>10.4f} "
              f"{metrics_mean['acc']:>6.4f}±{metrics_std['acc']:>4.4f}")

    
    # Save results
    output_file = os.path.join(args.output, 'results_gcos.json')
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(to_serializable(results), f, indent=2, ensure_ascii=False)
    
    print(f"\nResults saved to {output_file}")
    
    # Save parameter summary
    param_file = os.path.join(args.output, 'parameters_gcos.txt')
    with open(param_file, 'w', encoding='utf-8') as f:
        f.write("G-CoS - G-Eval Integration - Parameter Summary\n")
        f.write("=" * 80 + "\n\n")
        
        for model_name in results:
            f.write(f"\n{model_name}\n")
            f.write("-" * 40 + "\n")
            
            model_class = dict(models)[model_name]
            model_tmp = model_class(df)
            param_names = model_tmp.param_names
            
            params_mean = results[model_name]['params_mean']
            params_std = results[model_name]['params_std']
            
            for i, name in enumerate(param_names):
                f.write(f"{name:<15}: {params_mean[i]:>10.4f} ± {params_std[i]:.4f}\n")
            
            f.write("\nMetrics:\n")
            metrics_mean = results[model_name]['metrics_mean']
            metrics_std = results[model_name]['metrics_std']
            
            for metric in ['pcc', 'scc', 'mse', 'acc']:
                f.write(f"{metric.upper():<15}: {metrics_mean[metric]:>10.4f} ± {metrics_std[metric]:.4f}\n")
    
    print(f"Parameters saved to {param_file}")
    
    print("\n" + "=" * 80)
    print("Experiment Complete!")
    print("=" * 80)


if __name__ == '__main__':
    main()
