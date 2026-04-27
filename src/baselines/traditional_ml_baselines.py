"""
Baseline experiments for the G-CoS paper.

Implements the following baselines for user satisfaction prediction:
  - Traditional ML: Ridge, Random Forest, XGBoost, MLP
  - Sequence models: LSTM, Transformer
  - G-CoS (for reference, same implementation as gcos_model.py)

Significance testing uses sample-level paired bootstrap (B = 10,000),
following Efron & Tibshirani (1993) and Sakai (2006, SIGIR).

Corresponds to Table 3 of the paper.
"""

import os
import json
import ast
import argparse
import warnings
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Any, Dict, List, Tuple, Optional, cast

from scipy.stats import pearsonr, spearmanr
from scipy.optimize import differential_evolution
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import (
    accuracy_score, mean_squared_error, mean_absolute_error, f1_score
)

xgb: Any = None
try:
    import xgboost as _xgb
    xgb = _xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

torch: Any = None
nn: Any = None
optim: Any = None
TensorDataset: Any = None
DataLoader: Any = None

try:
    import torch as _torch
    import torch.nn as _nn
    import torch.optim as _optim
    from torch.utils.data import TensorDataset as _TensorDataset, DataLoader as _DataLoader
    torch = _torch
    nn = _nn
    optim = _optim
    TensorDataset = _TensorDataset
    DataLoader = _DataLoader
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print("PyTorch not installed. LSTM/Transformer will fallback to MLP.")

warnings.filterwarnings('ignore')


# ============================================================================
# Helper Functions
# ============================================================================

def safe_pearsonr(y_true, y_pred):
    if np.std(y_pred) < 1e-8 or np.std(y_true) < 1e-8:
        return 0.0
    try:
        r, _ = pearsonr(y_true, y_pred)
        r = cast(float, r)
        return r if not np.isnan(r) else 0.0
    except:
        return 0.0


def safe_spearmanr(y_true, y_pred):
    if np.std(y_pred) < 1e-8 or np.std(y_true) < 1e-8:
        return 0.0
    try:
        r, _ = spearmanr(y_true, y_pred)
        r = cast(float, r)
        return r if not np.isnan(r) else 0.0
    except:
        return 0.0


def classify(y_pred):
    y_cls = np.ones_like(y_pred, dtype=int)
    y_cls[y_pred >= 1.5] = 2
    y_cls[y_pred >= 2.5] = 3
    y_cls[y_pred >= 3.5] = 4
    y_cls[y_pred >= 4.5] = 5
    return y_cls


def compute_all_metrics(y_true, y_pred):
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


def clip_pred(y_pred):
    """Standardize raw predictions: handle NaN/Inf and clip to [1, 5]."""
    y_pred = np.nan_to_num(y_pred, nan=3.0, posinf=5.0, neginf=1.0)
    return np.clip(y_pred, 1, 5)


def clip_to_percentile(arr, p=99):
    t = np.percentile(arr, p)
    return np.clip(arr, 0, t)


def to_serializable(obj):
    if obj is None: return None
    if hasattr(obj, 'item'): return obj.item()
    if isinstance(obj, np.ndarray): return obj.tolist()
    if isinstance(obj, dict): return {k: to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return [to_serializable(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)): return obj
    try: return float(obj)
    except: return str(obj)


# ============================================================================
# Sample-Level Paired Bootstrap Significance Test
# ============================================================================

def paired_bootstrap_test(y_true, y_pred_ours, y_pred_base,
                          metric, n_resamples=10000, seed=2024):
    """
    Paired bootstrap hypothesis test at the sample level.

    Args:
        y_true:       Ground truth, shape (n_samples,)
        y_pred_ours:  Per-sample predictions from our system
        y_pred_base:  Per-sample predictions from baseline
        metric:       'pcc', 'scc', or 'mse'
        n_resamples:  Number of bootstrap iterations (default 10,000)
        seed:         Random seed

    Returns:
        dict with p_value, sig, delta_observed, metric_ours, metric_base
    """
    rng = np.random.RandomState(seed)
    n = len(y_true)
    assert len(y_pred_ours) == n == len(y_pred_base)

    if metric == 'pcc':
        fn = lambda yt, yp: safe_pearsonr(yt, yp)
        higher_is_better = True
    elif metric == 'scc':
        fn = lambda yt, yp: safe_spearmanr(yt, yp)
        higher_is_better = True
    elif metric == 'mse':
        fn = lambda yt, yp: mean_squared_error(yt, np.clip(yp, 1, 5))
        higher_is_better = False
    else:
        raise ValueError(f"Unsupported metric: {metric}")

    obs_ours = float(fn(y_true, y_pred_ours))
    obs_base = float(fn(y_true, y_pred_base))
    delta_obs = (obs_ours - obs_base) if higher_is_better else (obs_base - obs_ours)

    count_not_better = 0
    for _ in range(n_resamples):
        idx = rng.randint(0, n, size=n)
        s_ours = float(fn(y_true[idx], y_pred_ours[idx]))
        s_base = float(fn(y_true[idx], y_pred_base[idx]))
        delta = (s_ours - s_base) if higher_is_better else (s_base - s_ours)
        if delta <= 0:
            count_not_better += 1

    p_value = (count_not_better + 1) / (n_resamples + 1)

    if p_value < 0.01:   sig = '**'
    elif p_value < 0.05: sig = '*'
    else:                 sig = ''

    return {
        'p_value': p_value, 'sig': sig,
        'delta_observed': delta_obs,
        'metric_ours': obs_ours, 'metric_base': obs_base,
        'n_resamples': n_resamples,
    }


# ============================================================================
# Data Loading
# ============================================================================

def load_data(data_path: str, semantic_path: str) -> pd.DataFrame:
    """Load and preprocess dataset with semantic scores."""
    df = pd.read_csv(data_path)
    df = df[df['data_source'] == 'bingchat'].copy().reset_index(drop=True)

    df['s_semantic'] = 0.5

    if os.path.exists(semantic_path):
        with open(semantic_path, 'r', encoding='utf-8') as f:
            results = json.load(f)
        if isinstance(results, dict) and 'results' in results:
            results = results['results']
        if isinstance(results, list) and len(results) > 0:
            df_sem = pd.DataFrame(results)

            if 'geval_score' in df_sem.columns:
                df_sem['s_semantic'] = (pd.to_numeric(df_sem['geval_score'], errors='coerce') - 1.0) / 4.0
            elif 'geval' in df_sem.columns:
                df_sem['s_semantic'] = (pd.to_numeric(df_sem['geval'], errors='coerce') - 1.0) / 4.0
            elif 's_semantic' in df_sem.columns:
                df_sem['s_semantic'] = pd.to_numeric(df_sem['s_semantic'], errors='coerce')

            if 'index' in df_sem.columns:
                df_sem = df_sem[['index', 's_semantic']].dropna(subset=['s_semantic'])
                df['original_index'] = df.index
                df = df.merge(df_sem, left_on='original_index', right_on='index',
                              how='left', suffixes=('', '_geval'))
                df['s_semantic'] = df['s_semantic_geval'].fillna(0.5)
                df.drop(columns=['index', 's_semantic_geval', 'original_index'],
                        inplace=True, errors='ignore')
            else:
                vals = df_sem['s_semantic'].fillna(0.5).tolist()
                padded = (vals[:len(df)] + [0.5] * len(df))[:len(df)]
                df['s_semantic'] = padded

            df['s_semantic'] = df['s_semantic'].clip(0, 1)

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

    return df


def prepare_features(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    behavioral_features = ['duration_sec', 'click_count', 'query_reform_count', 'correction']
    semantic_features = ['s_semantic']
    X = np.hstack([df[behavioral_features].values, df[semantic_features].values])
    y = df['satisfaction'].to_numpy()
    feature_names = behavioral_features + semantic_features
    return X, y, feature_names


def prepare_sequences(df: pd.DataFrame, max_seq_len: int = 200):
    """Prepare sequence data for LSTM/Transformer models."""
    if 'behavior_sequence' not in df.columns:
        return None, None, None, 0

    ACTION_VOCAB = {
        'BEGIN_BROWSING': 1, 'MOUSE_MOVE': 2, 'CLICK': 3, 'SCROLL': 4,
        'QUERY': 5, 'ANSWER_SHOW': 6, 'ANSWER_HIDE': 7, 'SELECT_TEXT': 8,
        'END_SESSION': 9, '<PAD>': 0
    }

    n_samples = len(df)
    n_features = 5
    X_seq = np.zeros((n_samples, max_seq_len, n_features))
    seq_lengths = np.zeros(n_samples, dtype=int)
    semantic_features = df['s_semantic'].to_numpy().reshape(-1, 1)

    valid_sequences = 0
    for idx, row in df.iterrows():
        try:
            if pd.isna(row['behavior_sequence']):
                seq_lengths[idx] = 1
                continue
            if isinstance(row['behavior_sequence'], list):
                seq = row['behavior_sequence']
            elif isinstance(row['behavior_sequence'], str):
                seq = ast.literal_eval(row['behavior_sequence'])
            else:
                seq_lengths[idx] = 1
                continue
            if len(seq) == 0:
                seq_lengths[idx] = 1
                continue

            actual_len = min(len(seq), max_seq_len)
            seq_lengths[idx] = actual_len
            if actual_len > 1:
                valid_sequences += 1

            for t, action in enumerate(seq[:max_seq_len]):
                action_type = action.get('action', 'MOUSE_MOVE')
                X_seq[idx, t, 0] = ACTION_VOCAB.get(action_type, 2)
                X_seq[idx, t, 1] = np.log1p(action.get('duration', 0.0))
                x_val = action.get('x', 0.0)
                y_val = action.get('y', 0.0)
                X_seq[idx, t, 2] = x_val / 1000.0 if x_val else 0.0
                X_seq[idx, t, 3] = y_val / 1000.0 if y_val else 0.0
                sd = action.get('scroll_delta', 0.0)
                X_seq[idx, t, 4] = sd / 100.0 if sd else 0.0
        except Exception:
            seq_lengths[idx] = 1
            continue

    if valid_sequences < n_samples * 0.1:
        return None, None, None, len(ACTION_VOCAB)

    return X_seq, seq_lengths, semantic_features, len(ACTION_VOCAB)


# ============================================================================
# PyTorch Sequence Models
# ============================================================================

if HAS_TORCH:
    class LSTMWithSemantic(nn.Module):
        def __init__(self, seq_input_size=5, semantic_size=1,
                     hidden_size=64, num_layers=2, dropout=0.3):
            super().__init__()
            self.lstm = nn.LSTM(seq_input_size, hidden_size, num_layers,
                                batch_first=True,
                                dropout=dropout if num_layers > 1 else 0)
            self.semantic_fc = nn.Linear(semantic_size, 16)
            self.fc = nn.Sequential(
                nn.Linear(hidden_size + 16, 32), nn.ReLU(),
                nn.Dropout(0.3), nn.Linear(32, 1))

        def forward(self, x_seq, lengths, x_semantic):
            packed = nn.utils.rnn.pack_padded_sequence(
                x_seq, lengths.cpu(), batch_first=True, enforce_sorted=False)
            _, (hidden, _) = self.lstm(packed)
            seq_repr = hidden[-1]
            sem_repr = torch.relu(self.semantic_fc(x_semantic))
            return self.fc(torch.cat([seq_repr, sem_repr], dim=1)).squeeze()

    class TransformerWithSemantic(nn.Module):
        def __init__(self, seq_input_size=5, semantic_size=1,
                     d_model=64, nhead=4, num_layers=2, dropout=0.3):
            super().__init__()
            if d_model % nhead != 0:
                d_model = ((d_model // nhead) + 1) * nhead
            self.d_model = d_model
            self.input_proj = nn.Linear(seq_input_size, d_model)
            self.pos_embed = nn.Parameter(torch.randn(1, 500, d_model) * 0.02)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model, nhead, d_model * 4, dropout, batch_first=True)
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
            self.semantic_fc = nn.Linear(semantic_size, 16)
            self.fc = nn.Sequential(
                nn.Linear(d_model + 16, 32), nn.ReLU(),
                nn.Dropout(0.3), nn.Linear(32, 1))

        def forward(self, x_seq, lengths, x_semantic):
            batch_size, seq_len, _ = x_seq.shape
            x = self.input_proj(x_seq) + self.pos_embed[:, :seq_len, :]
            mask = torch.arange(seq_len, device=x.device)[None, :] >= lengths[:, None]
            x = self.transformer(x, src_key_padding_mask=mask)
            valid = (~mask).unsqueeze(-1).float()
            seq_repr = (x * valid).sum(1) / valid.sum(1).clamp(min=1)
            sem_repr = torch.relu(self.semantic_fc(x_semantic))
            return self.fc(torch.cat([seq_repr, sem_repr], dim=1)).squeeze()

    def train_model(model, X_seq_tr, len_tr, X_sem_tr, y_tr,
                    X_seq_val, len_val, X_sem_val, y_val,
                    epochs=50, batch_size=32, lr=0.001, device='cpu'):
        model = model.to(device)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

        dataset = TensorDataset(
            torch.FloatTensor(X_seq_tr), torch.LongTensor(len_tr),
            torch.FloatTensor(X_sem_tr), torch.FloatTensor(y_tr))
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        best_loss, patience, counter, best_state = float('inf'), 10, 0, None
        for epoch in range(epochs):
            model.train()
            for b_seq, b_len, b_sem, b_y in loader:
                b_seq, b_len = b_seq.to(device), b_len.to(device)
                b_sem, b_y = b_sem.to(device), b_y.to(device)
                optimizer.zero_grad()
                loss = criterion(model(b_seq, b_len, b_sem), b_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            model.eval()
            with torch.no_grad():
                v_seq = torch.FloatTensor(X_seq_val).to(device)
                v_len = torch.LongTensor(len_val).to(device)
                v_sem = torch.FloatTensor(X_sem_val).to(device)
                v_y = torch.FloatTensor(y_val).to(device)
                val_loss = criterion(model(v_seq, v_len, v_sem), v_y).item()

            if val_loss < best_loss:
                best_loss, counter = val_loss, 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                counter += 1
                if counter >= patience:
                    break

        if best_state:
            model.load_state_dict(best_state)
        return model


# ============================================================================
# G-CoS Model
# ============================================================================

class GCoSModel:
    def __init__(self, df):
        self.y   = df['satisfaction'].to_numpy(dtype=float)
        self.dur = df['duration_sec'].to_numpy(dtype=float)
        self.hid = df['click_count'].to_numpy(dtype=float)
        self.ref = df['query_reform_count'].to_numpy(dtype=float)
        self.cor = df['correction'].to_numpy(dtype=float)
        self.sem = df['s_semantic'].to_numpy(dtype=float)

        self.param_names = [
            'tau_T', 'tau_E', 'w_reform', 'k_E',
            'w_F', 'k_sig', 'F_mid',
            'gamma', 'alpha', 'beta',
        ]
        self.bounds = [
            (10, 250), (0.5, 10.0), (0.0, 10.0), (0.0, 5.0),
            (0.1, 6.0), (1.0, 50.0), (0.1, 2.0),
            (1.0, 5.0), (0.1, 3.0), (0.1, 3.0),
        ]

    def _extract(self, params):
        return {n: params[i] for i, n in enumerate(self.param_names)}

    def compute_score(self, p, idx):
        T = np.log(1 + self.dur[idx] / p['tau_T'])
        E = np.log(1 + self.hid[idx] + p['w_reform'] * self.ref[idx]) / p['tau_E']
        F = 1 / (1 + np.exp(-p['k_sig'] * (self.cor[idx] - p['F_mid'])))
        Cost = T * (1 + p['k_E'] * E) + p['w_F'] * F
        Gain = np.power(1 + self.sem[idx], p['alpha'])
        return np.clip(p['gamma'] * Gain / np.power(1 + Cost, p['beta']), 1, 5)

    def optimize(self, train_idx, seed=2024):
        target = self.y[train_idx]
        def objective(params):
            try:
                p = self._extract(params)
                y_pred = self.compute_score(p, train_idx)
                if np.std(y_pred) < 1e-8: return 1e6
                pcc = float(safe_pearsonr(target, y_pred))
                mse = np.mean((target - y_pred) ** 2)
                return 0.6 * (1 - pcc) + 0.4 * (mse / 4.0)
            except: return 1e6
        res = differential_evolution(objective, self.bounds,
                                     maxiter=500, popsize=25,
                                     seed=seed, polish=True)
        return res.x

    def predict(self, params, idx):
        """Return clipped per-sample predictions (for bootstrap test)."""
        p = self._extract(params)
        return clip_pred(self.compute_score(p, idx))

    def evaluate(self, params, test_idx):
        y_pred = self.predict(params, test_idx)
        return compute_all_metrics(self.y[test_idx], y_pred)


# ============================================================================
# Baseline Runner
# ============================================================================

class BaselineRunner:
    """
    Executes baseline methods with K-fold cross-validation.
    Each method returns (metrics, predictions) tuple for fair comparison.
    """
    def __init__(self, X, y, feature_names, df=None, seed=2024):
        self.X = X
        self.y = y
        self.feature_names = feature_names
        self.df = df
        self.seed = seed

        self.X_seq = self.seq_lengths = self.semantic_features = None
        if df is not None and HAS_TORCH:
            self.X_seq, self.seq_lengths, self.semantic_features, _ = \
                prepare_sequences(df, max_seq_len=200)

    def _ret(self, y_true, y_pred_raw):
        """Standardize output format: (metrics, clipped_predictions)."""
        y_pred = clip_pred(y_pred_raw)
        return compute_all_metrics(y_true, y_pred), y_pred

    # ------ baselines ------

    def run_ridge(self, train_idx, test_idx, fold_seed):
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(self.X[train_idx])
        Xte = scaler.transform(self.X[test_idx])
        model = Ridge(alpha=1.0, random_state=fold_seed)
        model.fit(Xtr, self.y[train_idx])
        return self._ret(self.y[test_idx], model.predict(Xte))

    def run_random_forest(self, train_idx, test_idx, fold_seed):
        model = RandomForestRegressor(n_estimators=100, max_depth=10,
                                       random_state=fold_seed)
        model.fit(self.X[train_idx], self.y[train_idx])
        return self._ret(self.y[test_idx], model.predict(self.X[test_idx]))

    def run_xgboost(self, train_idx, test_idx, fold_seed):
        if not HAS_XGBOOST:
            return None
        model = xgb.XGBRegressor(n_estimators=100, max_depth=5,
                                  learning_rate=0.1,
                                  random_state=fold_seed, verbosity=0)
        model.fit(self.X[train_idx], self.y[train_idx])
        return self._ret(self.y[test_idx], model.predict(self.X[test_idx]))

    def run_mlp(self, train_idx, test_idx, fold_seed):
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(self.X[train_idx])
        Xte = scaler.transform(self.X[test_idx])
        model = MLPRegressor(
            hidden_layer_sizes=(64, 32), alpha=0.01, max_iter=500,
            early_stopping=True, random_state=fold_seed, verbose=False)
        model.fit(Xtr, self.y[train_idx])
        return self._ret(self.y[test_idx], model.predict(Xte))

    def run_lstm(self, train_idx, test_idx, fold_seed):
        if not HAS_TORCH or self.X_seq is None:
            return self.run_mlp(train_idx, test_idx, fold_seed)

        if self.seq_lengths is None or self.semantic_features is None:
            return self.run_mlp(train_idx, test_idx, fold_seed)

        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        train_size = int(0.9 * len(train_idx))
        t_idx, v_idx = train_idx[:train_size], train_idx[train_size:]

        model = LSTMWithSemantic()
        model = train_model(
            model,
            self.X_seq[t_idx], self.seq_lengths[t_idx],
            self.semantic_features[t_idx], self.y[t_idx],
            self.X_seq[v_idx], self.seq_lengths[v_idx],
            self.semantic_features[v_idx], self.y[v_idx],
            epochs=50, batch_size=32, lr=0.001, device=device)

        model.eval()
        with torch.no_grad():
            te_seq = torch.FloatTensor(self.X_seq[test_idx]).to(device)
            te_len = torch.LongTensor(self.seq_lengths[test_idx]).to(device)
            te_sem = torch.FloatTensor(self.semantic_features[test_idx]).to(device)
            y_pred = model(te_seq, te_len, te_sem).cpu().numpy()
        return self._ret(self.y[test_idx], y_pred)

    def run_transformer(self, train_idx, test_idx, fold_seed):
        if not HAS_TORCH or self.X_seq is None:
            return self.run_mlp(train_idx, test_idx, fold_seed)

        if self.seq_lengths is None or self.semantic_features is None:
            return self.run_mlp(train_idx, test_idx, fold_seed)

        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        train_size = int(0.9 * len(train_idx))
        t_idx, v_idx = train_idx[:train_size], train_idx[train_size:]

        model = TransformerWithSemantic()
        model = train_model(
            model,
            self.X_seq[t_idx], self.seq_lengths[t_idx],
            self.semantic_features[t_idx], self.y[t_idx],
            self.X_seq[v_idx], self.seq_lengths[v_idx],
            self.semantic_features[v_idx], self.y[v_idx],
            epochs=50, batch_size=32, lr=0.001, device=device)

        model.eval()
        with torch.no_grad():
            te_seq = torch.FloatTensor(self.X_seq[test_idx]).to(device)
            te_len = torch.LongTensor(self.seq_lengths[test_idx]).to(device)
            te_sem = torch.FloatTensor(self.semantic_features[test_idx]).to(device)
            y_pred = model(te_seq, te_len, te_sem).cpu().numpy()
        return self._ret(self.y[test_idx], y_pred)


# ============================================================================
# Experiment Runner  (collects per-sample predictions)
# ============================================================================

def run_cv_experiment(method_fn, kf, n_samples, seed):
    """
    Run K-fold CV and collect per-sample predictions.

    Each sample appears in exactly one test fold, so at the end
    all_preds[i] is the prediction for sample i made by a model
    that was NOT trained on sample i.
    """
    fold_results = []
    all_preds = np.full(n_samples, np.nan)

    for fold, (train_idx, test_idx) in enumerate(kf.split(np.zeros(n_samples))):
        out = method_fn(train_idx, test_idx, seed + fold)
        if out is None:
            return None

        metrics, y_pred = out
        fold_results.append(metrics)
        all_preds[test_idx] = y_pred

    assert not np.any(np.isnan(all_preds)), \
        "Bug: some samples have no prediction after CV"

    stats = {}
    for k in fold_results[0]:
        vals = [r[k] for r in fold_results]
        stats[k] = {'mean': np.mean(vals), 'std': np.std(vals), 'values': vals}

    return {'fold_results': fold_results, 'stats': stats, 'predictions': all_preds}


def run_gcos_cv(df, kf, seed):
    """Run G-CoS with CV, collecting per-sample predictions."""
    model = GCoSModel(df)
    n = len(df)
    fold_results, fold_params = [], []
    all_preds = np.full(n, np.nan)

    for fold, (train_idx, test_idx) in enumerate(kf.split(np.zeros(n))):
        params = model.optimize(train_idx, seed=seed + fold)
        metrics = model.evaluate(params, test_idx)
        fold_results.append(metrics)
        fold_params.append(model._extract(params))
        all_preds[test_idx] = model.predict(params, test_idx)

    assert not np.any(np.isnan(all_preds)), \
        "Bug: some samples have no prediction after CV"

    stats = {}
    for k in fold_results[0]:
        vals = [r[k] for r in fold_results]
        stats[k] = {'mean': np.mean(vals), 'std': np.std(vals), 'values': vals}

    param_stats = {}
    for k in fold_params[0]:
        vals = [p[k] for p in fold_params]
        param_stats[k] = {'mean': np.mean(vals), 'std': np.std(vals)}

    return {
        'fold_results': fold_results, 'stats': stats,
        'param_stats': param_stats, 'predictions': all_preds,
    }


# ============================================================================
# Significance Wrapper
# ============================================================================

def compute_significance(results, y_true, ours_key='G-CoS',
                         n_resamples=10000, seed=2024):
    """
    Sample-level paired bootstrap for all baselines vs G-CoS.
    """
    if ours_key not in results:
        return {}

    pred_ours = results[ours_key]['predictions']
    sig_results = {}

    print(f"\n{'='*70}")
    print(f"Paired Bootstrap Test  (B={n_resamples:,}, sample-level, N={len(y_true)})")
    print(f"{'='*70}")

    for name, res in results.items():
        if name == ours_key:
            continue
        pred_base = res['predictions']
        info = {}
        print(f"\n  G-CoS vs {name}:")
        for metric in ['pcc', 'scc', 'mse']:
            bt = paired_bootstrap_test(
                y_true, pred_ours, pred_base,
                metric=metric, n_resamples=n_resamples, seed=seed)
            info[metric] = {
                'p': bt['p_value'], 'sig': bt['sig'],
                'delta': bt['delta_observed'],
                'ours': bt['metric_ours'], 'baseline': bt['metric_base'],
            }
            arrow = '↑' if metric != 'mse' else '↓'
            print(f"    {metric.upper()}{arrow}  ours={bt['metric_ours']:.4f}  "
                  f"base={bt['metric_base']:.4f}  "
                  f"Δ={bt['delta_observed']:+.4f}  "
                  f"p={bt['p_value']:.4f} {bt['sig']}")
        sig_results[name] = info

    return sig_results


# ============================================================================
# Output
# ============================================================================

def print_results_table(results, sig_results):
    """Print formatted results table."""
    print("\n" + "=" * 100)
    print(f"{'Method':<20} {'PCC↑':<18} {'SCC↑':<18} {'MSE↓':<18}")
    print("=" * 100)

    order = ['Ridge', 'RandomForest', 'XGBoost',
             'MLP', 'LSTM', 'Transformer']
    for name in order:
        if name not in results:
            continue
        s = results[name]['stats']
        sg = sig_results.get(name, {})
        print(f"{name:<20} "
              f"{s['pcc']['mean']:.4f}±{s['pcc']['std']:.4f}"
              f"{sg.get('pcc',{}).get('sig',''):<3} "
              f"{s['scc']['mean']:.4f}±{s['scc']['std']:.4f}"
              f"{sg.get('scc',{}).get('sig',''):<3} "
              f"{s['mse']['mean']:.4f}±{s['mse']['std']:.4f}"
              f"{sg.get('mse',{}).get('sig',''):<3}")

    print("-" * 100)
    if 'G-CoS' in results:
        s = results['G-CoS']['stats']
        print(f"{'G-CoS (Ours)':<20} "
              f"{s['pcc']['mean']:.4f}±{s['pcc']['std']:.4f}    "
              f"{s['scc']['mean']:.4f}±{s['scc']['std']:.4f}    "
              f"{s['mse']['mean']:.4f}±{s['mse']['std']:.4f}")
    print("=" * 100)
    print(f"* p<0.05, ** p<0.01 (paired bootstrap, sample-level)")


def print_learned_params(results):
    """Print learned G-CoS parameters."""
    if 'G-CoS' not in results:
        return
    p = results['G-CoS']['param_stats']
    print(f"\n{'='*60}\nG-CoS Parameters\n{'='*60}")
    print(f"  gamma={p['gamma']['mean']:.4f}  "
          f"alpha={p['alpha']['mean']:.4f}  "
          f"beta={p['beta']['mean']:.4f}")
    print(f"  tau_T={p['tau_T']['mean']:.2f}  "
          f"tau_E={p['tau_E']['mean']:.4f}  "
          f"k_E={p['k_E']['mean']:.4f}")
    print(f"  w_F={p['w_F']['mean']:.4f}  "
          f"k_sig={p['k_sig']['mean']:.4f}  "
          f"F_mid={p['F_mid']['mean']:.4f}")


def print_latex_table(results, sig_results):
    """Generate LaTeX table for paper."""
    print(f"\n{'='*70}\nLaTeX Table\n{'='*70}\n")
    print(r"\begin{table}[!t]")
    print(r"\centering")
    print(r"\caption{Baseline comparison results. "
          r"$^{*}p<0.05$, $^{**}p<0.01$ (bootstrap test vs.\ G-CoS).}")
    print(r"\label{tab:baselines}")
    print(r"\small")
    print(r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lccc}")
    print(r"\toprule")
    print(r"\textbf{Method} & \textbf{MSE$\downarrow$} & "
          r"\textbf{SCC$\uparrow$} & \textbf{PCC$\uparrow$} \\")
    print(r"\midrule")

    for key, name in [
        ('Transformer', 'Transformer'), ('LSTM', 'LSTM'),
        ('Ridge', 'Ridge'), ('RandomForest', 'Random Forest'),
        ('XGBoost', 'XGBoost'), ('MLP', 'MLP'),
    ]:
        if key not in results:
            continue
        s = results[key]['stats']
        sg = sig_results.get(key, {})
        def _fmt(metric):
            v = f"${s[metric]['mean']:.3f}$"
            mark = sg.get(metric, {}).get('sig', '')
            return v + (f"$^{{{mark}}}$" if mark else "")
        print(f"{name} & {_fmt('mse')} & {_fmt('scc')} & {_fmt('pcc')} \\\\")

    print(r"\midrule")
    if 'G-CoS' in results:
        s = results['G-CoS']['stats']
        print(f"\\textbf{{G-CoS (Ours)}} & "
              f"$\\mathbf{{{s['mse']['mean']:.3f}}}$ & "
              f"$\\mathbf{{{s['scc']['mean']:.3f}}}$ & "
              f"$\\mathbf{{{s['pcc']['mean']:.3f}}}$ \\\\")
    print(r"\bottomrule")
    print(r"\end{tabular*}")
    print(r"\end{table}")


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Baseline comparison experiments for G-CoS')
    parser.add_argument('--data', type=str, required=True,
        help='Path to main dataset CSV file')
    parser.add_argument('--semantic', type=str, required=True,
        help='Path to semantic scores JSON file')
    parser.add_argument('--output', type=str, default='./baseline_results',
        help='Output directory')
    parser.add_argument('--seed', type=int, default=2024,
        help='Random seed')
    parser.add_argument('--folds', type=int, default=5,
        help='Number of CV folds')
    parser.add_argument('--n-resamples', type=int, default=10000,
        help='Bootstrap resamples for significance testing')
    args = parser.parse_args()

    print("="*70)
    print("G-CoS Baseline Comparison")
    print("="*70)
    print(f"Seed: {args.seed} | Folds: {args.folds} | Bootstrap: {args.n_resamples:,}")

    df = load_data(args.data, args.semantic)
    X, y, feature_names = prepare_features(df)
    print(f"Dataset: {len(df)} samples, {len(feature_names)} features")

    kf = KFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    runner = BaselineRunner(X, y, feature_names, df=df, seed=args.seed)

    methods = {
        'Ridge':              runner.run_ridge,
        'RandomForest':       runner.run_random_forest,
        'XGBoost':            runner.run_xgboost,
        'MLP':                runner.run_mlp,
        'LSTM':               runner.run_lstm,
        'Transformer':        runner.run_transformer,
    }

    results = {}
    for name, method in methods.items():
        result = run_cv_experiment(method, kf, len(df), args.seed)
        if result:
            results[name] = result

    results['G-CoS'] = run_gcos_cv(df, kf, args.seed)

    y_true = df['satisfaction'].values
    sig_results = compute_significance(
        results, y_true,
        n_resamples=args.n_resamples, seed=args.seed)

    print_results_table(results, sig_results)
    print_learned_params(results)
    print_latex_table(results, sig_results)

    os.makedirs(args.output, exist_ok=True)

    save_res = {}
    for name, r in results.items():
        sr = {'fold_results': r['fold_results'], 'stats': r['stats']}
        if 'param_stats' in r:
            sr['param_stats'] = r['param_stats']
        save_res[name] = sr

    out = {
        'metadata': {
            'timestamp': datetime.now().isoformat(),
            'seed': args.seed,
            'folds': args.folds,
            'n_resamples': args.n_resamples,
            'n_samples': len(df),
        },
        'results': to_serializable(save_res),
        'significance': to_serializable(sig_results),
    }
    
    with open(f"{args.output}/results.json", 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)

    pred = {name: r['predictions'] for name, r in results.items()}
    pred['y_true'] = y_true
    np.savez(f"{args.output}/predictions.npz", **pred)

    print(f"\nResults saved to {args.output}/")
    print("="*70)


if __name__ == '__main__':
    main()
