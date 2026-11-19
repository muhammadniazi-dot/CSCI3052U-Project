"""
m5_common.py — shared code for Milestone 5 notebooks (Team 11, CSCI 3052U).

Data loading, temporal masks, metrics, the GNN, and a single fit_predict()
used by every model so the comparison stays fair. Notebooks 03-06 import
from here. Paths are resolved relative to the repo root (this file's
grandparent), so they work no matter which folder a notebook runs from.

UNTESTED against your exact CSVs. Check the column notes marked CHECK.
"""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (precision_recall_fscore_support, average_precision_score,
                             confusion_matrix, f1_score)
from torch_geometric.nn import GCNConv, GATConv

# ---------------------------------------------------------------- paths / config
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIGS = RESULTS / "figures"
CONFIGS = ROOT / "configs"
for d in (RESULTS, FIGS, CONFIGS):
    d.mkdir(parents=True, exist_ok=True)

SEEDS = [0, 1, 2, 3, 4]
N_TRIALS = 20
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# CHECK: raw feature file has txId, time step, then 165 feature columns.
# Columns 2..95 are the 94 local features, 96..166 are the 72 aggregated ones.
# Adjust LOCAL if your M4 notebook counted columns differently.
LOCAL = slice(0, 94)          # local features only, within the 0-based feature matrix

# ---------------------------------------------------------------- load once
_cache = {}

def load():
    """Load Elliptic into arrays/tensors once and cache. Returns a dict."""
    if _cache:
        return _cache
    feats = pd.read_csv(DATA / "elliptic_txs_features.csv", header=None)
    cls = pd.read_csv(DATA / "elliptic_txs_classes.csv", dtype=str)
    edges = pd.read_csv(DATA / "elliptic_txs_edgelist.csv")

    ids = feats[0].values
    idx = {t: i for i, t in enumerate(ids)}
    ts = feats[1].values.astype(int)
    X_raw = feats.iloc[:, 2:].values.astype(np.float32)        # (N, 165)
    y = (cls.set_index("txId").loc[ids.astype(str)]["class"]
         .map({"unknown": -1, "1": 1, "2": 0}).values.astype(int))

    src = edges.iloc[:, 0].map(idx).values
    dst = edges.iloc[:, 1].map(idx).values
    EI = torch.tensor(np.vstack([src, dst]), dtype=torch.long)

    lab = y >= 0
    masks = dict(train=lab & (ts <= 24),
                 val=lab & (ts >= 25) & (ts <= 34),
                 trainval=lab & (ts <= 34),
                 test=lab & (ts >= 35))
    _cache.update(X_raw=X_raw, y=y, ts=ts, EI=EI, M=masks,
                  Y=torch.tensor(np.where(y < 0, 0, y), dtype=torch.long))
    return _cache

# ---------------------------------------------------------------- helpers
def scaled(fit_mask, cols=slice(None)):
    d = load()
    sc = StandardScaler().fit(d["X_raw"][fit_mask][:, cols])
    return sc.transform(d["X_raw"][:, cols]).astype(np.float32)

def metrics(y_true, y_pred, y_score):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=[1], zero_division=0)
    return dict(precision=float(p[0]), recall=float(r[0]), f1=float(f[0]),
                pr_auc=float(average_precision_score(y_true, y_score)),
                macro_f1=float(f1_score(y_true, y_pred, average="macro")))

def mean_ci(x):
    x = np.asarray(x, float)
    m, s = x.mean(), x.std(ddof=1)
    h = stats.t.ppf(0.975, len(x) - 1) * s / np.sqrt(len(x))
    return m, s, m - h, m + h

def fmt(x):
    m, s, lo, hi = mean_ci(x)
    return f"{m:.3f} ± {s:.3f} [{lo:.3f}, {hi:.3f}]"

# ---------------------------------------------------------------- experiment log
_LOG_COLS = ["run_id", "stage", "model", "params", "seed", "split",
             "val_f1", "test_f1", "runtime_s", "notes"]

def log_run(**row):
    """Append one row to results/experiment_log.csv (safe across notebooks)."""
    path = RESULTS / "experiment_log.csv"
    df = pd.DataFrame([row]).reindex(columns=_LOG_COLS)
    df.to_csv(path, mode="a", header=not path.exists(), index=False)

# ---------------------------------------------------------------- GNN
class GNN(torch.nn.Module):
    def __init__(self, kind, d_in, hidden=64, layers=2, heads=4, drop=0.5):
        super().__init__()
        self.drop = drop
        self.convs = torch.nn.ModuleList()
        d = d_in
        for i in range(layers):
            last = (i == layers - 1)
            if kind == "gcn":
                self.convs.append(GCNConv(d, 2 if last else hidden))
                d = hidden
            else:  # gat
                self.convs.append(GATConv(d, 2 if last else hidden,
                                          heads=1 if last else heads, concat=not last))
                d = hidden * heads
    def forward(self, x, ei):
        for c in self.convs[:-1]:
            x = F.dropout(F.elu(c(x, ei)), self.drop, self.training)
        return self.convs[-1](x, ei)

# ---------------------------------------------------------------- unified fit/predict
def fit_predict(model_name, params, seed, train_key, eval_key,
                cols=slice(None), weighted=True, ei=None):
    """Fit model_name on the train_key mask, return illicit-class scores on eval_key.
    Works for dt/rf/hgb (sklearn) and gcn/gat (PyG). Unknown nodes stay in the
    graph for GNNs but never enter the masks (masks are labeled nodes only)."""
    d = load()
    torch.manual_seed(seed); np.random.seed(seed)
    tr, ev = d["M"][train_key], d["M"][eval_key]
    y = d["y"]
    Xs = scaled(tr, cols)

    if model_name in ("dt", "rf", "hgb"):
        cw = "balanced" if weighted else None
        if model_name == "dt":
            clf = DecisionTreeClassifier(class_weight=cw, random_state=seed, **params)
        elif model_name == "rf":
            clf = RandomForestClassifier(class_weight=cw, random_state=seed, n_jobs=-1, **params)
        else:
            clf = HistGradientBoostingClassifier(class_weight=cw, random_state=seed, **params)
        clf.fit(Xs[tr], y[tr])
        return clf.predict_proba(Xs[ev])[:, 1]

    # ---- GNN ----
    p = dict(params)
    lr = p.pop("lr", 1e-2)
    epochs = p.pop("epochs", 200)
    ei = d["EI"] if ei is None else ei
    X = torch.tensor(Xs).to(DEVICE)
    ei = ei.to(DEVICE)
    Y = d["Y"].to(DEVICE)
    model = GNN(model_name, X.shape[1], **p).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    trt = torch.tensor(tr, device=DEVICE)
    n1 = int((y[tr] == 1).sum()); n0 = int((y[tr] == 0).sum())
    w = torch.tensor([1.0, (n0 / n1) if weighted else 1.0], dtype=torch.float, device=DEVICE)
    for _ in range(epochs):
        model.train(); opt.zero_grad()
        out = model(X, ei)                      # forward over the WHOLE graph
        F.cross_entropy(out[trt], Y[trt], weight=w).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        score = F.softmax(model(X, ei), dim=1)[:, 1].cpu().numpy()
    return score[ev]

def evaluate(model_name, params, seed, train_key, eval_key, **kw):
    d = load()
    s = fit_predict(model_name, params, seed, train_key, eval_key, **kw)
    yt = d["y"][d["M"][eval_key]]
    return metrics(yt, (s >= 0.5).astype(int), s), s

# ---------------------------------------------------------------- search spaces
SPACE = {
    "dt":  dict(max_depth=[3, 5, 8, 12, 20], min_samples_leaf=[1, 5, 20, 50]),
    "rf":  dict(n_estimators=[100, 200, 300, 500], max_depth=[8, 12, 20, None],
                min_samples_leaf=[1, 5, 20]),
    "hgb": dict(learning_rate=[0.03, 0.05, 0.1, 0.2], max_depth=[3, 5, 8, None],
                max_iter=[100, 200, 400]),
    "gcn": dict(hidden=[32, 64, 128], layers=[2, 3], lr=[1e-3, 5e-3, 1e-2],
                drop=[0.3, 0.5], epochs=[100, 200]),
    "gat": dict(hidden=[16, 32, 64], layers=[2, 3], heads=[2, 4], lr=[1e-3, 5e-3, 1e-2],
                drop=[0.3, 0.5], epochs=[100, 200]),
}
MODEL_NAMES = {"dt": "Decision Tree", "rf": "Random Forest",
               "hgb": "HistGradientBoosting", "gcn": "GCN", "gat": "GAT"}

def sample_params(space, rng):
    return {k: v[int(rng.integers(len(v)))] for k, v in space.items()}
