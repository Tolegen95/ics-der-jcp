"""Loading ICS flow datasets and building leakage-safe splits.

Flows produced by ICSFlowGenerator share one schema, so the same feature list is
used for every dataset converted with it (ICS-Flow, CIC Modbus 2023, own captures).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = PROJECT_ROOT / "data" / "raw"

# Identifiers and timestamps: dropped from model inputs, otherwise the model
# memorises hosts and attack times instead of traffic behaviour.
ID_COLUMNS = [
    "sAddress", "rAddress", "sMACs", "rMACs", "sIPs", "rIPs",
    "startDate", "endDate", "start", "end", "startOffset", "endOffset",
]
LABEL_COLUMNS = ["IT_B_Label", "IT_M_Label", "NST_B_Label", "NST_M_Label"]
CATEGORICAL_COLUMNS = ["protocol"]
NORMAL = "Normal"


@dataclass
class FlowDataset:
    frame: pd.DataFrame          # full table, including ids and labels
    X: pd.DataFrame              # numeric model inputs
    y: pd.Series                 # multi-class label
    groups: np.ndarray           # split groups (attack episode or normal time block)
    name: str


def load_icsflow(label: str = "NST_M_Label", path: Path | None = None) -> pd.DataFrame:
    """Read the ICS-Flow labelled flow table (Dehlaghi-Ghadim et al., 2023).

    NST labels (attacker packets present in the flow) are the default: IT labels
    mark every flow inside an attack window as malicious and are noisy.
    """
    path = path or DATA_RAW / "icsflow" / "ICSFlow_Dataset.csv"
    df = pd.read_csv(path)
    df["label"] = df[label].astype(str)
    df = df.sort_values("start").reset_index(drop=True)
    return df


def feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    drop = [c for c in ID_COLUMNS + LABEL_COLUMNS + ["label", "group"] if c in df.columns]
    X = df.drop(columns=drop)
    X = pd.get_dummies(X, columns=[c for c in CATEGORICAL_COLUMNS if c in X.columns])
    X = X.apply(pd.to_numeric, errors="coerce").astype(float)
    return X.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def episode_groups(df: pd.DataFrame, gap_s: float = 60.0, normal_block_s: float = 600.0) -> np.ndarray:
    """Assign every flow to a split group.

    Attack flows: one group per attack episode (same class, gaps < ``gap_s``).
    Normal flows: one group per ``normal_block_s`` time block.
    Splitting by these groups keeps flows of one episode on one side of the split.
    """
    t = df["start"].to_numpy() - df["start"].min()
    groups = np.empty(len(df), dtype=object)
    normal = df["label"].to_numpy() == NORMAL
    groups[normal] = [f"normal_{int(x // normal_block_s)}" for x in t[normal]]
    for lab in df.loc[~normal, "label"].unique():
        idx = np.where(df["label"].to_numpy() == lab)[0]
        idx = idx[np.argsort(t[idx])]
        episode = np.concatenate([[0], np.cumsum(np.diff(t[idx]) > gap_s)])
        groups[idx] = [f"{lab}_{e}" for e in episode]
    return groups


def build(name: str = "icsflow", label: str = "NST_M_Label") -> FlowDataset:
    if name != "icsflow":
        raise ValueError(f"unknown dataset: {name}")
    df = load_icsflow(label)
    df["group"] = episode_groups(df)
    return FlowDataset(frame=df, X=feature_matrix(df), y=df["label"], groups=df["group"].to_numpy(), name=name)


def episode_split(ds: FlowDataset, test_frac: float = 0.3, seed: int = 42):
    """Hold out ``test_frac`` of the episodes of every class (at least one each)."""
    rng = np.random.default_rng(seed)
    test_groups = []
    for lab in ds.y.unique():
        g = np.unique(ds.groups[ds.y.to_numpy() == lab])
        k = max(1, int(round(len(g) * test_frac)))
        test_groups.extend(rng.choice(g, size=k, replace=False))
    test = np.isin(ds.groups, test_groups)
    return np.where(~test)[0], np.where(test)[0]
