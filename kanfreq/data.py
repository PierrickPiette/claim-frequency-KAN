"""Train / validation / test splits and the two feature sets shared by all models.

Every model uses the same rows:

* learn / test: the fixed split shipped with the data (column ``LearnTest``);
* train / validation: a random 10% split of learn (seed 125548). Every model is
  fitted on train; validation is used for early stopping, tuning, pruning and
  selection; the test set is used once, for the final evaluation.

Two feature sets are written for each split:

* the *common* set (GAM, FNN, CANN network, KANs), following the FNN example of
  the *AI Tools for Actuaries* material: ``VehAge``, ``DrivAge``, ``BonusMalus``,
  ``VehPower`` clipped to ``[0, upper]`` and standardized; ``Area`` as an ordinal
  code (A=0, ..., F=5), standardized; ``log(Density)`` rounded to 2 decimals,
  standardized; ``VehGas`` as a diesel indicator; ``VehBrand`` and ``Region`` as
  integer codes in lexicographic order of the labels, placed last (an arbitrary
  order: every model one-hot encodes them). The scalers are fitted on learn
  (train + validation), as in the example; the test set is never used;
* the *actuarial* set (GLMs), following the GLM example of the same material:
  ``AreaGLM`` (1-6), ``VehPowerGLM`` (capped at 9, factor), ``VehAgeGLM`` (bins
  0-5, 6-12, 12+), ``DrivAgeGLM`` (bins, reference 31-40), ``BonusMalusGLM``
  (capped at 150), ``DensityGLM`` (log), ``VehBrand``, ``VehGas``, ``Region``
  (factors).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OrdinalEncoder, StandardScaler

from kanfreq.utils import ROOT, file_sha256

log = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")
CLIP_COLUMNS = ("VehAge", "DrivAge", "BonusMalus", "VehPower")

DRIV_AGE_BINS = [17, 20, 25, 30, 40, 50, 70, 101]
DRIV_AGE_LABELS = ["18-20", "21-25", "26-30", "31-40", "41-50", "51-70", "71+"]
DRIV_AGE_REFERENCE = "31-40"
VEH_AGE_BINS = [-1, 5, 12, 101]
VEH_AGE_LABELS = ["0-5", "6-12", "12+"]
VEH_POWER_CAP = 9
BONUS_MALUS_CAP = 150
GLM_FEATURES = [
    "AreaGLM", "VehPowerGLM", "VehAgeGLM", "DrivAgeGLM", "BonusMalusGLM",
    "DensityGLM", "VehBrand", "VehGas", "Region",
]


# --------------------------------------------------------------------------- splits


@dataclass
class Splits:
    """Raw (unprocessed) learn, train, validation and test sets."""

    learn: pd.DataFrame
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def split_learn_test(df: pd.DataFrame, column: str = "LearnTest") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Learn ("L") and test ("T") sets of the fixed flag; row order preserved."""
    values = set(df[column].unique())
    if not values <= {"L", "T"}:
        raise ValueError(f"Unexpected values in {column}: {sorted(values)}")
    return df[df[column] == "L"].reset_index(drop=True), df[df[column] == "T"].reset_index(drop=True)


def make_splits(
    df: pd.DataFrame, learn_test_column: str = "LearnTest", val_size: float = 0.1, random_state: int = 125548
) -> Splits:
    """Learn / test from the flag, then a random train / validation split of learn."""
    learn, test = split_learn_test(df, learn_test_column)
    train, val = train_test_split(learn, test_size=val_size, random_state=random_state)
    return Splits(learn=learn, train=train, val=val, test=test)


# --------------------------------------------------------------------------- common feature set


def _log_round(x: pd.DataFrame, decimals: int = 2) -> pd.DataFrame:
    return np.log(x).round(decimals)


def _diesel_indicator(x: pd.DataFrame) -> pd.DataFrame:
    return (x == "Diesel").astype(np.float32)


def _clip_lower_zero(x: pd.DataFrame, upper: Sequence[float]) -> pd.DataFrame:
    return np.clip(x, a_min=0, a_max=np.asarray(upper, dtype=float))


def build_preprocessor(
    clip_upper: Mapping[str, float],
    density_log_decimals: int = 2,
    code_columns: Sequence[str] = ("VehBrand", "Region"),
) -> ColumnTransformer:
    """Unfitted preprocessor of the common feature set.

    Output columns: ``VehAge, DrivAge, BonusMalus, VehPower, Area, Density,
    VehGas, *code_columns``.
    """
    upper = [clip_upper[c] for c in CLIP_COLUMNS]
    clip_and_scale = Pipeline(
        [("clip", FunctionTransformer(_clip_lower_zero, kw_args={"upper": upper})), ("scale", StandardScaler())]
    )
    density = Pipeline(
        [
            ("log", FunctionTransformer(_log_round, kw_args={"decimals": density_log_decimals})),
            ("scale", StandardScaler()),
        ]
    )
    area = Pipeline([("encode", OrdinalEncoder()), ("scale", StandardScaler())])
    preprocessor = ColumnTransformer(
        transformers=[
            ("scale", clip_and_scale, list(CLIP_COLUMNS)),
            ("area", area, ["Area"]),
            ("density", density, ["Density"]),
            ("veh_gas", FunctionTransformer(_diesel_indicator), ["VehGas"]),
            ("codes", OrdinalEncoder(dtype=np.int64), list(code_columns)),
        ],
        verbose_feature_names_out=False,
    )
    return preprocessor.set_output(transform="pandas")


def transform_split(
    preprocessor: ColumnTransformer,
    df: pd.DataFrame,
    id_col: str = "IDpol",
    target_col: str = "ClaimNb",
    exposure_col: str = "Exposure",
) -> pd.DataFrame:
    """Apply a fitted preprocessor; identifier first, then features, target and exposure."""
    X = preprocessor.transform(df)
    code_cols = list(preprocessor.named_transformers_["codes"].feature_names_in_)
    num_cols = [c for c in X.columns if c not in code_cols]
    X = X.astype({c: np.float32 for c in num_cols} | {c: np.int64 for c in code_cols})
    return pd.concat(
        [
            df[[id_col]].astype(np.int64).reset_index(drop=True),
            X.reset_index(drop=True),
            df[[target_col, exposure_col]].reset_index(drop=True),
        ],
        axis=1,
    )


def category_mappings(preprocessor: ColumnTransformer) -> dict[str, list[str]]:
    """Level order (code -> label) of the ordinal encoders."""
    area_enc = preprocessor.named_transformers_["area"].named_steps["encode"]
    code_enc = preprocessor.named_transformers_["codes"]
    mappings = {"Area": [str(c) for c in area_enc.categories_[0]]}
    for col, cats in zip(code_enc.feature_names_in_, code_enc.categories_):
        mappings[str(col)] = [str(c) for c in cats]
    return mappings


def scaler_parameters(preprocessor: ColumnTransformer) -> dict[str, dict[str, float]]:
    """Mean and standard deviation of every fitted scaler (to map features back to their units)."""
    params: dict[str, dict[str, float]] = {}
    for name in ("scale", "area", "density"):
        pipe = preprocessor.named_transformers_[name]
        for col, mean, scale in zip(pipe.feature_names_in_, pipe.named_steps["scale"].mean_,
                                    pipe.named_steps["scale"].scale_):
            params[str(col)] = {"mean": float(mean), "std": float(scale)}
    return params


# --------------------------------------------------------------------------- actuarial feature set


def glm_features(
    df: pd.DataFrame, id_col: str = "IDpol", target_col: str = "ClaimNb", exposure_col: str = "Exposure"
) -> pd.DataFrame:
    """Actuarial feature set: ``id_col, *GLM_FEATURES, target_col, exposure_col`` (row order preserved)."""
    area_levels = list("ABCDEF")
    area = df["Area"].astype(str)
    if not area.isin(area_levels).all():
        raise ValueError("Area contains levels outside A-F.")
    driv_age = pd.cut(df["DrivAge"], bins=DRIV_AGE_BINS, labels=DRIV_AGE_LABELS)
    veh_age = pd.cut(df["VehAge"], bins=VEH_AGE_BINS, labels=VEH_AGE_LABELS)
    if driv_age.isna().any() or veh_age.isna().any():
        raise ValueError("DrivAge or VehAge outside the binning range.")
    driv_age_levels = [DRIV_AGE_REFERENCE] + [lev for lev in DRIV_AGE_LABELS if lev != DRIV_AGE_REFERENCE]
    veh_power = df["VehPower"].clip(upper=VEH_POWER_CAP)
    out = pd.DataFrame(
        {
            id_col: df[id_col].astype(np.int64).to_numpy(),
            "AreaGLM": area.map({a: i + 1 for i, a in enumerate(area_levels)}).astype(np.int64).to_numpy(),
            # String labels: integer categories are not restored as categorical from parquet.
            "VehPowerGLM": pd.Categorical(veh_power.astype(str),
                                          categories=[str(p) for p in range(4, VEH_POWER_CAP + 1)]),
            "VehAgeGLM": pd.Categorical(veh_age.astype(str), categories=VEH_AGE_LABELS, ordered=False),
            "DrivAgeGLM": pd.Categorical(driv_age.astype(str), categories=driv_age_levels, ordered=False),
            "BonusMalusGLM": df["BonusMalus"].clip(upper=BONUS_MALUS_CAP).to_numpy(),
            "DensityGLM": np.log(df["Density"]).to_numpy(),
            "VehBrand": pd.Categorical(df["VehBrand"]),
            "VehGas": pd.Categorical(df["VehGas"]),
            "Region": pd.Categorical(df["Region"]),
            target_col: df[target_col].to_numpy(),
            exposure_col: df[exposure_col].to_numpy(),
        }
    )
    if out["VehPowerGLM"].isna().any():
        raise ValueError("VehPower below 4: not covered by the GLM levels.")
    return out


# --------------------------------------------------------------------------- files


def processed_dir(cfg: dict) -> Path:
    return ROOT / cfg["paths"]["processed"]


def split_path(cfg: dict, split: str, feature_set: str = "common") -> Path:
    """Path of a prepared split: ``{split}.parquet`` (common) or ``{split}_glm.parquet``."""
    if split not in SPLITS or feature_set not in ("common", "glm"):
        raise ValueError(f"Unknown split or feature set: {split!r}, {feature_set!r}")
    return processed_dir(cfg) / (f"{split}.parquet" if feature_set == "common" else f"{split}_glm.parquet")


def prepare_data(cfg: dict) -> dict[str, dict[str, float]]:
    """Check the raw file, build the splits and write both feature sets and ``metadata.json``.

    Raises ``ValueError`` if the checksum of the raw file differs from
    ``data.sha256`` (set it to ``null`` to use another version of the data) or
    if the file has no learn / test flag. Returns rows, exposure, claims and
    frequency of each set.
    """
    d, cols = cfg["data"], cfg["columns"]
    raw_path = ROOT / cfg["paths"]["raw"]
    sha = file_sha256(raw_path)
    if d.get("sha256") and sha != d["sha256"]:
        raise ValueError(
            f"{raw_path.name}: SHA-256 {sha} differs from the expected {d['sha256']} (data.sha256 in "
            "config.yaml). Another version of the data gives other results; set data.sha256 to null to use it."
        )
    df = pd.read_parquet(raw_path)
    if d["learn_test_column"] not in df:
        raise ValueError(f"The raw file has no {d['learn_test_column']} column (learn / test flag).")
    log.info("Raw data: %d rows x %d columns, SHA-256 %s", *df.shape, sha)

    splits = make_splits(df, d["learn_test_column"], d["val_size"], d["random_state"])
    preprocessor = build_preprocessor(d["clip_upper"], d["density_log_decimals"], d["categorical_code_columns"])
    if d["fit_on"] not in ("train", "learn"):
        raise ValueError(f"data.fit_on must be 'train' or 'learn', got {d['fit_on']!r}")
    preprocessor.fit(getattr(splits, d["fit_on"]))

    processed_dir(cfg).mkdir(parents=True, exist_ok=True)
    summary = {}
    for split in SPLITS:
        part = getattr(splits, split)
        common = transform_split(preprocessor, part, cols["id"], cols["target"], cols["exposure"])
        glm = glm_features(part, cols["id"], cols["target"], cols["exposure"])
        common.to_parquet(split_path(cfg, split), index=False)
        glm.to_parquet(split_path(cfg, split, "glm"), index=False)
        n, v = float(part[cols["target"]].sum()), float(part[cols["exposure"]].sum())
        summary[split] = {"rows": int(len(part)), "exposure": v, "claims": n, "frequency": n / v}
    meta_cols = {cols["id"], cols["target"], cols["exposure"]}
    metadata = {
        "raw_sha256": sha,
        "data_config": d,
        "feature_columns": {"common": [c for c in common.columns if c not in meta_cols], "glm": GLM_FEATURES},
        "categorical_code_columns": list(d["categorical_code_columns"]),
        "category_mappings": category_mappings(preprocessor),
        "scaler_parameters": scaler_parameters(preprocessor),
        "sets": summary,
    }
    (processed_dir(cfg) / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return summary


def load_split(cfg: dict, split: str, feature_set: str = "common") -> pd.DataFrame:
    """One prepared split (identifier, features, target, exposure)."""
    path = split_path(cfg, split, feature_set)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run notebooks/00_data.ipynb first.")
    return pd.read_parquet(path)


def base_frame(cfg: dict, split: str) -> pd.DataFrame:
    """Identifier, target and exposure of a split: the first columns of every prediction file."""
    c = cfg["columns"]
    return load_split(cfg, split)[[c["id"], c["target"], c["exposure"]]].copy()


def load_metadata(cfg: dict) -> dict:
    """``metadata.json`` of the prepared data."""
    return json.loads((processed_dir(cfg) / "metadata.json").read_text(encoding="utf-8"))


def to_tensor(a):
    """Float32 tensor from an array, series or data frame."""
    import torch

    return torch.as_tensor(np.asarray(a, dtype=np.float32))


def load_tensors(cfg: dict) -> dict:
    """Tensors of the common feature set for every split, with the model dimensions.

    Keys: ``X``, ``y``, ``v`` (float32 tensors by split, used for training),
    ``claims``, ``exposure`` (float64 arrays by split, used for the reported
    metrics), ``n_continuous``, ``n_levels``, ``init_log_frequency`` (log of the
    training frequency), ``features``, ``mappings``, ``scalers``.
    """
    meta, c = load_metadata(cfg), cfg["columns"]
    features, cat_cols = meta["feature_columns"]["common"], meta["categorical_code_columns"]
    if list(features[-len(cat_cols):]) != list(cat_cols):
        raise RuntimeError(f"{cat_cols} must be the last feature columns.")
    data = {s: load_split(cfg, s) for s in SPLITS}
    n, v = data["train"][c["target"]].sum(), data["train"][c["exposure"]].sum()
    return {
        "X": {s: to_tensor(data[s][features]) for s in SPLITS},
        "y": {s: to_tensor(data[s][c["target"]]) for s in SPLITS},
        "v": {s: to_tensor(data[s][c["exposure"]]) for s in SPLITS},
        "claims": {s: data[s][c["target"]].to_numpy(dtype=float) for s in SPLITS},
        "exposure": {s: data[s][c["exposure"]].to_numpy(dtype=float) for s in SPLITS},
        "n_continuous": len(features) - len(cat_cols),
        "n_levels": [len(meta["category_mappings"][col]) for col in cat_cols],
        "init_log_frequency": float(np.log(n / v)),
        "features": features,
        "mappings": meta["category_mappings"],
        "scalers": meta["scaler_parameters"],
    }


def portfolio_overview(frames: Mapping[str, pd.DataFrame], target: str = "ClaimNb",
                       exposure: str = "Exposure") -> pd.DataFrame:
    """Table 2 of the paper: policies, exposure, claims, share of policies with a claim and empirical frequency
    (claims per policy-year), one column per frame (e.g. ``All``, ``Learn``, ``Test``)."""
    out = {}
    for name, df in frames.items():
        n, v = df[target].to_numpy(float), df[exposure].to_numpy(float)
        out[name] = {"Policies": len(df), "Exposure (policy-years)": v.sum(), "Claims": n.sum(),
                     "Policies with at least one claim (%)": 100 * np.mean(n > 0),
                     "Empirical frequency": n.sum() / v.sum()}
    return pd.DataFrame(out)


def original_units(df: pd.DataFrame, meta: dict, features: Sequence[str]) -> pd.DataFrame:
    """Undo the standardization of the common feature set (clipping and log-density kept)."""
    out = df.copy()
    for f in features:
        p = meta["scaler_parameters"].get(f)
        if p is not None:
            out[f] = df[f].astype(float) * p["std"] + p["mean"]
    # Values on an integer grid in original units: remove float32 rounding noise.
    for f in ("VehAge", "DrivAge", "BonusMalus", "VehPower", "Area"):
        if f in out:
            out[f] = out[f].round()
    if "Density" in out:
        out["Density"] = out["Density"].round(2)
    return out
