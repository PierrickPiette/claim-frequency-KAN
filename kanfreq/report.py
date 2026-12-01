"""Tables of the paper, comparison with the published numbers and paired bootstrap tests.

Nothing is fitted here: the tables are built from the per-seed metrics and the
predictions written by notebooks 01 to 06. Deviances are reported multiplied by
100, as in the paper: Table 3 (:func:`main_table`), Table 4
(:func:`bootstrap_table`) and Table 5 (:func:`simplified_table`), plus the
summary of the 13 models (:func:`summary_table`).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from kanfreq.metrics import paired_bootstrap_deviance
from kanfreq.utils import output_dirs

log = logging.getLogger(__name__)

#: Metrics and prediction files (prefixes) and the notebook that writes them.
SOURCES = {
    "glm": "01_glm_gam", "gam": "01_glm_gam", "mlp_onehot": "02_fnn_cann", "cann_onehot": "02_fnn_cann",
    "kan_additive": "03_kan_fit", "kan_onehot": "03_kan_fit", "kan_additive_pruned": "04_kan_additive_pruning",
    "kan_onehot_pruned": "05_kan_onehot_pruning", "symbolic": "06_kan_symbolic",
}

#: Models of the main table of the paper, in table order: label -> description.
PAPER_MODELS = {
    "GLM2": "Reference Poisson GLM: driver age, log-linear bonus-malus, vehicle brand, fuel, density, vehicle age, "
            "vehicle power",
    "GLM3": "GLM2 plus Region and area (main effects only)",
    "GAM-val": "Poisson GAM with P-splines, smoothing selected on validation",
    "FNN-onehot": "Network with hidden layers [20,15,10], one-hot categorical features",
    "CANN-onehot": "Frozen GLM2 with a multiplicative FNN-onehot correction",
    "KAN-additive": "[40,1], G = 5, sum of univariate functions on the log scale",
    "KAN-additive-pruned": "KAN-additive pruned (same model for both criteria)",
    "KAN-additive-pruned-symbolic-r2": "Closed form of KAN-additive-pruned, rule R-squared >= 0.99",
    "KAN-onehot": "[40,5,1], G = 5, one-hot categorical features",
    "KAN-pruned-attr": "KAN-onehot pruned by attribution scores",
    "KAN-pruned-dev": "KAN-onehot pruned by training deviance (drop1 analogue)",
    "KAN-pruned-attr-symbolic-r2": "Closed form of KAN-pruned-attr, rule R-squared >= 0.99",
    "KAN-pruned-dev-symbolic-r2": "Closed form of KAN-pruned-dev, rule R-squared >= 0.99",
}

#: Table label -> (variant shown, variant that must be identical to it).
MERGED = {"KAN-additive-pruned": ("KAN-additive-pruned-dev", "KAN-additive-pruned-attr")}

#: Rows of Table 3 of the paper (predictive performance), in table order.
MAIN_TABLE = ("GLM2", "GLM3", "GAM-val", "KAN-additive", "FNN-onehot", "CANN-onehot", "KAN-onehot")

#: Pairs (model, reference) of Table 4 of the paper (paired bootstrap on the test set), in table order.
BOOTSTRAP_TABLE = (
    ("GLM3", "GLM2"), ("GAM-val", "GLM2"), ("GAM-val", "GLM3"), ("KAN-additive", "GLM2"), ("FNN-onehot", "GLM2"),
    ("CANN-onehot", "GLM2"), ("KAN-onehot", "GLM2"), ("GAM-val", "KAN-additive"), ("CANN-onehot", "FNN-onehot"),
    ("KAN-onehot", "FNN-onehot"), ("KAN-onehot", "CANN-onehot"), ("KAN-additive", "FNN-onehot"),
    ("KAN-additive", "CANN-onehot"), ("KAN-additive", "KAN-onehot"),
)

#: Rows of Table 5 of the paper (simplified KANs): (label, form, unpruned KAN of the same architecture).
SIMPLIFIED_TABLE = (
    ("GLM2", "", None),
    ("GAM-val", "", None),
    ("KAN-additive", "splines", None),
    ("KAN-additive-pruned", "pruned splines", "KAN-additive"),
    ("KAN-additive-pruned-symbolic-r2", "closed form", "KAN-additive"),
    ("KAN-onehot", "splines", None),
    ("KAN-pruned-attr", "pruned splines", "KAN-onehot"),
    ("KAN-pruned-dev", "pruned splines", "KAN-onehot"),
    ("KAN-pruned-attr-symbolic-r2", "closed form", "KAN-onehot"),
    ("KAN-pruned-dev-symbolic-r2", "closed form", "KAN-onehot"),
)

SPLITS = ("train", "val", "test")
IDENTITY_TOLERANCE = 1e-6
ALPHA = 0.05


def load_all_metrics(cfg: dict) -> pd.DataFrame:
    """Per-seed metrics of every model (one row per variant, seed and split)."""
    tables = output_dirs(cfg)["tables"]
    frames = []
    for name, notebook in SOURCES.items():
        path = tables / f"{name}_metrics.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run notebooks/{notebook}.ipynb first.")
        frames.append(pd.read_csv(path))
    return pd.concat(frames, ignore_index=True)


def aggregate(metrics: pd.DataFrame) -> pd.DataFrame:
    """Mean and s.d. over the seeds (``ddof=1``) by variant and split, with the number of seeds."""
    cols = ["poisson_deviance", "calibration_ratio", "gini", "n_params", "fit_time_s"]
    g = metrics.groupby(["variant", "split"], sort=False)[cols]
    out = g.mean().join(g.std(ddof=1), rsuffix="_std")
    out.insert(0, "n_seeds", g.size())
    return out


def summary_table(metrics: pd.DataFrame, models: Sequence[str] = tuple(PAPER_MODELS)) -> pd.DataFrame:
    """Summary table of ``models`` (deviances x 100): one row per model, in the given order.

    A label of :data:`MERGED` shows its first variant after checking that the
    second one has the same deviance, Gini index and number of parameters. The
    number of active edges of the KANs (mean, minimum and maximum over the seeds)
    and the identifiable parameters of the additive closed form are added when the
    metrics have them (columns ``n_edges`` and ``n_params_identifiable``).
    """
    agg = aggregate(metrics)
    test = metrics[metrics["split"] == "test"]
    extra = {}
    for col in ("n_edges", "n_params_identifiable"):
        if col in test:
            extra[col] = test.groupby("variant")[col].agg(["mean", "min", "max"])
    rows = []
    for label in models:
        variant = MERGED.get(label, (label,))[0]
        missing = [s for s in SPLITS if (variant, s) not in agg.index]
        if missing:
            raise KeyError(f"No metrics of {label} ({variant}) on {missing}")
        if label in MERGED:
            other = MERGED[label][1]
            for split in SPLITS:
                a, b = agg.loc[(variant, split)], agg.loc[(other, split)]
                for col in ("poisson_deviance", "gini", "n_params"):
                    if abs(a[col] - b[col]) > IDENTITY_TOLERANCE:
                        raise ValueError(f"{label}: {variant} and {other} differ on {col} ({split}).")
        row = {"model": label, "variant": variant, "description": PAPER_MODELS.get(label, ""),
               "n_seeds": int(agg.loc[(variant, "val"), "n_seeds"]), "n_params": agg.loc[(variant, "val"), "n_params"]}
        for split in SPLITS:
            a = agg.loc[(variant, split)]
            row[f"deviance_x100_{split}"] = 100 * a["poisson_deviance"]
            row[f"deviance_x100_{split}_std"] = 100 * a["poisson_deviance_std"]
        test = agg.loc[(variant, "test")]
        row |= {"gini_val": agg.loc[(variant, "val"), "gini"], "gini_test": test["gini"],
                "gini_test_std": test["gini_std"], "calibration_test": test["calibration_ratio"],
                "fit_time_s": test["fit_time_s"]}
        stats = extra.get("n_edges")
        if stats is not None:
            row |= {k: stats.loc[variant, s] if variant in stats.index else np.nan
                    for k, s in (("n_edges", "mean"), ("n_edges_min", "min"), ("n_edges_max", "max"))}
        stats = extra.get("n_params_identifiable")
        if stats is not None:
            row["n_params_identifiable"] = stats.loc[variant, "mean"] if variant in stats.index else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def main_table(summary: pd.DataFrame, reference: str = "GLM2", models: Sequence[str] = MAIN_TABLE) -> pd.DataFrame:
    """Table 3 of the paper from :func:`summary_table`: deviances (x 100; mean and s.d. over the seeds) on the three
    sets, difference in test deviance from ``reference``, calibration ratio and Gini index on the test set."""
    s = summary.set_index("model")
    missing = [m for m in models if m not in s.index]
    if missing:
        raise KeyError(f"No summary row of {missing}")
    ref = s.loc[reference, "deviance_x100_test"]
    rows = []
    for m in models:
        r = s.loc[m]
        rows.append({"model": m, **{k: r[f"deviance_x100_{split}"] for k, split in
                                    (("train", "train"), ("val", "val"), ("test", "test"))},
                     "train_sd": r["deviance_x100_train_std"], "val_sd": r["deviance_x100_val_std"],
                     "test_sd": r["deviance_x100_test_std"],
                     "delta_test": np.nan if m == reference else r["deviance_x100_test"] - ref,
                     "calibration": r["calibration_test"], "gini": r["gini_test"]})
    cols = ["model", "train", "train_sd", "val", "val_sd", "test", "test_sd", "delta_test", "calibration", "gini"]
    return pd.DataFrame(rows)[cols]


def simplified_table(metrics: pd.DataFrame, rows: Sequence[tuple[str, str, str | None]] = SIMPLIFIED_TABLE
                     ) -> pd.DataFrame:
    """Table 5 of the paper: active edges (mean, minimum and maximum over the seeds), parameters, validation and test
    deviances (x 100), difference in test deviance from the unpruned KAN of the same architecture and test Gini."""
    s = summary_table(metrics, [r[0] for r in rows]).set_index("model")
    out = []
    for label, form, unpruned in rows:
        r = s.loc[label]
        out.append({"model": label, "form": form, "edges": r.get("n_edges", np.nan),
                    "edges_min": r.get("n_edges_min", np.nan), "edges_max": r.get("n_edges_max", np.nan),
                    "n_params": r["n_params"], "n_params_identifiable": r.get("n_params_identifiable", np.nan),
                    "val": r["deviance_x100_val"], "val_sd": r["deviance_x100_val_std"],
                    "test": r["deviance_x100_test"], "test_sd": r["deviance_x100_test_std"],
                    "delta_test": np.nan if unpruned is None
                    else r["deviance_x100_test"] - s.loc[unpruned, "deviance_x100_test"],
                    "gini": r["gini_test"]})
    return pd.DataFrame(out)


def _signed(x: float, decimals: int = 3) -> str:
    return "" if pd.isna(x) else f"${x:+.{decimals}f}$"


def _tabular(header: str, align: str, lines: Sequence[str], note: str) -> str:
    return "\n".join([f"% {note}", rf"\begin{{tabular}}{{{align}}}", r"\toprule", header + r" \\", r"\midrule",
                      *lines, r"\bottomrule", r"\end{tabular}", ""])


def main_table_latex(table: pd.DataFrame) -> str:
    """LaTeX ``tabular`` (booktabs) of :func:`main_table`, in the layout of Table 3 of the paper."""
    lines = []
    for r in table.itertuples(index=False):
        cells = [r.model, _with_sd(r.train, r.train_sd), _with_sd(r.val, r.val_sd), _with_sd(r.test, r.test_sd),
                 _signed(r.delta_test), f"{r.calibration:.3f}", f"{r.gini:.3f}"]
        lines.append(" & ".join(cells) + r" \\")
    header = r"Model & Train & Validation & Test & $\Delta$ vs GLM2 & Calibration & Gini"
    return _tabular(header, "lrrrrrr", lines, "Table 3. Poisson deviance x 100; mean (s.d.) over the seeds.")


def simplified_table_latex(table: pd.DataFrame) -> str:
    """LaTeX ``tabular`` (booktabs) of :func:`simplified_table`, in the layout of Table 5 of the paper."""
    lines = []
    for r in table.itertuples(index=False):
        edges = "" if pd.isna(r.edges) else f"{r.edges:,.0f}"
        if not pd.isna(r.edges) and r.edges_min != r.edges_max:
            edges += f" ({r.edges_min:,.0f}--{r.edges_max:,.0f})"
        params = f"{r.n_params:,.0f}"
        if not pd.isna(r.n_params_identifiable):
            params += f" ({r.n_params_identifiable:,.0f})"
        cells = [r.model, r.form, edges, params, _with_sd(r.val, r.val_sd), _with_sd(r.test, r.test_sd),
                 _signed(r.delta_test), f"{r.gini:.3f}"]
        lines.append(" & ".join(cells) + r" \\")
    header = r"Model & Form & Edges & Parameters & Validation & Test & $\Delta$ test & Gini"
    return _tabular(header, "llrrrrrr", lines, "Table 5. Poisson deviance x 100; mean (s.d.) over the seeds.")


def _with_sd(mean: float, sd: float) -> str:
    return f"{mean:.3f}" if pd.isna(sd) else f"{mean:.3f} ({sd:.3f})"


def to_latex(table: pd.DataFrame) -> str:
    """LaTeX ``tabular`` (booktabs) of :func:`summary_table`: parameters, deviances (x 100) and Gini indices."""
    lines = [
        "% Mean Poisson deviance x 100, mean (s.d.) over the seeds of the stochastic models.",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r" & & \multicolumn{2}{c}{Validation} & \multicolumn{3}{c}{Test} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-7}",
        r"Model & Parameters & Deviance & Gini & Deviance & Gini & Calibration \\",
        r"\midrule",
    ]
    for r in table.itertuples(index=False):
        cells = [r.model, f"{r.n_params:,.0f}", _with_sd(r.deviance_x100_val, r.deviance_x100_val_std),
                 f"{r.gini_val:.3f}", _with_sd(r.deviance_x100_test, r.deviance_x100_test_std), f"{r.gini_test:.3f}",
                 f"{r.calibration_test:.3f}"]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def compare_with_reference(metrics: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Largest absolute differences, by variant, between reproduced and published per-seed metrics.

    Columns: ``variant``, ``n_rows`` (seed and split pairs compared),
    ``max_abs_diff_deviance_x100``, ``max_abs_diff_gini``,
    ``max_abs_diff_calibration`` and ``n_params_equal``.
    """
    keys = ["variant", "seed", "split"]
    cols = ["poisson_deviance", "gini", "calibration_ratio", "n_params"]
    a = metrics[keys + cols].assign(seed=metrics["seed"].fillna(0).astype(int))
    b = reference[keys + cols].assign(seed=reference["seed"].fillna(0).astype(int))
    m = a.merge(b, on=keys, suffixes=("", "_ref"), validate="one_to_one")
    d = m.assign(**{f"d_{c}": (m[c] - m[f"{c}_ref"]).abs() for c in cols})
    out = d.groupby("variant", sort=False).agg(
        n_rows=("split", "size"),
        max_abs_diff_deviance_x100=("d_poisson_deviance", "max"),
        max_abs_diff_gini=("d_gini", "max"),
        max_abs_diff_calibration=("d_calibration_ratio", "max"),
        max_abs_diff_n_params=("d_n_params", "max"),
    ).reset_index()
    out["max_abs_diff_deviance_x100"] *= 100
    out["n_params_equal"] = out.pop("max_abs_diff_n_params") == 0
    return out


_SEED = re.compile(r"^(?P<variant>.+)_s(?P<seed>\d+)$")


def seed_pairs(a: Sequence[str], b: Sequence[str]) -> list[tuple[int | None, str, str]]:
    """Prediction columns to compare: ``(seed, column of a, column of b)``.

    Two stochastic models are paired seed by seed; a deterministic model (a
    single column without ``_s<seed>``) is compared with every seed of the other.
    """
    def seeds(cols):
        return {int(_SEED.match(c)["seed"]): c for c in cols if _SEED.match(c)}

    sa, sb = seeds(a), seeds(b)
    if sa and sb:
        return [(s, sa[s], sb[s]) for s in sorted(sa) if s in sb]
    if sa:
        return [(s, sa[s], b[0]) for s in sorted(sa)]
    if sb:
        return [(s, a[0], sb[s]) for s in sorted(sb)]
    return [(None, a[0], b[0])]


def prediction_columns(columns: Sequence[str]) -> dict[str, list[str]]:
    """Prediction columns grouped by variant: ``<variant>_s<seed>`` for a seeded model, the variant name otherwise."""
    out: dict[str, list[str]] = {}
    for col in columns:
        match = _SEED.match(col)
        out.setdefault(match["variant"] if match else col, []).append(col)
    return out


def load_predictions(cfg: dict, split: str, sources: Sequence[str] = tuple(SOURCES)
                     ) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Predictions of a split (files of ``sources``, see :data:`SOURCES`) in one frame, and the prediction columns
    of each variant."""
    preds = output_dirs(cfg)["predictions"]
    c = cfg["columns"]
    keys = [c["id"], c["target"], c["exposure"]]
    base = None
    for name in sources:
        path = preds / f"{name}_{split}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run notebooks/{SOURCES.get(name, '?')}.ipynb first.")
        frame = pd.read_parquet(path)
        if base is None:
            base = frame[keys].copy()
        elif not np.array_equal(frame[c["id"]].to_numpy(), base[c["id"]].to_numpy()):
            raise RuntimeError(f"The rows of {name}_{split}.parquet differ from the other prediction files.")
        for col in frame.columns.drop(keys):
            base[col] = frame[col].to_numpy()
    return base, prediction_columns(list(base.columns.drop(keys)))


def bootstrap_pairs(
    claims: np.ndarray,
    exposure: np.ndarray,
    preds: Mapping[str, np.ndarray],
    columns: Mapping[str, Sequence[str]],
    pairs: Sequence[Sequence[str]],
    n_boot: int,
    seed: int,
) -> pd.DataFrame:
    """Paired bootstrap (model minus reference) of each pair, seed by seed (:func:`seed_pairs`).

    ``preds`` maps a prediction column to its frequencies and ``columns`` a variant to its prediction columns.
    """
    rows = []
    for model, ref in pairs:
        for s, col_a, col_b in seed_pairs(columns[model], columns[ref]):
            res = paired_bootstrap_deviance(claims, exposure, np.asarray(preds[col_a], dtype=float),
                                            np.asarray(preds[col_b], dtype=float), n_boot=n_boot, seed=seed)
            rows.append({"model": model, "reference": ref, "seed": s, **res})
    return pd.DataFrame(rows, columns=["model", "reference", "seed", "diff", "ci_lower", "ci_upper", "se", "p_value"])


def bootstrap_tests(cfg: dict, splits: Sequence[str] = ("val", "test")) -> pd.DataFrame:
    """Paired bootstrap of the pairs of ``bootstrap.pairs`` (model minus reference), per seed and split."""
    b, c = cfg["bootstrap"], cfg["columns"]
    frames = []
    for split in splits:
        frame, columns = load_predictions(cfg, split)
        y, v = frame[c["target"]].to_numpy(float), frame[c["exposure"]].to_numpy(float)
        tests = bootstrap_pairs(y, v, frame, columns, b["pairs"], n_boot=b["n_boot"], seed=b["seed"])
        frames.append(tests.assign(split=split))
        log.info("Bootstrap tests on %s done", split)
    out = pd.concat(frames, ignore_index=True)
    return out[["split", *out.columns.drop("split")]]


def bootstrap_summary(tests: pd.DataFrame, alpha: float = ALPHA) -> pd.DataFrame:
    """Summary over the seeds of :func:`bootstrap_tests`, by split and pair (differences and s.e. x 100).

    ``n_significant`` counts the seeds with a two-sided p-value below ``alpha``
    (in either direction); ``p_value`` is given for a single comparison of two
    deterministic models only.
    """
    t = tests.assign(diff=100 * tests["diff"], se=100 * tests["se"], significant=tests["p_value"] < alpha)
    out = t.groupby(["split", "model", "reference"], sort=False).agg(
        diff_mean=("diff", "mean"), diff_min=("diff", "min"), diff_max=("diff", "max"), se_mean=("se", "mean"),
        n_significant=("significant", "sum"), n_seeds=("significant", "size"),
        p_single=("p_value", "first"), seed=("seed", "first"),
    ).reset_index()
    single = (out["n_seeds"] == 1) & out["seed"].isna()
    out["p_value"] = out["p_single"].where(single)
    return out.drop(columns=["p_single", "seed"])


def bootstrap_table(tests: pd.DataFrame, pairs: Sequence[Sequence[str]] = BOOTSTRAP_TABLE, split: str = "test",
                    alpha: float = ALPHA) -> pd.DataFrame:
    """Table 4 of the paper: :func:`bootstrap_summary` of ``pairs`` on ``split``, in the order of ``pairs``."""
    s = bootstrap_summary(tests[tests["split"] == split], alpha).set_index(["model", "reference"])
    missing = [tuple(p) for p in pairs if tuple(p) not in s.index]
    if missing:
        raise KeyError(f"No bootstrap test of {missing} on {split}: add the pairs to bootstrap.pairs in config.yaml.")
    return s.loc[[tuple(p) for p in pairs]].reset_index()


def bootstrap_table_latex(table: pd.DataFrame) -> str:
    """LaTeX ``tabular`` (booktabs) of :func:`bootstrap_table`, in the layout of Table 4 of the paper.

    A range over the seeds is written with two decimals (three when both ends
    round to the same value); a single comparison with three decimals and its p-value.
    """
    lines = []
    for r in table.itertuples(index=False):
        if pd.notna(r.p_value):
            p = "$p < 0.001$" if r.p_value < 0.001 else f"$p = {r.p_value:.3f}$"
            cells = [_signed(r.diff_mean), f"{r.se_mean:.3f}", p]
        else:
            d = 2 if f"{r.diff_min:+.2f}" != f"{r.diff_max:+.2f}" else 3
            cells = [f"{_signed(r.diff_min, d)} to {_signed(r.diff_max, d)}", f"{r.se_mean:.{d}f}",
                     f"{r.n_significant} of {r.n_seeds}"]
        lines.append(" & ".join([r.model, r.reference, *cells]) + r" \\")
    header = r"Model & Reference & Difference (range) & s.e. & Seeds at 5\%"
    return _tabular(header, "llrrc", lines, "Table 4. Paired bootstrap on the test set; deviance differences x 100.")
