"""Configuration, output folders, seeds, checksums, logging and the cached process pool."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import random
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import yaml

log = logging.getLogger(__name__)

#: Root of the repository (the folder that contains ``config.yaml`` and ``kanfreq/``).
ROOT = Path(__file__).resolve().parents[1]

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def _merge(base: dict, override: dict) -> dict:
    """Recursive update of ``base`` with ``override`` (dictionaries merged, other values replaced)."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(quick: bool = False, path: Path | None = None) -> dict:
    """Read ``config.yaml``; in quick mode, apply its ``quick`` section.

    Quick mode is on if ``quick`` is true or if the environment variable
    ``KANFREQ_QUICK`` is ``1``. ``cfg["quick"]`` records the mode.
    """
    cfg = yaml.safe_load((path or ROOT / "config.yaml").read_text(encoding="utf-8"))
    overrides = cfg.pop("quick", {})
    is_quick = bool(quick) or os.environ.get("KANFREQ_QUICK", "0") == "1"
    if is_quick:
        cfg = _merge(cfg, overrides)
    cfg["quick"] = is_quick
    return cfg


def output_dirs(cfg: dict) -> dict[str, Path]:
    """Output folders ``tables``, ``predictions``, ``models`` and ``logs`` (created if needed)."""
    base = ROOT / cfg["paths"]["results"]
    dirs = {name: base / name for name in ("tables", "predictions", "models", "logs")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def set_seed(seed: int) -> None:
    """Seed ``random``, ``numpy`` and ``torch`` (estimators receive their seed explicitly)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    import torch

    torch.manual_seed(seed)


def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    """SHA-256 checksum of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def setup_logging(cfg: dict, stage: str, console: bool = True) -> None:
    """Log to ``logs/<stage>.log`` (and to the console / notebook if ``console``).

    Called at the top of each notebook and in the initializer of the worker
    processes (``console=False``), so that the progress of long jobs can be
    followed in the log file while they run.
    """
    handlers: list[logging.Handler] = [
        logging.FileHandler(output_dirs(cfg)["logs"] / f"{stage}.log", encoding="utf-8")
    ]
    if console:
        handlers.append(logging.StreamHandler())
    logging.basicConfig(level=logging.WARNING, format=LOG_FORMAT, handlers=handlers, force=True)
    logging.getLogger("kanfreq").setLevel(logging.INFO)


def configure_torch(threads: int | None) -> None:
    """Thread count (``None``: PyTorch default) and deterministic algorithms, as in the paper runs."""
    import torch

    if threads:
        torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def config_fingerprint(settings) -> str:
    """Short hash of the settings that determine a result (any JSON-serializable object)."""
    text = json.dumps(settings, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def without(d: dict, *keys: str) -> dict:
    """Deep copy of ``d`` without ``keys`` (e.g. settings that change the run time, not the results)."""
    return copy.deepcopy({k: v for k, v in d.items() if k not in keys})


def run_parallel(
    func: Callable,
    jobs: Sequence[tuple],
    cache_files: Sequence[Path],
    n_workers: int,
    initializer: Callable | None = None,
    initargs: tuple = (),
    fingerprint=None,
) -> list:
    """Run ``func(*job)`` for every job in worker processes, with one cache file per job.

    A job whose cache file exists is loaded instead of being run, so that an
    interrupted notebook resumes where it stopped. With ``fingerprint`` (the
    settings that determine the results), every result (a dictionary) records
    their hash under ``_fingerprint``, and a cache file made with other
    settings is recomputed instead of being reused. Each result is saved with
    ``torch.save`` as soon as it is available. ``func`` and ``initializer`` must
    be defined at module level (worker processes import them). Returns the
    results in the order of ``jobs``.
    """
    import torch

    if len(jobs) != len(cache_files):
        raise ValueError("One cache file per job is needed.")
    fp = None if fingerprint is None else config_fingerprint(fingerprint)
    results: list = [None] * len(jobs)
    todo = []
    for k, path in enumerate(cache_files):
        if Path(path).exists():
            res = torch.load(path, weights_only=False)
            if fp is None or (isinstance(res, dict) and res.get("_fingerprint") == fp):
                results[k] = res
                continue
            log.warning("%s was computed with other settings: recomputed", Path(path).name)
        todo.append(k)
    log.info("%d jobs: %d cached, %d to run on %d workers", len(jobs), len(jobs) - len(todo), len(todo), n_workers)
    if not todo:
        return results
    with ProcessPoolExecutor(min(n_workers, len(todo)), initializer=initializer, initargs=initargs) as pool:
        futures = {pool.submit(func, *jobs[k]): k for k in todo}
        for n_done, fut in enumerate(as_completed(futures), start=1):
            k = futures[fut]
            results[k] = fut.result()
            if fp is not None:
                results[k]["_fingerprint"] = fp
            torch.save(results[k], cache_files[k])
            log.info("Job %s done (%d/%d)", jobs[k], n_done, len(todo))
    return results
