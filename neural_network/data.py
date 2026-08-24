"""Discovery and deterministic splitting of private recording files."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Iterable

LABEL_PREFIXES = ("noise", "L_single", "R_single", "blink_double")


def recording_label(path: Path | str) -> str:
    """Return the protocol label encoded by a recording filename."""
    name = Path(path).name
    if name.startswith("noise") or name.startswith("blink_single"):
        return "N"
    if name.startswith("L_single"):
        return "L"
    if name.startswith("R_single"):
        return "R"
    if name.startswith("blink_double"):
        return "B"
    raise ValueError(f"Unrecognised recording label: {name}")


def discover_recordings(data_directory: Path | str) -> list[Path]:
    """Find supported CSV recordings or explain how to supply private data."""
    data_directory = Path(data_directory)
    files = sorted(
        path
        for path in data_directory.glob("*.csv")
        if any(path.name.startswith(prefix) for prefix in LABEL_PREFIXES)
    )
    if not files:
        raise FileNotFoundError(
            f"No training recordings found in {data_directory}. "
            "See data/README.md for the required private dataset layout."
        )
    return files


def split_recordings(
    files: Iterable[Path | str],
    *,
    test_fraction: float = 0.1,
    seed: int = 42,
) -> tuple[list[Path], list[Path]]:
    """Create a stratified file-level split with no train/test overlap."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between zero and one")

    grouped: dict[str, list[Path]] = {label: [] for label in ("N", "L", "R", "B")}
    for file in files:
        path = Path(file)
        grouped[recording_label(path)].append(path)

    rng = random.Random(seed)
    testing: set[Path] = set()
    all_files: set[Path] = set()
    for label_files in grouped.values():
        label_files = sorted(label_files)
        all_files.update(label_files)
        if len(label_files) >= 2:
            count = max(1, int(len(label_files) * test_fraction))
            testing.update(rng.sample(label_files, count))

    training = all_files - testing
    if not training or not testing:
        raise ValueError("At least two recordings per represented class are required for a split")
    return sorted(training), sorted(testing)

