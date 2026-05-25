from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PlinkPrefix:
    prefix: Path
    bed: Path
    bim: Path
    fam: Path


def validate_plink_prefix(prefix: str | Path) -> PlinkPrefix:
    prefix_path = Path(prefix)
    files = PlinkPrefix(
        prefix=prefix_path,
        bed=prefix_path.with_suffix(".bed"),
        bim=prefix_path.with_suffix(".bim"),
        fam=prefix_path.with_suffix(".fam"),
    )
    missing = [path for path in (files.bed, files.bim, files.fam) if not path.exists()]
    if missing:
        raise FileNotFoundError(f"缺少 PLINK 文件: {', '.join(str(path) for path in missing)}")
    return files


def read_fam_sample_ids(prefix: str | Path) -> list[str]:
    plink_files = validate_plink_prefix(prefix)
    sample_ids: list[str] = []
    with plink_files.fam.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            sample_ids.append(stripped.split()[1])
    return sample_ids
