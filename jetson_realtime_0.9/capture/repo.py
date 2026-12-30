"""流程根目录。源码包和 Nuitka 打成的 .so 都能找到 models/、build/。"""

from __future__ import annotations

from pathlib import Path


def repo_root(start: Path | None = None) -> Path:
    here = Path(start or __file__).resolve()
    cur = here if here.is_dir() else here.parent
    for cand in (cur, *cur.parents):
        if (cand / "build").is_dir() and (
            (cand / "models").is_dir() or (cand / "calib").is_dir()
        ):
            return cand
    raise FileNotFoundError("找不到流程根目录（需要 build/ 以及 models/ 或 calib/）")
