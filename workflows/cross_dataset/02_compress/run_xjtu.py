"""独立任务：XJTU PIKAN 完整网格压缩与压缩前后性能评估。"""

from __future__ import annotations

from pathlib import Path
import sys

_HERE = Path(__file__).resolve().parent
for _p in (_HERE, _HERE.parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from cross_common import run_workflow_cli
from compress_dataset import run_compress_dataset


def main() -> None:
    run_workflow_cli(
        run_compress_dataset,
        default_config_name="workflow/cross_dataset/compress_xjtu",
        description=__doc__ or "",
    )


if __name__ == "__main__":
    main()
