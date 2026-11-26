"""独立任务：XJTU 量化网格后校准与校准前后/物理优势评估。"""

from __future__ import annotations

from pathlib import Path
import sys

_HERE = Path(__file__).resolve().parent
for _p in (_HERE, _HERE.parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from cross_common import run_workflow_cli
from postcalibrate_dataset import run_postcalibrate_dataset


def main() -> None:
    run_workflow_cli(
        run_postcalibrate_dataset,
        default_config_name="workflow/cross_dataset/postcalibrate_xjtu",
        description=__doc__ or "",
    )


if __name__ == "__main__":
    main()
