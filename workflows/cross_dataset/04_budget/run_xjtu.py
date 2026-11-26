"""独立任务：XJTU 不同训练电池数与标签比例下的后校准与评估。"""

from __future__ import annotations

from pathlib import Path
import sys

_HERE = Path(__file__).resolve().parent
for _p in (_HERE, _HERE.parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from budget_dataset import run_budget_dataset
from cross_common import run_workflow_cli


def main() -> None:
    run_workflow_cli(
        run_budget_dataset,
        default_config_name="workflow/cross_dataset/budget_xjtu",
        description=__doc__ or "",
    )


if __name__ == "__main__":
    main()
