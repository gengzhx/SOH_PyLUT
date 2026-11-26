"""独立任务：训练 XJTU 数据集的 PIKAN 模型并评估。"""

from __future__ import annotations

from pathlib import Path
import sys

_HERE = Path(__file__).resolve().parent
for _p in (_HERE, _HERE.parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from cross_common import run_workflow_cli
from train_dataset import run_train_dataset


def main() -> None:
    run_workflow_cli(
        run_train_dataset,
        default_config_name="workflow/cross_dataset/train_xjtu",
        description=__doc__ or "",
    )


if __name__ == "__main__":
    main()
