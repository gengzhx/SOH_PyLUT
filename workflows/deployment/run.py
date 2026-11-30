"""MCU 部署与性能评价批量工作流 CLI 入口。"""

from __future__ import annotations

from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from workflows._common import run_workflow_cli
from workflows.deployment.stage import run_deployment_workflow


def main() -> None:
    run_workflow_cli(
        run_deployment_workflow,
        default_config_name="workflow/soh_deployment",
        description=__doc__ or "",
    )


if __name__ == "__main__":
    main()
