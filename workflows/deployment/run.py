"""MCU 部署与性能评价批量工作流 CLI 入口。"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import yaml

from soh_pylut.runtime.context import require_repository_root
from soh_pylut.utils.config import compose_config, to_plain_dict
from workflows.deployment.stage import run_deployment_workflow


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    config_name = "workflow/soh_deployment"
    resume_dir: Path | None = None
    overrides: list[str] = []

    it = iter(args)
    for arg in it:
        if arg == "--config-name":
            config_name = next(it)
        elif arg.startswith("--config-name="):
            config_name = arg.split("=", 1)[1]
        elif arg == "--resume":
            resume_dir = Path(next(it))
        elif arg.startswith("--resume="):
            resume_dir = Path(arg.split("=", 1)[1])
        else:
            overrides.append(arg)

    repository = require_repository_root()
    cfg: dict[str, Any] = {}
    if resume_dir is None:
        cfg = to_plain_dict(
            compose_config(repository.root / "configs", config_name=config_name, overrides=overrides)
        )
    result = run_deployment_workflow(cfg, repository=repository, resume_dir=resume_dir)
    print(yaml.safe_dump(result, allow_unicode=True, sort_keys=False), end="")
    return 0 if result.get("status") == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
