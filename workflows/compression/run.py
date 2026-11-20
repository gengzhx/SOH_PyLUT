from __future__ import annotations

import argparse
from typing import Any

import yaml

from soh_pylut.runners.compress import run_compression, validate_compression_config
from soh_pylut.runners.experiment import run_experiment
from soh_pylut.runners.train import run_train
from soh_pylut.runtime.context import RepositoryContext, require_repository_root
from soh_pylut.utils.config import compose_config, to_plain_dict

__all__ = ["run_compression", "run_train", "validate_compression_config", "main"]


def _validate_entry(cfg: dict[str, Any], repository: RepositoryContext) -> dict[str, Any]:
    if "experiment" in cfg:
        jobs = []
        for job in cfg["experiment"]["jobs"]:
            job_cfg = to_plain_dict(compose_config(
                repository.root / "configs",
                config_name=job["config_name"],
                overrides=job.get("overrides", []),
            ))
            summary: dict[str, Any] = {"name": job.get("name"), "type": job["type"]}
            if job["type"] == "compress":
                summary["compression"] = validate_compression_config(job_cfg, context=repository)
            jobs.append(summary)
        return {"experiment": cfg["experiment"]["name"], "jobs": jobs}
    return validate_compression_config(cfg, context=repository)


def main() -> None:
    """组合压缩或实验配置并执行；--validate-only 只校验输入及矩阵，不创建运行目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-name", default="compression/soh_pikan")
    parser.add_argument("--validate-only", action="store_true")
    args, overrides = parser.parse_known_args()
    repository = require_repository_root()
    cfg = to_plain_dict(compose_config(
        repository.root / "configs", config_name=args.config_name, overrides=overrides,
    ))
    if args.validate_only:
        print(yaml.safe_dump(_validate_entry(cfg, repository), sort_keys=False))
        return
    if "experiment" in cfg:
        result = run_experiment(cfg, context=repository)
        print(result["output_dir"])
        return
    result = run_compression(cfg, context=repository)
    print(result["run_dir"])


if __name__ == "__main__":
    main()
