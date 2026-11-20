"""剪枝/量化后校准及阶段内完整性能评价入口。"""

import argparse

import yaml

from soh_pylut.runners.postcalibrate import run_postcalibration, validate_postcalibration_config
from soh_pylut.runtime.context import require_repository_root
from soh_pylut.utils.config import compose_config, to_plain_dict


def main():
    """组合具名方案；validate-only 仅核对输入与训练矩阵。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-name", default="workflow/soh_postcalibration")
    parser.add_argument("--validate-only", action="store_true")
    args, overrides = parser.parse_known_args()
    repository = require_repository_root()
    cfg = to_plain_dict(compose_config(
        repository.root / "configs", config_name=args.config_name, overrides=overrides,
    ))
    if args.validate_only:
        print(yaml.safe_dump(validate_postcalibration_config(cfg, repository), sort_keys=False))
        return
    result = run_postcalibration(cfg, context=repository)
    print(result["run_dir"])


if __name__ == "__main__":
    main()
