"""在训练前检查并保存固定标签视图的预算与身份，不启动训练或读取 Test。"""

import argparse
from pathlib import Path

from soh_pylut.data.views import read_calibration_view
from soh_pylut.runtime.context import require_repository_root
from soh_pylut.utils.config import compose_config, to_plain_dict
from soh_pylut.utils.io import write_yaml


def main():
    """使用与 dltrain 完全相同的视图物化函数，输出到显式新目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-name", default="training/soh_lut_postcalibration")
    parser.add_argument("--output", required=True)
    args, overrides = parser.parse_known_args()
    root = require_repository_root().root
    cfg = to_plain_dict(compose_config(root / "configs", config_name=args.config_name, overrides=overrides))
    output = (root / Path(args.output)).resolve()
    if not output.is_relative_to(root / "runs"):
        raise ValueError("view preparation output must be under runs/")
    output.mkdir(parents=True, exist_ok=False)
    data = cfg["data"]
    manifests = {}
    for role, fraction in (("train", data["label_fraction"]), ("val", data["validation_label_fraction"])):
        _, manifests[role] = read_calibration_view(
            root / data["dataset_root"], role, method=cfg["task"]["method"],
            label_unit=data["label_unit"], label_fraction=fraction, view_seed=data["view_seed"],
            train_battery_count=data["train_battery_count"],
            train_battery_indices=data["train_battery_indices"],
            battery_selection_seed=data["battery_selection_seed"], physics_scope=data["physics_scope"],
        )
    write_yaml(output / "views.yaml", manifests)
    print(output)


if __name__ == "__main__":
    main()
