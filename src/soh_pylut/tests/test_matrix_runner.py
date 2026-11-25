"""通用矩阵展开、run_matrix 执行、断点续跑与 CLI 入口测试。"""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from soh_pylut import cli
from soh_pylut.experiments.matrix import expand_matrix_jobs
from soh_pylut.runners import experiment as experiment_runner
from soh_pylut.runners.matrix import run_matrix
from soh_pylut.runtime.context import require_repository_root
from soh_pylut.utils.config import compose_config, to_plain_dict
from soh_pylut.utils.io import read_yaml


ROOT = Path(__file__).resolve().parents[3]


def _make_repository(root: Path):
    shutil.copytree(ROOT / "configs", root / "configs")
    (root / "pyproject.toml").write_text("", encoding="utf-8")
    (root / "src").mkdir()
    return require_repository_root(root)


def test_expand_matrix_jobs_union_deduplication_and_override_encoding():
    cfg = {
        "job_type": "train",
        "config_name": "postcalibration/single_lut",
        "fixed_overrides": ["data.dataset_root=data/processed/hust_battery_v001"],
        "items": [
            {
                "id": "M25_R16_B8",
                "overrides": ["model.asset_path=runs/a/asset.pt"],
                "metadata": {"source_tag": "M25_R16_B8", "bitwidth": 8},
            }
        ],
        "grids": [
            {
                "task.method": ["data_only", "data_physics"],
                "data.label_fraction": [0.1, 1.0],
                "trainer.inference_mode": [False],
                "data.train_battery_count": [None],
            },
            {
                "task.method": ["physics_only", "data_only"],
                "data.label_fraction": [0.0, 1.0],
                "trainer.inference_mode": [False],
                "data.train_battery_count": [None],
            },
        ],
    }

    jobs, param_records = expand_matrix_jobs(cfg)

    # 第一组 4 个 + 第二组 4 个，其中 (data_only, 1.0) 与第一组重复被去重，共 7 个。
    assert len(jobs) == 7
    assert len(param_records) == 7
    assert jobs[0]["name"] == "M25_R16_B8__0000"
    assert jobs[0]["type"] == "train"
    assert jobs[0]["overrides"][0] == "data.dataset_root=data/processed/hust_battery_v001"
    assert jobs[0]["overrides"][1] == "model.asset_path=runs/a/asset.pt"
    assert 'task.method="data_only"' in jobs[0]["overrides"]
    assert "trainer.inference_mode=false" in jobs[0]["overrides"]
    assert "data.train_battery_count=null" in jobs[0]["overrides"]
    assert param_records[0]["source_tag"] == "M25_R16_B8"
    assert param_records[0]["bitwidth"] == 8
    assert param_records[0]["task.method"] == "data_only"


def test_run_matrix_supports_cli_root_key_artifact_exporter_and_resume(tmp_path, monkeypatch):
    repository = _make_repository(tmp_path)
    calls: list[dict[str, object]] = []
    fail_second = True

    def fake_run_train(job_cfg, context=None):
        calls.append(job_cfg)
        seed = job_cfg["run"]["seed"]
        if fail_second and seed == 1:
            raise RuntimeError("transient error on seed 1")
        run_dir = tmp_path / "runs/mock" / f"seed_{seed}"
        ckpt = run_dir / "checkpoints/best.ckpt"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        ckpt.write_text("ckpt", encoding="utf-8")
        return {"status": "success", "run_dir": str(run_dir), "best_checkpoint": str(ckpt)}

    monkeypatch.setattr(experiment_runner, "run_train", fake_run_train)

    cfg = {
        "matrix": {
            "name": "seed_sweep",
            "job_type": "train",
            "config_name": "training/soh_mlp",
            "grids": {"run.seed": [0, 1]},
        }
    }

    def exporter(job, params, job_dir):
        target = job_dir / "asset.pt"
        target.write_text(f"seed={params['run.seed']}", encoding="utf-8")
        return target

    with pytest.raises(RuntimeError, match="transient error on seed 1"):
        run_matrix(cfg, context=repository, artifact_exporter=exporter, show_progress=False)

    matrix_dirs = list((tmp_path / "runs/matrices/seed_sweep").iterdir())
    assert len(matrix_dirs) == 1
    output_dir = matrix_dirs[0]
    assert len(calls) == 2

    fail_second = False
    resumed = run_matrix(
        cfg,
        context=repository,
        resume_dir=output_dir,
        artifact_exporter=exporter,
        show_progress=False,
    )

    # 续跑只执行未成功的 seed=1，seed=0 不重复训练
    assert len(calls) == 3
    assert resumed["status"] == "success"
    assert resumed["counts"] == {"total": 2, "pending": 0, "running": 0, "success": 2, "failed": 0, "interrupted": 0}
    assert [row["params"]["run.seed"] for row in resumed["records"]] == [0, 1]
    assert all(Path(row["artifact"]).is_file() for row in resumed["records"])
    saved = read_yaml(output_dir / "matrix_result.yaml")
    assert saved["records"][1]["checkpoint"].endswith("seed_1/checkpoints/best.ckpt")


def test_matrix_default_config_and_cli_validate_only(tmp_path):
    cfg = to_plain_dict(compose_config(ROOT / "configs", config_name="matrix"))
    assert cfg["matrix"]["name"] == "default"
    assert cfg["matrix"]["job_type"] == "train"

    proc = subprocess.run(
        [sys.executable, "-c", "from soh_pylut.cli import run_matrix; run_matrix()", "--validate-only"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "validation_only: true" in proc.stdout
    assert "matrix:" in proc.stdout
