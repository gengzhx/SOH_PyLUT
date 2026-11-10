"""数据集构建编排；数据表示、处理算法和存储格式由适配器拥有。"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import tempfile
from typing import Any,Dict
from uuid import uuid4

import shutil
from hydra.utils import instantiate

from soh_pylut.runtime.context import RepositoryContext
from soh_pylut.runtime.paths import DATA_ROOT, resolve_under_root
from soh_pylut.utils.config import to_plain_dict
from soh_pylut.utils.io import (
    ensure_dir,
    now_iso,
    read_yaml,
    write_yaml,
    file_hashes
)

from .adapters.base import DatasetAdapter


SCHEMA_VERSION = "adapter-dataset-v1"
PRODUCER = "soh_pylut.data_build.builder"


def run_data_build(
    cfg: Any,
    context: RepositoryContext | None = None,
) -> Dict[str, Any]:
    """保持现有 CLI 调用入口。"""
    payload = to_plain_dict(cfg)
    return build_dataset_version(
        payload.get("dataset_build", payload),
        root=context.root if context else None,
        allow_absolute=context.allow_absolute_paths if context else True,
    )


def build_dataset_version(
    cfg: Dict[str, Any],
    root: Path | None = None,
    *,
    allow_absolute: bool = True,
) -> Dict[str, Any]:
    """执行适配器流水线，校验后提交一个数据集版本。"""
    cfg = to_plain_dict(cfg)
    required = {
        "name", "version", "output_root", "seed",
        "adapter", "source", "split", "statistics",
    }
    if required - cfg.keys() or cfg.keys() - (required | {"overwrite"}):
        raise ValueError("dataset_build 存在缺失或不支持的字段")

    if any(
        not isinstance(cfg[key], Dict)
        for key in ("adapter", "source", "split", "statistics")
    ):
        raise TypeError(
            "adapter/source/split/statistics 必须是映射"
        )

    if any(
        not isinstance(cfg[key], str) or not cfg[key]
        for key in ("name", "version")
    ):
        raise ValueError("name/version 必须为非空字符串")

    seed = cfg["seed"]
    overwrite = cfg.get("overwrite", False)
    if type(seed) is not int or seed < 0:
        raise ValueError("seed 必须为非负整数")
    if type(overwrite) is not bool:
        raise TypeError("overwrite 必须为布尔值")

    # 这里只校验公共路径契约。
    root = (root or Path.cwd()).resolve()
    raw = Path(cfg["output_root"])
    raw = raw if raw.is_absolute() else root / raw

    if (
        (root / DATA_ROOT).resolve() != root / DATA_ROOT
        or raw.is_symlink()
    ):
        raise ValueError("数据输出路径不能通过符号链接重定向")

    output = resolve_under_root(
        root,
        cfg["output_root"],
        allowed_root=DATA_ROOT,
        field="dataset_build.output_root",
        allow_absolute=allow_absolute,
    )
    if (
        output.parent != root / DATA_ROOT
        or output.name != cfg["version"]
    ):
        raise ValueError(
            "output_root 必须为 data/processed/<version>"
        )

    _check_destination(output, root, overwrite=overwrite)#检查文件是否存在以及路径是否安全

    # 数据相关操作全部交给适配器。
    adapter = _build_adapter(cfg["adapter"])
    dataset = adapter.create_dataset(cfg["source"], seed=seed)
    splits = adapter.create_splits(
        dataset, cfg["split"], seed=seed
    )

    if (
        not isinstance(splits, dict)
        or set(splits) != {"train", "val", "test"}
    ):
        raise ValueError(
            "适配器必须返回 train/val/test 三个数据角色"
        )

    # 统计方法只接收训练数据，不接收整个 splits。
    statistics = adapter.create_statistics(
        splits["train"], cfg["statistics"]
    )
    if not isinstance(statistics, dict):
        raise TypeError("create_statistics 必须返回字典")

    ensure_dir(output.parent)
    with tempfile.TemporaryDirectory(
        prefix=f".{output.name}.build-",
        dir=output.parent,
    ) as temporary: #在最终目录 output 的同级目录中创建临时目录，名称类似 .数据集名.build-随机字符。程序退出 with 代码块后，临时目录会自动清理。
        staging = ensure_dir(Path(temporary) / "version")

        metadata = adapter.write_dataset(splits, staging) #适配器把数据分割（如 train/validation/test）写入 staging，并返回元数据。代码要求返回值是字典，且含有字符串类型的 schema_version。
        if (
            not isinstance(metadata, dict)
            or not isinstance(metadata.get("schema_version"), str)
        ):
            raise TypeError(
                "write_dataset 必须返回包含 schema_version 的元数据字典"
            )

        if any(
            (staging / name).exists()
            for name in ("statistics.yaml", "dataset.yaml")
        ):
            raise ValueError(
                "statistics.yaml/dataset.yaml 由 builder 统一写入"
            )

        write_yaml(staging / "statistics.yaml", statistics)

        manifest = {
            "build_config": cfg,
            "content_sha256": file_hashes(staging),
        }
        write_yaml(staging / "dataset.yaml", manifest)

        # 适配器检查具体文件格式，builder 检查公共产物完整性。
        if not isinstance(adapter.read_dataset(staging), dict):
            raise TypeError(
                "read_dataset 必须返回字典并完成格式读回校验"
            ) #确保read_dataset可以完成对数据集的读回

        if (
            read_yaml(staging / "dataset.yaml") != manifest
            or read_yaml(staging / "statistics.yaml") != statistics
            or file_hashes(staging) != manifest["content_sha256"]
        ):
            raise ValueError("构建产物读回不一致")

        backup = _commit(
            staging, output, root, overwrite=overwrite
        )

    return {
        "status": "success",
        "dataset_root": str(output),
        "dataset_yaml": str(output / "dataset.yaml"),
        "statistics_yaml": str(output / "statistics.yaml"),
        "split_counts": metadata.get("split_counts"),
    }


def _build_adapter(
    adapter_cfg: dict[str, Any],
) -> DatasetAdapter:
    if not isinstance(adapter_cfg.get("_target_"), str):
        raise ValueError(
            "adapter._target_ 必须为适配器类的完整路径"
        )

    adapter = instantiate(adapter_cfg, _convert_="all")
    if not isinstance(adapter, DatasetAdapter):
        raise TypeError("adapter 必须继承 DatasetAdapter")
    return adapter


def _check_destination(
    output: Path,
    root: Path,
    *,
    overwrite: bool,
) -> None:
    #用于在写入或覆盖数据集之前，检查目标路径是否安全、是否符合覆盖条件
    if output.is_symlink():
        raise ValueError("输出目录不能是符号链接")
    if not output.exists():
        return
    if not overwrite:
        raise FileExistsError(output)


def _commit(
    staging: Path,
    output: Path,
    root: Path,
    *,
    overwrite: bool,
) -> Path | None:
    """提交前再次检查归属；覆盖时保留旧目录，异常时恢复。"""
    lock = output.parent / f".{output.name}.commit.lock"
    descriptor = os.open(
        lock,
        os.O_CREAT | os.O_EXCL | os.O_WRONLY,
        0o600,
    )
    backup = None

    try:
        _check_destination(output, root, overwrite=overwrite)

        if output.exists(): 
            backup = output.with_name(
                f".{output.name}.backup-{uuid4().hex}"
            )
            output.rename(backup)

        try:
            staging.rename(output)
        except BaseException:
            if backup is not None:
                backup.rename(output)
            raise
        if backup is not None:
            shutil.rmtree(backup)
        return None
    finally:
        os.close(descriptor)
        lock.unlink()