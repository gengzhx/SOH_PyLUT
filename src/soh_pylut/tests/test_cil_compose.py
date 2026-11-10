"""验证命令行解析、真实 Hydra 配置组合和执行函数收到的参数。

以 ``uv run mlbuild-data --config-name=codex sample=2`` 为例。
``uv run`` 负责启动入口；Python 入口看到的 sys.argv 从 mlbuild-data 开始。
测试只替换最终的数据构建函数，保留 CLI 的解析、组合和动态分发过程。
"""

import sys
from unittest.mock import Mock

import pytest
from hydra.errors import ConfigCompositionException, MissingConfigException

from soh_pylut import cli
from soh_pylut.data_build import builder
from soh_pylut.utils.config import ContractError


@pytest.fixture
def cli_repository(tmp_path, monkeypatch):
    """在临时仓库中放置两个不同配置，检查 --config-name 是否真正生效。"""
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    (tmp_path / "src").mkdir()
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "codex.yaml").write_text(
        "sample: 1\nconfig_source: codex\n", encoding="utf-8"
    )
    (configs / "build_dataset.yaml").write_text(
        "sample: 9\nconfig_source: build_dataset\n", encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    # _run 会把临时仓库加入 sys.path；测试结束后恢复原来的搜索路径。
    monkeypatch.setattr(sys, "path", sys.path.copy())
    return tmp_path


@pytest.fixture
def build_handler(monkeypatch):
    """捕获真实 _execute 调用的 run_data_build，避免生成数据文件。"""
    handler = Mock(return_value={"status": "success"})
    monkeypatch.setattr(builder, "run_data_build", handler)
    return handler


@pytest.mark.parametrize("selector", [["--config-name=codex"], ["--config-name", "codex"]])
def test_parse_build_dataset_arguments(monkeypatch, selector):
    """控制参数与 Hydra override 分开，sample=2 在此阶段仍是字符串。"""
    monkeypatch.setattr(sys, "argv", ["mlbuild-data", *selector, "sample=2"])

    config_name, overrides, validation_only = cli._parse_arguments("build_dataset")

    assert config_name == "codex"
    assert overrides == ["sample=2"]
    assert validation_only is False


@pytest.mark.parametrize(
    "arguments, expected_config",
    [
        ([], {"sample": 9, "config_source": "build_dataset"}),
        (["--config-name=codex", "sample=2"], {"sample": 2, "config_source": "codex"}),
        (["--config-name", "codex", "sample=2"], {"sample": 2, "config_source": "codex"}),
    ],
)
def test_build_dataset_forwards_parsed_config_to_handler(
    cli_repository, build_handler, monkeypatch, arguments, expected_config
):
    """经过 build_dataset → _run → _compose → _execute 到达最终 handler。"""
    monkeypatch.setattr(sys, "argv", ["mlbuild-data", *arguments])

    result = cli.build_dataset()

    build_handler.assert_called_once()
    received_cfg = build_handler.call_args.args[0]
    context = build_handler.call_args.kwargs["context"]
    assert type(received_cfg) is dict
    assert type(received_cfg["sample"]) is int
    assert context.root == cli_repository
    assert context.cwd == cli_repository
    assert list(context.config_overrides) == (["sample=2"] if arguments else [])
    # 不传 cfg 时进入命令行模式：打印执行结果，返回 None。
    assert result is None
    assert not (cli_repository / "data").exists()
    assert received_cfg == expected_config


@pytest.mark.parametrize(
    "arguments, message",
    [
        (["--config-name"], "requires"),
        (["--config-name="], "requires"),
        (["--config-name", "--config-name=codex"], "requires"),
        (["--config-name=codex", "--config-name=codex"], "once"),
    ],
)
def test_invalid_config_selector_does_not_call_handler(
    cli_repository, build_handler, monkeypatch, arguments, message
):
    monkeypatch.setattr(sys, "argv", ["mlbuild-data", *arguments])

    with pytest.raises(ContractError, match=message):
        cli.build_dataset()

    build_handler.assert_not_called()


def test_unknown_override_does_not_call_handler(cli_repository, build_handler, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["mlbuild-data", "unknown_field=2"])

    with pytest.raises(ConfigCompositionException, match="unknown_field"):
        cli.build_dataset()

    build_handler.assert_not_called()


def test_missing_named_config_does_not_call_handler(cli_repository, build_handler, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["mlbuild-data", "--config-name=missing"])

    with pytest.raises(MissingConfigException, match="missing"):
        cli.build_dataset()

    build_handler.assert_not_called()
