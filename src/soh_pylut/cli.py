"""具有通用准入控制、仅校验模式以及退出状态支持的惰性加载公开命令"""
from __future__ import annotations

import importlib #
from dataclasses import replace #复制现有的 dataclass 实例，并在复制过程中替换指定的字段值，生成一个新的对象。
import sys
from pathlib import Path
from typing import Any

import yaml
from hydra import compose, initialize_config_dir #compose:根据指定的配置文件名和动态覆盖参数，合成并返回最终的配置对象. initialize_config_dir:初始化 Hydra 的配置搜索路径，专门用于传入绝对路径（Absolute Path）

from soh_pylut.utils.config import ContractError #配置或冻结执行契约不符合要求时抛出的异常
from soh_pylut.runtime.context import require_repository_root
from soh_pylut.utils.config import compose_config,to_plain_dict
#require_repository_root：检查当前目录（或传入的目录）是否包含 pyproject.toml、configs/ 和 src/，通过后返回描述仓库路径的 RepositoryContext。它是公共 CLI 的仓库根目录检查，不会创建运行目录
#resolve_execution(cfg, operation, context) :operation, context)	对配置做执行准入校验：检查配置字段和组件、解析数据等引用、生成执行身份，并核对正式执行契约。返回包含解析后配置、引用和身份信息的 ResolvedExecution；它不会分配 run 目录或实例化模型、数据组件。
OPERATIONS = {
    "build_dataset": ("soh_pylut.data_build.builder", "run_data_build"),
    "train": ("soh_pylut.runners.train", "run_train"),
    "hpo": ("soh_pylut.runners.hpo", "run_hpo"),
    "compress": ("soh_pylut.runners.compress", "run_compress"),
    "experiment": ("soh_pylut.runners.experiment", "run_experiment"),
    "matrix": ("soh_pylut.runners.matrix", "run_matrix"),
    "deploy": ("soh_pylut.runners.deploy", "run_deploy"),
} #命令路由映射表,将各个业务操作的字符串别名，映射为对应的 (模块导入路径, 目标执行函数名) 元组


def build_dataset(cfg: Any | None = None):
    """Build the configured processed dataset."""
    return _run("build_dataset", cfg) #对外暴露一个简洁的 Python API 用于构建数据集，内部统一委托给底层通用调度器 _run 处理。


def train(cfg: Any | None = None):
    """Train from the default or a named primary config using the shared runner."""
    return _run("train", cfg)

def run_hpo(cfg: Any | None = None):
    """组合搜索配置，并通过统一训练入口执行 Optuna 搜索。"""
    return _run("hpo", cfg)


def run_compress(cfg: Any | None = None):
    """组合压缩配置，并执行模型剪枝、LUT 构建与量化压缩流程。"""
    return _run("compress", cfg)


def run_experiment(cfg: Any | None = None):
    """Validate and dispatch the selected Execution Plan."""
    return _run("experiment", cfg)


def run_matrix(cfg: Any | None = None):
    """组合矩阵配置，并展开执行实验矩阵。"""
    return _run("matrix", cfg)


def deploy(cfg: Any | None = None):
    """执行单模型 MCU 部署、体积统计与推理速度评测。"""
    return _run("deploy", cfg)



def _execute(name, cfg, context):# execute:执行。它接收命令名称 name、配置 cfg 和运行上下文 context，负责具体执行对应的任务。
    module, function = OPERATIONS[name] #根据命令名称 name 查找对应的模块导入路径和目标执行函数名
    # 按字符串路径导入模块。
    loaded_module = importlib.import_module(module) #按照OPERATIONS中定义的名字对应的类路径导入模块

    # 从模块中取出指定名称的函数。
    handler = getattr(loaded_module, function)#从模块取出函数进行定义
        # 调用函数，并直接返回其结果。
    return handler(cfg, context=context) #使用此类方式可以实现动态加载和调用不同模块中的函数，从而根据命令名称执行相应的操作。

def _run(name: str, cfg=None): #所有上层命令都会进入此函数进行最终执行
    cli_mode = cfg is None #判断是否处于命令行模式
    context = require_repository_root() if cli_mode else None # 如果在命令行模式下运行程序，检查并获取仓库根目录上下文，否则就为空
    config_name, overrides, validation_only = _parse_arguments(name) if cli_mode else (name, [], False) #对命令行参数进行解析，得到配置文件名、覆盖参数和是否仅校验的标志
    if context is not None:#如果处于命令行模式，设置运行上下文，并将仓库根目录添加到 sys.path 中，以便项目自有的扩展模块可以像 Python -m workers 一样被导入。
        context = replace(context, config_overrides=overrides) #把命令行参数保存到 context 里
        # The supported CLI boundary is a verified source repository. Make
        # project-owned extension modules importable like Python -m workers.
        if str(context.root) not in sys.path:  #如果仓库根目录不在 sys.path 中，则将其插入到 sys.path 的开头，以确保项目自有的扩展模块可以被正确导入。
            sys.path.insert(0, str(context.root))
        cfg = compose_config(
            config_dir=context.root / "configs",
            config_name=config_name,
            overrides=overrides,
        ) #如果处于命令行模式，调用 compose_config 函数根据配置文件名和覆盖参数组合最终的配置对象

    payload = to_plain_dict(cfg) #to_plain_dict(cfg, resolve=False) 将 Hydra 配置对象转换为普通 Python 字典，resolve=False 表示不解析插值。
    if validation_only:
        result = {
            "status": "success",
            "validation_only": True,
            "config": payload,
        }
    else:
        result = _execute(name, payload, context)

    # Python 调用：返回结果，供调用者继续处理。
    if not cli_mode:
        return result

    # 命令行调用：将结果打印到终端。
    print(yaml.safe_dump(result, allow_unicode=True, sort_keys=False), end="")

    # 将业务状态转换为进程退出状态。
    if result.get("status") != "success":
        raise SystemExit(1)

    # console script 外层执行 sys.exit(None)，退出码为 0。
    return None

def _parse_arguments(name: str) -> tuple[str, list, bool]:
    """
    将用户在终端输入的命令行参数（sys.argv[1:]）进行分类与校验，把“系统控制标志”与“Hydra 配置覆盖项”分离开来。
    
    返回：
    config_name：传给 Hydra 用于查找和组合的主配置名称（默认等于命令名称 name，如 "train"，也可被覆盖为具体实验配置）。
    overrides：传给 Hydra 的配置覆盖项（命令行参数中除系统控制标志外的其他参数）。overrides = ["dataset_build.seed=42","dataset_build.source.n_samples=128",]
    validation_only：是否仅进行配置校验而不执行实际操作（由 --validate-only 标志控制）。
    """
    config_name = name #默认配置名即操作命令名（如执行 mltrain 时对应 "train"）。
    selected = False #
    validation_only = False #
    overrides = [] #得到 Hydra 的配置覆盖项
    arguments = iter(sys.argv[1:]) #将命令行参数转为迭代器，支持用 next(arguments) 方便地消费 --config-name <value> 这种以空格分隔的后续参数。
    #sys.argv 本身是一个由字符串构成的列表（list[str]），是根据空格来断开的，不能直接用来作为 Hydra 的配置覆盖项。
    for argument in arguments:
        if argument == "--validate-only":
            validation_only = True
        elif argument == "--config-name" or argument.startswith("--config-name="):
            if selected:#只允许指定一个主配置名
                raise ContractError("--config-name must be specified once")
            config_name = argument.split("=", 1)[1] if "=" in argument else next(arguments, "") #如果是 --config-name=<value> 形式，则直接取 = 后的值；如果是 --config-name <value> 形式，则使用 next(arguments) 获取下一个参数作为值。
            if not config_name or config_name.startswith("--"):
                raise ContractError("--config-name requires train or training/<name>")
            selected = True #检测到用户指定了 --config-name 参数，标记 selected 为 True，表示已经选择了一个具体的配置文件名。   
        else:
            overrides.append(argument) #所有未被上述系统级 flag 拦截的参数（例如 runtime=gpu、model.layers=4 等），全部作为 Hydra 的覆盖配置收集到 overrides 列表中。
    return config_name, overrides, validation_only
