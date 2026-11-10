"""将模板初始化为具体项目；默认预览，--apply 才执行。"""

from __future__ import annotations

import argparse
import keyword
from pathlib import Path
import re
import subprocess


OLD_PACKAGE = "dl_template"

ROOT_FILES = {
    "pyproject.toml",
    "README.md",
    "AGENTS.md",
    "ARCHITECTURE.md",
}
MANAGED_DIRS = {"src", "configs", "docs", ".github"}
TEXT_SUFFIXES = {".py", ".md", ".yaml", ".yml", ".toml"}

PACKAGE_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_])dl_template(?![A-Za-z0-9_])"
)
PROJECT_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_-])dl-template(?![A-Za-z0-9_-])"
)


def main() -> None:
    """读取项目名，预览或执行引用替换与源码目录改名。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "name",
        help="项目名，例如 wind-forecast 或 wind_forecast",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="执行修改；不指定时仅显示预览",
    )
    args = parser.parse_args()

    # 限定名称形式，使发行包名与 Python 包名能够直接对应。
    if not re.fullmatch(
        r"[a-z][a-z0-9]*(?:[-_][a-z0-9]+)*", args.name
    ):
        parser.error("名称须由小写字母、数字及单个连字符或下划线组成")

    project_name = args.name.replace("_", "-")
    package_name = args.name.replace("-", "_")

    if keyword.iskeyword(package_name) or package_name == OLD_PACKAGE:
        parser.error("请使用不同于模板名且不是 Python 关键字的项目名")

    root = Path(__file__).resolve().parents[1]
    source = root / "src" / OLD_PACKAGE
    target = root / "src" / package_name

    if source.is_symlink() or not source.is_dir():
        raise RuntimeError(f"模板源码目录不存在或不是普通目录：{source}")

    if target.exists() or target.is_symlink():
        raise FileExistsError(f"目标已存在，不会覆盖：{target}")

    tracked_files = subprocess.check_output(
        ["git", "ls-files", "-z"],
        cwd=root,
    ).decode("utf-8").split("\0")

    changes: list[tuple[Path, bytes]] = []

    for name in sorted(filter(None, tracked_files)):
        relative = Path(name)
        in_scope = (
            name in ROOT_FILES
            or relative.parts[0] in MANAGED_DIRS
        )
        if not in_scope or relative.suffix not in TEXT_SUFFIXES:
            continue

        path = root / relative
        if path.is_symlink() or not path.is_file():
            continue
        if not path.resolve().is_relative_to(root):
            raise RuntimeError(f"文件指向仓库外部：{relative}")

        # 使用 bytes 读写，避免顺带改变原文件的换行格式。
        before = path.read_bytes()
        text = before.decode("utf-8")
        text = PACKAGE_PATTERN.sub(package_name, text)
        text = PROJECT_PATTERN.sub(project_name, text)
        after = text.encode("utf-8")

        if after != before:
            changes.append((path, after))

    print(f"发行包名：dl-template -> {project_name}")
    print(f"Python 包：{OLD_PACKAGE} -> {package_name}")

    for path, _ in changes:
        print(f"UPDATE {path.relative_to(root)}")

    print(f"RENAME {source.relative_to(root)} -> {target.relative_to(root)}")

    if not args.apply:
        print("当前仅预览；添加 --apply 后执行。")
        return

    for path, content in changes:
        path.write_bytes(content)

    source.rename(target)
    print("源码与引用改名完成；请继续更新锁文件和安装环境。")


if __name__ == "__main__":
    main()