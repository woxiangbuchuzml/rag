# -*- coding: utf-8 -*-
"""下载 bge-m3 到本地。

重要：本脚本把「模型目录」和「modelscope 缓存」都放在项目目录内。
因为当前终端只有项目目录可写（用户目录、D 盘、~/.cache 都会
PermissionError WinError 5），modelscope 默认缓存 ~/.cache/modelscope
会直接失败。

路径选择顺序：
    1. 环境变量 BGE_M3_DIR（显式指定，失败就报错，不悄悄换地方）
    2. %USERPROFILE%\\models\\bge-m3
    3. %USERPROFILE%\\Downloads\\models\\bge-m3
    4. 本项目目录\\models\\bge-m3        ← 当前环境会落到这里

缓存固定放在 <模型目录的父目录>\\.modelscope-cache，下载完成后
可以用 `pip install modelscope` 后接 `modelscope cache clear` 清理，
或者直接删掉该子目录（不会影响已下载的模型文件）。
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent


def _candidates() -> list[Path]:
    explicit = os.getenv("BGE_M3_DIR", "").strip()
    if explicit:
        return [Path(explicit).expanduser()]

    home = Path.home()
    return [
        home / "models" / "bge-m3",
        home / "Downloads" / "models" / "bge-m3",
        REPO_ROOT / "models" / "bge-m3",
    ]


def _pick_target() -> Path:
    tried: list[str] = []
    for target in _candidates():
        tried.append(str(target))
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            continue
        return target

    raise SystemExit(
        "以下位置都无法创建目录：\n  "
        + "\n  ".join(tried)
        + "\n\n请手动指定一个可写目录后重试，例如：\n"
        + '  $env:BGE_M3_DIR = "D:\\models\\bge-m3"\n'
        + "  .\\.venv\\Scripts\\python.exe .\\download.py"
    )


def main() -> None:
    target = _pick_target()

    # 关键：缓存也必须在可写目录里，否则 modelscope 会去写 ~/.cache/modelscope
    cache_dir = target.parent / ".modelscope-cache"
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise SystemExit(f"无法创建缓存目录 {cache_dir}：{exc}") from exc
    os.environ["MODELSCOPE_CACHE"] = str(cache_dir)

    print(f"模型目录：{target}")
    print(f"缓存目录：{cache_dir}")
    print("（约 2.3GB，中断后重新运行会续传）\n")

    # 放在设置环境变量之后再导入，确保 modelscope 读到新的缓存路径
    from modelscope import snapshot_download

    model_dir = snapshot_download(
        "BAAI/bge-m3",
        local_dir=str(target),
        cache_dir=str(cache_dir),
    )

    print(f"\n模型已经下载到：{model_dir}")
    print("\n下一步：把 .env 里的 EMBED_MODEL 改成这一行（没有就新增）：")
    print(f"EMBED_MODEL={model_dir}")
    print("\n然后验证：")
    print("  .\\.venv\\Scripts\\python.exe .\\config.py")


if __name__ == "__main__":
    main()
