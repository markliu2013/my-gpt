"""把模型上传到 Hugging Face Hub（markliu2013/my-gpt 根目录）。

只上传 2 个文件：
    README.md        模型卡（开头带 license: mit）
    tiny-model.gguf  llama.cpp / Ollama 可直接运行

前置：已登录 HF（.venv\\Scripts\\hf.exe auth login）或 set HF_TOKEN=hf_xxx

运行（在 19-bigram-matrix 目录下）：
    ..\\.venv\\Scripts\\python.exe upload_hf.py --dry-run   # 只检查，不上传
    ..\\.venv\\Scripts\\python.exe upload_hf.py             # 上传
"""

import argparse
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi, get_token

DEFAULT_REPO_ID = "markliu2013/my-gpt"
FILES = ["README.md", "tiny-model.gguf"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default=os.environ.get("HF_REPO_ID") or DEFAULT_REPO_ID)
    parser.add_argument("--dry-run", action="store_true", help="只检查本地文件，不上传")
    args = parser.parse_args()

    # 1. 检查本地文件
    missing = [f for f in FILES if not Path(f).is_file()]
    if missing:
        print(f"缺少文件: {', '.join(missing)}")
        return 1
    print(f"目标仓库: {args.repo_id}（根目录）")
    for f in FILES:
        print(f"  - {f:<16} {Path(f).stat().st_size:>6} B")
    if args.dry_run:
        print("dry-run：只检查，不上传。")
        return 0

    # 2. 拿 token（环境变量优先，其次 HF 登录缓存）
    token = os.environ.get("HF_TOKEN") or get_token()
    if not token:
        print("没找到 token，请先运行: ..\\.venv\\Scripts\\hf.exe auth login")
        print("或设置环境变量: set HF_TOKEN=hf_xxx")
        return 1

    api = HfApi(token=token)
    print(f"登录账号: {api.whoami()['name']}")

    # 3. 仓库不存在就创建，然后逐个文件上传到根目录
    api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True)
    for f in FILES:
        api.upload_file(
            path_or_fileobj=str(Path(f).resolve()),
            path_in_repo=f,
            repo_id=args.repo_id,
            repo_type="model",
            commit_message=f"Upload {f}",
        )
        print(f"已上传 {f}")

    # 4. 校验远端
    remote = set(api.list_repo_files(args.repo_id, repo_type="model"))
    absent = [f for f in FILES if f not in remote]
    if absent:
        print(f"校验失败，远端缺少: {', '.join(absent)}")
        return 1
    print(f"校验通过，完成: https://huggingface.co/{args.repo_id}/tree/main")
    return 0


if __name__ == "__main__":
    sys.exit(main())
