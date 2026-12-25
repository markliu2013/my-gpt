"""Upload release/ (the files for moneynote-gpt) to Hugging Face Hub.

Prints step-by-step logs and per-file progress (and mirrors them to upload_hf.log),
including a heartbeat line every few seconds while a network call is in flight.

Usage:
    set HF_TOKEN=hf_xxx            (or: ../.venv/Scripts/hf.exe auth login)
    ../.venv/Scripts/python upload_hf.py
    ../.venv/Scripts/python upload_hf.py --dry-run     # only list what would be uploaded

Defaults to repo markliu2013/moneynote-gpt and local folder release/.
Override with --repo-id / --export-dir or HF_REPO_ID.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
import time
import traceback
from pathlib import Path

from huggingface_hub import HfApi, get_token
from huggingface_hub import __version__ as hub_version
from huggingface_hub import constants as hf_constants

from config import MODEL_NAME

DEFAULT_REPO_ID = "markliu2013/moneynote-gpt"
DEFAULT_LOG_FILE = "upload_hf.log"
HEARTBEAT_SECONDS = 5.0

REQUIRED_FILES = [
    "README.md",
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "model.safetensors",
    f"gguf/{MODEL_NAME}-f16.gguf",
    f"gguf/{MODEL_NAME}-q4_k_m.gguf",
]

log = logging.getLogger("upload_hf")


def setup_logging(log_file: str | None) -> None:
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    log.addHandler(stream)
    if log_file:
        file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        file_handler.setFormatter(fmt)
        log.addHandler(file_handler)
    log.propagate = False


def human_size(num_bytes: float) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / 1024 / 1024:.2f} MiB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.1f} KiB"
    return f"{num_bytes:.0f} B"


class heartbeat:
    """While a blocking network call runs, log 'still working' every few seconds."""

    def __init__(self, what: str) -> None:
        self.what = what
        self.done = threading.Event()
        self.thread: threading.Thread | None = None

    def _run(self) -> None:
        t0 = time.time()
        while not self.done.wait(HEARTBEAT_SECONDS):
            log.info("  ... %s 仍在进行中（已耗时 %.0fs）", self.what, time.time() - t0)

    def __enter__(self) -> "heartbeat":
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.done.set()
        if self.thread is not None:
            self.thread.join(timeout=1.0)


def collect_files(folder: Path) -> list[tuple[str, Path, int]]:
    files: list[tuple[str, Path, int]] = []
    for path in sorted(folder.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(folder).as_posix()
        if path.name == ".gitkeep" or "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        files.append((rel, path, path.stat().st_size))
    return files


def find_token() -> tuple[str | None, str]:
    for env_name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        value = os.environ.get(env_name)
        if value:
            return value.strip(), f"环境变量 {env_name}"
    cached = get_token()
    if cached:
        return cached, "HF 登录缓存"
    return None, "无"


def run(args: argparse.Namespace) -> int:
    folder = Path(args.export_dir)
    repo_id = args.repo_id
    log.info("=" * 64)
    log.info("moneynote-gpt → Hugging Face Hub 上传")
    log.info("本地目录 : %s", folder.resolve())
    log.info("目标仓库 : %s", repo_id)
    log.info("HF 端点  : %s", hf_constants.ENDPOINT)
    log.info("环境     : Python %s | huggingface_hub %s", sys.version.split()[0], hub_version)
    log.info("代理环境 : HTTPS_PROXY=%s | HTTP_PROXY=%s",
             "set" if os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy") else "未设置",
             "set" if os.environ.get("HTTP_PROXY") or os.environ.get("http_proxy") else "未设置")
    if args.log_file:
        log.info("日志文件 : %s", Path(args.log_file).resolve())

    # 1. Local files
    log.info("[1/6] 检查本地发布文件 ...")
    if not folder.is_dir():
        log.error("目录不存在: %s（先运行 ../.venv/Scripts/python build_release.py）", folder.resolve())
        return 1
    files = collect_files(folder)
    found = {rel for rel, _, _ in files}
    missing = [f for f in REQUIRED_FILES if f not in found]
    if missing:
        log.error("缺少必需文件: %s", ", ".join(missing))
        log.error("请先运行: ../.venv/Scripts/python build_release.py")
        return 1
    total = sum(size for _, _, size in files)
    log.info("待上传 %d 个文件，共 %s：", len(files), human_size(total))
    for rel, _, size in files:
        log.info("  - %-42s %10s", rel, human_size(size))

    if args.dry_run:
        log.info("dry-run 模式：只检查，不登录、不上传。")
        return 0

    # 2. Token
    log.info("[2/6] 检查登录凭据 ...")
    token, source = find_token()
    if not token:
        log.error("未找到 Hugging Face token（HF_TOKEN 环境变量与登录缓存均为空）。")
        log.error("请任选一种方式配置后重新运行：")
        log.error('  CMD:        set HF_TOKEN=hf_xxx')
        log.error('  PowerShell: $env:HF_TOKEN="hf_xxx"')
        log.error("  或写入登录缓存: ..\\.venv\\Scripts\\hf.exe auth login")
        log.error("token 需要 Write 权限（https://huggingface.co/settings/tokens）。")
        return 1
    log.info("已找到 token（来源：%s，内容不显示）", source)
    if token.startswith("hf_"):
        log.info("token 前缀 hf_，长度 %d", len(token))

    api = HfApi(token=token)

    # 3. whoami (also checks connectivity/auth)
    log.info("[3/6] 验证 token 与账号（whoami）...")
    t0 = time.time()
    try:
        with heartbeat("whoami 请求"):
            who = api.whoami()
    except Exception as exc:
        log.error("whoami 失败（%.1fs）: %s: %s", time.time() - t0, type(exc).__name__, exc)
        log.error("可能是 token 无效/无权限，或网络无法访问 %s（可检查代理）。", hf_constants.ENDPOINT)
        log.debug("traceback:\n%s", traceback.format_exc())
        return 1
    username = who.get("name", "?") if isinstance(who, dict) else getattr(who, "name", "?")
    log.info("账号验证通过: %s（耗时 %.1fs）", username, time.time() - t0)
    owner = repo_id.split("/")[0]
    if owner.lower() != str(username).lower():
        log.warning("注意：目标仓库所有者 %r 与当前账号 %r 不同，可能是组织仓库；无权限时上传会报 403。", owner, username)

    # 4. Repo
    log.info("[4/6] 检查/创建目标仓库（exist_ok=True）...")
    t0 = time.time()
    try:
        with heartbeat("create_repo 请求"):
            repo_url = api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=args.private)
    except Exception as exc:
        log.error("创建/打开仓库失败（%.1fs）: %s: %s", time.time() - t0, type(exc).__name__, exc)
        log.debug("traceback:\n%s", traceback.format_exc())
        return 1
    log.info("仓库就绪: %s（耗时 %.1fs）", repo_url, time.time() - t0)
    try:
        t0 = time.time()
        with heartbeat("list_repo_files 请求"):
            remote_before = api.list_repo_files(repo_id=repo_id, repo_type="model")
        log.info("远端现有 %d 个文件（%.1fs）: %s", len(remote_before), time.time() - t0,
                 ", ".join(remote_before[:8]) + (" ..." if len(remote_before) > 8 else ""))
    except Exception as exc:
        log.warning("读取远端文件列表失败（不影响继续上传）: %s: %s", type(exc).__name__, exc)

    # 5. Upload file by file with progress
    log.info("[5/6] 开始上传 %d 个文件（逐文件提交，每个文件一个 commit）...", len(files))
    uploaded = 0
    for idx, (rel, path, size) in enumerate(files, 1):
        log.info("[%d/%d] 上传 %s（%s）...", idx, len(files), rel, human_size(size))
        t0 = time.time()
        try:
            with heartbeat(f"[{idx}/{len(files)}] {rel}"):
                commit = api.upload_file(
                    path_or_fileobj=str(path),
                    path_in_repo=rel,
                    repo_id=repo_id,
                    repo_type="model",
                    commit_message=f"Upload {rel} ({MODEL_NAME})",
                )
        except Exception as exc:
            log.error("[%d/%d] 上传失败 %s（%.1fs）: %s: %s",
                      idx, len(files), rel, time.time() - t0, type(exc).__name__, exc)
            log.error("已成功上传 %d/%d 个文件；重新运行本脚本可断点续传（会重新提交全部文件）。", uploaded, len(files))
            log.debug("traceback:\n%s", traceback.format_exc())
            return 1
        elapsed = max(time.time() - t0, 0.001)
        oid = getattr(commit, "oid", "")[:8]
        log.info("[%d/%d] 完成 %s（%.1fs，%s/s，commit %s）",
                 idx, len(files), rel, elapsed, human_size(size / elapsed), oid or "-")
        uploaded += 1

    # 6. Verify remote listing
    log.info("[6/6] 校验远端文件 ...")
    try:
        t0 = time.time()
        with heartbeat("读取远端仓库信息"):
            info = api.model_info(repo_id=repo_id, files_metadata=True)
    except Exception as exc:
        log.warning("读取远端仓库信息失败（上传动作已完成）: %s: %s", type(exc).__name__, exc)
        log.info("上传完成: https://huggingface.co/%s", repo_id)
        return 0

    remote_sizes = {s.rfilename: s.size for s in (info.siblings or [])}
    ok = True
    for rel, _, size in files:
        remote_size = remote_sizes.get(rel)
        if remote_size == size:
            log.info("  OK  %-42s %10s", rel, human_size(size))
        elif remote_size is None:
            log.error("  缺失 %s", rel)
            ok = False
        else:
            log.error("  大小不一致 %s：本地 %d 字节 / 远端 %s 字节", rel, size, remote_size)
            ok = False
    if ok:
        log.info("全部 %d 个文件校验通过（耗时 %.1fs）", len(files), time.time() - t0)
        log.info("上传完成: https://huggingface.co/%s", repo_id)
        return 0
    log.error("上传结束，但远端校验存在差异，请检查上面的条目。")
    return 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo-id",
        default=os.environ.get("HF_REPO_ID") or DEFAULT_REPO_ID,
        help=f"target repo (default: {DEFAULT_REPO_ID})",
    )
    parser.add_argument("--export-dir", default="release", help="local release folder to upload")
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--log-file", default=DEFAULT_LOG_FILE, help=f"log file (default: {DEFAULT_LOG_FILE})")
    parser.add_argument("--dry-run", action="store_true", help="only check local files and exit")
    args = parser.parse_args()

    setup_logging(args.log_file)
    try:
        code = run(args)
    except KeyboardInterrupt:
        log.error("用户中断（Ctrl+C）。已上传的文件已提交，未上传的保持原样。")
        code = 130
    except Exception:
        log.error("未预期的错误:\n%s", traceback.format_exc())
        code = 1
    raise SystemExit(code)


if __name__ == "__main__":
    main()
