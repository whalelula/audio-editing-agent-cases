#!/usr/bin/env python3
from __future__ import annotations
"""
从 AutoDL 服务器（通过 SSH 打包压缩）或本地目录同步 trajectory_view 静态站点到本仓库，
自动隐藏站内失效链接、校验全部 HTML 音频引用完整性，并可选一键 git commit & push 发布到 GitHub Pages。

常用示例:
  # 1. 从 AutoDL 全量同步最新内容到本地
  python sync_and_publish.py

  # 2. 同步并一键发布到 GitHub Pages
  python sync_and_publish.py --publish -m "Update trajectory cases"

  # 3. 本地手动修改了 HTML/CSS 后，仅提交并发布（不覆盖本地改动）
  python sync_and_publish.py --publish-only -m "Tweak page layout"

  # 4. 校验本地音频引用完整性（可选自动从服务器补齐缺失音频）
  python sync_and_publish.py --fill-missing

  # 5. 从本地已有文件夹同步
  python sync_and_publish.py --local-src "D:\\path\\to\\trajectory_view" --publish
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

DEFAULT_SSH_HOST = "root@connect.westc.seetacloud.com"
DEFAULT_SSH_PORT = 47425
DEFAULT_REMOTE_DIR = "/root/autodl-tmp/eval-suite/results/exp3_v2_single_qwen/trajectory_view"

REPO_ROOT = Path(__file__).resolve().parent

HIDE_LINKS_STYLE = (
    '<style data-gh-pages-patch>'
    'a[href^="/analysis/"],a[href^="/human_eval/"]{display:none!important;}'
    '</style>'
)
AUDIO_REF_RE = re.compile(r'(?:\.\./)?(audio/[\w./-]+\.(?:mp3|wav|ogg|m4a|flac|json))', re.IGNORECASE)


def patch_html_files(root: Path, hide_links: bool) -> int:
    if not hide_links:
        return 0
    patched = 0
    for html_file in root.rglob("*.html"):
        text = html_file.read_text(encoding="utf-8")
        if "data-gh-pages-patch" in text:
            continue
        if "</head>" in text:
            text = text.replace("</head>", f"{HIDE_LINKS_STYLE}\n</head>", 1)
        else:
            text = HIDE_LINKS_STYLE + "\n" + text
        html_file.write_text(text, encoding="utf-8")
        patched += 1
    return patched


def collect_missing_refs(root: Path) -> tuple[int, list[str]]:
    refs: set[str] = set()
    html_files = []
    if (root / "index.html").is_file():
        html_files.append(root / "index.html")
    if (root / "samples").is_dir():
        html_files.extend((root / "samples").glob("*.html"))
    for hf in html_files:
        text = hf.read_text(encoding="utf-8")
        refs.update(AUDIO_REF_RE.findall(text))
    missing = sorted(r for r in refs if not (root / r).is_file())
    return len(refs), missing


def ssh_tar_extract(ssh_host: str, ssh_port: int, remote_dir: str, members: list[str], dest: Path) -> None:
    tgz = REPO_ROOT / ".sync_archive.tar.gz"
    if tgz.exists():
        tgz.unlink()
    member_str = " ".join(members) if members else "."
    remote_cmd = f"tar -czf - -C {remote_dir} {member_str}"
    cmd = [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=no",
        "-p", str(ssh_port),
        ssh_host,
        remote_cmd,
    ]
    try:
        with open(tgz, "wb") as out:
            proc = subprocess.run(cmd, stdout=out, stderr=subprocess.PIPE)
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="ignore").strip()
            raise RuntimeError(f"SSH 拉取失败 (exit={proc.returncode}): {err}")
        print(f"      压缩包下载完成: {tgz.stat().st_size / (1024 * 1024):.2f} MB，正在解压...")
        with tarfile.open(tgz, "r:gz") as tf:
            tf.extractall(path=dest)
    finally:
        if tgz.exists():
            tgz.unlink()


def sync_from_local(local_src: Path, dest: Path) -> None:
    print(f"[1/3] 正在从本地目录复制: {local_src}")
    if not local_src.is_dir():
        raise FileNotFoundError(f"本地源目录不存在: {local_src}")
    for name in ("index.html", "samples", "audio"):
        src = local_src / name
        if src.is_dir():
            shutil.copytree(src, dest / name)
        elif src.is_file():
            shutil.copy2(src, dest / name)


def print_repo_summary(root: Path) -> None:
    total_refs, missing = collect_missing_refs(root)
    total_bytes = 0
    file_count = 0
    mp3_count = 0
    max_file_bytes = 0
    max_file_path = ""
    oversized = []

    for r, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in (".git", ".sync_tmp")]
        for f in files:
            fp = Path(r) / f
            sz = fp.stat().st_size
            total_bytes += sz
            file_count += 1
            if f.lower().endswith(".mp3"):
                mp3_count += 1
            if sz > max_file_bytes:
                max_file_bytes = sz
                max_file_path = str(fp.relative_to(root))
            if sz > 95 * 1024 * 1024:
                oversized.append((str(fp.relative_to(root)), sz))

    print("\n=== 仓库校验汇总 ===")
    print(f"文件总数: {file_count}（含 {mp3_count} 个 MP3 音频）")
    print(f"仓库总大小: {total_bytes / (1024 * 1024):.2f} MB")
    print(f"HTML 音频引用校验: {total_refs - len(missing)}/{total_refs} 完整（缺失 {len(missing)}）")
    if max_file_path:
        print(f"最大单文件: {max_file_path} ({max_file_bytes / (1024 * 1024):.2f} MB)")
    if oversized:
        print("[错误] 存在超过 GitHub 100MB 单文件限制的文件:", oversized)
        sys.exit(1)
    if missing:
        print("[错误] 存在缺失的音频资源（前 10 个）：", missing[:10])
        sys.exit(1)


def replace_site_files(tmp_dir: Path, hide_links: bool) -> None:
    print("[2/3] 处理 HTML 页面链接并校验完整性...")
    patched = patch_html_files(tmp_dir, hide_links=hide_links)
    if hide_links:
        print(f"      已隐藏 /analysis/ 与 /human_eval/ 链接（处理 {patched} 个 HTML 文件）")

    print("[3/3] 更新本地仓库文件...")
    for name in ("index.html", "samples", "audio"):
        old = REPO_ROOT / name
        if old.is_dir():
            shutil.rmtree(old)
        elif old.exists():
            old.unlink()
        new = tmp_dir / name
        if new.exists():
            shutil.move(str(new), str(old))

    print_repo_summary(REPO_ROOT)


def fill_missing_from_ssh(ssh_host: str, ssh_port: int, remote_dir: str) -> None:
    total_refs, missing = collect_missing_refs(REPO_ROOT)
    print(f"当前音频引用: {total_refs - len(missing)}/{total_refs}，缺失 {len(missing)} 个")
    if not missing:
        print_repo_summary(REPO_ROOT)
        return
    missing_dirs = sorted({f"audio/{p.split('/')[1]}" for p in missing if p.startswith("audio/")})
    print(f"正在补齐 {len(missing_dirs)} 个缺失的音频目录...")
    ssh_tar_extract(ssh_host, ssh_port, remote_dir, missing_dirs, REPO_ROOT)
    print_repo_summary(REPO_ROOT)


def git_publish(message: str) -> None:
    def run(cmd: list[str]) -> None:
        print("+", " ".join(cmd))
        subprocess.run(cmd, cwd=REPO_ROOT, check=True)

    run(["git", "add", "-A"])
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if not status:
        print("没有文件变更，无需提交。")
        return
    run(["git", "commit", "-m", message])
    run(["git", "push", "origin", "main"])
    print("\n已推送到 GitHub，约 1~2 分钟后线上页面生效：")
    print("https://whalelula.github.io/audio-editing-agent-cases/")


def main() -> None:
    parser = argparse.ArgumentParser(description="同步静态实验页到 GitHub Pages 仓库")
    parser.add_argument("--ssh-host", default=DEFAULT_SSH_HOST, help="SSH 主机，如 root@host")
    parser.add_argument("--ssh-port", type=int, default=DEFAULT_SSH_PORT, help="SSH 端口")
    parser.add_argument("--remote-dir", default=DEFAULT_REMOTE_DIR, help="远程 trajectory_view 目录")
    parser.add_argument("--local-src", type=Path, default=None, help="改为从本地目录同步")
    parser.add_argument("--keep-links", action="store_true", help="保留 /analysis/ 和 /human_eval/ 链接")
    parser.add_argument("--fill-missing", action="store_true", help="仅补齐本地缺失的音频目录并校验")
    parser.add_argument("--publish", action="store_true", help="同步后自动 git commit 并 push")
    parser.add_argument("--publish-only", action="store_true", help="跳过同步，直接提交并推送当前本地修改")
    parser.add_argument("-m", "--message", default="Update site content", help="git commit 信息")
    args = parser.parse_args()

    if args.fill_missing:
        fill_missing_from_ssh(args.ssh_host, args.ssh_port, args.remote_dir)
    elif not args.publish_only:
        tmp_dir = REPO_ROOT / ".sync_tmp"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        try:
            if args.local_src is not None:
                sync_from_local(args.local_src, tmp_dir)
            else:
                print(f"[1/3] 正在通过 SSH 打包拉取: {args.ssh_host}:{args.ssh_port} -> {args.remote_dir}")
                ssh_tar_extract(args.ssh_host, args.ssh_port, args.remote_dir, [], tmp_dir)
            replace_site_files(tmp_dir, hide_links=not args.keep_links)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    if args.publish or args.publish_only:
        git_publish(args.message)


if __name__ == "__main__":
    main()
