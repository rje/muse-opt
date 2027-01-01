#!/usr/bin/env python3
"""Cross-platform mock-HTTP tests for root install.sh (Linux) and install.ps1 (Windows)."""

from __future__ import annotations

import functools
import hashlib
import http.server
import json
import os
import pathlib
import platform
import shutil
import socketserver
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import zipfile

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _start_static_server(directory: pathlib.Path):
    class QuietServer(socketserver.TCPServer):
        allow_reuse_address = True

    class QuietHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

    handler = functools.partial(QuietHandler, directory=str(directory))
    srv = QuietServer(("127.0.0.1", 0), handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, f"http://127.0.0.1:{port}"


@pytest.mark.skipif(platform.system() != "Linux", reason="install.sh targets Linux x86_64")
def test_install_sh_end_to_end_and_sha_mismatch(tmp_path: pathlib.Path) -> None:
    srv_dir = tmp_path / "srv"
    dl_dir = srv_dir / "dl"
    dl_dir.mkdir(parents=True)

    # Create a tiny valid tar.gz containing fake `smiddy` and `libsmiddy_engine.so`.
    pkg_root = tmp_path / "pkg" / "smiddy-linux-x86_64"
    pkg_root.mkdir(parents=True)
    fake_bin = pkg_root / "smiddy"
    fake_bin.write_text("#!/usr/bin/env bash\necho 'smiddy 3.3.0-test'\n", encoding="utf-8")
    fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IEXEC)
    (pkg_root / "libsmiddy_engine.so").write_bytes(b"\x7fELFmock-engine")

    asset_name = "smiddy-linux-x86_64-glibc235.tar.gz"
    tar_path = dl_dir / asset_name
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(pkg_root, arcname="smiddy-linux-x86_64")

    good_sha = _sha256_file(tar_path)
    (dl_dir / "SMIDDY_SHA256SUMS").write_text(f"{good_sha}  {asset_name}\n", encoding="utf-8")
    (srv_dir / "release.json").write_text(json.dumps({"tag_name": "v3.3.0"}), encoding="utf-8")

    srv, base = _start_static_server(srv_dir)
    try:
        install_dir = tmp_path / "install_ok"
        env = os.environ.copy()
        env["SMIDDY_API_URL"] = f"{base}/release.json"
        env["SMIDDY_RELEASE_BASE_URL"] = f"{base}/dl"
        res = subprocess.run(
            ["bash", str(REPO_ROOT / "install.sh"), "--install-dir", str(install_dir)],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
        assert "smiddy 3.3.0-test" in res.stdout
        assert (install_dir / "smiddy").is_file()
        assert (install_dir / "libsmiddy_engine.so").is_file()

        # Corrupt SMIDDY_SHA256SUMS and confirm install.sh refuses to install.
        (dl_dir / "SMIDDY_SHA256SUMS").write_text(f"{'0' * 64}  {asset_name}\n", encoding="utf-8")
        bad_dir = tmp_path / "install_bad"
        res_bad = subprocess.run(
            ["bash", str(REPO_ROOT / "install.sh"), "--install-dir", str(bad_dir)],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert res_bad.returncode != 0
        assert "SHA-256 mismatch" in res_bad.stderr
        assert not (bad_dir / "smiddy").exists()
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.skipif(platform.system() != "Windows", reason="install.ps1 targets Windows x86_64")
def test_install_ps1_end_to_end_and_sha_mismatch(tmp_path: pathlib.Path) -> None:
    srv_dir = tmp_path / "srv"
    dl_dir = srv_dir / "dl"
    dl_dir.mkdir(parents=True)

    # Use a tiny copy of python.exe (or cmd wrapper? install.ps1 runs `& $DstBin --version`)
    # Python prints `Python 3.x` for `--version`, which exits 0 cleanly!
    asset_name = "smiddy-windows-x86_64.zip"
    zip_path = dl_dir / asset_name
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(sys.executable, arcname="smiddy-windows-x86_64/smiddy.exe")
        zf.writestr("smiddy-windows-x86_64/smiddy_engine.dll", b"MZmock-engine")

    good_sha = _sha256_file(zip_path)
    (dl_dir / "SMIDDY_SHA256SUMS").write_text(f"{good_sha}  {asset_name}\n", encoding="utf-8")
    (srv_dir / "release.json").write_text(json.dumps({"tag_name": "v3.3.0"}), encoding="utf-8")

    pwsh = shutil.which("pwsh") or shutil.which("powershell")
    assert pwsh, "PowerShell not found on Windows runner"

    srv, base = _start_static_server(srv_dir)
    try:
        install_dir = tmp_path / "install_ok"
        env = os.environ.copy()
        env["SMIDDY_API_URL"] = f"{base}/release.json"
        env["SMIDDY_RELEASE_BASE_URL"] = f"{base}/dl"
        res = subprocess.run(
            [
                pwsh,
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(REPO_ROOT / "install.ps1"),
                "-InstallDir",
                str(install_dir),
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
        assert (install_dir / "smiddy.exe").is_file()
        assert (install_dir / "smiddy_engine.dll").is_file()

        # Corrupt SHA-256 and confirm rejection.
        (dl_dir / "SMIDDY_SHA256SUMS").write_text(f"{'0' * 64}  {asset_name}\n", encoding="utf-8")
        bad_dir = tmp_path / "install_bad"
        res_bad = subprocess.run(
            [
                pwsh,
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(REPO_ROOT / "install.ps1"),
                "-InstallDir",
                str(bad_dir),
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert res_bad.returncode != 0
        assert not (bad_dir / "smiddy.exe").exists()
    finally:
        srv.shutdown()
        srv.server_close()
