"""B2-backed Google Colab job runner unified onto cloudrun's bootstrap.sh.

Uses the official `google-colab-cli` (`colab run`) to execute existing `cloud/jobs/<job>.toml`
jobs on Colab GPU/TPU VMs via the EXACT same `src/cloudrun/bootstrap.sh` + `cloudrun.transfer`
+ `cloudrun.sync` pipeline used on Vast.ai.

That guarantees:
  - Identical atomic `.part` B2 transfers, size verification, and multipart concurrency (`cloudrun.b2`).
  - Identical `seed_from_remote()`, 3s stability guard, rolling checkpoint pruning, and B2 heartbeats.
  - `python -m cloudrun pull <job> <dest>` and `cloudrun logs <job>` work identically for Colab and Vast.

GPU Capacity Waterfall & Optional Vast Fallback:
  - Pass `--gpus H100,G4,A100,L4` (or default waterfall when neither `--gpu` nor `--gpus` is set)
    to try Colab accelerators in priority order.
  - STRICT SAFETY INVARIANT: `colab_run.py` ONLY advances to the next GPU (or `--vast-fallback`)
    when allocation failed BEFORE `[colab] Session READY` (pure capacity/HTTP 503/412 failure).
    If a VM reached `Session READY` and then failed with a code/runtime error, it stops immediately
    instead of retrying or burning quota.

Quota & Teardown Safety:
  - Always runs `colab run` WITHOUT `--keep` and WITH an explicit unique session name (`-s`).
  - Wraps live execution in `try ... finally` + SIGINT/SIGTERM handlers that ALWAYS run
    `colab stop -s <session>` and verify with `colab sessions` so an idle VM cannot linger.
  - Enforces a hard remote wall-clock cap (`--max-hours`, default from TOML `budget.max_hours`, max 23h)
    that sends SIGTERM to `bootstrap.sh`, waits up to 90s for final B2 checkpoint flush, then kills.
  - Prints `colab usage` before and after `--live` runs plus the exact compute-unit delta.

Security:
  - B2 credentials are loaded locally from `cloudrun.toml`'s `b2_env` (mode 600) and passed to the
    remote VM only in `--live` mode via `colab run --env KEY=VALUE`.
  - Secrets are NEVER hardcoded, written into generated scripts, or printed.

Usage:
  python scripts/colab_run.py <job_name> [--gpu G | --gpus H100,G4,A100,L4] [--vast-fallback] [--dry-run | --live] [--max-hours H]
"""

from __future__ import annotations

import argparse
import base64
import os
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from cloudrun import b2, config, creds  # noqa: E402

VALID_GPUS = ("T4", "L4", "G4", "A100", "H100")
VALID_TPUS = ("V5E1", "V6E1")
DEFAULT_WATERFALL = ("H100", "G4", "A100", "L4")
SESSION_READY_MARKER = "[colab] Session READY"

_USAGE_RE = re.compile(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute units", re.I)
_ALLOC_ERR_RE = re.compile(
    r"(HTTP\s*(?:412|502|503|504)|TooManyAssignments|capacity|temporarily unavailable|Service Unavailable|timed out)",
    re.I,
)


def parse_usage_balance(text: str) -> float | None:
    """Extract numeric compute-unit balance from `colab usage` stdout."""
    m = _USAGE_RE.search(text or "")
    return float(m.group(1)) if m else None


def parse_gpu_list(gpu: str | None, gpus: str | None) -> list[str]:
    """Resolve `--gpu` / `--gpus` into a validated ordered priority list."""
    if gpu and gpus:
        raise ValueError("Specify either --gpu or --gpus, not both")
    if gpus:
        items = [x.strip().upper() for x in gpus.split(",") if x.strip()]
    elif gpu:
        items = [gpu.strip().upper()]
    else:
        items = list(DEFAULT_WATERFALL)
    if not items:
        raise ValueError("GPU list is empty")
    bad = [x for x in items if x not in VALID_GPUS]
    if bad:
        raise ValueError(f"Unsupported GPU(s): {bad}; valid: {VALID_GPUS}")
    # deduplicate preserving order
    seen, out = set(), []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def parse_accelerator_list(
    gpu: str | None = None,
    gpus: str | None = None,
    tpu: str | None = None,
    accelerators: str | None = None,
) -> list[tuple[str, str]]:
    """Resolve `--gpu` / `--gpus` / `--tpu` / `--accelerators` into `[(kind, name), ...]`."""
    chosen = sum(1 for x in (gpu, gpus, tpu, accelerators) if x)
    if chosen > 1:
        raise ValueError("Specify at most one of --gpu, --gpus, --tpu, or --accelerators")
    if tpu:
        raw = [x.strip().upper() for x in tpu.split(",") if x.strip()]
        bad = [x for x in raw if x not in VALID_TPUS]
        if bad:
            raise ValueError(f"Unsupported TPU(s): {bad}; valid: {VALID_TPUS}")
        items = [("tpu", x) for x in raw]
    elif accelerators:
        raw = [x.strip().upper() for x in accelerators.split(",") if x.strip()]
        items = []
        for x in raw:
            if x in VALID_GPUS:
                items.append(("gpu", x))
            elif x in VALID_TPUS:
                items.append(("tpu", x))
            else:
                raise ValueError(f"Unsupported accelerator: {x!r}; valid GPUs={VALID_GPUS}, TPUs={VALID_TPUS}")
    else:
        items = [("gpu", g) for g in parse_gpu_list(gpu, gpus)]
    if not items:
        raise ValueError("Accelerator list is empty")
    seen, out = set(), []
    for pair in items:
        if pair not in seen:
            seen.add(pair)
            out.append(pair)
    return out


def is_allocation_failure(output: str, session_ready: bool) -> bool:
    """True ONLY if Colab failed to allocate BEFORE the VM reached Session READY."""
    if session_ready:
        return False
    return bool(_ALLOC_ERR_RE.search(output or ""))


def _check_usage(auth: str | None = None, label: str = "") -> float | None:
    cmd = ["colab"] + (["--auth", auth] if auth else []) + ["usage"]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    out = ((res.stdout or "") + ("\n" + res.stderr if res.stderr else "")).strip()
    if label:
        print(f"[colab_run] {label}:", flush=True)
    for line in out.splitlines():
        print(f"  {line}", flush=True)
    return parse_usage_balance(out)


def _git_commit_and_origin_check(repo_dir: str) -> str:
    sha = subprocess.check_output(["git", "-C", repo_dir, "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", repo_dir, "status", "--porcelain"], text=True).strip()
    if dirty:
        print(f"WARNING: working tree has uncommitted changes; remote will fetch pushed SHA {sha[:8]}", flush=True)
    branches = subprocess.check_output(["git", "-C", repo_dir, "branch", "-r", "--contains", sha], text=True).strip()
    if not branches:
        raise SystemExit(f"ERROR: commit {sha[:8]} is not reachable from any remote branch. Push before running.")
    return sha


def _b64(s: str) -> str:
    return base64.b64encode(s.encode()).decode()


def _build_remote_python(
    project: config.Project,
    job: config.Job,
    sha: str,
    sync_every: int,
    max_hours: float,
    episode: int = 0,
) -> str:
    """Build a self-contained zero-secret launcher executed by `colab run` on the remote VM.

    Fetches the commit tarball (same URL & retry loop as `cloudrun.supervisor.onstart_script`),
    sets the exact `CLOUDRUN_*` env vars, runs `src/cloudrun/bootstrap.sh` while streaming AND
    tee-ing output to `/content/job.log`, and enforces a clean SIGTERM wall-clock cap.
    """
    data_lines = "\n".join(f"{project.key(d.remote)} {d.local}" for d in job.data)
    setup_lines = "\n".join(job.setup)
    cloudrun_env = {
        "WORK": "/content",
        "CLOUDRUN_REPO": project.repo,
        "CLOUDRUN_COMMIT": sha,
        "CLOUDRUN_BUCKET": project.bucket,
        "CLOUDRUN_ROOT": project.root,
        "CLOUDRUN_JOB": job.name,
        "CLOUDRUN_EPISODE": str(int(episode)),
        "CLOUDRUN_COMMAND_B64": _b64(job.command),
        "CLOUDRUN_SETUP_B64": _b64(setup_lines),
        "CLOUDRUN_DATA_B64": _b64(data_lines),
        "CLOUDRUN_PROGRESS_RE_B64": _b64(job.progress_regex),
        "CLOUDRUN_ROLLING": job.rolling,
        "CLOUDRUN_KEEP_ROLLING": str(int(job.keep_rolling)),
        "CLOUDRUN_SYNC_S": str(int(sync_every)),
        "PYTHONUNBUFFERED": "1",
    }
    job_env = {str(k): str(v) for k, v in job.env.items()}

    return f'''"""Auto-generated Colab launcher for cloudrun job: {job.name} @ {sha[:8]}."""
import io
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
from pathlib import Path

WORK = Path("/content")
CODE = WORK / "code"
LOG = WORK / "job.log"
REPO = {project.repo!r}
COMMIT = {sha!r}
CLOUDRUN_ENV = {cloudrun_env!r}
JOB_ENV = {job_env!r}
MAX_WALL_S = {float(max_hours) * 3600.0:.1f}
FLUSH_GRACE_S = 90.0


def _ensure_python_on_path(env: dict[str, str]) -> None:
    if shutil.which("python", path=env.get("PATH")):
        return
    shim = WORK / ".bin"
    shim.mkdir(parents=True, exist_ok=True)
    py_link = shim / "python"
    if not py_link.exists():
        py_link.symlink_to(sys.executable)
    env["PATH"] = f"{{shim}}:{{env.get('PATH', '')}}"


def _fetch_code() -> None:
    url = f"https://codeload.github.com/{{REPO}}/tar.gz/{{COMMIT}}"
    tmp = WORK / "code-tmp"
    for attempt in range(1, 6):
        try:
            data = urllib.request.urlopen(url, timeout=120).read()
            shutil.rmtree(CODE, ignore_errors=True)
            shutil.rmtree(tmp, ignore_errors=True)
            tarfile.open(fileobj=io.BytesIO(data)).extractall(tmp)
            (root,) = os.listdir(tmp)
            os.rename(tmp / root, CODE)
            print(f"[colab_run] code fetched: {{url}}", flush=True)
            return
        except Exception as exc:
            print(f"[colab_run] code fetch attempt {{attempt}}/5 failed: {{exc}}", flush=True)
            if attempt == 5:
                raise
            time.sleep(10)


def main() -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    _fetch_code()

    env = os.environ.copy()
    env.update(JOB_ENV)
    env.update(CLOUDRUN_ENV)
    _ensure_python_on_path(env)

    bootstrap = CODE / "src" / "cloudrun" / "bootstrap.sh"
    if not bootstrap.is_file():
        raise SystemExit(f"[colab_run] missing bootstrap.sh at {{bootstrap}}")

    print(f"[colab_run] starting bootstrap.sh (max_wall={{MAX_WALL_S/3600:.2f}}h, sync_s={{CLOUDRUN_ENV['CLOUDRUN_SYNC_S']}})", flush=True)
    with open(LOG, "w", encoding="utf-8", buffering=1) as logf:
        proc = subprocess.Popen(
            ["bash", str(bootstrap)],
            cwd=str(WORK),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            bufsize=1,
            start_new_session=True,
        )

        def _pump():
            assert proc.stdout is not None
            for line in proc.stdout:
                logf.write(line)
                logf.flush()
                sys.stdout.write(line)
                sys.stdout.flush()

        reader = threading.Thread(target=_pump, daemon=True)
        reader.start()

        timed_out = False
        try:
            rc = proc.wait(timeout=MAX_WALL_S)
        except subprocess.TimeoutExpired:
            timed_out = True
            print(f"[colab_run] wall-clock cap {{MAX_WALL_S/3600:.2f}}h reached; sending SIGTERM for B2 flush...", flush=True)
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=FLUSH_GRACE_S)
            except subprocess.TimeoutExpired:
                print("[colab_run] flush grace exceeded; sending SIGKILL", flush=True)
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
            rc = 124
        finally:
            reader.join(timeout=10)

    print(f"[colab_run] bootstrap exited rc={{rc}} (timed_out={{timed_out}})", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _validate_b2_data(project: config.Project, job: config.Job) -> None:
    b2_path = project.path(project.b2_env)
    bc = creds.b2_from_file(b2_path)
    s3 = b2.client(bc)
    for d in job.data:
        pfx = project.key(d.remote).rstrip("/") + "/"
        sizes = b2.remote_sizes(s3, project.bucket, pfx)
        if not sizes:
            raise SystemExit(f"ERROR: B2 prefix s3://{project.bucket}/{pfx} is empty or missing")
        tot_mb = sum(sizes.values()) / (1024 * 1024)
        print(f"  data ok: s3://{project.bucket}/{pfx} ({len(sizes)} objects, {tot_mb:.1f} MiB)", flush=True)


def _force_stop_session(session_name: str, auth: str | None = None) -> None:
    """Belt-and-suspenders teardown: always stop the Colab session and verify none lingers."""
    prefix = ["colab"] + (["--auth", auth] if auth else [])
    print(f"[colab_run] ensuring Colab session '{session_name}' is stopped...", flush=True)
    subprocess.run(prefix + ["stop", "-s", session_name], check=False)
    res = subprocess.run(prefix + ["sessions"], capture_output=True, text=True, check=False)
    out = (res.stdout or "").strip()
    if session_name in out:
        print(f"[colab_run] WARNING: session '{session_name}' still listed; retrying stop...", flush=True)
        subprocess.run(prefix + ["stop", "-s", session_name], check=False)
    else:
        print(f"[colab_run] verified: session '{session_name}' is stopped.", flush=True)


def _run_one_gpu(cmd: list[str]) -> tuple[int, bool, str]:
    """Stream `colab run` output live; return `(returncode, session_ready, captured_tail)`."""
    env = os.environ.copy()
    env.setdefault("COLAB_CLI_ASSIGN_RETRIES", "0")
    env.setdefault("COLAB_CLI_REQUEST_TIMEOUT", "60")
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", bufsize=1, env=env
    )
    session_ready = False
    tail: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        if SESSION_READY_MARKER in line:
            session_ready = True
        tail.append(line)
        if len(tail) > 80:
            tail.pop(0)
    rc = proc.wait()
    return rc, session_ready, "".join(tail)


def run_waterfall(
    job_name: str,
    gpus: list[str] | list[tuple[str, str]],
    auth: str | None,
    high_mem: bool,
    env_flags: list[str],
    script_path: str,
    vast_fallback: bool,
    project_path: str,
    active_session: list[str | None],
    runner=_run_one_gpu,
    stopper=_force_stop_session,
    vast_launcher=None,
) -> int:
    """Execute Colab GPU/TPU waterfall, stopping strictly on Session READY or success."""
    targets: list[tuple[str, str]] = [
        item if isinstance(item, tuple) else ("gpu", item) for item in gpus
    ]
    all_alloc_failed = True
    last_rc = 1
    for i, (kind, acc) in enumerate(targets):
        session_name = f"jm-{job_name[:16]}-{acc.lower()}-{int(time.time()) % 100000}"
        active_session[0] = session_name
        flag = "--tpu" if kind == "tpu" else "--gpu"
        cmd = ["colab"] + (["--auth", auth] if auth else []) + [
            "run", "-s", session_name, flag, acc, "--timeout", "0",
        ]
        if high_mem and kind == "gpu":
            cmd.append("--high-mem")
        cmd = cmd + env_flags + [script_path]
        print(
            f"[colab_run] [{i + 1}/{len(targets)}] trying Colab {kind.upper()}={acc} (session={session_name}, secrets redacted)...",
            flush=True,
        )
        rc, session_ready, tail = 1, False, ""
        try:
            rc, session_ready, tail = runner(cmd)
        finally:
            stopper(session_name, auth)
            active_session[0] = None

        last_rc = rc
        if rc == 0:
            print(f"[colab_run] SUCCESS on Colab {kind.upper()}={acc} (session={session_name})", flush=True)
            return 0
        if session_ready:
            print(
                f"[colab_run] ABORT: Colab {kind.upper()}={acc} reached Session READY then exited rc={rc}; "
                "not waterfalling to avoid retrying a runtime/code failure.",
                flush=True,
            )
            return rc
        if not is_allocation_failure(tail, session_ready):
            print(
                f"[colab_run] ABORT: Colab {kind.upper()}={acc} exited rc={rc} with non-capacity error before Session READY; "
                "not waterfalling.",
                flush=True,
            )
            return rc
        print(f"[colab_run] Colab {kind.upper()}={acc} unavailable (allocation/capacity error); advancing waterfall...", flush=True)

    if all_alloc_failed and vast_fallback:
        names = [a for _, a in targets]
        print(f"[colab_run] all Colab targets {names} unavailable; invoking Vast.ai fallback for {job_name}...", flush=True)
        if vast_launcher is None:
            vcmd = [sys.executable, "-m", "cloudrun", "--project", project_path, "launch", job_name, "--yes"]
            return subprocess.call(vcmd, cwd=ROOT, env={**os.environ, "PYTHONPATH": os.path.join(ROOT, "src")})
        return vast_launcher(job_name, project_path)
    return last_rc


def main():
    ap = argparse.ArgumentParser(description="Run a cloudrun TOML job on Google Colab via bootstrap.sh + B2.")
    ap.add_argument("job_name", help="Job name under cloud/jobs/<job_name>.toml")
    ap.add_argument("--gpu", default=None, choices=VALID_GPUS, help="Single Colab GPU variant")
    ap.add_argument("--gpus", default=None,
                    help="Comma-separated Colab GPU priority waterfall (default: H100,G4,A100,L4 when no selector set)")
    ap.add_argument("--tpu", default=None,
                    help="Colab TPU variant or comma-separated TPU waterfall (e.g. V5E1 or V6E1,V5E1)")
    ap.add_argument("--accelerators", default=None,
                    help="Mixed comma-separated GPU/TPU waterfall (e.g. V5E1,L4)")
    ap.add_argument("--vast-fallback", action="store_true",
                    help="If every Colab target fails allocation (before Session READY), fall back to `cloudrun launch --yes`")
    ap.add_argument("--high-mem", action="store_true", help="Pass --high-mem to colab run (GPUs only)")
    ap.add_argument("--auth", choices=("oauth2", "adc"), default=None, help="Optional colab --auth strategy")
    ap.add_argument("--episode", type=int, default=0, help="Cloudrun episode number for B2 heartbeat/log keys")
    ap.add_argument("--project", default=os.path.join(ROOT, "cloud", "cloudrun.toml"))
    ap.add_argument("--sync-every", type=int, default=60, help="Seconds between background B2 checkpoint syncs")
    ap.add_argument("--max-hours", type=float, default=0.0,
                    help="Hard remote wall-clock cap in hours (default: job TOML budget.max_hours, capped at 23.0)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Validate and print plan only (default)")
    mode.add_argument("--live", action="store_true", help="Provision a Colab VM and run the job live")
    a = ap.parse_args()

    accel_list = parse_accelerator_list(a.gpu, a.gpus, a.tpu, a.accelerators)
    project = config.load_project(a.project)
    job_path = os.path.join(ROOT, "cloud", "jobs", f"{a.job_name}.toml")
    if not os.path.isfile(job_path):
        raise SystemExit(f"ERROR: job file not found: {job_path}")
    job = config.load_job(job_path)

    max_hours = min(23.0, a.max_hours if a.max_hours > 0 else float(job.budget.max_hours))
    sha = _git_commit_and_origin_check(ROOT)
    print(f"JOB {job.name} (ep{a.episode:03d}) @ {sha[:8]} -> Colab waterfall={accel_list} (high_mem={a.high_mem}, vast_fallback={a.vast_fallback})", flush=True)
    print(f"  B2 run prefix: s3://{project.bucket}/{project.key('runs', job.name, 'run')}/", flush=True)
    print(f"  Runner       : shared src/cloudrun/bootstrap.sh (codeload tarball + cloudrun.transfer + cloudrun.sync)", flush=True)
    print(f"  Wall-clock   : hard cap {max_hours:.2f}h | B2 sync every {a.sync_every}s + SIGTERM flush", flush=True)
    print("  Teardown     : auto-stop via `colab run` (no --keep) + explicit `finally: colab stop` per attempt", flush=True)
    _validate_b2_data(project, job)

    remote_py = _build_remote_python(project, job, sha, a.sync_every, max_hours, episode=a.episode)

    with tempfile.NamedTemporaryFile("w", suffix=f"_{job.name}_colab.py", delete=False) as tf:
        tf.write(remote_py)
        script_path = tf.name

    if not a.live:
        print("\nDRY RUN waterfall commands:")
        for kind, acc in accel_list:
            flag = "--tpu" if kind == "tpu" else "--gpu"
            base_cmd = ["colab"] + (["--auth", a.auth] if a.auth else []) + [
                "run", "-s", f"jm-{job.name[:16]}-{acc.lower()}-<ts>", flag, acc, "--timeout", "0",
            ]
            if a.high_mem and kind == "gpu":
                base_cmd.append("--high-mem")
            base_cmd += [
                "--env", "CLOUDRUN_B2_KEY_ID=<from b2_env>",
                "--env", "CLOUDRUN_B2_APPLICATION_KEY=<redacted>",
                "--env", "CLOUDRUN_B2_ENDPOINT=<from b2_env>",
                "<ephemeral_runner.py>",
            ]
            print(f"  {shlex.join(base_cmd)}")
        if a.vast_fallback:
            print(f"  [fallback] python3 -m cloudrun --project {a.project} launch {job.name} --yes")
        print("--- BEGIN REMOTE RUNNER PREVIEW (first 25 lines) ---")
        for line in remote_py.splitlines()[:25]:
            print(line)
        print("--- END PREVIEW ---")
        try:
            os.unlink(script_path)
        except OSError:
            pass
        print("\ndry run: no Colab VM provisioned, no temp file left behind, no secrets printed.", flush=True)
        return

    cu_before = _check_usage(a.auth, label="pre-run Colab compute-unit balance")

    b2_path = project.path(project.instance_b2_env or project.b2_env)
    bc = creds.b2_from_file(b2_path)
    env_flags = []
    for k, v in bc.as_instance_env().items():
        env_flags.extend(["--env", f"{k}={v}"])

    active_session: list[str | None] = [None]

    def _on_signal(signum, frame):
        cur = active_session[0]
        print(f"\n[colab_run] interrupted (signal {signum}); tearing down active session ({cur})...", flush=True)
        if cur:
            _force_stop_session(cur, a.auth)
        sys.exit(128 + signum)

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    rc = 1
    try:
        rc = run_waterfall(
            job_name=job.name,
            gpus=accel_list,
            auth=a.auth,
            high_mem=a.high_mem,
            env_flags=env_flags,
            script_path=script_path,
            vast_fallback=a.vast_fallback,
            project_path=a.project,
            active_session=active_session,
        )
    finally:
        cu_after = _check_usage(a.auth, label="post-run Colab compute-unit balance")
        if cu_before is not None and cu_after is not None:
            print(f"[colab_run] compute units used: {cu_before - cu_after:.2f} CU ({cu_before:.2f} -> {cu_after:.2f})", flush=True)
        try:
            os.unlink(script_path)
        except OSError:
            pass
    sys.exit(rc)


if __name__ == "__main__":
    main()
