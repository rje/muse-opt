"""Thin wrapper around `muse-inference serve` enabling native idle-session eviction and request queueing.

Prevents `HTTP 429 Session capacity exhausted` when running standard OpenAI-compatible clients
(AIPerf, lm-eval, EvalPlus) that do not explicitly call `DELETE /v1/sessions/{id}`.

Usage:
  /opt/venvs/muse/bin/python scripts/serve_muse.py --port 8000 --context 65536 --concurrency 2 --prefix-cache-entries 2
  /opt/venvs/muse/bin/python scripts/serve_muse.py --no-evict-idle-sessions --port 8000
"""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    evict = True
    queue = True
    forwarded: list[str] = []
    for arg in raw:
        if arg == "--no-evict-idle-sessions":
            evict = False
        elif arg == "--no-queue-requests":
            queue = False
        else:
            forwarded.append(arg)

    from muse_inference import cli, runtime

    orig_serve = runtime.serve

    def _wrapped_serve(model, settings, listener=None, **kwargs):
        kwargs.setdefault("evict_idle_sessions", evict)
        kwargs.setdefault("queue_requests", queue)
        print(
            f"[serve_muse] runtime.serve(evict_idle_sessions={kwargs['evict_idle_sessions']}, "
            f"queue_requests={kwargs['queue_requests']})",
            file=sys.stderr,
            flush=True,
        )
        return orig_serve(model, settings, listener=listener, **kwargs)

    runtime.serve = _wrapped_serve
    return cli.main(["serve", *forwarded])


if __name__ == "__main__":
    raise SystemExit(main())
