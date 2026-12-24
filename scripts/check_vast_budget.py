#!/usr/bin/env python3
"""Hard Vast.ai budget & idle-instance safety guard.

Auto-refill triggers at $0 on Vast, so every Vast launch must pass this guard first.
Exits nonzero if live credit minus --require-headroom would fall below --floor (default $6.00),
or if --require-idle is set and active instances exist.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import tomllib

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from cloudrun.vast import Vast  # noqa: E402


def load_vast_key(config_path: pathlib.Path | None = None) -> str:
    cfg_path = config_path or (REPO_ROOT / "cloud" / "cloudrun.toml")
    d = tomllib.loads(cfg_path.read_text())
    vp = pathlib.Path(d["vast_env"]).expanduser()
    for line in vp.read_text().splitlines():
        line = line.strip()
        if line.startswith("VAST_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError(f"VAST_API_KEY not found in {vp}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=pathlib.Path, default=None)
    ap.add_argument("--require-headroom", type=float, default=0.0,
                    help="USD max_spend of the upcoming job; requires credit - headroom >= floor")
    ap.add_argument("--floor", type=float, default=6.00,
                    help="Absolute minimum remaining Vast credit allowed (USD)")
    ap.add_argument("--require-idle", action="store_true",
                    help="Fail if any Vast instances are currently active")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    key = load_vast_key(args.config)
    v = Vast(key)
    user = v.call("GET", "/users/current/")
    insts = v.instances()

    credit = float(user.get("credit") or 0.0)
    balance = float(user.get("balance") or 0.0)
    projected = credit - float(args.require_headroom)
    ok_budget = projected >= float(args.floor)
    ok_idle = (len(insts) == 0) if args.require_idle else True
    ok = ok_budget and ok_idle

    out = {
        "credit": round(credit, 4),
        "balance": round(balance, 4),
        "floor": round(float(args.floor), 4),
        "require_headroom": round(float(args.require_headroom), 4),
        "projected_after": round(projected, 4),
        "active_instances": len(insts),
        "active_ids": [i.get("id") for i in insts],
        "ok": ok,
    }

    if args.json:
        print(json.dumps(out, indent=2))
    else:
        print(
            f"[vast-budget] credit=${credit:.2f} balance=${balance:.2f} "
            f"headroom=${args.require_headroom:.2f} projected=${projected:.2f} "
            f"floor=${args.floor:.2f} active={len(insts)} ok={ok}"
        )
        if not ok_budget:
            print(
                f"[vast-budget] REFUSED: projected credit ${projected:.2f} < floor ${args.floor:.2f}",
                file=sys.stderr,
            )
        if not ok_idle:
            print(
                f"[vast-budget] REFUSED: {len(insts)} active instance(s): {out['active_ids']}",
                file=sys.stderr,
            )

    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
