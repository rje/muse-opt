#!/usr/bin/env bash
# Generic 16 GB consumer GPU launcher wrapper (RTX 5080, 5070 Ti, 5060 Ti 16 GB,
# RTX 4080 / 4080 SUPER, RTX 4070 Ti SUPER, RTX 4060 Ti 16 GB).
# Delegates to serve_local_5080.sh, which auto-detects sm120/sm89/sm86.
set -euo pipefail
exec bash "$(cd "$(dirname "$0")" && pwd)/serve_local_5080.sh" "$@"
