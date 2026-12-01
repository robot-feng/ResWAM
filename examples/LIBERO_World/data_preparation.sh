#!/usr/bin/env bash
set -euo pipefail

export STARVLA_DIR="${STARVLA_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"
exec bash "${STARVLA_DIR}/examples/simBenchmarks/LIBERO/data_preparation.sh" "$@"
