#!/usr/bin/env bash
# Reassemble pytorch_model.pt from the 90 MiB parts and check its sha256.
set -euo pipefail
cd "$(dirname "$0")"
cat pytorch_model.pt.part* > pytorch_model.pt
sha256sum -c pytorch_model.pt.sha256
