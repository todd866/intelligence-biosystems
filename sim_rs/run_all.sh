#!/usr/bin/env bash
# Regenerates every JSON result file for biosystems/3_intelligence deterministically.
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.cargo/bin:$PATH"
cargo build --release
BIN=target/release/intelligence_sim
for assay in vas_scaling fig1_vas code_formation perturbation cortex; do
  echo "== $assay $(date -u +%H:%M:%SZ)"
  "$BIN" "$assay" out=../results
done
echo "== done $(date -u +%H:%M:%SZ)"
