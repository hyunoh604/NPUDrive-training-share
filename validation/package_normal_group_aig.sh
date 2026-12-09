#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
stage="$repo/artifacts/aig-normal-group-all-mild7-gpu-v1"
name="dave2-normal-mild7-gpu-v1"
bundle="$stage/$name"
archive="$stage/$name.tar"
model="$stage/toolkit/dave2_roi_speed_quantized"
server="$stage/server/topst-nn-server-dave2.roi.speed"

[[ -f "$model/net.so" && -f "$model/network.h" && -f "$model/output_contract.txt" ]] || {
  echo "Missing quantized model; build step 4 first" >&2; exit 1;
}
[[ -x "$server" ]] || { echo "Missing server binary; build step 5 first" >&2; exit 1; }
grep -Eq '^output_quant_scale=2\.7818$' "$model/output_contract.txt" || {
  echo "Unexpected output scale in model" >&2; exit 1;
}
grep -Fq 'DAVE2_OUTPUT_QUANT_SCALE   (2.7818f)' "$stage/server/inc/dave2_quant_params.h" || {
  echo "Server header and model output scale disagree" >&2; exit 1;
}
[[ ! -e "$bundle" && ! -e "$archive" ]] || {
  echo "Bundle/archive already exists; preserving it" >&2; exit 1;
}

mkdir -p "$bundle"
cp -a "$model" "$bundle/model"
cp -a "$server" "$bundle/topst-nn-server-dave2"
cp -a "$stage/server/inc/dave2_quant_params.h" "$bundle/"
cp -a "$repo/artifacts/normal-group-all-mild7-gpu-v1/model_contract.json" "$bundle/"
{
  echo "name=$name"
  echo "source_checkpoint_sha256=ad4c57f99443852ee859211055ce4c0f582aaf09d6fc980e0581e40c5eb9d8e5"
  echo "source_onnx_sha256=906291c30564b3b52da3b92ae8d172730928c7d22f196f8a56fb0d67f1afe6aa"
  echo "input=RGB [1,3,66,200] top speed bar; NPU INT8 scale 128"
  echo "output=Linear_3 INT8; dequant real=q/2.7818"
  echo "comparison_baseline=/home/root/experiments/dave2-dec08-road-v2"
} > "$bundle/PROVENANCE.txt"

(
  cd "$bundle"
  find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
  sha256sum -c SHA256SUMS
)
tar -cf "$archive" -C "$stage" "$name"
echo "Ready: $archive"
ls -lh "$archive"
