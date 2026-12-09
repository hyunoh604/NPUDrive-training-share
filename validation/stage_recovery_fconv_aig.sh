#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
base="$repo/artifacts/aig-team-dec08-road-v2"
source_onnx="$repo/artifacts/recovery-fconv-aig-trial-v1/speed_fconv_aig.onnx"
stage="$repo/artifacts/aig-recovery-fconv-aig-trial-v1"
toolkit="$repo/../zonal-architecture-kit.ROI.speed/tc-nn-toolkit"

[[ -f "$source_onnx" && -f "$repo/artifacts/recovery-fconv-aig-trial-v1/model_contract.json" ]] || {
  echo "Export the FConv checkpoint first" >&2; exit 1;
}
[[ -x "$toolkit/venv/bin/python3" && -d "$base/toolkit/EnlightSDK" ]] || {
  echo "Existing Python 3.8 Enlight SDK missing" >&2; exit 1;
}
[[ -d "$base/toolkit/build_network" && -d "$base/server" && -d "$base/input/calib_datasets/dave2_roi_speed" ]] || {
  echo "Existing model build sources or calibration data missing" >&2; exit 1;
}
[[ ! -e "$stage" ]] || { echo "Already staged (preserved): $stage" >&2; exit 1; }

mkdir -p "$stage/toolkit" "$stage/input/calib_datasets"
cp -a "$repo/artifacts/aig-normal-group-all-mild7-gpu-v1/toolkit/4-build_dave2_model.sh" "$stage/toolkit/"
python3 - "$stage/toolkit/4-build_dave2_model.sh" <<'PY'
from pathlib import Path
import sys
path = Path(sys.argv[1])
source = path.read_text()
marker = 'echo "convert result:"\nls -lh "$OUT_NET_DIR/${MODEL_NAME}.enlight"'
guard = '''echo "convert result:"
ls -lh "$OUT_NET_DIR/${MODEL_NAME}.enlight"

# Converter reports incompatible layers but can return success. Stop before PTQ.
python3 - "$ROOT/log/compatibility_results/${MODEL_NAME}_compatibility.log" <<'PY_COMPAT'
import re, sys
from pathlib import Path
path = Path(sys.argv[1])
if not path.is_file():
    raise SystemExit("Missing NPU compatibility report; refusing quantization")
report = path.read_text(errors="replace")
match = re.search(r"Number of incompatible layers[^\\n]*?([0-9]+)", report)
if match is None or int(match.group(1)) != 0:
    raise SystemExit("NPU compatibility failure; inspect " + str(path))
print("NPU compatibility: 0 incompatible layers")
PY_COMPAT'''
if source.count(marker) != 1:
    raise SystemExit("Unrecognized build script: compatibility guard not installed")
path.write_text(source.replace(marker, guard))
PY
cp -a "$base/toolkit/build_network" "$stage/toolkit/"
ln -s "$base/toolkit/EnlightSDK" "$stage/toolkit/EnlightSDK"
ln -s "$toolkit/venv" "$stage/toolkit/venv"
cp -a "$base/server" "$stage/server"
# A previous compiled binary/header must never be shipped if the new build fails.
rm -f "$stage/server/topst-nn-server-dave2.roi.speed" "$stage/server/inc/dave2_quant_params.h"
cp -a "$base/input/calib_datasets/dave2_roi_speed" "$stage/input/calib_datasets/"
cp -a "$source_onnx" "$stage/input/speed_fconv_aig.onnx"
cp -a "$repo/artifacts/recovery-fconv-aig-trial-v1/model_contract.json" "$stage/model_contract.json"
tar -cf "$stage/input.tar" -C "$stage/input" speed_fconv_aig.onnx calib_datasets
{
  echo "checkpoint=$repo/runs/recovery-fconv-aig-trial-v1/best.pt"
  echo "onnx=$source_onnx"
  echo "calibration=$base/input/calib_datasets/dave2_roi_speed (reused; 177 images)"
  sha256sum "$repo/runs/recovery-fconv-aig-trial-v1/best.pt" "$source_onnx" "$stage/input.tar"
} > "$stage/provenance.txt"
echo "Staged: $stage"
