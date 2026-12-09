#!/usr/bin/env bash
set -euo pipefail

# Create an independent AI-G porting workspace without touching road-v2 files.
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
base="$repo/artifacts/aig-team-dec08-road-v2"
candidate="$repo/artifacts/normal-group-all-mild7-gpu-v1"
stage="$repo/artifacts/aig-normal-group-all-mild7-gpu-v1"

[[ -f "$candidate/speed.onnx" ]] || { echo "Missing candidate ONNX" >&2; exit 1; }
[[ -d "$base/toolkit/EnlightSDK" ]] || { echo "Missing existing SDK" >&2; exit 1; }
[[ -x "$repo/zonal-architecture-kit.ROI.speed/tc-nn-toolkit/venv/bin/python" ]] || { echo "Missing Python 3.8 toolkit venv" >&2; exit 1; }
[[ -d "$base/toolkit/build_network" ]] || { echo "Missing existing build source" >&2; exit 1; }
[[ -d "$base/input/calib_datasets/dave2_roi_speed" ]] || { echo "Missing existing calibration set" >&2; exit 1; }
[[ -f "$base/server/5-build_topst_nn_server.sh" ]] || { echo "Missing server build script" >&2; exit 1; }
[[ ! -e "$stage" ]] || { echo "Stage already exists: $stage (preserved)" >&2; exit 1; }

mkdir -p "$stage/toolkit" "$stage/input/calib_datasets"
cp -a "$base/toolkit/4-build_dave2_model.sh" "$stage/toolkit/"
python3 - "$stage/toolkit/4-build_dave2_model.sh" <<'PY'
from pathlib import Path
import sys
path = Path(sys.argv[1])
src = path.read_text()
old = 'if [ -d venv ]; then\n  # shellcheck disable=SC1091\n  source venv/bin/activate\nfi'
new = ('if [ -x "$ROOT/venv/bin/python3" ]; then\n'
       '  PATH="$ROOT/venv/bin:$PATH"\n'
       '  export PATH\n'
       'fi\n'
       'echo "SDK Python: $(command -v python3) ($(python3 --version 2>&1))"')
if src.count(old) != 1:
    raise SystemExit('Unexpected build script environment block; refusing to alter stage')
path.write_text(src.replace(old, new))
PY
cp -a "$base/toolkit/build_network" "$stage/toolkit/"
ln -s "$base/toolkit/EnlightSDK" "$stage/toolkit/EnlightSDK"
ln -s "$repo/zonal-architecture-kit.ROI.speed/tc-nn-toolkit/venv" "$stage/toolkit/venv"
cp -a "$base/server" "$stage/server"
cp -a "$base/input/calib_datasets/dave2_roi_speed" "$stage/input/calib_datasets/"
cp -a "$candidate/speed.onnx" "$stage/input/speed.onnx"
cp -a "$candidate/model_contract.json" "$stage/model_contract.json"
tar -cf "$stage/input.tar" -C "$stage/input" speed.onnx calib_datasets

{
  echo "candidate_checkpoint=$repo/runs/normal-group-all-mild7-gpu-v1/final.pt"
  echo "candidate_onnx=$candidate/speed.onnx"
  echo "calibration_source=$base/input/calib_datasets/dave2_roi_speed"
  echo "server_source=$base/server"
  sha256sum "$repo/runs/normal-group-all-mild7-gpu-v1/final.pt" "$candidate/speed.onnx" "$stage/input.tar"
} > "$stage/provenance.txt"

echo "Staged: $stage"
echo "The old SDK is referenced by symlink; builds and generated outputs use the new stage."
echo "Next: bash '$stage/toolkit/4-build_dave2_model.sh' --speedbar 1 --package '$stage/input.tar'"
