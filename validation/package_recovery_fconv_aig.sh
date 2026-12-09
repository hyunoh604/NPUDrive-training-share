#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
stage="$repo/artifacts/aig-recovery-fconv-aig-trial-v1"
name="dave2-recovery-fconv-aig-trial-v1"
model="$stage/toolkit/dave2_roi_speed_quantized"
server="$stage/server/topst-nn-server-dave2.roi.speed"
header="$stage/server/inc/dave2_quant_params.h"
bundle="$stage/$name"
archive="$stage/$name.tar"

[[ -s "$model/net.so" && -s "$model/network.h" && -s "$model/output_contract.txt" && -x "$server" && -s "$header" ]] || {
  echo "Quantized model or matching server missing; complete build steps 4 and 5" >&2; exit 1;
}
[[ ! -e "$bundle" && ! -e "$archive" ]] || { echo "Bundle already exists; preserving it" >&2; exit 1; }
python3 "$stage/server/tools/gen_dave2_quant_params.py" --network-h "$model/network.h" --verify-header "$header"
python3 - "$model/output_contract.txt" "$header" "$stage/model_contract.json" <<'PY'
import json, re, sys
from pathlib import Path
contract = dict(line.split('=', 1) for line in Path(sys.argv[1]).read_text().splitlines() if '=' in line)
header = Path(sys.argv[2]).read_text()
model = json.loads(Path(sys.argv[3]).read_text())
assert model['input_shape'] == [1, 3, 66, 200]
assert model['speed_bar']['rows'] == [0, 1, 2, 3]
assert contract['output_dtype'] == 'INT8' and contract['output_shape'] == '1,1,1,1'
scale = re.search(r'#define\s+DAVE2_OUTPUT_QUANT_SCALE\s+\(([0-9.eE+-]+)f\)', header)
assert scale and abs(float(scale.group(1)) - float(contract['output_quant_scale'])) < 1e-6
assert contract['output_zero_point'] == '0'
print('Verified model/server output scale:', scale.group(1))
PY

mkdir -p "$bundle"
cp -a "$model" "$bundle/model"
cp -a "$server" "$bundle/topst-nn-server-dave2"
cp -a "$header" "$bundle/"
cp -a "$stage/model_contract.json" "$bundle/"
cp -a "$stage/provenance.txt" "$bundle/"
{
  echo "name=$name"
  echo "purpose=isolated short live trial; not a validated replacement"
  echo "baseline=/home/root/experiments/dave2-normal-mild7-gpu-v1"
  echo "checkpoint_sha256=$(sha256sum "$repo/runs/recovery-fconv-aig-trial-v1/best.pt" | cut -d' ' -f1)"
  echo "onnx_sha256=$(sha256sum "$repo/artifacts/recovery-fconv-aig-trial-v1/speed_fconv_aig.onnx" | cut -d' ' -f1)"
  cat "$model/output_contract.txt"
} > "$bundle/PROVENANCE.txt"
(
  cd "$bundle"
  find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
  sha256sum -c SHA256SUMS
)
tar -cf "$archive" -C "$stage" "$name"
echo "Ready: $archive"
