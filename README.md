# Dave2 Speed 모델을 AI-G에서 실행하기

[AI-G 배포 패키지 다운로드](./dave2-normal-mild7-gpu-v1.tar?raw=true)

배포 패키지에는 양자화 모델과 AI-G 실행 파일이 들어 있습니다. 보드 주행에서는 오른쪽 쏠림이 관찰되었으므로 짧은 구간에서 수동 전환을 준비하고 시험하세요. 아래 명령은 Ubuntu 홈 디렉터리에서 저장소 ZIP을 풀어 `~/NPUDrive-training/`에 둔 경우입니다. 학습 데이터는 팀 공유 드라이브의 별도 자료를 사용합니다.

- [AI-G 배포 패키지 보드 실행](#1-ai-g-배포-패키지-보드-실행)
- [모델 학습](#2-모델-학습)

## 1. AI-G 배포 패키지 보드 실행

학습 환경 설치 없이 다운로드한 배포용 tar로 실행합니다. PC/WSL, Windows, AI-G, D3-G의 터미널을 구분해서 진행하세요.

### 1.1 PC / WSL에서 AI-G로 패키지 복사

저장소를 받은 **Ubuntu-22.04 / WSL** 터미널에서 실행합니다. 팀원 PC에서 경로가 다르면 첫 줄만 바꿉니다.

```bash
cd ~/NPUDrive-training
scp ./dave2-normal-mild7-gpu-v1.tar root@192.168.0.100:/home/root/
ssh root@192.168.0.100
```

### 1.2 Windows에서 ETS2와 속도 송신 준비

- ETS2 화면을 켜고 AI-G 카메라가 도로를 보도록 맞춥니다. 모델 입력은 1280×720 화면의 ROI `(x=170, y=360, w=940, h=310)`를 200×66 RGB로 줄이고 상단 네 행에 속도를 표시합니다. PC나 카메라 위치가 달라지면 입력도 달라집니다.
- `Ets2Telemetry.exe`에서 `Connected to the simulator (ETS2)`를 확인합니다.
- Windows PC에 Python 3.10 이상을 설치하고, **Windows PowerShell**에서 아래를 실행해 `pygame`을 설치·확인합니다. WSL의 학습 환경과는 별개입니다. 송신기는 `python` 명령을 사용하므로 그 명령이 가리키는 Windows Python에 설치합니다.

```powershell
python --version
python -m pip install pygame
python -c "import pygame; print(pygame.version.ver)"
```

- Windows PowerShell에서 저장소의 `pc1/start_pc1_speed_sender.ps1`을 실행합니다. 아래 WSL 경로가 다르면 수정하고, `-LocalIp`에는 **자신의 Windows PC 유선 LAN IP**를 넣습니다. `-D3gPort 7777`은 아래 브리지의 `--telemetry-port 7777`과 같아야 합니다. 실행 정책은 이 PowerShell 프로세스에서만 우회합니다.

```powershell
$ubuntuUser = (& wsl.exe -d Ubuntu-22.04 -- whoami).Trim()
$repo = "\\wsl.localhost\Ubuntu-22.04\home\$ubuntuUser\NPUDrive-training"
$sender = Join-Path $repo 'pc1\start_pc1_speed_sender.ps1'
powershell.exe -NoProfile -ExecutionPolicy Bypass -File $sender -LocalIp 192.168.0.8 -D3gIp 192.168.0.101 -D3gPort 7777
```

`192.168.0.8`은 이 PC에서 사용했던 IP입니다. 팀원은 `ipconfig`로 자기 LAN IPv4를 확인해 교체합니다. 속도 송신기를 하나만 실행하고 창을 열어 둡니다.

### 1.3 AI-G에서 패키지 풀고 무결성 확인

**AI-G** 터미널에서 실행합니다. 보드 시간이 PC보다 과거이면 `tar`가 미래 시각 경고를 낼 수 있습니다. 파일별 해시 검증이 모두 `OK`인지 확인합니다.

```bash
mkdir -p /home/root/experiments
cd /home/root/experiments
if [ ! -e dave2-normal-mild7-gpu-v1 ]; then
  tar -xf /home/root/dave2-normal-mild7-gpu-v1.tar
fi
cd dave2-normal-mild7-gpu-v1
sha256sum -c SHA256SUMS
cat model/output_contract.txt
```

`output_quant_scale=2.7818`을 확인합니다. 패키지의 `topst-nn-server-dave2`와 `model/`은 한 쌍입니다. 이전 실행 파일이나 다른 양자화 모델과 섞지 않습니다.

### 1.4 AI-G에서 추론 서버 실행

RP2040의 AUTO를 끄고, AI-G 카메라를 사용하는 기존 서버를 종료합니다. 기존 프로그램을 직접 실행한 터미널이 있다면 그곳에서 `Ctrl+C`를 누릅니다. 그다음 **AI-G**에서 실행합니다.

```bash
systemctl stop vssn.service dave2-roi-speed.service dave2-roi.service 2>/dev/null || true
cd /home/root
DAVE2_STATE_UDP_PORT=9997 \
  ./experiments/dave2-normal-mild7-gpu-v1/topst-nn-server-dave2 \
  -n ./experiments/dave2-normal-mild7-gpu-v1/model \
  -N ./yolov8s_quantized/ \
  -i camera -j -v
```

`state UDP listening on port 9997`과 `[dave2] ... steering=...`를 확인합니다. `camera_set_config failed`라면 `fuser /dev/video2`로 카메라 점유 프로세스를 확인하고 기존 서버를 종료한 뒤 재시도합니다. 이 서버는 터미널에서 `Ctrl+C`로 종료합니다.

### 1.5 D3-G에서 Bridge 실행

별도 터미널에서 **D3-G**에 접속합니다. 기존 Bridge가 실행 중이면 그 터미널에서 `Ctrl+C`를 눌러 중지하고 하나만 실행합니다.

```bash
ssh topst@192.168.0.101
cd /home/topst/TOPST_Education/ch11_Zonal_Application/Bridge_App
python3 ./zonal_app_vssn.py \
  --aig-ip 192.168.0.100 \
  --aig-json-port 9998 \
  --aig-state-port 9997 \
  --telemetry-port 7777 \
  --serial-port /dev/ttyAMA1 \
  --serial-baud 115200 \
  --steering-scale 1.3 \
  --steering-bias 0 \
  --max-step 30 \
  --smooth-alpha 0.9 \
  --output-deadzone 3.0 \
  --joystick-x-sign 1
```

`aig_json=OK`, `/dev/ttyAMA1` 시리얼 연결, 주행 중 `speed=`의 변화를 확인합니다. `serial disabled`라면 RP2040으로 조향이 전달되지 않습니다. AUTO를 켜기 전에 수동으로 조금 움직여 AI-G에도 실제 속도가 표시되는지 확인합니다. 이후 저속의 짧은 구간에서 AUTO를 시험하고, 우측 이탈이 시작되면 즉시 AUTO를 끕니다.

현재 우측 이탈은 `--output-deadzone 0` 시험과 우향 명령을 +4로 제한한 시험에서도 남았습니다. 임의의 이득이나 바이어스로 해결됐다고 가정하지 마세요. D3-G 로그는 실행 명령 끝에 `2>&1 | tee ~/dave2-mild7-bridge.log`를 붙여 저장할 수 있습니다. ETS2 화면을 유지하는 동안 로그를 읽을 필요는 없습니다.

### 1.6 원래 모델로 되돌리기

AUTO를 끄고 AI-G 서버와 D3-G Bridge를 각 터미널에서 `Ctrl+C`로 종료합니다. 기존 모델을 실행할 때 사용한 명령으로 다시 시작합니다. 이 가이드는 기존 `/home/root/experiments/` 폴더를 변경하지 않습니다.

## 2. 모델 학습

### 2.1 데이터 및 Python 환경 준비

저장소 ZIP을 Ubuntu 홈(`~`)에서 풀어 `~/NPUDrive-training/`을 만든다고 가정합니다. GitHub에는 학습 데이터가 포함되지 않습니다. 기존 정상 주행 자료는 팀원이 올린 자료를 사용하고, 새 복귀 주행 원본은 [팀 공유 드라이브](https://drive.google.com/drive/folders/1UxjMG1wcG0ODWcWZFWp6fp6IHx_9iYwg)에서 `straight_train_recovery_01.tar.gz`을 받아야 합니다. 두 자료가 모두 있어야 복귀 학습을 재현할 수 있습니다.

정상 주행 자료를 `data/team-dec08-road/`에 놓습니다. 이 폴더에 `labels.csv`, `train.csv`, `val.csv`, `test.csv`, `dataset_report.json`, `images/`가 있어야 합니다. 팀원이 올린 자료가 원본 수집 파일이면 먼저 해당 자료의 전처리 방법으로 이 형식을 만듭니다.

```bash
cd ~/NPUDrive-training
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
test -f data/team-dec08-road/labels.csv
test -d data/team-dec08-road/images
./.venv/bin/python validation/build_normal_group_cv.py \
  --source data/team-dec08-road --out data/normal-group-cv-v1
```

### 2.2 정상 주행 모델 학습

정상 주행 10,337장으로 현재 배포 모델의 학습 절차를 재현하는 명령입니다. CPU 학습은 오래 걸릴 수 있습니다. 출력은 `runs/`에 저장됩니다.

```bash
./.venv/bin/python -m npu_train train \
  --data data/normal-group-cv-v1/all \
  --config validation/normal_group_cv_config.json \
  --out runs/normal-group-all-mild7-reproduction \
  --train-all --epochs 7 --schedule-epochs 20 \
  --low-speed-weight 3 --mild-steer-weight 2
```

### 2.3 복귀 데이터 준비 및 미세조정

복귀 데이터를 사용하려면 공유 드라이브의 `straight_train_recovery_01.tar.gz`을 `~/NPUDrive-training/`에 내려받습니다. 압축에는 우리가 새로 수집한 복귀 원본의 라벨, 3,143개 프레임과 텔레메트리만 들어 있습니다. 정상 주행 이미지는 중복하지 않았습니다. 이미 출력 폴더가 있으면 데이터 생성 명령을 다시 실행하지 마세요.

```bash
cd ~/NPUDrive-training
echo "fa11f2a1b2d27e84524fbe1a484dcb77933dd7ba39b628c8e22a1e78af83d591  straight_train_recovery_01.tar.gz" | sha256sum -c -
mkdir -p data/recovery_capture/straight_train_recovery_01
tar -xzf straight_train_recovery_01.tar.gz \
  -C data/recovery_capture/straight_train_recovery_01
test -f data/recovery_capture/straight_train_recovery_01/raw/label.csv
./.venv/bin/python validation/build_recovery_mild7_trial.py \
  --base data/normal-group-cv-v1/all \
  --recovery data/recovery_capture/straight_train_recovery_01 \
  --out data/recovery-mild7-trial-v1
```

미세조정에는 위 정상 주행 학습 결과인 `runs/normal-group-all-mild7-reproduction/final.pt`가 필요합니다. 복귀 데이터의 검증 에피소드는 같은 촬영 세션에 속하므로 실제 도로 성능을 보장하지 않습니다.

```bash
./.venv/bin/python -m npu_train train \
  --data data/recovery-mild7-trial-v1 \
  --config validation/recovery_mild7_trial_config.json \
  --out runs/recovery-mild7-finetune-reproduction \
  --init-checkpoint runs/normal-group-all-mild7-reproduction/final.pt \
  --allow-no-test \
  --low-speed-weight 1.5 --mild-steer-weight 2 \
  --selection-low-speed-mix 0.25
```

기존 배포용 tar에는 이미 양자화한 모델과 AI-G 실행 파일이 들어 있습니다. 새로 학습한 체크포인트를 보드에서 실행하려면 ONNX 변환과 NPU 양자화·패키징을 별도로 진행합니다. [복귀 실험 절차](validation/recovery-mild7-trial-runbook.md)를 참고하세요.
