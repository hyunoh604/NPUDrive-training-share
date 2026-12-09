# Dave2 Speed 모델을 AI-G에서 실행하기

[AI-G 배포 패키지 다운로드](./dave2-normal-mild7-gpu-v1.tar?raw=true)

이 패키지는 `normal-group-all-mild7-gpu-v1` 체크포인트의 양자화 모델과 **그 모델의 출력 스케일 2.7818에 맞춰 빌드한 서버**를 함께 담습니다. 보드 추론과 AUTO 조향은 실행됐지만, 주행 중 **우측으로 차선을 벗어나는 현상이 남아 있습니다.** 감독하에 짧은 시험에 사용하세요. 기존 보드 모델은 덮어쓰지 않습니다.

## 1. PC / WSL에서 AI-G로 패키지 복사

저장소를 받은 **Ubuntu-22.04 / WSL** 터미널에서 실행합니다. 팀원 PC에서 경로가 다르면 첫 줄만 바꿉니다.

```bash
cd /home/oasis/NPUDrive/NPUDrive-training
scp ./dave2-normal-mild7-gpu-v1.tar root@192.168.0.100:/home/root/
ssh root@192.168.0.100
```

## 2. Windows에서 ETS2와 속도 송신 준비

- ETS2 화면을 켜고 AI-G 카메라가 도로를 보도록 맞춥니다. 모델 입력은 1280×720 화면의 ROI `(x=170, y=360, w=940, h=310)`를 200×66 RGB로 줄이고 상단 네 행에 속도를 표시합니다. PC나 카메라 위치가 달라지면 입력도 달라집니다.
- `Ets2Telemetry.exe`에서 `Connected to the simulator (ETS2)`를 확인합니다.
- Windows PowerShell에서 저장소의 `pc1/start_pc1_speed_sender.ps1`을 실행합니다. Python과 `pygame`이 필요한 스크립트입니다. 아래 WSL 경로가 다르면 수정하고, `-LocalIp`에는 **자신의 Windows PC 유선 LAN IP**를 넣습니다. `-D3gPort 7777`은 아래 브리지의 `--telemetry-port 7777`과 같아야 합니다. 실행 정책은 이 PowerShell 프로세스에서만 우회합니다.

```powershell
$repo = '\\wsl.localhost\Ubuntu-22.04\home\oasis\NPUDrive\NPUDrive-training'
powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $repo 'pc1\start_pc1_speed_sender.ps1') -LocalIp 192.168.0.8 -D3gIp 192.168.0.101 -D3gPort 7777
```

`192.168.0.8`은 이 PC에서 사용했던 IP입니다. 팀원은 `ipconfig`로 자기 LAN IPv4를 확인해 교체합니다. 속도 송신기를 하나만 실행하고 창을 열어 둡니다.

## 3. AI-G에서 패키지 풀고 무결성 확인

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

## 4. AI-G에서 추론 서버 실행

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

## 5. D3-G에서 Bridge 실행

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

## 6. 원래 모델로 되돌리기

AUTO를 끄고 AI-G 서버와 D3-G Bridge를 각 터미널에서 `Ctrl+C`로 종료합니다. 기존 모델을 실행할 때 사용한 명령으로 다시 시작합니다. 이 가이드는 기존 `/home/root/experiments/` 폴더를 변경하지 않습니다.
