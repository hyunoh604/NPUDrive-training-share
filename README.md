# Dave2 Speed AI-G 포팅 및 ETS2 비교 가이드

팀 데이터로 처음부터 학습한 Dave2 Speed의 AI-G 실행 패키지가 준비되어 있습니다. WSL에서 Enlight INT8 양자화, ARM64 추론 서버 빌드, 패키지 체크섬 확인까지 끝냈습니다. AI-G 전송, 보드 추론 확인, ETS2 주행 비교가 남아 있습니다. 공유할 파일은 이 가이드와 `dave2-e0-aig.tar`입니다. 패키지를 다시 빌드하지 않고 아래 절차로 설치할 수 있습니다.

## 모델과 비교 조건

- 패키지에는 새 추론 서버, `net.so`, `npu_cmd.bin`, `quantized_network.bin`, `network.h`, 모델 규격, SHA-256 목록이 들어 있습니다. **서버와 model 폴더는 함께 사용합니다.**
- 모델은 RGB 200×66 영상의 상단 4행 속도바를 받아 조향값 하나를 출력합니다. 팀 파일럿으로 학습하고 별도 주행 세션으로 검증했습니다. 최적 체크포인트의 검증 MAE는 1.67이었고, 큰 조향·복귀 구간의 성능은 별도로 확인해야 합니다.
- AI-G `192.168.0.100`에는 현재 `vssn.service`가 운영 중입니다. 기존 Dave2 Speed는 `dave2-roi-speed.service`로 설치되어 있습니다. 팀 데이터의 효과는 **기존 Dave2 Speed와 새 Dave2 Speed**를 같은 조건에서 비교합니다. VSSN의 성능은 별도 실행으로 기록할 수 있습니다.

## 1. 새 모델을 AI-G에 전송

공유받은 tar가 있는 WSL 폴더에서 실행합니다.

```bash
scp dave2-e0-aig.tar root@192.168.0.100:/home/root/
```

AI-G에서 실행합니다. `dave2-e0` 폴더가 이미 있으면 현재 파일을 먼저 확인하고 새 경로에 풉니다.

```bash
mkdir -p /home/root/experiments
cd /home/root/experiments
test ! -e dave2-e0 && tar -xf /home/root/dave2-e0-aig.tar
cd dave2-e0
sha256sum -c SHA256SUMS
```

## 2. Windows에서 텔레메트리와 ETS2 준비

1. Funbit `Ets2Telemetry.exe`와 `start_pc1_speed_sender.ps1` 또는 팀에서 쓰는 속도 송신기를 켭니다. 송신기는 Funbit API를 읽고 **D3-G `192.168.0.101:7777`(UDP)**로 속도를 보냅니다.
2. ETS2를 실행하고 Funbit에 `Connected to the simulator (ETS2)`가 표시되는지 확인합니다. 동일한 차량·시점·저장 지점·목표 속도를 비교에 사용합니다.
3. Windows에서 RP2040이 ETS2 조향 컨트롤러로 잡히는지 확인합니다. D3-G에서 RP2040의 실제 직렬 장치를 기존 설정이나 배선으로 확인합니다. `/dev/ttyAMA1`은 보드에 표시된 후보입니다.

## 3. 기존 Dave2 Speed로 기준 주행

ETS2 차량을 정지시키고 AI-G에서 기존 VSSN을 중지한 뒤 설치된 Dave2 Speed를 시작합니다.

```bash
systemctl stop vssn.service
systemctl start dave2-roi-speed.service
systemctl is-active dave2-roi-speed.service
```

D3-G에서 Bridge를 실행합니다. 아래 명령의 직렬 장치를 확인한 경로로 바꾸고, 팀이 이미 쓰는 조향 보정 인자가 있으면 두 주행에 동일하게 적용합니다.

```bash
cd /home/topst/TOPST_Education/ch11_Zonal_Application/Bridge_App
python3 zonal_app_vssn.py --auto --aig-ip 192.168.0.100 \
  --serial-port /dev/확인한_포트 --serial-baud 115200
```

주행 전에 Funbit에서 차량 속도가 갱신되는지 확인합니다. 짧은 저속 구간에서 D3-G와 AI-G 로그의 속도가 ETS2 계기판과 함께 바뀌고, 화면과 조향 방향이 올바른지 확인합니다. Bridge는 AI-G에 속도를 UDP `9997`로 보내고, AI-G의 TCP `9998`에서 `steering`을 읽습니다. 차량이 움직이는데 속도가 0에 머무르면 송신기와 Bridge 설정을 먼저 확인합니다.

## 4. 새 모델로 같은 구간 주행

차량을 정지시키고 Bridge를 종료한 후 AI-G에서 기존 Dave2 Speed를 중지하고 새 서버를 실행합니다.

```bash
systemctl stop dave2-roi-speed.service
cd /home/root
./experiments/dave2-e0/topst-nn-server-dave2 \
  -n ./experiments/dave2-e0/model \
  -N ./yolov8s_quantized/ -i camera -j -v
```

같은 Bridge 설정을 사용하고 ETS2의 같은 저장 지점에서 출발합니다. Funbit과 속도 송신기는 계속 켜둡니다. 모델별로 같은 구간을 반복하고 차선 이탈·충돌 횟수, 완주 여부·시간, 평균 속도, 첫 급커브에서 조향을 시작한 위치를 기록합니다.

새 모델의 INT8 출력은 후처리 전 약 −20.4~+20.2 조향 단위를 표현합니다. 급커브에서 `dave2_raw_q`가 −128 또는 127에 계속 머무르면, 해당 위치와 차선 이탈 여부를 함께 기록합니다.

## 5. 원래 운영 상태 복구

ETS2 차량을 정지시키고 Bridge와 실험 서버를 종료합니다. AI-G에서 원래 서비스를 시작하고 상태를 확인합니다.

```bash
systemctl start vssn.service
systemctl is-active vssn.service
```
