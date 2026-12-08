# Dave2 Speed를 AI-G에서 실행하기

[AI-G 배포 패키지 다운로드](./dave2-dec08-e04-aig.tar?raw=true)

## 1. Windows에서 파일 보내기

다운로드한 `dave2-dec08-e04-aig.tar`를 Windows **다운로드** 폴더에 저장합니다. Windows PowerShell을 열고 실행합니다.

```powershell
scp "$env:USERPROFILE\Downloads\dave2-dec08-e04-aig.tar" root@192.168.0.100:/home/root/
```

전송이 끝나면 MobaXterm으로 AI-G에 접속합니다.

## 2. Windows에서 주행 프로그램 준비

- **ETS2**를 실행하고 주행 화면을 엽니다.
- **Telemetry**는 `Ets2Telemetry.exe`를 실행하고 `Connected to the simulator (ETS2)`를 확인합니다.
- **속도 송신기**는 `start_pc1_speed_sender.ps1`을 실행합니다.

## 3. AI-G에서 압축 풀기

접속한 AI-G 터미널에서 아래 명령을 실행합니다. 파일마다 `OK`가 표시되면 다음 단계로 넘어갑니다.

```bash
mkdir -p /home/root/experiments
cd /home/root/experiments
if [ ! -e dave2-dec08-e04 ]; then
  tar -xf /home/root/dave2-dec08-e04-aig.tar
fi
cd dave2-dec08-e04 && sha256sum -c SHA256SUMS
```

## 4. AI-G에서 모델 실행하기

ETS2 차량을 정지시키고 RP2040의 AUTO를 끕니다. 다른 터미널에서 추론 서버를 직접 실행 중이면 해당 터미널에서 `x`를 눌러 종료합니다. AI-G 터미널에서 아래 명령을 실행합니다.

```bash
systemctl stop vssn.service dave2-roi-speed.service
cd /home/root
DAVE2_STATE_UDP_PORT=9997 \
  ./experiments/dave2-dec08-e04/topst-nn-server-dave2 \
  -n ./experiments/dave2-dec08-e04/model \
  -N ./yolov8s_quantized/ \
  -i camera -j -v
```

`state UDP listening on port 9997`과 `[dave2] ... steering=...` 로그가 보이면 모델이 실행 중입니다. 서버를 사용하는 동안 이 터미널을 열어 둡니다.

## 5. D3-G에서 Bridge 실행하기

MobaXterm으로 D3-G에 접속합니다. 기존 Bridge가 실행 중이면 해당 터미널에서 `Ctrl+C`로 종료하고 아래 명령을 실행합니다.

```bash
cd /home/topst/TOPST_Education/ch11_Zonal_Application/Bridge_App
python3 ./zonal_app_vssn.py \
  --aig-ip 192.168.0.100 \
  --aig-json-port 9998 \
  --aig-state-port 9997 \
  --telemetry-port 5015 \
  --serial-baud 115200 \
  --serial-port /dev/ttyAMA1 \
  --steering-scale 1.3 \
  --steering-bias 0 \
  --max-step 30 \
  --smooth-alpha 0.9 \
  --output-deadzone 3.0 \
  --joystick-x-sign 1
```

D3-G에서 `aig_json=OK`가 표시되고, 수동 주행 중 D3-G와 AI-G의 `speed=`가 ETS2 계기판과 함께 변하는지 확인합니다. 이후 RP2040의 AUTO를 켜고 저속에서 조향이 들어오는지 확인합니다.
