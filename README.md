# NAVI둬 조향 모델 학습

## 이번 구현 범위

중간보고서 3~6쪽에 맞춰 첫 모델은 Dave2 Speed로 고정한다. RGB 도로 영상 200×66의 상단 4행에 속도바를 그리고, 입력 FP32 NCHW [1,3,66,200]을 0~1로 정규화한다. 출력은 HID127 조향 회귀값 하나다. ONNX opset은 11이다. 교수님 배포 speed ONNX를 기준으로 Conv 채널 24→36→48→64→64, Flatten 1152, FC 100→50→10→1을 재현한다. 기본 학습은 무작위 초기화다. 기존 PyTorch 체크포인트와 조향 스케일을 확인한 뒤에만 추가 학습과 비교한다.

팀 보고서의 대상은 급커브에서 조향이 늦거나 부족한 문제와 차선 중앙 복귀다. 학습 모델은 조향만 낸다. 감속, 속도 회복, 조향 게인과 평활화는 보드 및 브리지의 제어 설정으로 기록한다.

## 1. 데이터 확인과 준비

팀 중간보고서 3~6쪽을 모델과 평가의 기준으로 사용한다. 10주차 강의 36~41쪽의 Dave2 단일 조향 회귀와 10 fps 샘플링, 11주차 강의 24쪽과 28~35쪽의 Smooth L1, AdamW, cosine 감쇠, 영상–라벨 정렬과 분포 확인을 적용한다. 11주차 강의의 VSSN 이중 브랜치와 하단 밴드 200×70 예시는 별도 구조다. 이 프로젝트의 배포 입력은 보고서에 명시된 200×66 상단 4행 속도바를 사용한다.

| 원본 아카이브 | CSV 세션 ID | RGB 1280×720 JPEG / CSV 행 | `label_x` 범위 | 시간 차이 >100ms | 파일럿 분할 |
|---|---|---:|---:|---:|---|
| `train_curve_pilot_01.tar.gz` | `train_curve_pilot_01` | 2736 / 2736 | −54.48 ~ 127.00 | 7 | train |
| `train_curve_pilot_02.tar.gz` | `train_curve_pilot_01_001` | 2577 / 2577 | −9.60 ~ 9.10 | 12 | val |
| `wheel_trial_do_not_train_003 (1).tar.gz` | `wheel_trial_do_not_train_003` | 2934 / 2934 | −9.26 ~ 6.19 | 1 | 제외 |

세 원본의 CSV는 모두 `train`, `normal`, `collect_on=1`이다. 누락 JPEG 및 매칭된 일시정지 행은 없었다. 첫 번째 파일럿에는 큰 조향 표본이 있어 학습에 배정했다. 두 번째 파일럿은 검증에 사용하며 급커브·복귀 성능 확인에는 독립 주행이 필요하다. 아카이브의 `overlay_config.json`은 하단 바와 다른 ROI를 지정하므로, `raw/frames_raw/`에서 실습 패키지 및 보고서 기준으로 전처리한다. CSV `label_x`를 스케일 1로 사용한다. 시작 화면과 주행 이탈을 샘플 영상에서 확인하여 파일럿 01의 프레임 1–51, 2501–2736과 파일럿 02의 프레임 1–30을 제외했다. 제외 범위는 `configs/team_pilot_exclusions.json`에 CSV 타임스탬프로 기록했다. 수집 당시 gameSteer 입력 모드와 실제 조향축 부호는 수집 설정 및 보드에서 확인해야 한다.

Ubuntu 프로젝트 폴더 `NPUDrive-training`에서 파일럿 기준 모델을 실행한다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -m npu_train prepare \
  --archives ../Download_team/train_curve_pilot_01.tar.gz ../Download_team/train_curve_pilot_02.tar.gz \
  --splits configs/team_pilot_splits.json --exclude configs/team_pilot_exclusions.json \
  --allow-no-test --out data/team-pilot10-reviewed
python -m npu_train train --data data/team-pilot10-reviewed --allow-no-test --cache-road-images --out runs/e0-team-pilot-reviewed
python -m npu_train export --data data/team-pilot10-reviewed \
  --checkpoint runs/e0-team-pilot-reviewed/best.pt --out artifacts/e0-team-pilot-reviewed
```

독립 테스트 세션을 확보하면 아래 일반 절차에 따라 세션 맵에 `test`를 추가한다.

1. 각 세션의 `raw/label.csv`, `raw/frames_raw/`와 해상도를 확인한다. `label_x`가 사람이 운전할 때의 gameSteer 기반 HID127인지, 좌우 부호가 배포 조이스틱 축과 맞는지 확인한다. 모델은 `joystick_x_raw` 대신 `label_x`를 읽는다.
2. 영상과 조향 시간을 대조하고, 일시정지·충돌 직후·수집 시작 및 종료 구간을 영상으로 판별한다. 수집 상태가 꺼진 행과 프레임–텔레메트리 차이가 기본 100ms를 넘는 행을 제외한다. 100ms는 첫 품질 점검용이며 매칭 간격 분포를 본 뒤 조정한다. `--exclude` JSON은 세션 ID를 키로, 제외할 frame_ts_ms의 [시작,끝] 구간 목록을 값으로 받는다. 원본 CSV와 라벨은 수정하지 않는다.
3. 분할은 세션/노선 기준으로 고정한다. 수집 CSV가 이미 세션 단위로 train/val/test를 지정했다면 그대로 쓴다. 아니라면 `--splits` JSON으로 세션 ID마다 split을 지정한다. 예를 들어 실제 세션 ID를 넣어 `{"session_a":"train","session_b":"val","session_c":"test"}`를 만든다. 같은 노선을 반복한 세션은 일반화 평가를 위해 가능하면 같은 split에 넣는다. 세션 세 개뿐이면 각 split의 분산이 크므로 결과를 예비 결과로 기록한다.
4. 10 fps로 고른 뒤 세션별 정합 실패 수, 좌/우 조향 분포, speed <40/40~59/≥60 및 정상/복귀 건수를 확인한다. 보드 입력은 RGB 1280×720 원본에서 (170,360,940,310)을 잘라 200×66으로 축소하는 기준이다. 입력 JPEG가 이미 속도바를 포함하면 원본이나 ROI-only 영상을 확보한다. 200×66 ROI-only는 그대로 사용할 수 있다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -m npu_train prepare \
  --archives /path/run1.tar.gz /path/run2.tar.gz /path/run3.tar.gz \
  --splits /path/session_splits.json --out data/team10 --fps 10 --match-ms 100
```

이미 기존 Step 1/2에서 병합한 데이터라면 `prepare` 대신 해당 폴더를 `--data`로 넘긴다. 학습 로더는 `train.csv`, `val.csv`, `test.csv`와 여기서 가리키는 이미지를 사용한다. 런타임과 맞추기 위해 로더가 속도 값을 읽어 0~120 km/h의 중앙 확장 막대를 매번 그린다.

## 2. 실험 순서

| 순서 | 실행 조건 | 판단 기준 |
|---|---|---|
| E0 | 무보정 기준, batch 32, AdamW 1e-3, weight decay 1e-4, cosine 35 epochs, Smooth L1 beta 1 HID 단위 | val MAE, RMSE, 예측 곡선과 부호 확인 |
| E1 | 같은 split과 seed, 큰 조향 오차에 2배 가중치 또는 복귀에 1.5배 | 전체 MAE와 큰 조향·복귀 그룹의 MAE를 같이 확인 |
| E2 | 영상 대비 조향이 늦는 것이 확인되면 +2/+4 프레임 후보를 비교 | 10 fps 기준 약 0.2/0.4초. 세션·episode 경계를 넘지 않으며 공통 여유 4프레임을 고정한다. 타깃 시점이 달라지므로 각 MAE만으로 우열을 확정하지 않고 같은 구간 폐루프 결과를 비교한다. |
| E3 | 필요하면 LR 3e-4/1e-3 또는 batch 16/32를 한 변수씩 비교 | val로 선택하고 확정한 모델만 test에 실행 |

큰 조향 기준 20 HID는 시작값이며 실제 곡률 라벨이 없을 때 쓰는 대리 지표다. 팀이 급커브 구간을 별도로 기록하면 폐루프 평가에서 그 구간만 따로 집계한다. 평활화와 좌우 반전 증강은 첫 실험에서 끄고, 개선 폭을 검증할 때 별도로 적용한다. 고속 직선 데이터만 추가하기보다, 실패했던 급커브와 차선 복귀를 양방향·여러 가지 속도로 추가 수집한다.

```bash
python -m npu_train train --data data/team10 --out runs/e0
python -m npu_train train --data data/team10 --out runs/e1_curve --curve-weight 2
python -m npu_train train --data data/team10 --out runs/e1_recovery --recovery-weight 1.5

# 타이밍 비교를 할 때 offset=0 대조군에도 공통 여유를 준다.
python -m npu_train train --data data/team10 --out runs/e2_offset0 --common-margin 4
python -m npu_train train --data data/team10 --out runs/e2_offset2 --common-margin 4 --offset-frames 2
python -m npu_train train --data data/team10 --out runs/e2_offset4 --common-margin 4 --offset-frames 4
```

학습 결과는 실행별 `config.json`, `history.json`, val MAE가 가장 낮은 epoch의 `best.pt`에 남긴다. 아래에서 `e0`는 선정된 실행명으로 바꾼다.

```bash
python -m npu_train evaluate --data data/team10 --checkpoint runs/e0/best.pt --out runs/e0-test
python -m npu_train export --data data/team10 --checkpoint runs/e0/best.pt --out artifacts/e0
```

## 3. 포팅 담당자에게 전달

- `best.pt`, 고정 설정, 데이터 보고서, test MAE/RMSE와 프레임별 예측 CSV.
- `speed.onnx`와 `model_contract.json`. 내보내기 명령은 ONNX Checker와 실제 val 이미지 최대 32장으로 PyTorch/ONNX Runtime 출력 차이를 검사한다.
- AIG Enlight 변환에는 훈련 split의 직선/좌우 커브/속도 구간을 대표하는 별도의 calibration 표본을 고른다. NPU 입력의 RGB 순서와 정규화가 일치하는지, 새 `network.h`의 출력 양자화 파라미터를 적용했는지 확인한다.
- 주행 비교는 기존 튜닝 모델과 새 모델을 동일한 차량, 경로, 시작 위치, 속도 로직, 조향 보정으로 반복한다. 급커브 이탈·충돌, 완주 여부와 시간, 평균 속도를 기록한다. 주행 제어 변경을 같이 비교할 때는 별도 실행으로 기록한다.
