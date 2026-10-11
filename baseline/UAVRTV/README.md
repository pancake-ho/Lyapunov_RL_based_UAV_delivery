# UAVRTV common-scenario baseline — paper SAC v2

기준: `exp/v-sweep`, `32fe96e9bb6f1d28cc75fcb87c0477398a39ca45`.
Dan Wu et al., *UAV-Assisted Real-Time Video Transmission for Vehicles:
A Soft Actor–Critic DRL Approach*, IEEE Internet of Things Journal 11(8), 2024.

이번 코드의 목표는 UAVRTV의 SAC/QoE-energy 구조를 유지하면서 공통 RSU/UAV
시나리오에서 비교하는 것이다. 원 논문의 SUMO mobility, 연속 trajectory,
bandwidth optimization, PSNR/rate ladder, propulsion 모델까지 그대로 재현하는
구현은 아니다. 공통 시나리오에 적용한 부분을 아래에 명시했다.
Proposed와 NDTVS의 소스 및 현재 실행 중인 evaluation은 교체하지 않는다.

## 적용

ZIP 안의 `baseline/UAVRTV/` 파일들을 프로젝트의
`research/Lyapunov_uav/baseline/UAVRTV/`에 덮어쓴다. 아래 명령은 모두
`research/Lyapunov_uav/`에서 실행한다. 기존 run 폴더는 유지한다.

보상/action/SAC 구조가 바뀌었으므로 기존 `shared_sac_seed2026` 모델을 resume하지
않는다. 기본 새 출력은 `baseline/UAVRTV/runs/paper_sac_seed2026/`이다.
새 코드에서 학습한 모델끼리만 replay/optimizer/RNG를 포함해 resume한다.

## 확정한 제어 분리

| 항목 | 담당 |
|---|---|
| UAV hiring | 공통 reachable point/battery feasibility가 있으면 항상 고용. SAC action 아님 |
| UAV hovering point | frame 시작 SAC의 point latent를 현재 feasible point 목록에 대응 |
| UAV video quality | slot마다 SAC의 해당 사용자 quality latent를 공통 4단계에 대응 |
| chunk 수 | `environment/transmission.py`의 별도 평균 채널 전송 규칙 |
| UAV power | 공통 reserved resource에 맞춘 고정 power 규칙 + 공통 battery projection |
| bandwidth | 공통 고정 `WR/JR`, `WU/JU`; 최적화 action 없음 |
| scheduling | frame 시작 `(현재 buffer, user ID)` 순서로 RSU 우선, 다음 residual 사용자를 UAV에 할당 |
| RSU 전송 | 평균 fading=1에서 최소 1 chunk가 들어가는 가장 높은 품질을 찾은 뒤 최대 chunk 요청 |
| 실제 delivery | 공통 actual fading에서 `all_or_nothing`; policy/rule은 실제 fading을 미리 읽지 않음 |

원 논문에는 본 시나리오의 RSU scheduling이 없다. 위 RSU 규칙은 공통 환경에
적용하기 위한 추가 규칙이다. 현재 region 사용자만 해당 RSU/UAV에 scheduling하며,
frame 안에서 association/point/hiring은 고정한다. 공통 mobility에 따라 다음 frame에서
membership을 다시 정한다. Proposed의 DPP 후보 solver 또는 PPO를 호출하지 않는다.
공통 guard는 buffer admissible chunk 상한을 계산하는 데만 사용한다.

SAC action 차원은 `1 + num_users`이다. index 0은 frame point,
index `1+user`는 UAV quality다. frame point latent는 frame 첫 슬롯에만 사용한다.
비활성 차원은 action=0이며 entropy에서 제외한다. Gaussian tanh latent를 이산
point/quality로 대응시키므로 원 논문의 연속 trajectory action과 동일하다고 주장하지 않는다.

## 별도 전송 규칙

선택한 품질 k의 chunk 수:

```
chunks = min(Lmax, buffer-admissible cap,
             floor(mean_capacity_bps * slot_duration_s / chunk_size_bits[k]))
```

`mean_capacity`는 거리와 fading=1로 계산한다. UAV는 고정 reserved power와 현재
배터리 상한을 사용한다. 실제 fading 및 다음 슬롯 상태를 의사결정에 사용하지 않는다.
공통 버퍼 순서는 playback departure 후 delivery arrival이다.

사용자당 nominal UAV power는 `Pmax/Ju`를 공통 이산 power ladder로 **내림**한다.
현재 `Pmax=3W`, `Ju=2`, `levels=7`이면 level=3, 사용자당 1.5W다.
이 power는 전송이 있을 때만 요청한다. chunk 계획에는
`min(nominal_power, battery_power_cap/Ju)`를 보수적으로 사용하고,
실제 transition은 공통 전체 requested power를 정확히 projection한다.
따라서 배터리가 충분하면 고정 power이고, 배터리 제약이 걸리면 executed power가 줄어든다.
서비스 사용자가 적다고 남은 bandwidth/power를 별도로 재배분하지 않는다.

## 보상식과 공통 시나리오 대응

각 region-slot에서 다음을 최대화한다:

```
r = beta * sum_success(PSNR[k] / PSNRmax)
    - delta * sum_success(abs(bitrate[k] - last_successful_bitrate))
    - phi * sum_attempt(D)
    - varsigma * (relocation_J_if_frame_first_slot + hover_J)
    - frame_first_slot * lambda_h * hiring_cost_per_frame * hired

D = slot_duration_s - (requested_batch_bits / actual_capacity_bps
                       + encoding_time_s + decoding_time_s)
requested_batch_bits = requested_chunks * chunk_size_bits[selected_quality]
```

- 논문 Eq.12의 **인쇄된 부호 그대로** 사용한다. positive-part, 절댓값, stall/rebuffer
  치환을 넣지 않는다. 지연된 요청의 D는 음수이며 `-phi*D`가 보상을 증가시킨다.
  reward 상승만으로 stall 개선을 판단하지 않는다. `negative_delay_request_ratio`를 기록한다.
- 논문 VI-A 계수는 beta=1, delta=1e-6 [/bps], phi=10 [/s], varsigma=0.01 [/J].
  scale=1을 사용하며 진단 결과에 따라 계수를 자동 변경하지 않는다.
- 공통 PSNR ladder는 `(34.0, 36.64, 39.11, 41.64)`이다. PSNR/PSNRmax 형태를 유지한다.
  논문 Table III의 수치 자체를 가져와 공통 workload를 바꾸지는 않는다.
- quality는 성공 user-slot당 한 번이다. chunk 수를 품질 gain에 곱하지 않는다.
  bitrate는 `chunk_size_bits / chunk_playback_seconds`이며 첫 성공 수신의 switch는 0이다.
- 실패한 요청도 requested **전체 batch**의 download time을 계산한다. quality/switch는 0이다.
  무요청/unscheduled는 quality/switch/delay=0으로 둔다. 이는 원 논문에서 정의하지 않은
  공통 all-or-nothing/idle 경계에 대한 대응 규칙이다. 모든 사용자는 평가 분모에 포함한다.
- 실제 capacity=0인 요청은 식이 정의되지 않으므로 오류로 중단한다. epsilon/clipping으로
  임의 reward를 만들지 않는다. 정상 mean-rule에서는 mean capacity=0이면 무요청이다.
- 공통 chunk는 미리 인코딩되어 있으므로 기본 `ENCODING_TIME_S=DECODING_TIME_S=0`이다.
  논문이 보고한 codec 시간 수치라는 의미는 아니다. config와 checkpoint에 저장한다.
- 논문 Eq.4/14 energy 항은 propulsion이다. 공통 환경의 이동+hover를 대응시킨다.
  RF 통신 에너지는 **실제 배터리와 `energy_consumed_j`에는 포함**하고 native reward에서 제외한다.
  미고용 시 공통 depot 복귀 이동 에너지도 포함하며 충전 입력 에너지는 소비 penalty가 아니다.
- 고용 비용은 공통 `lambda_h * c_h`를 고용된 **각 frame마다 한 번** 부과한다.
  연속 고용에서도 반복 부과하고 Lyapunov V는 곱하지 않는다.

학습 보상은 `uavrtv_reward_*`, native QoE는 `uavrtv_qoe_*`다.
`paper_qoe_*`는 Proposed/NDTVS와 비교하기 위한 **NDTVS 공통 observer 지표**이며,
UAVRTV reward와 다른 산식이다. 공통 DPP cost 열도 진단값이고 SAC가 이를 학습하지 않는다.

## SAC 학습 구조

`models/sac.py`는 논문의 value-network SAC 구조를 사용한다:

- Gaussian actor, online soft Q 하나, online V, target V.
- Q target: `r + gamma * (1-done) * target_V(next_state)`.
- V target: `Q(state, sampled_action) - alpha * log_pi`.
- actor loss: `alpha*log_pi - Q + stop_gradient(V)`.
- target V만 tau로 soft update; twin-Q/target-Q/auto-temperature 구조를 사용하지 않는다.

`HIDDEN_DIMS=(256,256)`, lr=.001, gamma=.99, tau=.005, alpha=.2 등은 기존 코드의
구체적인 수치 설정을 유지한 것이다. 논문이 해당 수치를 보고했다는 주장은 하지 않는다.
`AUTO_ALPHA=False`로 고정한다. 네트워크별 parameter 수는 `model_size.json`에 저장한다.

## 설정과 실행 순서

설정은 전부 `baseline/UAVRTV/config.py`에서 바꾼다. export/echo는 필요 없다.
공통 환경은 `SOURCE_CONFIG`와 `SOURCE_RUNTIME`의 기존 Proposed run에서 검증해 읽는다.
기본 source는 `proposed/outputs/hppo/hrl_resume_job145847/`이다.
본인 서버의 실제 경로가 다르면 `SOURCE_RUN`을 수정한다. 다른 실험 파일을 임의 대체하지 않는다.
`episode_offset`은 새 baseline 학습에서 0으로 사용하고 evaluation은 별도 held-out ID를 사용한다.
`PYTHON`, `PARTITION`, GPU/CPU/MEMORY/TIME_LIMIT도 기존 서버에 맞춰 확인한다.

먼저 source/모델/보상 정의 확인:

```bash
/data/surt321/anaconda3/envs/lab/bin/python baseline/UAVRTV/main.py inspect
```

서버에서 CPU 통합 검증을 수행할 수 있는 자원 할당 세션에서는:

```bash
/data/surt321/anaconda3/envs/lab/bin/python -m unittest discover -s baseline/UAVRTV/tests -v
```

이 전달 환경에는 PyTorch가 없어 `test_shared.py`의 SAC update/resume/eval 통합 테스트를
실행하지 못했다. 서버에 PyTorch가 있는데도 skipped가 출력되면 정상 검증으로 간주하지 않는다.
서버 smoke를 먼저 수행해야 한다. 실제 장기 작업은 sbatch를 사용한다:

```bash
python baseline/UAVRTV/submit.py --mode preflight
python baseline/UAVRTV/submit.py --mode smoke
```

각 작업이 정상 종료한 뒤 본 학습:

```bash
python baseline/UAVRTV/submit.py --mode train --dry-run
python baseline/UAVRTV/submit.py --mode train
```

preflight는 low/high/random 고정 profile과 독립 trace audit으로 부호/크기를 확인한다.
이 profile은 학습 정책이나 연구 성능이 아니다. train 시작 때 같은 preflight가 있으면 검증 후 재사용한다.
smoke는 **같은 50명/30frame/10slot 물리 설정**, 작은 (64,64) SAC, 2 episode로
실행한다. `runs/paper_sac_seed2026_smoke/`에 저장하며 본 학습 OUT과 구분한다.
smoke도 수렴을 판단하는 실험이 아니다. 명령을 한꺼번에 제출하지 말고 종료 로그를 확인한다.

기본 학습 500 episode, 매 20 episode 고정 validation 5개 scenario,
마지막에도 validation을 수행한다. best.pt는 mean native UAVRTV reward로 선택한다.
논문의 signed delay 때문에 **best native reward와 lowest stall 모델은 다를 수 있다**.
실제 stall/quality/coverage를 함께 확인한다.

## 출력과 resume

본 학습 출력 `config.OUT`:

- `latest.pt`: 완료 episode의 actor/Q/V/target V, optimizer, replay, RNG, 회차.
- `best.pt`: 고정 validation에서 mean native reward 최대 모델.
- `training.csv`, `validation.csv`, `status.json`, `resolved_config.json`, `runtime.json`.
- `model_size.json`: actor와 Q/V/target V의 parameter 수 분리.
- `episodes/`, `validation/`: per-user, summary, reward components, 선택적 full trace.
- `preflight/report.json`: 각 항의 signed mean, absolute magnitude, 음수 비율.
- `plots/learning.png`, `plots/learning.pdf`: 정상 학습 종료 후 생성.

Slurm 로그: `baseline/UAVRTV/slurm_logs/uavrtv-paper-sac-<mode>-<jobid>.out/.err`.
제출 시 config 사본을 저장하므로 대기 중 config 수정이 이미 제출한 작업을 바꾸지 않는다.
PAUSED(exit 75)는 같은 설정/OUT으로 train 재제출한다. 강제 취소는 마지막 완료 episode에서
replay/RNG를 포함해 복구한다. 진행 중인 episode의 일부 update는 commit하지 않는다.
중단된 validation은 재수행한다. 같은 OUT에 train을 중복 제출하지 않는다.

추가 학습은 `TRAIN_EPISODES`만 총 목표로 늘리고 같은 명령을 제출한다.
보상/학습 구조/공통 physics/source/validation을 바꾸면 새 OUT을 사용한다.
기존 shared SAC v1 checkpoint는 새 형식 검사에서 거부된다.

그림을 따로 갱신할 때:

```bash
/data/surt321/anaconda3/envs/lab/bin/python baseline/UAVRTV/main.py plot
```

## 고정 모델 evaluation

학습 및 validation 종료 후:

```bash
python baseline/UAVRTV/submit.py --mode eval
```

새 `best.pt`를 `EVAL_OUT/inputs/`에 freeze한 뒤 공통 SNR offsets
`(-10,-5,0,5,10)` × seed `(2026,2027,2028)` × 30 held-out episode를 실행한다.
이 offset은 공통 noise PSD를 바꾸는 relative link-SNR shift이며 모든 링크가
절대 SNR 25/30/35/40/45dB라는 의미는 아니다. 실제 평균 fading은 동일 seed로 유지한다.
정책을 업데이트하지 않고 checkpoint의 learning/reward/codec 설정을 복구한다.
각 SNR/seed 첫 episode는 full audit하고 이어서 누락된 scenario만 resume한다.

출력 `config.EVAL_OUT` (`runs/evaluation/paper_sac/`):
`state.json`, `episodes.csv`, `means.csv`, `verification.json`, episode별 per-user/summary/audit.
SNR별 mean은 같은 모델의 scenario 평균이며 independent training seed uncertainty는 아니다.
quality는 received chunk PSNR 평균/PSNRmax이고 무수신 episode는 defined=False로 기록해
quality 평균에서 제외한다. service coverage와 실제 stall의 분모는 모든 사용자를 포함한다.

현재 UAVRTV는 독립 evaluator이다. 기존 Proposed/NDTVS benchmark의 MODELS에는
자동 추가하지 않는다. 세 방법 결과를 합칠 때 held-out seed/episode ID/fingerprint가
일치하는지 확인해야 한다. SNR별 새 evaluation 그림 생성/기존 benchmark 등록은 이 패키지 범위에 없다.

## 기능별 파일

| 폴더/파일 | 기능 |
|---|---|
| `config.py` | 공통 source, 보상, 학습, 평가, 서버 제출 설정 |
| `common/` | source/config/checkpoint/RNG digest, pairing 관측, reporting |
| `environment/shared.py` | 공통 물리 환경 adapter, frame scheduling, SAC point/quality mapping |
| `environment/transmission.py` | 외부 chunk/fixed-power/mean-channel rules |
| `models/sac.py` | paper value-network SAC와 replay |
| `rewards/paper.py` | literal signed Eq.12와 항별 native reward |
| `training/` | rollout, 학습, validation, pause/resume |
| `evaluation/` | preflight, 독립 audit, frozen SNR sweep |
| `plot/` | 학습 reward/validation/stall/quality/coverage/자원/항별 그림 |
| `tests/test_native.py` | PyTorch 없이 물리/보상/CSI/pairing 테스트 |
| `tests/test_shared.py` | PyTorch SAC target/mask/resume/eval/CLI 통합 검증 |
| `submit.py`, `job.sbatch`, `main.py` | config 기반 제출 및 실행 진입점 |

실제로 수행한 검증과 미실행 범위는 `VALIDATION.json`에 기록했다.
50명·300슬롯의 고정 profile audit 통과는 구현 검증이며 학습 수렴/우수성 증거가 아니다.
