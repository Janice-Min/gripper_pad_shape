# Proximal + distal pad 반복 최적화

기존 Janice-Min/gripper_pad_shape 저장소에 추가하는 확장 코드. 기존 파일은 덮어쓰지 않는다. `dual_pad.py`를 `generate_pads.py`, `optimize_embeddings.py`, `config.json`이 있는 저장소 루트에 복사한다. 기존 Shap-E 환경과 `requirements_base.txt`의 패키지를 사용하고 `trimesh`를 추가 설치한다.

## PowerShell 실행

```powershell
cd C:\Users\User\Desktop\BEAR_lab\gripper_pad_shape
python -m pip install trimesh
```

기존 가상환경을 활성화한 뒤 실행한다. Shap-E 위치가 config.json과 다르면 `--shap-e-dir`로 실제 폴더를 지정한다. 기존 런타임의 `--allow-modified-mc` 옵션도 전달할 수 있다.

### 1. 모델·물체·평가 프로토콜 먼저 확인 (Shap-E 생성 없이)

```powershell
python dual_pad.py check --out runs_dual_check --limit-objects 5
python dual_pad.py view --out runs_dual_check --baseline --object object_0000
```

check는 평평한 3.5 mm 기준 pad 4개를 부착하여 초기 중첩, 파지 여부, 실제 상승량을 출력한다. 대상 파일명은 실제 파일에 맞게 지정한다. 초기 중첩 시 정지 화면만 보여준다. 물체가 너무 멀거나 가까우면 `--x`를 변경한 별도 출력 폴더로 확인한다.

### 2. 소규모 전체 파이프라인 확인

```powershell
python dual_pad.py run --out runs_dual_smoke --rounds 2 --count 2 --elites 1 --limit-objects 5 --device cuda
```

점수가 모두 0이면 임베딩 학습을 중단한다. 5개 물체에 대한 테스트가 성공한다고 전체 500개에 대한 성공이 보장되는 것은 아니다. smoke와 full의 결과 폴더를 분리한다.

### 3. 전체 실험

```powershell
python dual_pad.py run --objects random_objects --out runs_dual --rounds 5 --count 100 --elites 12 --device cuda
```

동일 명령으로 재실행하면 완결된 세대, 원본 생성 후보, SQLite에 저장된 개별 물체 평가를 재사용한다. `--rounds`를 늘려 계속할 수 있다. 설정, 코드, 물체 목록, 원본 XML 변경 시 새 출력 폴더를 사용한다. 기존 임베딩 파일만 있고 동반 JSON이 없는 중단 상태는 해당 불완전 은행을 확인 후 삭제하고 다시 실행해야 한다. 한 출력 폴더에 동시에 여러 프로세스를 실행하지 않는다.

### 4. 원하는 물체와 pad 보기

```powershell
python dual_pad.py view --out runs_dual --best --object object_0042
python dual_pad.py view --out runs_dual --distal runs_dual/distal/round_000/pad_0007 --proximal runs_dual/proximal/round_001/pad_0012 --object object_0042
```

OBJ 이름은 experiment.json에 포함된 실제 이름으로 지정한다. `.obj` 확장자도 가능하다. 개별 pad 입력은 surface.npz, metadata.json, pad_upper.stl, pad_lower.stl이 있는 생성 후보 폴더다. Viewer는 기존 평가 코드를 같은 조건으로 실행하고 마지막 상태를 창을 닫을 때까지 보여준다. 초기 중첩은 점수 0이며 정지 화면만 나타난다.

## 설계 및 평가

- XML의 capsule 중심선 길이를 읽어 proximal 60.647 mm, distal 40.770 mm에서 각각 5 mm씩 여유를 둔다. 기존 pad 너비 14 mm, 두께 1.5–5.5 mm 설정을 유지한다. 상하 손가락은 동일 pad 형상을 미러링한다. 실제 출력 geometry는 Shap-E mesh의 투영 높이장을 capsule 표면에 재구성한 것이다.
- 독립된 두 집단을 생성한다. 각 세대에서 proximal을 고정하고 distal 후보를 평가, 가장 좋은 distal 또는 기존 incumbent를 유지한다. 그 상태에서 proximal 후보를 평가한다. 각 집단 상위 12개를 원본 optimize_embeddings.py에 전달한다. 두 조건 은행은 별개이며 다음 세대에서 각 은행을 순환하여 sampling한다. 원래 모델 가중치는 학습하지 않는다.
- 물체별 점수는 0 또는 1. 기존 평가 모듈의 양쪽 손가락 접촉력(0.1 N 이상), 마지막 측정 구간 접촉 비율(90%), 최대 이동 8 mm, 최대 회전 30도 기준을 유지한다. 추가로 drop_time 없음과 실제 물체 상승량 40 mm 이상을 요구한다. 외란은 제거한다. 기본 tendon control 20, ramp 0.6 s, close 1 s, lift 0.5 s, hold 2 s, lift 50 mm는 config 또는 명령 옵션으로 결정된다. score 합계 최대 500. 초기 중첩은 0점, 시뮬레이션 경고도 0점. 컴파일 오류는 숨기지 않고 중단한다. 특정 pad 직접 접촉은 필수 조건이 아니다. 동점은 후보 ID 오름차순이며 incumbent 동점에서는 기존 설계를 유지한다.
- 기준 질량 0.05 kg 고정, 원래 OBJ의 m 단위 유지, 각 축 10–100 mm 검사, bounding box 중심 정렬, 원본 자세(회전 없음), 기본 x=-0.075 m, y=0, z=0.16 m. 후보마다 동일한 초기 조건을 적용한다. 다양한 물체가 동일 위치에서 접근 가능한지는 check로 검토해야 한다. 물체 위치 및 질량이 실물과 일치하는 것은 아니다. support는 물체와만 충돌한다.
- pad는 rigid convex cell + compliant contact 근사다. solref="0.015 1", solimp="0.85 0.95 0.002 0.5 2", friction="1.2 0.005 0.0001", priority=1. 실제 탄성체 변형이나 Young's modulus를 재현한 모델이 아니다. 모든 후보의 동일 조건 비교용이며 실물 재질 실험으로 보정해야 한다. pad는 여러 convex cell로 구성되어 골을 일부 보존한다. 물체 collision은 단일 convex hull, visual은 원본 OBJ를 사용한다. 오목한 물체는 collision에서 실제와 다를 수 있다.
- 모든 500개가 최적화에 쓰이므로 결과는 학습 물체에 대한 점수다. 일반화 성능은 별도 미사용 물체로 검증해야 한다. 교대 최적화는 전수 조합 최적해를 보장하지 않는다.

## 옵션

| 옵션 | 기본값 | 내용 |
|---|---|---|
| --objects | random_objects | OBJ 폴더 |
| --out | runs_dual | 결과 폴더 |
| --rounds | 5 | 세대 수 |
| --count | 100 | 링크별 새 후보 수 |
| --elites | 12 | 링크별 임베딩 학습 대상 수 |
| --limit-objects | 미지정 | 테스트용 앞 N개 OBJ만 사용; 미지정이면 정확히 500개 요구 |
| --mass | 0.05 | 물체 질량 kg |
| --x | -0.075 | 물체 중심 x, m |
| --hold | 2 | 유지 시간 s |
| --contact-time | 0.015 | pad contact solref 시간 상수 s |
| --friction | 1.2 | pad sliding friction |
| --device | auto | Shap-E device |
| --shap-e-dir | config 기반 | Shap-E 소스 폴더 |

## 출력 구조

```text
runs_dual/
  experiment.json              # 고정 실험 설정, OBJ 목록, 해시
  distal_config.json
  proximal_config.json
  objects_cache/               # 원본 OBJ 복사(중심 정렬), convex hull
  trials.sqlite                # 개별 pair × object 평가 재개용
  distal/
    flat_reference/
    round_000/
      pad_0000/                # STL, surface.npz, latent.pt, condition.pt
      ...
      evaluation/
        ranking.csv            # 후보당 총점, 고정 상대 pad, 성공률
        pad_0000_trials.csv    # 물체별 결과 및 0/1 점수
        incumbent_trials.csv
        elites.json
      next_embeddings.pt
      next_embeddings.json
  proximal/                    # 동일 구조, 별도 임베딩
  round_000/best_pair.json
  history.csv                  # 세대별 유지된 최선 조합
  best_pair.json               # 최종 조합 경로와 점수
```

각 세대 기본 100,000 trial(기준 조합 추가 평가 제외). 순차 CPU 시뮬레이션이므로 전체 실행 전 작은 테스트로 성능 및 소요 시간을 측정한다. GPU는 Shap-E 생성/학습용이다. `runs_dual*/`, `random_objects/`는 기존 .gitignore에 별도로 추가할 것을 권장한다.

## 검증 범위

GitHub의 기존 코드 인터페이스를 확인하여 작성했다. Python 문법 검사만 실제 수행했으며, MuJoCo와 Shap-E 실환경, 사용자의 500개 OBJ 파일에서는 실행하지 못했다. 기존 코드에서 사용한 MuJoCo 버전과 Shap-E 수정 여부에 따라 smoke test가 필요하다. 원본 모델과 GitHub 파일은 변경하지 않았다.
