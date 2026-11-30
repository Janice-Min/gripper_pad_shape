# Gripper Pad Shape Optimization

Shap-E와 MuJoCo를 이용한 tendon-driven two-finger gripper의 접촉 패드 형상 최적화 연구.
기존 그리퍼의 링크, 관절 및 텐던 구조를 유지하면서 다양한 물체를 안정적으로 파지할 수 있는 패드 형상을 탐색한다.

## 1. 실험 구성

| 구분 | Dual pad | Single pad |
|---|---|---|
| 부착 위치 | Proximal + distal link (총 4개) | Distal link (총 2개) |
| 평가 물체 | Shap-E로 생성한 OBJ 500개 | 기본 형상 train 8개 / validation 5개 |
| 평가 기준 | 파지 성공 물체 수 (물체당 0 또는 1점) | 들어 올리기 및 외란 유지 점수 (trial당 최대 15점) |
| 실행 코드 | `dual_pad.py` | `run_optimization.py` |
| 기본 결과 폴더 | `runs_dual/` | `runs/` |

공통 최적화 흐름:

```text
Shap-E 형상 생성 → 패드 형상 후처리 및 부착 → MuJoCo 파지 평가
      ↑                                          ↓
      └──── 조건 임베딩 최적화 ← 상위 후보 선택 ────┘
```

Shap-E 모델 가중치는 고정하고 우수 후보의 원본 latent를 이용해 조건 임베딩만 갱신한다.

## 2. 설치 및 실행 환경

저장소 루트에서 실행한다. 아래는 Windows PowerShell 기준이다.

```powershell
git clone https://github.com/Janice-Min/gripper_pad_shape.git
cd gripper_pad_shape
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements_shap_e.txt
python -m pip install trimesh
```

- Shap-E 소스를 별도로 준비한다. `config.json`의 `shap_e_dir`를 실제 `shap_e/` 패키지를 포함하는 폴더로 지정하거나, 생성·학습 실행 시 `--shap-e-dir` 옵션을 사용한다.
- `generate_random_objects.py`는 Shap-E를 직접 import하므로 동일한 Shap-E 소스의 루트가 Python 경로에 포함되어 있어야 한다. PowerShell에서 `$env:PYTHONPATH = "C:\path\to\shap-e"`와 같이 실제 경로를 지정할 수 있다.
- CUDA 사용 시 GPU와 호환되는 PyTorch를 설치한다. GPU는 Shap-E 생성 및 임베딩 학습에 사용되며 MuJoCo 평가는 CPU에서 수행된다.
- MuJoCo만 사용할 경우 `requirements_base.txt`를 설치하면 된다(dual pad의 OBJ 처리에는 `trimesh`도 필요).

## 3. Dual pad 최적화 (proximal + distal)

### 3.1 실행 순서

**① Random object 생성** (이미 500개를 생성했다면 생략)

```powershell
python generate_random_objects.py --num 500 --min-mm 10 --max-mm 100 --out random_objects
```

각 축의 크기가 10–100 mm인 OBJ 물체를 생성한다. 기본 `--mode uniform`은 원본 비율을 유지하며 `nonuniform`은 축별 크기를 독립적으로 조절한다. 결과는 m 단위로 저장된다. 전체 실험에는 정확히 500개의 OBJ가 필요하다.

**② 기준 패드 및 물체 위치 확인**

```powershell
python dual_pad.py check --objects random_objects --out runs_dual_check --limit-objects 5
python dual_pad.py view --out runs_dual_check --baseline --object object_0000
```

평면 패드로 초기 중첩, 파지 및 물체 상승량을 확인한다. 필요하면 `--x`를 조절하여 별도 결과 폴더에서 다시 확인한다.

**③ 소규모 테스트**

```powershell
python dual_pad.py run --objects random_objects --out runs_dual_smoke --rounds 2 --count 2 --elites 1 --limit-objects 5 --device cuda
```

링크별 2개 후보, 물체 5개로 생성·평가·임베딩 학습 과정을 확인한다.

**④ 전체 최적화**

```powershell
python dual_pad.py run --objects random_objects --out runs_dual --rounds 5 --count 100 --elites 12 --device cuda
```

- 매 round에서 distal 및 proximal 패드를 각각 100개 생성한다.
- Proximal을 고정하여 distal 후보를 평가하고, 가장 좋은 distal(또는 기존 우수 패드)을 고정하여 proximal 후보를 평가한다.
- 각 링크의 상위 12개 후보로 별도의 조건 임베딩을 학습한 후 다음 round에서 사용한다.
- 물체를 실제로 들어 올리고 안정적으로 유지하면 1점, 실패하면 0점이다. 최대 500점이며, 이 실험에는 외란을 적용하지 않는다.
- 동일한 설정 및 출력 폴더로 재실행하면 저장된 결과를 재사용한다. 설정이나 물체를 변경할 때는 새 `--out` 폴더를 사용한다.

**⑤ MuJoCo에서 최적 패드 또는 지정한 패드 조합 확인**

```powershell
python dual_pad.py view --out runs_dual --best --object object_0042
python dual_pad.py view --out runs_dual --distal runs_dual/distal/round_000/pad_0007 --proximal runs_dual/proximal/round_001/pad_0012 --object object_0042
```

`--best`는 `best_pair.json`이 생성된 후 사용할 수 있다. 후보 경로와 물체 이름은 실제 결과에 맞게 지정한다.

### 3.2 주요 실행 옵션

| 옵션 | 기본값 | 의미 |
|---|---|---|
| `--objects` | `random_objects` | 평가용 OBJ 폴더 |
| `--out` | `runs_dual` | 결과 저장 폴더 |
| `--rounds` | 5 | 최적화 반복 횟수 |
| `--count` | 100 | 링크별 round당 후보 수 |
| `--elites` | 12 | 링크별 임베딩 학습 대상 수 |
| `--limit-objects` | 미지정 | 테스트용 물체 수 제한 |
| `--device` | `auto` | Shap-E 실행 장치 (`cuda`, `cpu`, `auto`) |
| `--mass` | 0.05 | 물체 질량 (kg) |
| `--x` | -0.075 | 물체 초기 x 위치 (m) |
| `--hold` | 2.0 | 파지 유지 시간 (s) |
| `--contact-time` | 0.015 | 패드 접촉 시간 상수 (s) |
| `--friction` | 1.2 | 패드 미끄럼 마찰계수 |

## 4. Single pad 최적화 (distal only)

### 4.1 실행 순서

**① 그리퍼 및 기준 모델 확인**

```powershell
python inspect_gripper.py
python make_baselines.py
python calibrate_positions.py
```

`calibrate_positions.py`는 물체 초기 위치를 탐색한다. 실제 설정 파일에 반영하려면 `--write`를 추가한다(기존 결과와 설정이 달라지면 새 출력 폴더 사용).

**② 후보 생성 → 평가 → 상위 후보 선택 → 임베딩 최적화**

```powershell
python generate_pads.py --round 0 --count 100 --device cuda
python evaluate_pads.py --round-dir runs/round_000 --suite train --repeats 3 --out runs/round_000/eval_train
python select_elites.py --summary runs/round_000/eval_train/summary.csv --out runs/round_000/elites.json
python optimize_embeddings.py --elites runs/round_000/elites.json --out runs/round_000/next_embeddings.pt --device cuda
python generate_pads.py --round 1 --count 100 --embedding runs/round_000/next_embeddings.pt --device cuda
```

또는 위 과정을 처음부터 자동으로 반복한다(수동 실험과 별개로 시작하거나 동일한 호환 설정을 사용).

```powershell
python run_optimization.py --rounds 5 --count 100 --repeats 3 --device cuda
```

기본 설정에서는 들어 올리기 후 유지 5점, 5방향 외란을 견딜 때 각각 2점으로 최대 15점이다. train 평가의 평균 점수를 우선하여 상위 12개를 선택한다. `config_light.json`은 더 가벼운 물체 및 외란 조건을 제공한다.

**③ 최종 후보 검증 및 시각화**

```powershell
python evaluate_pads.py --candidate runs/round_004/pad_0000 --suite validation --repeats 3 --out runs/validation
python view_candidate.py --candidate runs/round_004/pad_0000 --suite validation --case 0 --slow 4
python preview_pads.py --elites runs/round_004/elites.json --out runs/round_004/elites.png
python preview_mount.py --candidate runs/round_004/pad_0000 --out runs/round_004/mount.png
```

위 `pad_0000`은 예시이다. 실제 최종 후보는 train 결과(`ranking.csv` 또는 `elites.json`)를 확인해 선택하고 validation은 최적화에 사용하지 않는다.

## 5. 코드 및 설정 파일 설명

### 실행 스크립트

| 파일 | 역할 |
|---|---|
| `generate_random_objects.py` | Shap-E 평가용 랜덤 물체 생성 및 크기 조절 |
| `dual_pad.py` | Dual pad 기준 검사, 교대 최적화, 평가, MuJoCo 재생 |
| `run_optimization.py` | Single pad 전체 최적화 반복 자동 실행 |
| `generate_pads.py` | Shap-E 패드 생성 및 부착 가능 형상으로 변환 |
| `evaluate_pads.py` | Single pad의 여러 물체 파지 및 외란 평가 |
| `select_elites.py` | 평가 점수 정렬 및 상위 후보 선택 |
| `optimize_embeddings.py` | 우수 latent를 이용한 조건 임베딩 학습 |
| `inspect_gripper.py` | 원본 그리퍼 및 distal pad 치수 확인 |
| `make_baselines.py` | 원본 그리퍼와 평면 패드 대조군 생성 |
| `calibrate_positions.py` | Single pad 평가 물체 초기 위치 탐색 |
| `build_gripper.py` | 후보 데이터로 패드 부착 XML 재생성 |
| `preview_pads.py` | 패드 STL 형상 및 두께 지도 시각화 |
| `preview_mount.py` | 그리퍼 패드 부착 위치 단면 시각화 |
| `view_candidate.py` | Single pad 파지 시험 MuJoCo 재생 |

### 공통 모듈 및 설정

| 파일 / 폴더 | 역할 |
|---|---|
| `padopt/__init__.py` | 공통 모듈 패키지 초기화 |
| `padopt/common.py` | 설정, 경로, JSON, 후보 및 실험 서명 관리 |
| `padopt/geometry.py` | 생성 mesh 후처리, 패드 표면 및 STL 생성 |
| `padopt/xml_model.py` | 그리퍼 패드 부착 및 평가용 MuJoCo 모델 구성 |
| `padopt/evaluation.py` | 파지 시뮬레이션, 접촉 및 안정성 지표 계산 |
| `padopt/shap_e_runtime.py` | Shap-E 모델 로딩, 장치 및 텐서 관리 |
| `assets/design0009.xml` | 기존 tendon-driven 그리퍼 모델 |
| `config.json` | 패드 치수, 생성, 임베딩 및 평가 설정 |
| `config_light.json` | Single pad 경량 평가 조건 (100 g, 0.5 N 외란) |
| `requirements_base.txt` / `requirements_shap_e.txt` | 의존 패키지 목록 |
| `tests/test_pipeline.py` | 형상, XML, 평가 파이프라인 단위 테스트 |
| `.gitignore` | Git 추적 제외 규칙 |

## 6. 결과 폴더 및 파일

### Dual pad 결과: `runs_dual/`

| 경로 | 결과 의미 |
|---|---|
| `random_objects/` (저장소 루트) | 평가 대상 OBJ 및 `metadata.csv` (형상 종류, 크기, seed 등) |
| `runs_dual/experiment.json` | 전체 실험 설정, 물체 목록 및 코드·XML 해시 |
| `runs_dual/distal_config.json`, `proximal_config.json` | 각 링크에 맞춘 독립 설정 |
| `runs_dual/objects_cache/` | 중심 정렬된 OBJ, 충돌용 convex hull 및 메타데이터 |
| `runs_dual/distal/flat_reference/`, `proximal/flat_reference/` | 초기 평면 패드 |
| `runs_dual/distal/round_XXX/`, `proximal/round_XXX/` | 각 링크의 round별 생성 후보 및 학습 결과 |
| `.../round_XXX/evaluation/ranking.csv` | 각 후보의 총점, 성공률, 상대 링크 패드 정보 |
| `.../round_XXX/evaluation/pad_XXXX_trials.csv` | 후보별 개별 물체의 파지 성공 여부 및 상세 지표 |
| `.../round_XXX/evaluation/incumbent_trials.csv` | 기존 우수 조합의 물체별 평가 결과 |
| `.../round_XXX/evaluation/elites.json` | 다음 학습에 사용할 상위 후보 목록 |
| `runs_dual/round_XXX/best_pair.json` | 해당 round에서 유지된 최선의 패드 조합 |
| `runs_dual/history.csv` | round별 최선 조합 및 점수 변화 |
| `runs_dual/best_pair.json` | 최종 유지된 패드 조합 및 점수 |
| `runs_dual/trials.sqlite` | 패드 조합 × 물체 평가 캐시 (재실행용) |
| `runs_dual_check/`, `runs_dual_smoke/` | 기준 검사 및 소규모 테스트 결과 |

### Single pad 결과: `runs/`

| 경로 | 결과 의미 |
|---|---|
| `runs/baselines/` | 원본 그리퍼 및 평면 패드 대조군 |
| `runs/round_XXX/` | round별 패드 생성 및 최적화 결과 |
| `.../eval_train/summary.csv` | 후보별 평균 점수, 성공률 등 요약 |
| `.../eval_train/trials.csv` | 물체 및 초기 자세별 상세 결과 |
| `.../eval_train/evaluation.json`, `records/` | 평가 설정 및 후보별 재실행 캐시 |
| `.../ranking.csv`, `elites.json` | 전체 후보 순위 및 상위 후보 목록 |
| `runs/validation/` | 별도 validation 물체 평가 결과 (위 실행 예시 기준) |

### 공통 round 및 후보 파일

| 파일 | 결과 의미 |
|---|---|
| `run.json`, `generation_summary.json` | 생성 설정 및 완료 후보 수 |
| `rejected.jsonl` | 형상 생성 중 탈락 기록 (발생 시) |
| `pad_XXXX/raw_shap_e.stl` | Shap-E 원본 mesh (저장 설정이 켜진 경우) |
| `pad_XXXX/pad_upper.stl`, `pad_lower.stl` | 후처리한 실제 부착용 패드 형상 (m 단위) |
| `pad_XXXX/surface.npz` | 패드 표면 격자와 두께 데이터 |
| `pad_XXXX/latent.pt`, `condition.pt` | 원본 형상 latent 및 생성 조건 임베딩 |
| `pad_XXXX/metadata.json` | 후보의 생성 및 형상 정보 (생성 완료 표시) |
| `pad_XXXX/gripper_with_pad.xml` | 생성 단계의 패드 부착 모델 (dual의 최종 조합은 `dual_pad.py view`에서 구성) |
| `next_embeddings.pt`, `next_embeddings.json` | 다음 round 생성 조건 및 임베딩 학습 기록 |
| `model_cache/`, `shap_e_model_cache/` | 모델 다운로드 캐시 (실행 환경에 따라 생성) |

`round_000`은 최초 생성 집단, `round_001`부터는 이전 round의 학습된 조건 임베딩으로 생성한 집단이다.

## 7. 실험 참고 사항

- Dual pad는 교대 최적화이므로 모든 distal–proximal 조합의 전역 최적해를 보장하지 않는다.
- Dual pad의 말랑한 재질은 compliant contact로 근사하며 실제 탄성체의 변형을 계산하지 않는다. OBJ 충돌은 convex hull로 근사한다.
- Dual pad의 500개 물체는 최적화에 사용되므로 일반화 성능은 별도의 미사용 물체로 검증해야 한다.
- 대용량 생성 결과를 Git에 올리지 않으려면 기존 `.gitignore`에 `/runs_dual*/`를 추가한다. 이미 추적 중인 파일은 별도 추적 해제가 필요하다.
- 실행 옵션은 `python dual_pad.py run -h`, `python generate_pads.py -h`와 같이 확인할 수 있다.
- 공통 모듈 테스트: `python -m unittest discover -s tests -v`

## 8. 상세 문서 및 참고 자료

- [README_ko.md](README_ko.md): Single pad 상세 실행 방법 및 평가 기준
- [README_dual_ko.md](README_dual_ko.md): Dual pad 상세 실행 방법 및 평가 기준
- [EXPERIMENT_GUIDE_ko.md](EXPERIMENT_GUIDE_ko.md): 실험 설계 및 방법
- [REFERENCE_MAP_ko.md](REFERENCE_MAP_ko.md): 기존 참고 코드와의 대응
- [VERIFICATION.md](VERIFICATION.md): 검증 범위 및 제한 사항
- [Shap-E](https://github.com/openai/shap-e) · [MuJoCo](https://mujoco.readthedocs.io/)
