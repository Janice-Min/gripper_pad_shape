gripper pad 생성 중단 복구
==========================

원인
- proximal/round_002/pad_0043에서 설정된 횟수만큼 생성했지만 유효하고
  중복되지 않은 표면을 얻지 못해 중단되었습니다.
- 64/64는 Shap-E의 diffusion sampling 단계 완료를 뜻합니다.
  그 뒤의 pad 유효성/중복 검사는 별개입니다.
- 정확한 거절 사유는 기존 rejected.jsonl을 확인해야 합니다.

적용
1. 이 압축파일의 dual_pad.py와 generate_pads.py를 기존 프로젝트의 같은
   이름 파일에 덮어씁니다. 두 파일을 함께 교체합니다.
2. 기존 runs_dual_filtered_100 폴더와 설정 JSON, 이전 next_embeddings.pt를
   그대로 둡니다.
3. 원래 사용한 python dual_pad.py run ... 명령을 그대로 다시 실행합니다.
   run의 기본 신규 시도 횟수는 미완성 후보당 64회입니다.
   필요하면 기존 명령 끝에 --max-attempts 64를 붙일 수 있습니다.
   원래 사용한 나머지 옵션은 유지합니다. --rounds는 총 목표 라운드 수입니다.

변경 내용
- 완료된 pad 파일을 보존하고 생성에서 건너뜁니다.
- 기존 rejected.jsonl의 index/attempt를 읽어 실패한 시도 다음부터 시작합니다.
  로그의 마지막 attempt가 7이면 다음 시도는 8(0부터 센 번호)입니다.
- 앞으로의 시도는 pad_XXXX/attempt_state.json에도 저장합니다.
- 재시도 한도에 다시 도달해도 같은 명령으로 다음 seed부터 이어갈 수 있습니다.
- 실패 사유를 터미널에도 출력하고 실패한 GPU 텐서 참조를 해제합니다.
- 100회 이상 재시도할 때 다음 후보의 초기 seed 구간을 재사용하지 않습니다.
- 확인한 이전 코드와 이번 수정본 사이의 호환성을 추가합니다.
  experiment.json과 fast_execution.json을 수동 수정할 필요가 없습니다.
- 기존의 표면 유효성, 중복 검사, 조건 임베딩, 평가 기준은 유지합니다.
  무효한 후보를 정상 pad로 대체하지 않습니다.

거절 기록 확인 (프로젝트 폴더에서 PowerShell)
Get-Content .\runs_dual_filtered_100\proximal\round_002\rejected.jsonl -Tail 8

검증
- CPU에서 18개 회귀 검사를 통과했습니다.
- 원본 generator가 index 43에서 8회 실패하는 상황을 재현하고, 수정본이
  기존 43개를 바이트 단위로 보존하며 attempt 8부터 재개함을 확인했습니다.
- 같은 명령의 반복 재개, 완료 후보 건너뛰기, 코드/설정/임베딩 불일치 거부,
  중복 거부, 캐시 호환성, Windows 줄바꿈/BOM, 손상된 로그 마지막 줄 복구를
  확인했습니다. 두 Python 파일의 문법 검사도 통과했습니다.
- 테스트에서는 Shap-E 추론, torch 저장, XML 컴파일을 모의 객체로 대체했습니다.
  실제 CUDA 생성 및 MuJoCo 물리 평가는 이 환경에서 실행하지 않았습니다.
  재시도 횟수를 늘려도 특정 조건 임베딩에서 유효 pad 생성을 보장하지 않습니다.

기준 소스
- Janice-Min/gripper_pad_shape의 e39349e11f5f6bec694e1154724bcc7f47e1ec6d
  generate_pads.py 및 dual_pad.py, 이전 제공 dual_pad.py를 확인했습니다.
- 확인되지 않은 다른 코드나 실험 설정 변경은 계속 거부합니다.
