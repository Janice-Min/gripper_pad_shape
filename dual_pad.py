# =============================================================================
# dual_pad.py 실행 안내
# =============================================================================
# 목적
#   proximal(근위 링크)과 distal(원위 링크)의 패드 형상을 각각 생성하고,
#   다른 링크의 패드를 고정한 상태에서 순서대로 평가·선택한다.
#   각 후보는 위·아래 손가락에 대칭으로 부착하는 한 종류의 패드 형상이다.
#   이 파일을 generate_pads.py, optimize_embeddings.py, config.json,
#   padopt/가 있는 프로젝트 폴더에 두고 가상환경을 활성화한 뒤 실행한다.
#   아래 명령은 PowerShell에 한 줄로 입력하면 된다. 경로에 공백이 있으면
#   --objects "C:\경로 이름\random_objects"처럼 해당 경로를 따옴표로 감싼다.
#
# [1] 자주 사용하는 실행 명령
#
# 전체 최적화: 5라운드, 매 라운드 링크별 후보 100개, 링크별 상위 12개 선택.
#   python dual_pad.py run --objects random_objects --out runs_dual_documented --rounds 5 --count 100 --elites 12 --device cuda --skip-invalid-objects
#   두 링크에서 합계 200개/라운드, 5라운드에서 총 1,000개 후보를 생성한다.
#   --count 100은 평가 물체 수가 아니다. 물체 수는 --objects와
#   --limit-objects, 메시 유효성 검사 결과로 정해진다.
#
# 소규모 실행: 파일명 순서상 첫 물체 3개, 1라운드, 링크별 후보 4개.
#   python dual_pad.py run --objects random_objects --out runs_dual_smoke --rounds 1 --count 4 --elites 2 --limit-objects 3 --device cuda --skip-invalid-objects
#
# 파지 동작 점검: 평면 기준 패드로 첫 물체 3개의 시뮬레이션만 실행.
#   python dual_pad.py check --objects random_objects --out runs_dual_check --limit-objects 3 --skip-invalid-objects
#   check는 후보 생성·임베딩 학습 없이 상태, 점수, 들어 올린 높이를 출력한다.
#   GUI는 열지 않는다. 아래 view --baseline으로 동작을 화면에서 확인한다.
#
# 기준 패드 시각화: check 또는 run으로 해당 출력 폴더를 준비한 뒤 실행.
#   python dual_pad.py view --out runs_dual_check --object object_0001 --baseline
#
# 최종 선택 패드 시각화: 모든 라운드가 끝나 best_pair.json이 생성된 뒤 실행.
#   python dual_pad.py view --out runs_dual_documented --object object_0001 --best
#   시각화할 물체는 해당 실험에 포함된 물체여야 한다.
#
# 도움말: python dual_pad.py --help
#         python dual_pad.py run --help
#         python dual_pad.py view --help
#
# [2] run / check 공통 옵션: 괄호 안은 기본값
#
# --config PATH (config.json)
#   그리퍼 XML, Shap-E 경로, 생성·학습·평가 설정을 읽을 JSON 파일.
#   run/check는 이 설정을 바탕으로 링크별 설정 파일을 --out에 저장한다.
# --objects DIR (random_objects)
#   평가할 원본 OBJ 폴더. 이 폴더 바로 아래의 *.obj만 파일명 순서로 읽는다.
#   --limit-objects를 생략하면 원본 파일이 정확히 500개 있어야 한다.
#   좌표 단위는 m이며, 각 축의 전체 폭은 10~100 mm여야 한다.
# --out DIR (runs_dual)
#   이번 실험의 설정, 물체 캐시, 패드, 평가 결과, 임베딩을 저장할 최상위 폴더.
# --rounds N (5)
#   최적화 라운드 수. 1 이상의 정수.
# --count N (100)
#   매 라운드 각 링크에서 생성할 패드 후보 수. 두 링크 합계는 2*N개.
# --elites N (12)
#   각 링크의 평가 순위에서 임베딩 학습에 사용할 상위 후보 수.
#   1 <= elites <= count 조건을 만족해야 한다.
# --limit-objects N (미지정)
#   파일명 순서상 첫 N개 OBJ만 검사·평가한다. 물체를 무작위로 뽑지 않는다.
#   1 <= N <= 폴더 내 OBJ 수. 일부가 잘못된 메시이면 유효 물체 수는 더 적다.
# --skip-invalid-objects (기본: 끔)
#   복구 불가능한 메시를 사유와 함께 기록하고 제외한다.
#   지정하지 않으면 잘못된 메시가 있을 때 최적화를 시작하지 않고 중단한다.
#   500개 중 1개를 제외하면 성공률 분모는 실제 평가한 499개가 된다.
#   원본 OBJ는 수정·삭제하지 않는다. 유효 물체가 0개이면 항상 중단한다.
# --device DEVICE (auto)
#   Shap-E 생성·임베딩 학습 장치. auto는 CUDA 사용 가능 시 GPU, 아니면 CPU.
#   cpu, cuda, cuda:0 등도 지정 가능하다. cuda는 CUDA 지원 PyTorch가 필요하다.
#   MuJoCo 파지 시뮬레이션을 GPU로 전환하는 옵션은 아니다.
# --shap-e-dir DIR (미지정 시 config.json의 shap_e_dir)
#   shap_e/ 폴더를 포함하는 Shap-E 소스 저장소의 최상위 경로.
# --allow-modified-mc (기본: 끔)
#   수정된 marching-cubes 등가면 기준을 검사하는 제한에 예외를 허용한다.
#   수정된 Shap-E 소스를 의도적으로 사용할 때 지정하며, 이 옵션 자체가
#   Shap-E 소스나 패드 형상을 수정하는 것은 아니다.
# --hold SECONDS (2.0 s)
#   들어 올린 뒤 물체를 유지하는 시뮬레이션 시간. 양수여야 한다.
#   전체 시뮬레이션 시간은 config의 닫기 시간 + 들어 올리기 시간 + hold이다.
# --mass KG (0.05 kg = 50 g)
#   평가 물체에 공통 적용할 질량. 양수여야 한다.
# --x METRES (-0.075 m = -75 mm)
#   물체 중심의 초기 월드 X 좌표. Y는 0, Z는 config의 position_z_m을 사용한다.
# --contact-time SECONDS (0.015 s)
#   패드 접촉 solref의 시간 상수. 0.002 s 이상이어야 한다.
#   값을 바꾸면 접촉 응답이 달라진다. solref의 두 번째 값은 1.0으로 고정한다.
# --friction VALUE (1.2)
#   패드 접촉의 미끄럼 마찰계수. 양수여야 한다.
#   비틀림·구름 마찰계수는 각각 0.005, 0.0001로 고정한다.
# -h / --help
#   해당 명령이 지원하는 옵션 목록을 출력하고 종료한다.
#
# check도 같은 옵션을 받지만, 후보 생성·임베딩 학습 단계는 실행하지 않는다.
# 따라서 rounds는 반복 실행 횟수로 쓰이지 않고, count/elites는 후보 생성에
# 쓰이지 않는다. device와 Shap-E 관련 옵션도 check의 시뮬레이션 장치를 바꾸지 않는다.
#
# [3] view 옵션
# --out DIR (runs_dual): 기존 실험 폴더. experiment.json의 물체 목록을 사용한다.
# --object NAME (필수): object_0001, object_0001.obj 또는 기록된 원본 전체 경로.
# --best: 전체 최적화 완료 후 --out/best_pair.json에 기록된 최종 패드 조합.
# --baseline: 평면 기준 패드 조합. 최적화 완료 전에도 check/run 준비 후 사용 가능.
# --distal DIR / --proximal DIR: 직접 선택한 두 링크의 후보 폴더를 각각 지정.
#   --best, --baseline, 직접 지정한 경로 쌍 중 한 가지 방법을 사용한다.
#   예: python dual_pad.py view --out runs_dual_documented --object object_0001 --distal runs_dual_documented/distal/round_000/pad_0000 --proximal runs_dual_documented/proximal/round_000/pad_0000
#   viewer 창은 최종 상태에서도 유지되며, 확인 후 창을 닫으면 종료된다.
#
# [4] generate: run이 내부적으로 호출하는 링크별 후보 생성 명령
#   보통 직접 실행할 필요가 없다. run이 만든 해당 링크의 config를 사용한다.
#   예: python dual_pad.py generate --role distal --config runs_dual_documented/distal_config.json --round 0 --count 100 --device cuda
# --role {distal,proximal} (필수): 형상을 생성할 링크. config의 링크 종류와 맞춘다.
# --config PATH (config.json): 해당 링크용 설정 JSON. 설정의 output_dir에 저장한다.
# --round N (0): 생성할 라운드 번호. run의 --rounds와 다르며 0부터 시작한다.
# --count N (생략 시 config의 generation.count): 이 호출에서 생성할 후보 수.
# --embedding FILE (미지정): 이전 라운드의 next_embeddings.pt를 입력한다.
#   round > 0일 때 반드시 지정한다. round 0은 기본적으로 텍스트 조건을 사용한다.
# --device / --shap-e-dir / --allow-modified-mc: 위의 설명과 같다.
#   generate는 --out, --objects, --elites를 받지 않는다.
#
# [5] 저장되는 파일: 아래 경로는 모두 --out 기준
# objects_validation.json  : 검사한 물체 수, 유효·불량 개수, 불량 사유와 원본 경로.
# objects_cache/           : 중심을 맞춘 시각화 메시, 충돌용 볼록 껍질, 전처리 정보.
# distal_config.json / proximal_config.json : 실제 사용한 링크별 설정.
# experiment.json          : 실험에 포함된 물체, 설정, 코드 등 입력 정보.
# trials.sqlite            : 물체별 파지 결과 캐시. 중단 후 동일 실험 재실행 시 재사용.
# distal/flat_reference/, proximal/flat_reference/ : 평면 기준 패드.
# distal/round_000/pad_0000/ 등 : 생성한 패드 메시·surface.npz·메타데이터 등.
# {distal,proximal}/round_000/evaluation/ranking.csv : 해당 링크의 후보 순위·성공률.
# {distal,proximal}/round_000/evaluation/elites.json : 학습에 선택한 상위 후보 목록.
# {distal,proximal}/round_000/evaluation/*_trials.csv : 물체별 파지 평가 결과.
# {distal,proximal}/round_000/next_embeddings.pt     : 다음 라운드 생성 조건 임베딩.
# round_000/best_pair.json  : 해당 라운드에서 선택한 패드 조합.
# history.csv              : 완료된 라운드별 선택 결과와 점수.
# best_pair.json           : 모든 라운드가 완료된 뒤 저장되는 최종 선택 결과.
#   round_000은 첫 라운드이며, 두 번째는 round_001, 다섯 번째는 round_004이다.
#   {distal,proximal}은 두 실제 폴더를 줄여 쓴 표기이며 파일명 일부가 아니다.
#
# [6] 재실행과 기존 실험 폴더
#   동일한 코드·설정·물체·모델 옵션으로 같은 --out을 지정하면 완료 결과를
#   재사용한다. 중단된 시점에 따라 완료 표시가 없는 작업은 다시 실행될 수 있다.
#   설정이나 입력이 바뀌면 새 --out을 사용한다.
#   이 코드는 파일 전체의 해시를 기록하므로 주석만 수정해도 기존 experiment.json과
#   달라진다. 이미 시작한 실험을 재개하려면 교체 전 코드를 유지하거나,
#   이 주석 추가본으로 실행할 때 runs_dual_documented처럼 새 출력 폴더를 지정한다.
# =============================================================================

"""Dual-link Shap-E pad optimization. Place beside generate_pads.py in original repo."""
import argparse
import copy
import csv
import json
import math
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from functools import lru_cache

import numpy as np
from padopt.common import read_config, save_json, source_signature, file_sha, digest
from padopt import geometry, xml_model, evaluation

ROOT = Path(__file__).resolve().parent
ROLES = ('distal', 'proximal')
OBJECT_PREPROCESS_VERSION = 2


def links(path, role):
    """Read the actual symmetric capsule dimensions from the original XML."""
    root = ET.parse(path).getroot()
    index, color = (2, 'red') if role == 'distal' else (1, 'green')
    result = {}
    for side, sign in [('upper', -1), ('lower', 1)]:
        body = f'{side}_link{index}'
        geom = f'{side}_{color}_link'
        node = root.find(f".//body[@name='{body}']/geom[@name='{geom}']")
        if node is None or node.get('type') != 'capsule':
            raise ValueError(f'Missing capsule: {body}/{geom}')
        xyz = np.fromstring(node.get('fromto', ''), sep=' ')
        if xyz.shape != (6,) or not np.allclose(xyz[:3], 0) or not np.allclose(xyz[4:], 0) or xyz[3] >= 0:
            raise ValueError('Expected capsule along local -X from origin')
        result[side] = dict(body=body, geom=geom, length_m=float(-xyz[3]),
                            radius_m=float(node.get('size').split()[0]), inward_sign=sign)
    for key in ('length_m', 'radius_m'):
        if not np.isclose(result['upper'][key], result['lower'][key]):
            raise ValueError('Symmetric fingers required')
    return result


@contextmanager
def role_geometry(role):
    """Reuse existing Shap-E projection and XML builder for either link type."""
    old = geometry.parse_gripper, xml_model.parse_gripper
    geometry.parse_gripper = xml_model.parse_gripper = lambda path: links(path, role)
    try:
        yield
    finally:
        geometry.parse_gripper, xml_model.parse_gripper = old


def role_config(base, role, out, args):
    cfg = copy.deepcopy(base)
    cfg.pop('config_path', None)
    cfg['output_dir'] = str((out / role).resolve())
    cfg['pad']['role'] = role  # included in original source_signature
    if role == 'proximal':
        cfg['generation']['seed'] += 1000000
    cfg['generation']['count'] = args.count
    cfg['optimization']['elite_count'] = args.elites
    # Existing prompts describe fingertip pads; use length-specific language.
    cfg['generation']['prompts'] = [p.replace('fingertip', role + ' link').replace('gripping pad', role + ' link gripping pad') for p in cfg['generation']['prompts']]
    e = cfg['evaluation']
    e.update(disturbances=[], hold_s=args.hold, position_x_m=args.x,
             object_mass_kg=args.mass, support_size_mm=[120., 120., 6.],
             score_grasp=1, score_per_disturbance=0, success_requires_pad_contact=False)
    cfg['dual_contact'] = {'solref': [args.contact_time, 1.0], 'solimp': [0.85, 0.95, 0.002, 0.5, 2.0],
                           'friction': [args.friction, 0.005, 0.0001]}
    path = out / f'{role}_config.json'
    if path.exists() and json.loads(path.read_text(encoding='utf-8')) != cfg:
        raise RuntimeError(f'Configuration changed: use a new --out ({path})')
    save_json(path, cfg)
    return read_config(path)


def baseline(cfg, role):
    folder = Path(cfg['output_dir']) / 'flat_reference'
    if not (folder / 'metadata.json').exists():
        with role_geometry(role):
            stats = geometry.save_pad(folder, cfg, *geometry.flat_pad(cfg, 3.5))
        save_json(folder / 'metadata.json', dict(source='baseline', source_signature=source_signature(cfg), **stats))
    return folder


def attach(root, cfg, role, candidate):
    """Attach mirrored pad meshes and convex collision cells with unique names."""
    from padopt.common import assert_candidate_compatible
    assert_candidate_compatible(cfg, candidate)
    candidate = Path(candidate).resolve()
    with np.load(candidate / 'surface.npz', allow_pickle=False) as grid:
        s, z, radius, thickness = grid['s'], grid['z'], float(grid['radius']), grid['thickness']
    asset = root.find('asset')
    if asset is None:
        asset = ET.Element('asset')
        root.insert(list(root).index(root.find('worldbody')), asset)
    n = xml_model.numbers
    soft = cfg['dual_contact']
    rgba = '0.12 0.72 0.65' if role == 'proximal' else '0.95 0.60 0.15'
    for side, link in links(cfg['base_xml'], role).items():
        body = root.find(f".//body[@name='{link['body']}']")
        name = f'pad_visual_{side}_{role}'
        ET.SubElement(asset, 'mesh', name=name, file=(candidate / f'pad_{side}.stl').as_posix())
        ET.SubElement(body, 'geom', name=name, type='mesh', mesh=name, contype='0', conaffinity='0', mass='0', group='2', rgba=rgba+' 1')
        bottom, top = geometry.grid_vertices(s, z, radius, thickness, cfg['pad']['embed_mm']*.001, link['inward_sign'])
        for k, (v, f, volume) in enumerate(geometry.convex_parts(bottom, top)):
            name = f'pad_collision_{side}_{role}_{k}'
            ET.SubElement(asset, 'mesh', name=name, vertex=n(v), face=' '.join(map(str, f.ravel())))
            ET.SubElement(body, 'geom', name=name, type='mesh', mesh=name, mass=str(volume*cfg['pad']['density']),
                          friction=n(soft['friction']), solref=n(soft['solref']), solimp=n(soft['solimp']),
                          priority='1', condim='4', group='3', rgba=rgba+' 0')


def object_meshes(path):
    """원본 크기를 유지하고, 정규화된 좌표에서 충돌용 볼록 껍질을 계산한다.

    작은 SI 단위 좌표의 수치 오차를 줄인 뒤 다시 미터로 복원한다.
    꼭짓점을 무작위로 이동하거나 두께를 추가해 잘못된 형상을 통과시키지 않는다.
    """
    import trimesh
    from scipy.spatial import ConvexHull, QhullError

    try:
        mesh = trimesh.load(path, force='mesh', process=False)
    except (ValueError, TypeError, IndexError, KeyError) as exc:
        raise ValueError(f'Cannot parse OBJ: {exc}') from exc
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError('OBJ contains no triangle mesh')
    if len(mesh.vertices) < 4 or len(mesh.faces) < 4:
        raise ValueError('Mesh needs at least 4 vertices and 4 faces')
    if not np.isfinite(mesh.vertices).all():
        raise ValueError('Mesh contains non-finite vertex coordinates')
    if mesh.faces.min() < 0 or mesh.faces.max() >= len(mesh.vertices):
        raise ValueError('Mesh faces reference invalid vertex indices')
    mesh.remove_unreferenced_vertices()
    if len(mesh.vertices) < 4:
        raise ValueError('Mesh has fewer than 4 referenced vertices')
    dims = mesh.extents
    if np.any(dims < .01-1e-6) or np.any(dims > .1+1e-6):
        raise ValueError(f'Expected metre coordinates with 10-100 mm dimensions, got {(dims*1000).tolist()} mm')
    mesh.apply_translation(-mesh.bounds.mean(axis=0))
    scale = float(dims.max())
    points = np.unique(np.asarray(mesh.vertices) / scale, axis=0)
    # XYZ 방향의 폭이 모두 양수여도 기울어진 평면에는 부피가 없다.
    # 상대 임계값은 수치적 퇴화를 검출하며 물체의 크기를 바꾸지 않는다.
    singular = np.linalg.svd(points - points.mean(axis=0), compute_uv=False)
    if len(points) < 4 or singular[-1] <= singular[0] * 1e-10:
        raise ValueError('Vertices are coplanar/collinear or numerically degenerate; no reliable 3D volume')
    errors = []
    for options in ('Qt QbB Pp', 'Qt Qx Pp'):
        try:
            result = ConvexHull(points, qhull_options=options)
        except QhullError as exc:
            errors.append(str(exc).splitlines()[0])
            continue
        # 작은 삼각형을 자동으로 병합하거나 삭제해 구멍을 만들지 않는다.
        hull = trimesh.Trimesh(vertices=points.copy(), faces=result.simplices.copy(), process=False)
        hull.remove_unreferenced_vertices()
        trimesh.repair.fix_normals(hull, multibody=False)
        if not hull.is_volume or not np.isfinite(hull.volume) or hull.volume <= 0:
            errors.append(f'{options}: hull is not a closed, consistently oriented positive volume')
            continue
        hull.apply_scale(scale)
        if hull.is_volume and np.isfinite(hull.volume) and hull.volume > 0:
            return mesh, hull, f'normalized_scipy_convex_hull ({options})'
        errors.append(f'{options}: hull is invalid after restoring metre coordinates')
    raise ValueError('Invalid convex hull after normalization and normal repair: ' + '; '.join(errors))


def prepare_objects(folder, out, limit, skip_invalid=False):
    """모든 물체를 검사하고 제외 사유와 실제 평가 물체 수를 저장한다.

    기본값은 오류가 있으면 중단한다. --skip-invalid-objects를 명시한 경우에만
    복구 불가능한 물체를 제외한다. 원본 OBJ 파일은 수정하거나 삭제하지 않는다.
    """
    files = sorted(p for p in Path(folder).glob('*.obj') if p.is_file())
    if not files:
        raise ValueError('No OBJ files in --objects')
    if limit is None and len(files) != 500:
        raise ValueError(f'Expected 500 OBJ files, found {len(files)}; use --limit-objects for a smoke test')
    if limit is not None:
        if limit < 1 or limit > len(files):
            raise ValueError('Invalid object limit')
        files = files[:limit]
    out = Path(out)
    target = out / 'objects_cache'
    target.mkdir(parents=True, exist_ok=True)
    records = []
    invalid = []
    print(f'[objects] validating {len(files)} meshes (skip_invalid={skip_invalid})', flush=True)
    for p in files:
        sha = file_sha(p)
        # 새 전처리 결과는 별도 파일에 저장해 기존 실험의 캐시를 덮어쓰지 않는다.
        stem = f'{p.stem}_{sha[:12]}_geom{OBJECT_PREPROCESS_VERSION}'
        visual = target / f'{stem}.obj'
        hull_path = target / f'{stem}_hull.obj'
        meta = visual.with_suffix('.json')
        record = None
        if meta.exists() and visual.exists() and hull_path.exists():
            record = json.loads(meta.read_text(encoding='utf-8'))
            if record.get('preprocess_version') != OBJECT_PREPROCESS_VERSION or record.get('sha') != sha:
                record = None
        if record is None:
            try:
                mesh, hull, method = object_meshes(p)
            except ValueError as exc:
                reason = str(exc)
                invalid.append(dict(name=p.stem, source=str(p.resolve()), sha=sha, reason=reason))
                print(f'[objects] INVALID {p.name}: {reason}', flush=True)
                continue
            # 저장 실패를 형상 불량으로 오인하지 않도록 예외 처리 밖에서 저장한다.
            mesh.export(visual)
            hull.export(hull_path)
            record = dict(name=p.stem, source=str(p.resolve()), sha=sha, visual=str(visual.resolve()),
                          hull=str(hull_path.resolve()), half_height=float(mesh.extents[2]/2),
                          dims_mm=(mesh.extents*1000).tolist(), watertight=bool(mesh.is_watertight),
                          hull_volume_m3=float(hull.volume), preprocessing=method,
                          preprocess_version=OBJECT_PREPROCESS_VERSION)
            save_json(meta, record)
        record['source'] = str(p.resolve())
        records.append(record)
    report = out / 'objects_validation.json'
    save_json(report, dict(preprocess_version=OBJECT_PREPROCESS_VERSION,
                           source_directory=str(Path(folder).resolve()), selected_count=len(files),
                           valid_count=len(records), invalid_count=len(invalid),
                           skip_invalid_objects=bool(skip_invalid), invalid_objects=invalid))
    print(f'[objects] valid={len(records)}, invalid={len(invalid)}; report: {report}', flush=True)
    if not records:
        raise ValueError(f'No valid objects remain. Inspect {report}')
    if invalid and not skip_invalid:
        raise ValueError(f'{len(invalid)} invalid object(s). Inspect {report}; repair the sources or explicitly use --skip-invalid-objects')
    if invalid:
        print(f'[objects] excluding {len(invalid)} invalid mesh(es); evaluation denominator = {len(records)} objects', flush=True)
    return records


@lru_cache(maxsize=4)
def pair_template(config_json, distal, proximal):
    configs = json.loads(config_json)
    root = ET.parse(configs['distal']['base_xml']).getroot()
    for role, candidate in [('distal', distal), ('proximal', proximal)]:
        attach(root, configs[role], role, candidate)
    return ET.tostring(root, encoding='unicode')


def compile_pair(configs, pair, obj):
    import mujoco as mj
    cfg = configs['distal']
    root = ET.fromstring(pair_template(json.dumps(configs, sort_keys=True), str(pair['distal']), str(pair['proximal'])))
    # Reuse test rig with equivalent half height, then replace the primitive with mesh.
    xml_model.add_test_rig(root, cfg, {'type':'box', 'size': [obj['dims_mm'][0]/2000, obj['dims_mm'][1]/2000, obj['half_height']]})
    asset = root.find('asset')
    ET.SubElement(asset, 'mesh', name='random_hull', file=Path(obj['hull']).as_posix())
    ET.SubElement(asset, 'mesh', name='random_visual', file=Path(obj['visual']).as_posix())
    body = root.find(".//body[@name='object_body']")
    geom = body.find("geom[@name='object']")
    geom.attrib.pop('size', None)
    geom.set('type', 'mesh'); geom.set('mesh', 'random_hull')
    geom.set('rgba', '0.2 0.5 1 0'); geom.set('conaffinity', '3')
    ET.SubElement(body, 'geom', name='random_object_visual', type='mesh', mesh='random_visual',
                  mass='0', contype='0', conaffinity='0', rgba='0.2 0.5 1 1', group='2')
    support = root.find(".//geom[@name='support']")
    support.set('contype', '2'); support.set('conaffinity', '0')  # only object collides with plate
    xml_model.add_lift_axis(root, cfg)
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    return model, mj.MjData(model)


class PacedViewer:
    def __init__(self, handle, data):
        self.handle, self.data = handle, data
        self.start = time.perf_counter()
    def sync(self):
        if self.handle.is_running():
            delay = float(self.data.time) - (time.perf_counter()-self.start)
            if delay > 0:
                time.sleep(delay)
            self.handle.sync()
    def close(self):
        # Keep final state visible until window is closed.
        try:
            while self.handle.is_running():
                self.handle.sync(); time.sleep(.03)
        finally:
            self.handle.close()


def trial(configs, pair, obj, visualize=False):
    cfg = configs['distal']
    model, data = compile_pair(configs, pair, obj)
    pos = np.array([cfg['evaluation']['position_x_m'], 0., cfg['evaluation']['position_z_m']])
    quat = np.array([1., 0., 0., 0.])
    old = evaluation._object_half_height
    evaluation._object_half_height = lambda model, geom: obj['half_height']
    launch = None
    if visualize:
        import mujoco.viewer as viewer
        launch = viewer.launch_passive
        viewer.launch_passive = lambda m, d: PacedViewer(launch(m, d), d)
    try:
        result = evaluation.single_trial(cfg, model, data, pos, quat, visualize=visualize)
    finally:
        evaluation._object_half_height = old
        if launch is not None:
            viewer.launch_passive = launch
    if visualize and result['status'] == 'initial_overlap':
        PacedViewer(launch(model, data), data).close()
    # Binary reward: actual lift, sustained bilateral contact and no drop.
    success = (result['status'] == 'ok' and result['success'] == 1 and result['drop_time_s'] is None
               and result['lift_achieved_mm'] >= .8*cfg['evaluation']['lift_height_m']*1000)
    result['legacy_score'] = result.get('score', 0)
    result['legacy_success'] = result.get('success', 0)
    result['success'] = result['score'] = int(success)
    return result


def write_csv(path, rows):
    if not rows: return
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    tmp.replace(path)


def pair_score(db, configs, pair, objects):
    # Cache at object level; each result is committed so interrupted runs resume.
    key = digest({r: [str(Path(pair[r]).resolve()), file_sha(Path(pair[r])/'surface.npz')] for r in ROLES})
    rows = []
    for i, obj in enumerate(objects):
        row = db.execute('SELECT result FROM trials WHERE pair=? AND object=?', (key, obj['sha']+obj['name'])).fetchone()
        if row:
            result = json.loads(row[0])
        else:
            result = trial(configs, pair, obj)
            db.execute('INSERT INTO trials VALUES (?,?,?)', (key, obj['sha']+obj['name'], json.dumps(result, allow_nan=False)))
            db.commit()
        rows.append({'object': obj['name'], **result})
    return sum(x['score'] for x in rows), rows


def rank_role(db, configs, role, candidates, incumbent, objects, folder, elite_count):
    folder.mkdir(parents=True, exist_ok=True)
    partner = next(r for r in ROLES if r != role)
    reference = incumbent.copy()
    base_score, base_rows = pair_score(db, configs, reference, objects)
    write_csv(folder/'incumbent_trials.csv', base_rows)
    rows = []
    for i, candidate in enumerate(candidates):
        pair = {**reference, role: candidate}
        score, details = pair_score(db, configs, pair, objects)
        write_csv(folder/(candidate.name+'_trials.csv'), details)
        rows.append(dict(candidate_id=candidate.name, candidate_dir=str(candidate.resolve()), score=score,
                         max_score=len(objects), success_rate=score/len(objects),
                         partner_dir=str(reference[partner].resolve()), invalid_trials=sum(x['status']!='ok' for x in details)))
        print(f'{role} [{i+1}/{len(candidates)}] {candidate.name}: {score}/{len(objects)}', flush=True)
    rows.sort(key=lambda r: (-r['score'], r['candidate_id']))
    ranked = [{'rank': i+1, **r} for i,r in enumerate(rows)]
    write_csv(folder/'ranking.csv', ranked)
    selected = [{'rank': r['rank'], 'candidate_id': r['candidate_id'], 'candidate_dir': r['candidate_dir'], 'metrics':r} for r in ranked[:elite_count]]
    save_json(folder/'elites.json', {'suite':'train', 'elites':selected, 'partner_dir':str(reference[partner]), 'incumbent_score':base_score})
    if rows[0]['score'] == 0:
        raise RuntimeError(f'All {role} candidates scored zero. Inspect {folder} before fitting embeddings.')
    if rows[0]['score'] > base_score:
        incumbent = {**incumbent, role: Path(rows[0]['candidate_dir'])}
    return incumbent, max(base_score, rows[0]['score'])


def run_script(script, flags):
    command = [sys.executable, str(ROOT/script), *map(str, flags)]
    print('RUN:', subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def run(args):
    if not (1 <= args.elites <= args.count and args.rounds >= 1 and args.hold > 0 and args.contact_time >= .002 and args.mass > 0 and args.friction > 0):
        raise ValueError('Invalid optimization parameters')
    out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    base = read_config(args.config)
    configs = {role: role_config(base, role, out, args) for role in ROLES}
    objects = prepare_objects(args.objects, out, args.limit_objects, args.skip_invalid_objects)
    manifest = dict(configs={r: configs[r] for r in ROLES}, objects=objects,
                    code={str(p.resolve().relative_to(ROOT)):file_sha(p) for p in [Path(__file__), ROOT/'generate_pads.py', ROOT/'optimize_embeddings.py', *sorted((ROOT/'padopt').glob('*.py'))]},
                    xml_sha=file_sha(base['base_xml']),
                    model_options=[args.device, args.shap_e_dir, args.allow_modified_mc])
    mp = out/'experiment.json'
    if mp.exists() and json.loads(mp.read_text(encoding='utf-8')) != manifest:
        raise RuntimeError('Experiment inputs changed; choose new --out')
    save_json(mp, manifest)
    incumbent = {r:baseline(configs[r], r) for r in ROLES}
    opts = ['--device',args.device]
    if args.shap_e_dir: opts += ['--shap-e-dir', str(Path(args.shap_e_dir).resolve())]
    if args.allow_modified_mc: opts += ['--allow-modified-mc']
    if args.command == 'check':
        for obj in objects:
            result = trial(configs, incumbent, obj)
            print(obj['name'], result['status'], 'score=', result['score'], 'lift_mm=', result['lift_achieved_mm'], flush=True)
        return
    with sqlite3.connect(out/'trials.sqlite') as db:
        db.execute('CREATE TABLE IF NOT EXISTS trials (pair TEXT, object TEXT, result TEXT, PRIMARY KEY(pair, object))')
        history = []
        for i in range(args.rounds):
            folder = out/f'round_{i:03d}'; folder.mkdir(exist_ok=True)
            done = folder/'best_pair.json'
            if done.exists():
                state = json.loads(done.read_text(encoding='utf-8'))
                incumbent = {r:Path(state[r]) for r in ROLES}
                history.append(state); write_csv(out/'history.csv', history)
                continue
            # Generate both independent populations before ranking either.
            for role in ROLES:
                cfg = configs[role]; rf = Path(cfg['output_dir'])/f'round_{i:03d}'
                flags = ['generate', '--role',role, '--config',cfg['config_path'], '--round',i,'--count',args.count,*opts]
                if i: flags += ['--embedding',Path(cfg['output_dir'])/f'round_{i-1:03d}'/'next_embeddings.pt']
                run_script('dual_pad.py', flags)
            scores = {}
            for role in ROLES:
                cfg = configs[role]; rf = Path(cfg['output_dir'])/f'round_{i:03d}'
                candidates = [p for p in sorted(rf.glob('pad_*')) if (p/'metadata.json').exists()]
                if len(candidates) != args.count:
                    raise RuntimeError(f'Expected exactly {args.count} candidates: {rf}')
                incumbent, scores[role] = rank_role(db, configs, role, candidates, incumbent, objects, rf/'evaluation', args.elites)
            for role in ROLES:
                cfg = configs[role]; rf = Path(cfg['output_dir'])/f'round_{i:03d}'
                bank = rf/'next_embeddings.pt'; elites = rf/'evaluation'/'elites.json'
                if bank.exists():
                    # Original training manifest protects against stale banks after restart.
                    meta = json.loads(bank.with_suffix('.json').read_text(encoding='utf-8'))
                    if meta['elite_selection_sha256'] != file_sha(elites) or meta['source_signature'] != source_signature(cfg) or meta['config'] != cfg['optimization']:
                        raise RuntimeError(f'Embedding mismatch: {bank}')
                else:
                    run_script('optimize_embeddings.py', ['--config',cfg['config_path'],'--elites',elites,'--out',bank,*opts])
            state = {'round':i, **{r:str(incumbent[r].resolve()) for r in ROLES}, 'score':scores['proximal'], 'max_score':len(objects)}
            save_json(done,state); history.append(state); write_csv(out/'history.csv',history)
        save_json(out/'best_pair.json', history[-1])
    print('Best pair:', out/'best_pair.json')


def view(args):
    out = Path(args.out).resolve()
    configs = {r:read_config(out/f'{r}_config.json') for r in ROLES}
    if args.baseline:
        pair = {r:baseline(configs[r], r) for r in ROLES}
    elif args.best:
        pair = json.loads((out/'best_pair.json').read_text(encoding='utf-8'))
    elif args.distal and args.proximal:
        pair = {'distal':args.distal,'proximal':args.proximal}
    else:
        raise ValueError('Use --best or both --distal and --proximal')
    pair = {r:Path(pair[r]).resolve() for r in ROLES}
    objects = json.loads((out/'experiment.json').read_text(encoding='utf-8'))['objects']
    matches = [obj for obj in objects if args.object in (obj['name'], Path(obj['source']).name, obj['source'])]
    if len(matches)!=1:
        raise ValueError('Object not uniquely found in experiment manifest; pass object_XXXX or its filename')
    result = trial(configs,pair,matches[0], visualize=True)
    print(json.dumps(result, indent=2))
    if result['status']=='initial_overlap':
        print('Initial overlap: trial scored zero. Showing initial pose only.')


def main():
    # Delegate original generation with role-specific geometry adapter.
    if len(sys.argv)>1 and sys.argv[1]=='generate':
        import generate_pads
        p=argparse.ArgumentParser(add_help=False); p.add_argument('--role',choices=ROLES,required=True)
        a, rest=p.parse_known_args(sys.argv[2:]); sys.argv=[sys.argv[0],*rest]
        with role_geometry(a.role): generate_pads.main()
        return
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command',required=True)
    r=sub.add_parser('run', aliases=['check']); r.add_argument('--config',default='config.json'); r.add_argument('--objects',default='random_objects')
    r.add_argument('--out',default='runs_dual'); r.add_argument('--rounds',type=int,default=5); r.add_argument('--count',type=int,default=100)
    r.add_argument('--elites',type=int,default=12); r.add_argument('--limit-objects',type=int); r.add_argument('--device',default='auto')
    r.add_argument('--skip-invalid-objects',action='store_true',help='Exclude irreparable objects, record reasons in objects_validation.json, and evaluate only valid objects')
    r.add_argument('--shap-e-dir'); r.add_argument('--allow-modified-mc',action='store_true')
    r.add_argument('--hold',type=float,default=2.0); r.add_argument('--mass',type=float,default=.05)
    r.add_argument('--x',type=float,default=-.075); r.add_argument('--contact-time',type=float,default=.015); r.add_argument('--friction',type=float,default=1.2)
    v=sub.add_parser('view'); v.add_argument('--out',default='runs_dual'); v.add_argument('--object',required=True); v.add_argument('--best',action='store_true')
    v.add_argument('--baseline',action='store_true'); v.add_argument('--distal'); v.add_argument('--proximal')
    a=p.parse_args(); (view if a.command=='view' else run)(a)

if __name__=='__main__': main()
