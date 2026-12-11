# =============================================================================
# dual_pad.py | 통합 실행 안내 (Windows PowerShell)
# =============================================================================
# 기존 dual_pad.py + dual_pad_fast.py를 통합한 파일. 프로젝트 루트에 저장.
# 함께 제공한 generate_pads.py도 교체한다. config.json, padopt/는 그대로 사용.
# 가상환경 활성화 후 아래 명령을 한 줄씩 실행한다.
#
# [1] 실행 명령어 예시
# 최적화: 필터링 물체 100개, 각 링크 후보 100개, elite 12개, 1라운드.
# python dual_pad.py run --objects random_objects_filtered --out runs_dual_filtered_100 --rounds 1 --count 100 --elites 12 --limit-objects 100 --device cuda --workers 4 --reuse-from runs_dual
#
# 이어서 총 5라운드까지 실행 (같은 설정 유지, rounds만 증가).
# python dual_pad.py run --objects random_objects_filtered --out runs_dual_filtered_100 --rounds 5 --count 100 --elites 12 --limit-objects 100 --device cuda --workers 4 --reuse-from runs_dual
#
# 소규모 시험: 새 결과 폴더에서 링크별 4개, 물체 3개, elite 2개.
# python dual_pad.py run --objects random_objects --out runs_dual_smoke --rounds 1 --count 4 --elites 2 --limit-objects 3 --device cuda --workers 2
#
# Flat pad 파지 확인 (생성/학습/GUI 없음).
# python dual_pad.py check --objects random_objects --out runs_dual_check --limit-objects 3
#
# Best pair + 평가에 포함된 물체 (이름으로 검색).
# python dual_pad.py view --out runs_dual_filtered_100 --best --object object_0001
#
# Best pair + 필터링 폴더의 원하는 물체 (평가 목록에 없어도 가능).
# python dual_pad.py view --out runs_dual_filtered_100 --best --object random_objects_filtered/object_0045.obj
# python dual_pad.py view --out runs_dual_filtered_100 --best --objects random_objects_filtered --object object_0045
#
# Best pair + 원본 500개 중 임의의 물체.
# python dual_pad.py view --out runs_dual_filtered_100 --best --object random_objects/object_0045.obj
#
# Baseline (양쪽 flat pad) 비교.
# python dual_pad.py view --out runs_dual_filtered_100 --baseline --object random_objects_filtered/object_0045.obj
#
# 원하는 distal/proximal 후보 직접 선택.
# python dual_pad.py view --out runs_dual_filtered_100 --distal runs_dual_filtered_100/distal/round_000/pad_0007 --proximal runs_dual_filtered_100/proximal/round_000/pad_0012 --object random_objects_filtered/object_0045.obj
#
# 특정 완료 라운드의 best pair 확인 (--round는 0부터 시작).
# python dual_pad.py view --out runs_dual_filtered_100 --best --round 0 --object random_objects_filtered/object_0045.obj
#
# 도움말
# python dual_pad.py --help
# python dual_pad.py run --help
# python dual_pad.py view --help
# python dual_pad.py generate --help
#
# [2] run / check 옵션 (기본값)
# --config config.json    : 기존 그리퍼 XML, 생성/학습/평가 설정 파일.
# --objects random_objects : 평가할 원본 OBJ 폴더. 단위 m, 각 축 10~100 mm.
# --out runs_dual          : 실험 결과 폴더. 기존 설정이 다르면 새 폴더 지정.
# --rounds 5               : 총 라운드 수. 기존 완료 라운드를 포함한다.
# --count 100              : 링크별 pad 후보 수. 한 라운드 총 200개.
# --max-attempts 64        : 미완성 후보마다 이번 실행에서 새로 시도할 횟수.
#                           완료 후보는 보존하고 실패 attempt 다음 seed부터 재개.
#                           기존 설정 JSON을 바꿀 필요가 없다.
# --elites 12              : 링크별 상위 후보 수. 1 <= elites <= count.
# --limit-objects N        : 파일명 순서상 첫 N개 OBJ. 생략하면 폴더 전체.
# --skip-invalid-objects   : 불량 OBJ를 기록하고 제외. 기본은 오류 시 중단.
# --device auto            : Shap-E 생성/학습 장치 (cuda, cpu, cuda:0 등).
# --shap-e-dir DIR         : Shap-E 소스 경로. 생략 시 config 설정 사용.
# --allow-modified-mc      : 수정된 marching cubes 사용 검사 예외 허용.
# --hold 2.0               : 들어 올린 후 유지하는 시뮬레이션 시간(s).
# --mass 0.05              : 모든 물체 공통 질량(kg).
# --x -0.075               : 물체 중심 초기 X 위치(m). Y=0, Z는 config 값.
# --contact-time 0.015     : pad 접촉 solref 시간 상수(s), >= 0.002.
# --friction 1.2           : pad 미끄럼 마찰계수.
# --workers N             : CPU 병렬 프로세스 수 (기본 min(4, CPU 논리 코어)).
#                           Windows spawn 사용, 1~61. MuJoCo는 CPU 실행.
# --reuse-from DIR        : 이전 실험 캐시를 가져올 폴더. 반복 지정 가능.
#                           예: --reuse-from runs_dual --reuse-from runs_dual_100
# --full-trials           : 조기 종료 끄기. 별도 결과 폴더 사용 권장.
#                           기존 fast_execution.json의 모드와 달라지면 중단.
# check는 flat pad 점검만 하며 생성/임베딩/병렬 캐시 평가 옵션은 사용하지 않는다.
#
# [3] view 옵션
# --out DIR               : 실험 결과 폴더 (config와 best_pair.json 읽기).
# --object NAME_OR_PATH   : 필수. 물체 이름 또는 실제 OBJ 경로.
# --objects DIR           : 이름으로 불러올 OBJ 폴더를 명시 (view 전용 선택 옵션).
#                           생략 시 manifest, random_objects_filtered, random_objects 순서.
# --best                  : 최종 best_pair.json. 완료된 결과만 사용.
# --round N               : --best와 함께 특정 완료 라운드 선택 (0부터 시작).
# --baseline              : 양쪽 flat reference pad 사용.
# --distal DIR --proximal DIR : 사용자 지정 pad 후보 폴더 한 쌍.
# --best / --baseline / 직접 지정 중 하나만 사용.
# 외부 OBJ는 view_cache/에 전처리하며 experiment.json, 학습 점수는 변경하지 않는다.
# GUI는 전체 시뮬레이션을 실행하고 최종 상태를 창을 닫을 때까지 유지한다.
# python dual_pad.py view --out runs_dual_filtered_100 --best --object random_objects_filtered/object_0014.obj
#
#
# [4] generate (내부 호출; 직접 실행 가능)
# python dual_pad.py generate --role distal --config runs_dual_filtered_100/distal_config.json --round 0 --count 100 --device cuda
# --role distal|proximal : 생성할 링크. 필수.
# --config PATH         : 링크별 설정 파일.
# --round N             : 생성 라운드 (0부터 시작, 기본 0).
# --count N             : 생성 후보 수. 생략 시 config 값.
# --max-attempts N      : 이번 실행의 미완성 후보별 재시도 횟수.
# --embedding FILE      : 이전 라운드 next_embeddings.pt (round > 0 필수).
# --device / --shap-e-dir / --allow-modified-mc : run과 동일.
#
# [5] 결과 저장 및 재사용
# experiment.json          : 실험 입력/코드 기록. 임의 수정 금지.
# distal_config.json / proximal_config.json : 링크별 설정.
# objects_cache/           : 평가 OBJ 및 충돌용 convex hull.
# view_cache/              : 외부 OBJ 시각화용 전처리 (학습과 분리).
# trials.sqlite            : 기존 순차 평가 캐시 (있으면 읽기 전용 재사용).
# trials_fast.sqlite       : 통합 병렬 평가/가져온 결과 캐시 (물체별 커밋).
# fast_execution.json      : 빠른 평가 모드/코드 및 실험 호환 정보.
# fast_execution.legacy.json : 구버전 fast 실행 기록 백업 (전환 시 생성 가능).
# distal/, proximal/       : flat_reference 및 round_000/pad_XXXX 형상/latent.
# .../evaluation/ranking.csv, elites.json, *_trials.csv : 점수/선정/물체별 결과.
# .../next_embeddings.pt   : 다음 라운드 조건 임베딩.
# round_000/best_pair.json : 완료 라운드 최적 조합. history.csv : 라운드 점수.
# best_pair.json           : 마지막 완료 최적 조합.
# 조기 종료 행의 metrics_complete=False, early_terminated=True: 점수는 유효하지만
# 전체 시간의 물리 지표는 불완전하다. 전체 지표 분석은 full-trials 사용.
# 확인된 이전 코드와 이번 재개 수정본의 해시만 호환하며 설정/형상은 검증.
# 동일 폴더 재실행은 기존 설정과 물체 목록을 유지해야 한다. --rounds는 늘릴 수 있다.
# 중단 전에 커밋한 평가를 재사용한다. runs_dual 등 원본 캐시 폴더는 보존한다.
# =============================================================================

"""Dual-link Shap-E pad optimization. Place beside generate_pads.py in original repo."""
import os
# CPU 병렬 평가에서 BLAS의 중첩 스레드로 인한 과부하를 방지한다.
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
import argparse
import inspect
import multiprocessing as mp
import textwrap
import hashlib
import shutil
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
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


class InvalidObject(ValueError):
    pass


def prepare_object(p, target):
    """Preprocess one OBJ, sharing the original evaluation geometry pipeline."""
    p = Path(p).resolve()
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)
    sha = file_sha(p)
    stem = f'{p.stem}_{sha[:12]}_geom{OBJECT_PREPROCESS_VERSION}'
    visual = target / f'{stem}.obj'
    hull_path = target / f'{stem}_hull.obj'
    meta = visual.with_suffix('.json')
    record = None
    if meta.exists() and visual.exists() and hull_path.exists():
        record = read_json(meta)
        if record.get('preprocess_version') != OBJECT_PREPROCESS_VERSION or record.get('sha') != sha:
            record = None
    if record is None:
        try:
            mesh, hull, method = object_meshes(p)
        except ValueError as exc:
            raise InvalidObject(str(exc)) from exc
        mesh.export(visual)
        hull.export(hull_path)
        record = dict(name=p.stem, source=str(p), sha=sha, visual=str(visual.resolve()),
                      hull=str(hull_path.resolve()), half_height=float(mesh.extents[2]/2),
                      dims_mm=(mesh.extents*1000).tolist(), watertight=bool(mesh.is_watertight),
                      hull_volume_m3=float(hull.volume), preprocessing=method,
                      preprocess_version=OBJECT_PREPROCESS_VERSION)
        save_json(meta, record)
    record['source'] = str(p)
    return record


def prepare_objects(folder, out, limit, skip_invalid=False):
    """모든 물체를 검사하고 제외 사유와 실제 평가 물체 수를 저장한다.

    기본값은 오류가 있으면 중단한다. --skip-invalid-objects를 명시한 경우에만
    복구 불가능한 물체를 제외한다. 원본 OBJ 파일은 수정하거나 삭제하지 않는다.
    """
    files = sorted(p for p in Path(folder).glob('*.obj') if p.is_file())
    if not files:
        raise ValueError('No OBJ files in --objects')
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
        try:
            records.append(prepare_object(p, target))
        except InvalidObject as exc:
            reason = str(exc)
            invalid.append(dict(name=p.stem, source=str(p.resolve()), sha=file_sha(p), reason=reason))
            print(f'[objects] INVALID {p.name}: {reason}', flush=True)
            continue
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


# Patch only the worker's private copy, never modify the original evaluator file.
# These tests are irreversible under the existing binary success predicate.
NEEDLE = '            if t < window_start or step % stride:\n'
EARLY = '''            if (not visualize and until is None and (
                    drop_time is not None or max_drift * 1000 > e["translation_limit_mm"]
                    or max_rot > e["rotation_limit_deg"] or floor_seen or support_seen)):
                reason = ("floor_contact" if floor_seen else "support_contact" if support_seen
                          else "drop" if drop_time is not None else "translation_limit"
                          if max_drift * 1000 > e["translation_limit_mm"] else "rotation_limit")
                return {**result, "status": "ok", "success": 0, "pad_success": 0,
                        "score": 0, "early_terminated": True, "termination_reason": reason,
                        "metrics_complete": False, "simulated_s": float(data.time),
                        "contact_fraction": None, "pad_contact_fraction": None,
                        "mean_normal_force_N": None, "max_drift_mm": max_drift * 1000,
                        "max_rotation_deg": max_rot, "max_tendon_force_N": max_tendon,
                        "floor_contact": int(floor_seen), "support_contact": int(support_seen),
                        "lift_achieved_mm": None, "drop_time_s": drop_time,
                        "held_after_lift": None, "disturbances_survived": None}
'''


def install_early_stop():
    src = textwrap.dedent(inspect.getsource(evaluation.single_trial))
    if src.count(NEEDLE) != 1 or 'def single_trial(' not in src:
        raise RuntimeError('Unsupported evaluation.py version; early-stop insertion point not found.')
    exec(compile(src.replace(NEEDLE, EARLY + NEEDLE), '<dual_pad:single_trial>', 'exec'), evaluation.__dict__)


def worker_init(early):
    if early:
        install_early_stop()


def worker_trial(configs, pair, obj):
    return trial(configs, pair, obj)


def normalized_result(result, origin):
    r = dict(result)
    if r.get('score') not in (0, 1) or r.get('success') != r['score']:
        raise ValueError('Cache result does not use the expected binary success score.')
    r.setdefault('early_terminated', False)
    r.setdefault('termination_reason', '')
    r.setdefault('metrics_complete', r.get('status') == 'ok')
    r.setdefault('simulated_s', None)
    r['cache_origin'] = origin
    return r


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def readonly_db(path):
    return sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True, timeout=30)


@lru_cache(maxsize=8192)
def sha(path):
    return file_sha(path)


def pair_key(pair):
    # Exactly the old implementation, including the old absolute candidate paths.
    return digest({role: [str(Path(pair[role]).resolve()), sha(Path(pair[role]) / 'surface.npz')]
                   for role in ROLES})


@lru_cache(maxsize=8192)
def same_pad(current, previous):
    if not all((p / 'surface.npz').is_file() for p in (current, previous)):
        return False
    a, b = current / 'surface.npz', previous / 'surface.npz'
    if sha(a) != sha(b):
        with np.load(a, allow_pickle=False) as x, np.load(b, allow_pickle=False) as y:
            if set(x.files) != set(y.files) or any(x[k].dtype != y[k].dtype or not np.array_equal(x[k], y[k]) for k in x.files):
                return False
    for name in ('pad_upper.stl', 'pad_lower.stl'):
        if not (current / name).is_file() or not (previous / name).is_file():
            return False
        if sha(current / name) != sha(previous / name):
            return False
    return True


# Only these exact uploaded predecessor sources (and newline/BOM variants) are trusted.
LEGACY_DUAL_HASHES = ['253c228e97384de66317aa75b8e2ebe0f3ce90b51aa9a69879119ef1fecbe3ed', '3af878f71d241c76af8b76f9276f1f71684eac3b042c61c691c3dacc0db1b9f8', '7263e54a84ac65c59700f63bb125ad1ec86f0be511e0202307f0c2a21a198e8e', 'cd96ffaafa0f0ea1c2c293b64ac55418944d776b06c16a35bcf4f71d7c2c1bc5']
LEGACY_FAST_HASHES = ['280daca805f4953c733d4141f9d3b5c273b0a2025599555293b31d1b23ed0c31', '5659eaf2713ca28bcd37c5f62bbb7879e4162c7cac4b82624f1d90cb0562e02f', 'd132ad6f1156909baa340d7e826c84979a9bd21a0ff8b724cb4d62b6f387db87', 'd8d4b96ce6fc8f8205faf70a473fbd6df621902b9d389c5401acf5489750fc22']

# Filled below with exact verified source hashes, including Windows newlines/BOM.
RESUME_DUAL_HASHES = ["1ff4df595def4ddc0b4b09c1f65342a1cdbbf37ce914f7a51f1945453a8b9d48", "620bb2b82422411d75bfc10749c3d9580de7aa6551b8bca79191437b80561cad", "6ce61bdfe2ef027701be671fc513f90eaf917a370faca8b98d197a2b26b5320c", "763a58793144fa090c1992d771233df5bfb00d8e0a633b647387a6a94e809316", "a6b5f65719a7e15ace5266c6561922148c8ecb09a59042064074662f8cce7c0f", "b56c99a9a1f86f114eddbe9865144c17551aa3e47d4da6d3f68f42f512c58961", "f1dd8a56df575574df5081b5e8e8379d0c68a064329e7644be01d778cb1fac1b", "fcdfd942fbd33ffc62a08e9122472ab52039977bc4eb81a2e0194307e50f2877"]
RESUME_GENERATOR_HASHES = ["255a83db371ab9f77c285c2cb095b6bf4d3bea6c8906234352910b23930b4722", "4c6bd77dd509586c95756e1487d3893f36c3507ee822ff0177aab06a881f7022", "50b994462692a7def8883c801e4e3a4b98728aca99af2247cb6ca2ae0cdf559d", "7ea990c78a713348d520bd4a1ccfe73175ee912aca54361c9cadea55096e0dd8", "b03293209fc335705a427be0d09a4b22bae769eaab50a5d4828571a104ac7914", "cc036e742f00467d3b7c4518222a80922bcef76b0be494dfb6bca5d8d4f8e0e4", "cc978eade54836511d2a8b74a6ac112a0629efb05c98fdb0af15f4ed4beaf9ca", "d782a6fed01fda01e808d9d5116c5fab3a886aee0f23cf888362f695d5d3fe4a"]
LEGACY_DUAL_HASHES += RESUME_DUAL_HASHES


@lru_cache(maxsize=1)
def current_code_hashes():
    raw = Path(__file__).read_bytes().replace(b'\r\n', b'\n').removeprefix(b'\xef\xbb\xbf')
    return {hashlib.sha256(prefix + data).hexdigest()
            for prefix in (b'', b'\xef\xbb\xbf')
            for data in (raw, raw.replace(b'\n', b'\r\n'))}


def compatible_code(a, b):
    a, b = dict(a or {}), dict(b or {})
    x, y = a.pop('dual_pad.py', None), b.pop('dual_pad.py', None)
    gx, gy = a.pop('generate_pads.py', None), b.pop('generate_pads.py', None)
    # Only the inspected generator and this exact resume patch may differ.
    # Geometry, evaluation, optimization and all other hashes must still match.
    known_generators = set(RESUME_GENERATOR_HASHES)
    generation_matches = (gx == gy or (gx in known_generators and gy in known_generators))
    trusted = set(LEGACY_DUAL_HASHES) | current_code_hashes()
    return a == b and generation_matches and x in trusted and y in trusted


def compatible_manifest(current, previous):
    a, b = dict(current), dict(previous)
    return compatible_code(a.pop('code', None), b.pop('code', None)) and a == b


def validate_fast_manifest(root, early=None):
    path = root / 'fast_execution.json'
    protocol = read_json(path)
    if (protocol.get('experiment_sha') != file_sha(root / 'experiment.json')
            or protocol.get('wrapper_sha') not in set(LEGACY_FAST_HASHES) | set(RESUME_DUAL_HASHES) | current_code_hashes()
            or type(protocol.get('early_stop')) is not bool
            or (early is not None and protocol['early_stop'] != early)):
        raise RuntimeError(f'Fast cache protocol mismatch: {path}. Preserve old files; use a fresh --out or matching settings.')
    return protocol


def compare_protocol(current, previous):
    # Strict: a changed file may mean a changed physical simulation.
    if not compatible_code(current.get('code'), previous.get('code')) or current.get('xml_sha') != previous.get('xml_sha'):
        raise RuntimeError('Cache reuse refused: unrecognized code or different base XML. Preserve original files; do not edit manifests.')
    for role in ROLES:
        a, b = current['configs'][role], previous['configs'][role]
        for key in ('pad', 'evaluation', 'dual_contact'):
            if a.get(key) != b.get(key):
                raise RuntimeError(f'Cache reuse refused: {role}.{key} differs.')


class PreviousCache:
    def __init__(self, root, current, early):
        self.root = Path(root).resolve()
        self.manifest = read_json(self.root / 'experiment.json')
        compare_protocol(current, self.manifest)
        self.early = early
        self.dbs = []
        if (self.root / 'trials_fast.sqlite').is_file():
            validate_fast_manifest(self.root)
            self.dbs.append(readonly_db(self.root / 'trials_fast.sqlite'))
        if (self.root / 'trials.sqlite').is_file():
            self.dbs.append(readonly_db(self.root / 'trials.sqlite'))
        if not self.dbs:
            raise FileNotFoundError(f'No trial cache in {self.root}')
        self.objects = {(x['name'], x['sha']): x for x in self.manifest['objects']}
        self.compatible_objects = set()
        for obj in current['objects']:
            key = obj['name'], obj['sha']
            old = self.objects.get(key)
            if old is None:
                continue
            attrs = ('dims_mm', 'half_height', 'preprocess_version')
            if any(obj.get(k) != old.get(k) for k in attrs):
                continue
            if all(Path(obj[k]).is_file() and Path(old[k]).is_file() and sha(Path(obj[k])) == sha(Path(old[k])) for k in ('visual', 'hull')):
                self.compatible_objects.add(key)
        print(f'[reuse] {self.root}: {len(self.compatible_objects)}/{len(current["objects"])} compatible objects', flush=True)

    def key_for(self, configs, pair):
        old_pair = {}
        for role in ROLES:
            current = Path(pair[role]).resolve()
            try:
                rel = current.relative_to(Path(configs[role]['output_dir']).resolve())
            except ValueError:
                return None
            old = Path(self.manifest['configs'][role]['output_dir']).resolve() / rel
            if not same_pad(current, old):
                return None
            old_pair[role] = old
        return pair_key(old_pair)

    def get(self, key, obj):
        if key is None or (obj['name'], obj['sha']) not in self.compatible_objects:
            return None
        for db in self.dbs:
            row = db.execute('SELECT result FROM trials WHERE pair=? AND object=?', (key, obj['sha'] + obj['name'])).fetchone()
            if row:
                result = json.loads(row[0])
                if self.early or not result.get('early_terminated', False):
                    return result
        return None

    def close(self):
        for db in self.dbs:
            db.close()


class FastEvaluator:
    def __init__(self, out, sources, workers, early):
        self.out = Path(out).resolve()
        self.sources = [Path(x).resolve() for x in sources]
        self.workers = workers
        self.early = early
        self.pool = self.db = self.legacy_db = None
        self.old = []
        self.ready = False

    def start(self):
        current = read_json(self.out / 'experiment.json')
        protocol = dict(experiment_sha=file_sha(self.out / 'experiment.json'), early_stop=self.early,
                        wrapper_sha=file_sha(Path(__file__)))
        manifest = self.out / 'fast_execution.json'
        if manifest.exists():
            validate_fast_manifest(self.out, self.early)
        elif (self.out / 'trials_fast.sqlite').exists():
            raise RuntimeError('Unverified trials_fast.sqlite: fast_execution.json is missing.')
        # Verify source caches and the evaluator before opening a new writable DB.
        if self.early and inspect.getsource(evaluation.single_trial).count(NEEDLE) != 1:
            raise RuntimeError('Unsupported evaluation.py version for early termination.')
        if (self.out / 'trials.sqlite').is_file():
            self.legacy_db = readonly_db(self.out / 'trials.sqlite')
        for source in dict.fromkeys(self.sources):
            if source != self.out:
                self.old.append(PreviousCache(source, current, self.early))
        if manifest.exists() and read_json(manifest)['wrapper_sha'] in LEGACY_FAST_HASHES:
            backup = self.out / 'fast_execution.legacy.json'
            if not backup.exists():
                shutil.copy2(manifest, backup)
            save_json(manifest, protocol)
        elif not manifest.exists():
            save_json(manifest, protocol)
        self.db = sqlite3.connect(self.out / 'trials_fast.sqlite', timeout=30)
        self.db.execute('CREATE TABLE IF NOT EXISTS trials (pair TEXT, object TEXT, result TEXT, PRIMARY KEY(pair, object))')
        self.db.commit()
        self.ready = True
        print(f'[fast] workers={self.workers}, early_stop={self.early}', flush=True)

    def store(self, key, obj, result):
        self.db.execute('INSERT OR REPLACE INTO trials VALUES (?,?,?)', (key, obj['sha'] + obj['name'], json.dumps(result, allow_nan=False)))
        self.db.commit()

    def __call__(self, configs, pair, objects):
        if not self.ready:
            self.start()
        key = pair_key(pair)
        old_keys = [(source, source.key_for(configs, pair)) for source in self.old]
        rows = [None] * len(objects)
        missing = []
        counts = dict(fast=0, local=0, imported=0, simulated=0)
        start = time.perf_counter()
        for i, obj in enumerate(objects):
            objkey = obj['sha'] + obj['name']
            q = 'SELECT result FROM trials WHERE pair=? AND object=?'
            cached = self.db.execute(q, (key, objkey)).fetchone()
            if cached and (self.early or not json.loads(cached[0]).get('early_terminated', False)):
                result = normalized_result(json.loads(cached[0]), 'fast_cache')
                counts['fast'] += 1
            else:
                cached = self.legacy_db.execute(q, (key, objkey)).fetchone() if self.legacy_db is not None else None
                if cached:
                    result = normalized_result(json.loads(cached[0]), 'local_original_cache')
                    counts['local'] += 1
                else:
                    result = None
                    for source, old_key in old_keys:
                        value = source.get(old_key, obj)
                        if value is not None:
                            result = normalized_result(value, 'import:' + source.root.name)
                            counts['imported'] += 1
                            break
                    if result is None:
                        missing.append(i)
                        continue
                self.store(key, obj, result)
            rows[i] = {'object': obj['name'], **result}
        print(f'[cache] {Path(pair["distal"]).name}/{Path(pair["proximal"]).name}: '
              f'fast={counts["fast"]}, local={counts["local"]}, imported={counts["imported"]}, pending={len(missing)}', flush=True)
        if missing:
            if self.pool is None:
                self.pool = ProcessPoolExecutor(max_workers=self.workers, mp_context=mp.get_context('spawn'), initializer=worker_init, initargs=(self.early,))
            iterator = iter(missing)
            pending = {}
            def submit():
                i = next(iterator, None)
                if i is not None:
                    pending[self.pool.submit(worker_trial, configs, pair, objects[i])] = i
            for _ in range(min(len(missing), 2 * self.workers)):
                submit()
            last = time.perf_counter()
            while pending:
                finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                for f in finished:
                    i = pending.pop(f)
                    result = normalized_result(f.result(), 'new_simulation')
                    self.store(key, objects[i], result)
                    rows[i] = {'object': objects[i]['name'], **result}
                    counts['simulated'] += 1
                    submit()
                if time.perf_counter() - last >= 10 or not pending:
                    print(f'[evaluate] {len(objects)-len(missing)+counts["simulated"]}/{len(objects)} | new={counts["simulated"]}/{len(missing)} | {time.perf_counter()-start:.1f}s', flush=True)
                    last = time.perf_counter()
        return sum(x['score'] for x in rows), rows

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
        for source in self.old:
            source.close()
        if self.legacy_db is not None:
            self.legacy_db.close()
        if self.db is not None:
            self.db.close()


def write_csv(path, rows):
    # Mixed old/full/early-stopped rows have different fields; preserve all columns.
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)
    tmp.replace(path)




def rank_role(evaluator, configs, role, candidates, incumbent, objects, folder, elite_count):
    folder.mkdir(parents=True, exist_ok=True)
    partner = next(r for r in ROLES if r != role)
    reference = incumbent.copy()
    base_score, base_rows = evaluator(configs, reference, objects)
    write_csv(folder/'incumbent_trials.csv', base_rows)
    rows = []
    for i, candidate in enumerate(candidates):
        pair = {**reference, role: candidate}
        score, details = evaluator(configs, pair, objects)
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
    manifest_path = out/'experiment.json'
    if manifest_path.exists():
        if not compatible_manifest(manifest, read_json(manifest_path)):
            raise RuntimeError('Experiment inputs/code changed; choose new --out. Do not edit the previous manifest.')
        print('[resume] verified existing experiment; keeping experiment.json unchanged', flush=True)
    else:
        save_json(manifest_path, manifest)
    incumbent = {r:baseline(configs[r], r) for r in ROLES}
    opts = ['--device',args.device]
    if args.shap_e_dir: opts += ['--shap-e-dir', str(Path(args.shap_e_dir).resolve())]
    if args.allow_modified_mc: opts += ['--allow-modified-mc']
    if args.command == 'check':
        for obj in objects:
            result = trial(configs, incumbent, obj)
            print(obj['name'], result['status'], 'score=', result['score'], 'lift_mm=', result['lift_achieved_mm'], flush=True)
        return
    evaluator = FastEvaluator(out, args.reuse_from, args.workers, not args.full_trials)
    try:
        evaluator.start()
        completed = [int(path.parent.name.split('_')[-1]) for path in out.glob('round_*/best_pair.json')
                     if path.parent.name.split('_')[-1].isdigit()]
        if completed and args.rounds <= max(completed):
            raise ValueError('Requested rounds is below already completed rounds; increase --rounds.')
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
                flags = ['generate', '--role',role, '--config',cfg['config_path'], '--round',i,'--count',args.count,
                         '--max-attempts',args.max_attempts,*opts]
                if i: flags += ['--embedding',Path(cfg['output_dir'])/f'round_{i-1:03d}'/'next_embeddings.pt']
                run_script(Path(__file__).name, flags)
            scores = {}
            for role in ROLES:
                cfg = configs[role]; rf = Path(cfg['output_dir'])/f'round_{i:03d}'
                candidates = [p for p in sorted(rf.glob('pad_*')) if (p/'metadata.json').exists()]
                if len(candidates) != args.count:
                    raise RuntimeError(f'Expected exactly {args.count} candidates: {rf}')
                incumbent, scores[role] = rank_role(evaluator, configs, role, candidates, incumbent, objects, rf/'evaluation', args.elites)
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
    finally:
        evaluator.close()
    print('Best pair:', out/'best_pair.json')


def resolve_view_object(args, out):
    """Explicit OBJ path/folder wins; otherwise search recorded objects then default folders."""
    value = args.object
    requested = Path(value).expanduser()
    # A path with directories is explicit; don't silently substitute another mesh.
    if requested.is_absolute() or requested.parent != Path('.') or '/' in value or '\\' in value:
        if not requested.is_file() or requested.suffix.lower() != '.obj':
            raise FileNotFoundError(f'OBJ file not found: {requested}')
        return prepare_object(requested, out / 'view_cache')
    filename = requested.name if requested.suffix.lower() == '.obj' else requested.name + '.obj'
    if args.objects:
        target = Path(args.objects).expanduser() / filename
        if not target.is_file():
            raise FileNotFoundError(f'OBJ file not found: {target}')
        return prepare_object(target, out / 'view_cache')
    manifest_path = out / 'experiment.json'
    objects = read_json(manifest_path)['objects'] if manifest_path.is_file() else []
    matches = [obj for obj in objects if value in (obj['name'], Path(obj['source']).name, obj['source'])]
    if len(matches) > 1:
        raise ValueError('Ambiguous object name; specify the OBJ file path or --objects directory.')
    if matches:
        obj = matches[0]
        if all(Path(obj[key]).is_file() for key in ('visual', 'hull')):
            return obj
        source = Path(obj['source'])
        if source.is_file() and file_sha(source) == obj['sha']:
            return prepare_object(source, out / 'view_cache')
        raise FileNotFoundError('Recorded mesh cache and matching source missing; specify an OBJ path.')
    for folder in (ROOT / 'random_objects_filtered', ROOT / 'random_objects'):
        target = folder / filename
        if target.is_file():
            return prepare_object(target, out / 'view_cache')
    raise FileNotFoundError(f'Object {value} not found. Specify --object PATH or --objects DIR.')


def view(args):
    out = Path(args.out).resolve()
    configs = {r:read_config(out/f'{r}_config.json') for r in ROLES}
    if args.round is not None and (not args.best or args.round < 0):
        raise ValueError('--round requires --best and a non-negative index.')
    if int(args.baseline) + int(args.best) + int(bool(args.distal or args.proximal)) != 1:
        raise ValueError('Choose exactly one: --best, --baseline, or --distal DIR --proximal DIR.')
    if args.baseline:
        pair = {r:baseline(configs[r], r) for r in ROLES}
    elif args.best:
        best_file = out/'best_pair.json' if args.round is None else out/f'round_{args.round:03d}'/'best_pair.json'
        if not best_file.is_file():
            raise FileNotFoundError(f'Completed best pair not found: {best_file}. Finish a round or specify --round N.')
        pair = read_json(best_file)
    elif args.distal and args.proximal:
        pair = {'distal':args.distal,'proximal':args.proximal}
    else:
        raise ValueError('Provide both --distal and --proximal.')
    pair = {r:Path(pair[r]).resolve() for r in ROLES}
    obj = resolve_view_object(args, out)
    print(f'[view] distal={pair["distal"]}\n[view] proximal={pair["proximal"]}\n[view] object={obj["source"]}', flush=True)
    result = trial(configs,pair,obj, visualize=True)
    print(json.dumps(result, indent=2))
    if result['status']=='initial_overlap':
        print('Initial overlap: trial scored zero. Showing initial pose only.')


def main():
    # Delegate original generation with role-specific geometry adapter.
    if len(sys.argv)>1 and sys.argv[1]=='generate':
        import generate_pads
        if '--help' in sys.argv[2:] or '-h' in sys.argv[2:]:
            print('generate requires --role distal|proximal; remaining options:')
            sys.argv = [sys.argv[0], '--help']
            generate_pads.main()
            return
        p=argparse.ArgumentParser(add_help=False); p.add_argument('--role',choices=ROLES,required=True)
        a, rest=p.parse_known_args(sys.argv[2:]); sys.argv=[sys.argv[0],*rest]
        with role_geometry(a.role): generate_pads.main()
        return
    p=argparse.ArgumentParser(description=__doc__, epilog='Generation: python dual_pad.py generate --help'); sub=p.add_subparsers(dest='command',required=True)
    r=sub.add_parser('run', aliases=['check']); r.add_argument('--config',default='config.json'); r.add_argument('--objects',default='random_objects')
    r.add_argument('--out',default='runs_dual'); r.add_argument('--rounds',type=int,default=5); r.add_argument('--count',type=int,default=100)
    r.add_argument('--elites',type=int,default=12); r.add_argument('--limit-objects',type=int); r.add_argument('--device',default='auto')
    r.add_argument('--max-attempts',type=int,default=64,help='New attempts per unfinished pad this invocation; keeps saved pads/configuration')
    r.add_argument('--skip-invalid-objects',action='store_true',help='Exclude irreparable objects, record reasons in objects_validation.json, and evaluate only valid objects')
    r.add_argument('--shap-e-dir'); r.add_argument('--allow-modified-mc',action='store_true')
    r.add_argument('--hold',type=float,default=2.0); r.add_argument('--mass',type=float,default=.05)
    r.add_argument('--x',type=float,default=-.075); r.add_argument('--contact-time',type=float,default=.015); r.add_argument('--friction',type=float,default=1.2)
    r.add_argument('--workers', type=int, default=min(4, os.cpu_count() or 1), help='CPU simulation processes (1-61)')
    r.add_argument('--reuse-from', action='append', default=[], help='Previous experiment directory; repeatable')
    r.add_argument('--full-trials', action='store_true', help='Disable early termination')
    v=sub.add_parser('view'); v.add_argument('--out',default='runs_dual'); v.add_argument('--object',required=True); v.add_argument('--best',action='store_true')
    v.add_argument('--baseline',action='store_true'); v.add_argument('--distal'); v.add_argument('--proximal')
    v.add_argument('--objects', help='OBJ directory for view; accepts objects outside the experiment')
    v.add_argument('--round', type=int, help='Completed round index for --best')
    a=p.parse_args()
    if a.command != 'view' and not 1 <= a.workers <= 61:
        p.error('--workers must be in [1, 61]')
    if a.command != 'view' and a.max_attempts < 1:
        p.error('--max-attempts must be positive')
    (view if a.command=='view' else run)(a)

if __name__=='__main__':
    mp.freeze_support()
    main()
