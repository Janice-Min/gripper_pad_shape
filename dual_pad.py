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


def prepare_objects(folder, out, limit):
    """Validate all source meshes, center them, keep original SI dimensions.
    Collision uses one convex hull; visual geometry retains the original shape.
    """
    import trimesh
    files = sorted(p for p in Path(folder).glob('*.obj') if p.is_file())
    if not files:
        raise ValueError('No OBJ files in --objects')
    if limit is None and len(files) != 500:
        raise ValueError(f'Expected 500 OBJ files, found {len(files)}; use --limit-objects for a smoke test')
    if limit is not None:
        if limit < 1 or limit > len(files):
            raise ValueError('Invalid object limit')
        files = files[:limit]
    target = out / 'objects_cache'
    target.mkdir(parents=True, exist_ok=True)
    records = []
    for p in files:
        sha = file_sha(p)
        visual = target / f'{p.stem}_{sha[:12]}.obj'
        hull_path = target / f'{p.stem}_{sha[:12]}_hull.obj'
        meta = visual.with_suffix('.json')
        if meta.exists() and visual.exists() and hull_path.exists():
            record = json.loads(meta.read_text(encoding='utf-8'))
        else:
            mesh = trimesh.load(p, force='mesh', process=True)
            if len(mesh.vertices) < 4 or len(mesh.faces) < 4 or not np.isfinite(mesh.vertices).all():
                raise ValueError(f'Invalid mesh: {p}')
            mesh.remove_unreferenced_vertices()
            dims = mesh.extents
            if np.any(dims < .01-1e-6) or np.any(dims > .1+1e-6):
                raise ValueError(f'{p}: expected metre coordinates with 10–100 mm dimensions, got {dims*1000}')
            mesh.apply_translation(-mesh.bounds.mean(axis=0))
            hull = mesh.convex_hull
            if not hull.is_volume or hull.volume <= 0:
                raise ValueError(f'Invalid convex hull: {p}')
            mesh.export(visual)
            hull.export(hull_path)
            record = dict(name=p.stem, source=str(p.resolve()), sha=sha, visual=str(visual.resolve()),
                          hull=str(hull_path.resolve()), half_height=float(mesh.extents[2]/2),
                          dims_mm=(dims*1000).tolist(), watertight=bool(mesh.is_watertight))
            save_json(meta, record)
        records.append(record)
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
    objects = prepare_objects(args.objects, out, args.limit_objects)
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
    r.add_argument('--shap-e-dir'); r.add_argument('--allow-modified-mc',action='store_true')
    r.add_argument('--hold',type=float,default=2.0); r.add_argument('--mass',type=float,default=.05)
    r.add_argument('--x',type=float,default=-.075); r.add_argument('--contact-time',type=float,default=.015); r.add_argument('--friction',type=float,default=1.2)
    v=sub.add_parser('view'); v.add_argument('--out',default='runs_dual'); v.add_argument('--object',required=True); v.add_argument('--best',action='store_true')
    v.add_argument('--baseline',action='store_true'); v.add_argument('--distal'); v.add_argument('--proximal')
    a=p.parse_args(); (view if a.command=='view' else run)(a)

if __name__=='__main__': main()
