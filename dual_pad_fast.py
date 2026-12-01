"""Fast entry point for the existing dual_pad.py (Windows-safe).
Keep dual_pad.py and padopt/* unchanged. Run this from the repository root.
Extra options: --workers 4 --reuse-from runs_dual [repeatable] --full-trials.
"""
import os
# Each simulation gets one CPU process; avoid nested BLAS thread pools.
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
import argparse
import csv
import inspect
import json
import multiprocessing as mp
import sqlite3
import sys
import time
import textwrap
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
from functools import lru_cache
import numpy as np
import dual_pad as D
from padopt import evaluation
from padopt.common import digest, file_sha, save_json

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
    exec(compile(src.replace(NEEDLE, EARLY + NEEDLE), '<dual_pad_fast:single_trial>', 'exec'), evaluation.__dict__)


def worker_init(early):
    if early:
        install_early_stop()


def worker_trial(configs, pair, obj):
    return D.trial(configs, pair, obj)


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
                   for role in D.ROLES})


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


def compare_protocol(current, previous):
    # Strict: a changed file may mean a changed physical simulation.
    for key in ('code', 'xml_sha'):
        if current.get(key) != previous.get(key):
            raise RuntimeError(f'Cache reuse refused: experiment {key} differs. Preserve original files; do not edit manifests.')
    for role in D.ROLES:
        a, b = current['configs'][role], previous['configs'][role]
        for key in ('pad', 'evaluation', 'dual_contact'):
            if a.get(key) != b.get(key):
                raise RuntimeError(f'Cache reuse refused: {role}.{key} differs.')


class PreviousCache:
    def __init__(self, root, current):
        self.root = Path(root).resolve()
        self.manifest = read_json(self.root / 'experiment.json')
        compare_protocol(current, self.manifest)
        self.db = readonly_db(self.root / 'trials.sqlite')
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
        for role in D.ROLES:
            current = Path(pair[role]).resolve()
            rel = current.relative_to(Path(configs[role]['output_dir']).resolve())
            old = Path(self.manifest['configs'][role]['output_dir']).resolve() / rel
            if not same_pad(current, old):
                return None
            old_pair[role] = old
        return pair_key(old_pair)

    def get(self, key, obj):
        if key is None or (obj['name'], obj['sha']) not in self.compatible_objects:
            return None
        row = self.db.execute('SELECT result FROM trials WHERE pair=? AND object=?', (key, obj['sha'] + obj['name'])).fetchone()
        return json.loads(row[0]) if row else None


class FastEvaluator:
    def __init__(self, out, sources, workers, early):
        self.out = Path(out).resolve()
        self.sources = [Path(x).resolve() for x in sources]
        self.workers = workers
        self.early = early
        self.pool = self.db = None
        self.old = []
        self.ready = False

    def start(self):
        current = read_json(self.out / 'experiment.json')
        protocol = dict(experiment_sha=file_sha(self.out / 'experiment.json'), early_stop=self.early,
                        wrapper_sha=file_sha(Path(__file__)))
        manifest = self.out / 'fast_execution.json'
        if manifest.exists() and read_json(manifest) != protocol:
            raise RuntimeError('Fast evaluation protocol changed. Use a fresh --out or preserve the original wrapper/options.')
        self.db = sqlite3.connect(self.out / 'trials_fast.sqlite', timeout=30)
        self.db.execute('CREATE TABLE IF NOT EXISTS trials (pair TEXT, object TEXT, result TEXT, PRIMARY KEY(pair, object))')
        for source in dict.fromkeys(self.sources):
            if source == self.out:
                continue  # local old DB is checked separately
            self.old.append(PreviousCache(source, current))
        save_json(manifest, protocol)
        if self.early:
            # Validate insertion point before scheduling workers.
            if inspect.getsource(evaluation.single_trial).count(NEEDLE) != 1:
                raise RuntimeError('Unsupported evaluation.py version for early termination.')
        self.ready = True
        print(f'[fast] workers={self.workers}, early_stop={self.early}', flush=True)

    def store(self, key, obj, result):
        self.db.execute('INSERT OR REPLACE INTO trials VALUES (?,?,?)', (key, obj['sha'] + obj['name'], json.dumps(result, allow_nan=False)))
        self.db.commit()

    def __call__(self, original_db, configs, pair, objects):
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
            if cached:
                result = normalized_result(json.loads(cached[0]), 'fast_cache')
                counts['fast'] += 1
            else:
                cached = original_db.execute(q, (key, objkey)).fetchone()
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
            source.db.close()
        if self.db is not None:
            self.db.close()


def write_csv_union(path, rows):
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


def main():
    # Original parser and round logic remain intact. For view/generate use original file.
    if len(sys.argv) < 2 or sys.argv[1] != 'run':
        print('Usage: python dual_pad_fast.py run [dual_pad.py options] --workers 4 --reuse-from runs_dual')
        print('Extra flags: --workers N, --reuse-from DIR (repeatable), --full-trials (disable early stop).')
        return
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--workers', type=int, default=min(4, os.cpu_count() or 1))
    p.add_argument('--reuse-from', action='append', default=[])
    p.add_argument('--full-trials', action='store_true')
    p.add_argument('--out', default='runs_dual')
    extra, rest = p.parse_known_args(sys.argv[2:])
    if not 1 <= extra.workers <= 61:
        p.error('--workers must be in [1, 61] (Windows process-pool limit)')
    # D.run uses its original __file__, preserving the existing manifest hashes.
    fast = FastEvaluator(extra.out, extra.reuse_from, extra.workers, not extra.full_trials)
    D.pair_score = fast
    D.write_csv = write_csv_union
    sys.argv = [str(D.ROOT / 'dual_pad.py'), 'run', '--out', extra.out, *rest]
    try:
        D.main()
    finally:
        fast.close()


if __name__ == '__main__':
    mp.freeze_support()
    main()
