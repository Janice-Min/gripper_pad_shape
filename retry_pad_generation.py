"""기존 dual_pad 실험의 중단된 Shap-E 후보 생성 복구.

예: python retry_pad_generation.py --out runs_dual_filtered_100 --role proximal --round 1 --device cuda --attempts 32
원본 generate_pads.py, config, experiment.json은 수정하지 않는다.
유효성/중복 검사와 조건 임베딩은 유지하고 재시도 상한만 실행 중 늘린다.
"""
import argparse
import hashlib
import inspect
import json
from datetime import datetime, timezone
from pathlib import Path
import sys
import textwrap


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True)
    p.add_argument('--role', choices=['distal', 'proximal'], required=True)
    p.add_argument('--round', type=int, required=True)
    p.add_argument('--attempts', type=int, default=32)
    p.add_argument('--device', default='cuda')
    p.add_argument('--shap-e-dir')
    p.add_argument('--allow-modified-mc', action='store_true')
    a = p.parse_args()
    if a.round < 0 or not 1 <= a.attempts <= 100:
        p.error('--round >= 0 and 1 <= --attempts <= 100 required')
    import dual_pad
    import generate_pads
    from padopt.common import read_config
    out = Path(a.out).resolve()
    config = out / f'{a.role}_config.json'
    cfg = read_config(config)
    original = int(cfg['generation']['max_attempts_per_candidate'])
    if a.attempts <= original:
        p.error(f'--attempts must exceed original limit {original}')
    folder = Path(cfg['output_dir']) / f'round_{a.round:03d}'
    if not (folder / 'run.json').is_file():
        p.error(f'Existing generation run not found: {folder / "run.json"}')
    if (out / f'round_{a.round:03d}' / 'best_pair.json').exists():
        p.error('This round is already completed; recovery is not needed.')
    embedding = Path(cfg['output_dir']) / f'round_{a.round-1:03d}' / 'next_embeddings.pt' if a.round else None
    if embedding is not None and not embedding.is_file():
        p.error(f'Missing previous embedding: {embedding}')
    source = textwrap.dedent(inspect.getsource(generate_pads.main))
    old = 'range(cfg["generation"]["max_attempts_per_candidate"])'
    if source.count(old) != 1:
        raise RuntimeError('Unsupported generate_pads.py; retry loop not uniquely found.')
    patched = source.replace(old, f'range({a.attempts})', 1)
    exec(compile(patched, '<retry_pad_generation>', 'exec'), generate_pads.__dict__)
    flags = ['generate_pads.py', '--config', str(config), '--round', str(a.round), '--count', str(cfg['generation']['count']), '--device', a.device]
    if embedding is not None:
        flags += ['--embedding', str(embedding)]
    if a.shap_e_dir:
        flags += ['--shap-e-dir', str(Path(a.shap_e_dir).resolve())]
    if a.allow_modified_mc:
        flags += ['--allow-modified-mc']
    record = {'utc': datetime.now(timezone.utc).isoformat(), 'role': a.role, 'round': a.round,
              'original_attempt_limit': original, 'recovery_attempt_limit': a.attempts,
              'generator_sha256': hashlib.sha256(Path(generate_pads.__file__).read_bytes()).hexdigest(),
              'note': 'Only retry budget changed in memory; original generation signature retained.'}
    with (folder / 'recovery_attempts.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(record) + '\n')
    print(f'[recovery] {a.role} round {a.round}: attempt limit {original} -> {a.attempts}', flush=True)
    saved_argv = sys.argv
    try:
        sys.argv = flags
        with dual_pad.role_geometry(a.role):
            generate_pads.main()
    finally:
        sys.argv = saved_argv


if __name__ == '__main__':
    main()
