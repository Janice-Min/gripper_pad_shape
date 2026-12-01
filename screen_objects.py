"""Screen existing round-0 object trials without rerunning MuJoCo."""
import argparse
import csv
import shutil
from collections import Counter
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', default='runs_dual')
    p.add_argument('--objects', default='random_objects')
    p.add_argument('--round', type=int, default=0)
    p.add_argument('--copy', action='store_true', help='Copy retained OBJ files')
    p.add_argument('--out', default='random_objects_filtered')
    a = p.parse_args()
    run = Path(a.run)
    objects = {f.stem: f for f in sorted(Path(a.objects).glob('*.obj'))}
    if not objects:
        p.error('No OBJ files found')
    names = set(objects)
    stats = {name: Counter() for name in objects}
    used, skipped = [], []
    counts = Counter()
    for role in ('distal', 'proximal'):
        folder = run / role / f'round_{a.round:03d}' / 'evaluation'
        files = sorted(folder.glob('pad_*_trials.csv'))
        if (folder / 'incumbent_trials.csv').is_file():
            files.append(folder / 'incumbent_trials.csv')
        for f in files:
            try:
                with f.open(encoding='utf-8-sig', newline='') as stream:
                    rows = list(csv.DictReader(stream))
                if len(rows) != len(names) or {r['object'] for r in rows} != names:
                    raise ValueError('incomplete or different object set')
                parsed = [(r['object'], float(r['score']), r['status']) for r in rows]
                if any(score not in (0, 1) or (score == 1 and status != 'ok') for _, score, status in parsed):
                    raise ValueError('expected binary score with valid success status')
            except (OSError, ValueError, KeyError, TypeError) as exc:
                skipped.append((str(f), str(exc)))
                continue
            used.append(str(f))
            counts[role + ('_baseline' if f.name == 'incumbent_trials.csv' else '_candidate')] += 1
            for name, score, status in parsed:
                s = stats[name]
                s['evaluations'] += 1
                s['successes'] += int(score)
                s['ok_trials'] += int(status == 'ok')
                s['initial_overlap'] += int(status == 'initial_overlap')
                s['other_invalid'] += int(status not in ('ok', 'initial_overlap'))
    if not used:
        raise SystemExit('No complete matching trial CSVs found. Nothing excluded.')
    if not counts['distal_candidate']:
        raise SystemExit('No complete distal candidate CSVs found. Nothing excluded.')
    failed = [n for n, s in stats.items() if s['successes'] == 0]
    kept = [n for n, s in stats.items() if s['successes'] > 0]
    report = run / f'object_screening_round_{a.round:03d}'
    report.mkdir(parents=True, exist_ok=True)
    fields = ['object', 'evaluations', 'successes', 'failures', 'ok_trials', 'initial_overlap', 'other_invalid', 'decision']
    with (report / 'object_summary.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=fields)
        w.writeheader()
        for n, s in stats.items():
            w.writerow(dict(object=n, evaluations=s['evaluations'], successes=s['successes'],
                            failures=s['evaluations']-s['successes'], ok_trials=s['ok_trials'],
                            initial_overlap=s['initial_overlap'], other_invalid=s['other_invalid'],
                            decision='keep' if s['successes'] else 'exclude'))
    for filename, group in [('always_failed.txt', failed), ('retained.txt', kept)]:
        (report / filename).write_text(''.join(f'{n}.obj\n' for n in group), encoding='utf-8')
    (report / 'used_trial_files.txt').write_text('\n'.join(used)+'\n', encoding='utf-8')
    (report / 'skipped_trial_files.txt').write_text(''.join(f'{f}: {reason}\n' for f, reason in skipped), encoding='utf-8')
    print('Complete CSVs:', dict(counts), 'Skipped:', len(skipped))
    print(f'Total={len(objects)} | Always failed={len(failed)} | Retained={len(kept)}')
    print('All initial overlaps:', sum(stats[n]['initial_overlap'] == stats[n]['evaluations'] for n in failed))
    print('Reports:', report.resolve())
    if a.copy:
        if not kept:
            raise SystemExit('No objects to copy; inspect report first.')
        target = Path(a.out)
        if target.exists():
            raise SystemExit(f'Output already exists: {target}. Choose another --out; no files overwritten.')
        target.mkdir(parents=True)
        for n in kept:
            shutil.copy2(objects[n], target / objects[n].name)
        print(f'Copied {len(kept)} OBJ files to {target.resolve()}')


if __name__ == '__main__':
    main()
