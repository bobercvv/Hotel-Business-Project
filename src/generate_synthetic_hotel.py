"""Offline synthetic history with input audit and safe replacement."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import uuid

import pandas as pd

from file_access import inherit_project_access
from synthetic_inputs import fingerprint, load_inputs
from synthetic_model import VERSION, load_config, simulate, validate_history

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class InputCoverageError(ValueError):
    def __init__(self, report: dict):
        self.report = report
        super().__init__('Required input data are incomplete: ' + '; '.join(report['errors']))


def _period(start, end):
    if start is None or end is None:
        from common import SETTINGS
        start = start or str(SETTINGS.start_date)
        end = end or str(SETTINGS.end_date)
    if pd.Timestamp(start) > pd.Timestamp(end): raise ValueError('Start date exceeds end date')
    return str(pd.Timestamp(start).date()), str(pd.Timestamp(end).date())


def _context(root, config_path, start, end, seed):
    config = load_config(root, config_path)
    reference = json.loads((root / 'config/synthetic_market_reference.json').read_text(encoding='utf-8'))
    bundle = load_inputs(root, start, end, config)
    training_reference = {k: reference[k] for k in ['segment', 'calibration_year', 'target_occupancy_pct',
                                                  'target_weighted_adr_rub', 'level_source', 'seasonality_source']}
    spec = {'generator_version': VERSION, 'seed': seed, 'period': [start, end],
            'parameters': config, 'reference': training_reference, 'input_sha256': bundle.files,
            'reference_file_sha256': fingerprint(root / 'config/synthetic_market_reference.json'),
            'code_sha256': {name: fingerprint(Path(__file__).parent / name) for name in
                            ['generate_synthetic_hotel.py', 'synthetic_inputs.py', 'synthetic_model.py', 'file_access.py']}}
    key = hashlib.sha256(json.dumps(spec, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()
    return config, reference, bundle, spec, key


def check_synthetic_inputs(config_path=None, *, project_root=None, start=None, end=None):
    root = (Path(project_root) if project_root else PROJECT_ROOT).resolve()
    start, end = _period(start, end)
    report = load_inputs(root, start, end, load_config(root, config_path)).report()
    report.update(generator_version=VERSION, period=[start, end])
    return report


def _output_paths(root):
    return {'history': root / 'data/raw/synthetic_hotel/hotel_history.csv',
            'features': root / 'data/processed/synthetic_generation/features.csv',
            'diagnostics': root / 'data/diagnostics/synthetic_generation/diagnostics.csv'}


def _cache_valid(root, path, metadata, key, start, end):
    try:
        meta = json.loads(metadata.read_text(encoding='utf-8'))
        if meta.get('generation_key') != key or meta.get('generator_version') != VERSION or meta.get('status') != 'complete': return False
        hashes = meta['artifact_sha256']
        if not {str(p.relative_to(root)).replace('\\', '/') for p in _output_paths(root).values()}.issubset(hashes): return False
        for rel, digest in hashes.items():
            artifact = (root / rel).resolve()
            if not artifact.is_relative_to(root.resolve()) or not artifact.is_file() or fingerprint(artifact) != digest: return False
        history = pd.read_csv(path)
        validate_history(history)
        return history.date.iloc[0] == start and history.date.iloc[-1] == end
    except (OSError, ValueError, KeyError, TypeError): return False


def _commit(root, outputs, metadata_path, metadata):
    """Stage, backup and replace; restore previous files if any replacement fails."""
    root = root.resolve()
    if any(not p.resolve().is_relative_to(root) for p in [*outputs, metadata_path]):
        raise ValueError('All output paths must remain inside the project')
    destination = metadata_path.parent
    destination.mkdir(parents=True, exist_ok=True)
    previous = [p for p in [*outputs, metadata_path] if p.exists()]
    backup = None
    if previous:
        name = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:8]
        backup = destination / 'backups' / name
        for path in previous:
            target = backup / path.relative_to(root)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            inherit_project_access(target)
    metadata['backup_directory'] = str(backup.relative_to(root)).replace('\\', '/') if backup else None
    payloads = dict(outputs)
    payloads[metadata_path] = json.dumps(metadata, indent=2, ensure_ascii=False).encode('utf-8')
    changed = []
    with tempfile.TemporaryDirectory(prefix='.generation_stage_', dir=destination) as stage:
        if not Path(stage).resolve().is_relative_to(root): raise ValueError('Invalid staging directory')
        staged = {}
        for i, (path, data) in enumerate(payloads.items()):
            tmp = Path(stage) / str(i); tmp.write_bytes(data); staged[path] = tmp
        try:
            # Metadata is the last replacement and marks the bundle complete.
            for path, tmp in staged.items():
                path.parent.mkdir(parents=True, exist_ok=True)
                os.replace(tmp, path); changed.append(path)
                inherit_project_access(path, refresh=True)
        except BaseException:
            for path in reversed(changed):
                if path in previous: shutil.copy2(backup / path.relative_to(root), path)
                else: path.unlink(missing_ok=True)
            raise


def _csv_bytes(frame):
    return frame.to_csv(index=False, date_format='%Y-%m-%d').encode('utf-8')


def generate_synthetic_hotel_history(seed: int = 42, force: bool = False, *, config_path=None,
                                     project_root=None, start=None, end=None) -> Path:
    root = (Path(project_root) if project_root else PROJECT_ROOT).resolve()
    start, end = _period(start, end)
    config, reference, bundle, spec, key = _context(root, config_path, start, end, seed)
    if bundle.errors: raise InputCoverageError(bundle.report())
    paths = _output_paths(root)
    path = paths['history']; metadata_path = path.with_suffix('.meta.json')
    if not force and _cache_valid(root, path, metadata_path, key, start, end): return path
    if path.exists() and not force:
        raise FileExistsError('Existing history is not a matching v2 result. Use synthetic --force after input checks; the old file will be backed up.')
    result = simulate(bundle.features, config, reference, seed)
    outputs = {paths['history']: _csv_bytes(result.history), paths['features']: _csv_bytes(result.features),
               paths['diagnostics']: _csv_bytes(result.diagnostics)}
    metadata = {**spec, 'generation_key': key, 'status': 'complete', 'calibration': result.calibration,
                'saved_at_utc': datetime.now(timezone.utc).isoformat(), 'input_report': bundle.report(),
                'artifact_sha256': {str(p.relative_to(root)).replace('\\', '/'): hashlib.sha256(b).hexdigest() for p, b in outputs.items()},
                'diagnostics_warning': 'Latent demand, noise and reference prices are not forecast features. Observed future weather is unavailable to a forecast.'}
    _commit(root, outputs, metadata_path, metadata)
    return path


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--config')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--check-inputs', action='store_true')
    args = parser.parse_args()
    try:
        if args.check_inputs:
            report = check_synthetic_inputs(args.config)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            if report['status'] != 'ready': raise SystemExit(1)
        else: print(generate_synthetic_hotel_history(args.seed, args.force, config_path=args.config))
    except InputCoverageError as exc:
        print(json.dumps(exc.report, ensure_ascii=False, indent=2)); raise SystemExit(1)
    except (ValueError, OSError) as exc:
        print(json.dumps({'status': 'error', 'error': str(exc)}, ensure_ascii=False)); raise SystemExit(1)


if __name__ == '__main__': main()
