"""Thin CLI dispatcher. Source-specific logic lives in separate files."""
from __future__ import annotations

import argparse
import json

from common import PROJECT_ROOT, RAW_DIR, LOG_DIR, STATE_PATH, SETTINGS
from collect_consultant import collect_consultant_calendar
from collect_open_meteo import collect_open_meteo
from collect_cbr import collect_cbr
from collect_timepad import collect_timepad
from generate_synthetic_hotel import (generate_synthetic_hotel_history, check_synthetic_inputs,
                                      InputCoverageError)


def main():
    parser = argparse.ArgumentParser(description='Hotel Business Analytics: local data collectors')
    parser.add_argument('source', nargs='?', default='status', choices=[
        'status', 'consultant', 'open-meteo', 'cbr', 'timepad', 'synthetic'
    ])
    parser.add_argument('--force', action='store_true', help='Refetch data / regenerate synthetic history')
    parser.add_argument('--month', help='Timepad YYYY-MM, текущий месяц по вчера включительно по Москве. Без параметра — завершённые месяцы.')
    parser.add_argument('--config', help='Synthetic generator JSON configuration overrides')
    parser.add_argument('--year', type=int, help='Consultant calendar year')
    parser.add_argument('--seed', type=int, default=42, help='Synthetic generator seed')
    parser.add_argument('--check-inputs', action='store_true', help='Synthetic: audit without generation')
    args = parser.parse_args()
    if args.source != 'synthetic' and (args.config or args.check_inputs or args.seed != 42):
        parser.error('Synthetic configuration and audit options require source=synthetic')
    if args.year is not None and args.source != 'consultant':
        parser.error('--year requires source=consultant')
    if args.source == 'consultant':
        response = collect_consultant_calendar(force=args.force, year=args.year)
    elif args.source == 'open-meteo':
        response = collect_open_meteo(force=args.force)
    elif args.source == 'cbr':
        response = collect_cbr(force=args.force)
    elif args.source == 'timepad':
        response = collect_timepad(args.month, force=args.force)
    elif args.source == 'synthetic':
        try:
            if args.check_inputs:
                response = {'source': 'synthetic_hotel', **check_synthetic_inputs(args.config)}
            else:
                path = generate_synthetic_hotel_history(args.seed, force=args.force, config_path=args.config)
                response = {'source': 'synthetic_hotel', 'status': 'success', 'file': str(path.relative_to(PROJECT_ROOT))}
        except InputCoverageError as exc:
            response = {'source': 'synthetic_hotel', **exc.report}
        except (ValueError, OSError) as exc:
            response = {'source': 'synthetic_hotel', 'status': 'error', 'error': str(exc)}
    else:
        response = {'project_root': str(PROJECT_ROOT), 'raw_dir': str(RAW_DIR),
                    'period': [str(SETTINGS.start_date), str(SETTINGS.end_date)],
                    'collectors': ['consultant', 'open-meteo', 'cbr', 'timepad', 'synthetic']}
    print(json.dumps(response, ensure_ascii=False, indent=2))
    if response.get('status') in ('error', 'partial', 'incomplete'):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
