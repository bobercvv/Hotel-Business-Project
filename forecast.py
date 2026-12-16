"""On-demand forecast from VS Code or the terminal. No background scheduling."""
import csv
from datetime import date, timedelta
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def show_forecast(folder, today):
    manifest = json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    cutoff = today - timedelta(days=1)
    if date.fromisoformat(manifest['end']) != cutoff:
        raise ValueError('История не дошла до вчерашнего дня по Москве. Повторите запуск.')
    with (folder/'forecast.csv').open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    data = {(date.fromisoformat(r['target_date']),r['target']):float(r['prediction']) for r in rows}
    days = [today + timedelta(days=h) for h in range(7)]
    targets = ['occupancy_pct','avg_room_price_rub','revpar_rub']
    if (len(rows)!=21 or set(data)!={(day,t) for day in days for t in targets}
            or any(r['origin_date']!=cutoff.isoformat() for r in rows)):
        raise ValueError('Даты или состав прогноза не совпадают с текущим периодом.')
    print(f'\nСинтетическая история по {cutoff:%d.%m.%Y} включительно (Москва)')
    print(f'Прогноз с {days[0]:%d.%m.%Y} по {days[-1]:%d.%m.%Y}\n')
    print('Дата          Загрузка       ADR, руб.    RevPAR, руб.')
    for day in days:
        occ, adr, rev = (data[day,t] for t in targets)
        print(f'{day:%d.%m.%Y}    {occ:7.2f}%  {adr:14.2f}  {rev:14.2f}')
    print(f'\nТаблица с интервалами — {folder / "forecast.csv"}')


def main():
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
        os.environ[name] = '1'
    sys.path.insert(0,str(ROOT/'src'))
    from daily_history import yesterday
    from forecasting.mart import publish
    print('Проверяю историю и загружаю недостающие дни по вчера включительно…',flush=True)
    state = publish(ROOT,'daily')
    if state['status']=='cached':
        print('Все данные уже получены. Использован проверенный прогноз.')
    show_forecast(ROOT/'data/mart/snapshots'/state['run_id'],yesterday()+timedelta(days=1))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        sys.exit(f'Прогноз не обновлён. {error}')
