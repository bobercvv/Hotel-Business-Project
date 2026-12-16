"""Display signed contributions from the same snapshot as the seven-day forecast."""
import hashlib
import json
from math import exp, expm1, fsum, isclose

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

OCC, ADR, REV = 'occupancy_pct', 'avg_room_price_rub', 'revpar_rub'
GROUPS = {'occupancy':'История загрузки', 'price':'История ADR', 'season':'Сезонность по месяцам',
          'calendar':'День недели и календарь', 'weather':'Погода в прошлом', 'economy':'Показатели ЦБ'}
TEAL, ORANGE = '#007d73', '#bd501a'


def fmt(x, signed=False, digits=2):
    text = f'{x:+,.{digits}f}' if signed else f'{x:,.{digits}f}'
    return text.replace(',', ' ').replace('.', ',')


def ridge_view(record, prediction):
    adr = record['target'] == ADR
    unit = '%' if adr else 'п. п.'
    terms = pd.DataFrame(record['terms'])
    terms['impact'] = terms.z * terms.coefficient
    groups = {GROUPS[key]: fsum(g.impact) for key, g in terms.groupby('group')}
    intercept = record['intercept']
    total = fsum(groups.values())
    raw = intercept + total
    result = exp(raw) if adr else min(100., max(0., raw))
    if not isclose(prediction, result, abs_tol=1e-9):
        st.error('Сумма вкладов не согласуется с прогнозом. Проверьте снимок.')
        return
    effects = {k: 100 * expm1(v) if adr else v for k, v in groups.items()}
    ranked = sorted(effects.items(), key=lambda pair: pair[1])
    a, b, c = st.columns(3)
    a.metric('База модели', fmt(exp(intercept) if adr else intercept) + (' ₽' if adr else ' %'))
    b.metric('Все группы вместе', fmt(100 * expm1(total) if adr else total, True) + ' ' + unit)
    c.metric('Прогноз', fmt(prediction) + (' ₽' if adr else ' %'))
    st.caption('База — значение при нулевых стандартизированных признаках для этого горизонта. '
               'Она зависит от обучающей выборки и не равна значению за вчера.')
    if adr:
        st.caption('Ridge прогнозирует логарифм ADR. На графике каждый вклад переведён в проценты от базы. '
                   'Множители групп перемножаются, складывать проценты нельзя.')
    elif raw != result:
        st.warning(f'До ограничения загрузки диапазоном 0–100 % модель дала {fmt(raw)} %.')
    lines = []
    for (label, value), sign, verb in [(ranked[-1], 1, 'повышает'), (ranked[0], -1, 'снижает')]:
        if sign * value > 0:
            lines.append(f'Сильнее всего прогноз {verb} группа «{label}» ({fmt(value, True)} {unit}).')
    st.write(' '.join(lines) or 'Вклады всех групп равны нулю.')
    values = [v for _, v in ranked]
    fig = go.Figure(go.Bar(x=values, y=[k for k, _ in ranked], orientation='h',
                           marker_color=[TEAL if v >= 0 else ORANGE for v in values],
                           text=[fmt(v, True) for v in values], textposition='outside',
                           hovertemplate='%{y} · %{text} '+unit+'<extra></extra>'))
    limit = max(.01, max(map(abs, values))) * 1.35
    fig.update_xaxes(range=[-limit,limit], zeroline=True, zerolinecolor='#8096a3',
                     title='Относительное изменение ADR, %' if adr else 'Вклад в загрузку, п. п.')
    fig.update_layout(height=310, margin=dict(t=8,b=10,l=5,r=12), yaxis_automargin=True)
    st.plotly_chart(fig, width='stretch', config={'displayModeBar':False}, key='factors_'+record['target'])
    with st.expander('Проверить расчёт по признакам · '+('ADR' if adr else 'загрузка')):
        scale = 'логарифма ADR' if adr else 'загрузки'
        st.write(f'Расчёт {scale} до обратного преобразования или ограничения. '
                 f'Свободный член {fmt(intercept, digits=6)} плюс сумма вкладов '
                 f'({fmt(total, True, 6)}) даёт {fmt(raw, digits=6)}.')
        st.caption('Вклад = коэффициент × стандартизированное значение z. '
                   'Пропуски заполнены медианами обучения. Индикаторы missingindicator_ входят в группу '
                   'своего признака. Строки упорядочены по модулю вклада.')
        terms['group'] = terms.group.map(GROUPS)
        terms = terms.sort_values('impact', key=abs, ascending=False)
        st.dataframe(terms.rename(columns={'feature':'Признак', 'group':'Группа', 'coefficient':'Коэффициент',
                                           'impact':'Вклад в ln(ADR)' if adr else 'Вклад, п. п.'}).round(7),
                     hide_index=True, width='stretch')


def explanation_view(folder, info, tables, target, today):
    st.subheader('Из чего складывается прогноз')
    if not tables or 'explanations.json' not in info.get('files', {}):
        st.info('В снимке нет объяснений. Для их расчёта выполните офлайн-обновление src/run_analytics.py refresh.')
        return
    try:
        payload = (folder/'explanations.json').read_bytes()
        if hashlib.sha256(payload).hexdigest() != info['files']['explanations.json']:
            raise ValueError('Контрольная сумма объяснений не совпала.')
        data = json.loads(payload)
        if data['run_id'] != info['run_id']:
            raise ValueError('Объяснения относятся к другому прогнозу.')
    except (OSError, ValueError, KeyError) as error:
        st.error(f'Объяснения недоступны. {error}')
        return
    fc = tables['forecast']
    days = sorted(fc.target_date.dt.date.unique())
    labels = [d.strftime('%d.%m.%Y') for d in days]
    default = next((i for i,d in enumerate(days) if d >= today), 0)
    label = st.selectbox('Дата объясняемого прогноза', labels, index=default, key='why_'+info['run_id'])
    day = days[labels.index(label)]
    forecast = fc[fc.target_date.dt.date.eq(day)].set_index('target').prediction
    st.caption('Используется прогноз на семь дней. Фильтры истории выше на него не влияют. '
               'Показаны связи внутри модели. Они не доказывают причинного влияния факторов.')
    if target == REV:
        st.write(f'**RevPAR {fmt(forecast[REV])} ₽** = ADR {fmt(forecast[ADR])} ₽ × '
                 f'загрузка {fmt(forecast[OCC])} % / 100. Расчёт выполнен до округления.')
    for t in ((OCC, ADR) if target == REV else (target,)):
        record = next(r for r in data['records'] if r['date'] == day.isoformat() and r['target'] == t)
        title, unit = ('Загрузка', '%') if t == OCC else ('ADR', '₽')
        name = record['model']
        if name == 'ridge':
            st.markdown(f'**{title} · Ridge · горизонт {record["horizon"]} дн.**')
            ridge_view(record, forecast[t])
        elif name == 'naive':
            previous = pd.Timestamp(record['previous']).strftime('%d.%m.%Y')
            st.write(f'**{title} · сезонный прогноз** повторяет факт за тот же день недели '
                     f'семью днями ранее, {previous} — {fmt(record["value"])} {unit}.')
        else:
            st.info(f'{title} · градиентный бустинг · {fmt(forecast[t])} {unit}. '
                    'Для деревьев линейное разложение Ridge неприменимо. Вклады не рассчитаны.')
    st.caption('Для моделей с внешними признаками доступны только прошедшая погода и показатели ЦБ с задержкой. '
               'Timepad участвует в генерации истории и анализе спроса, в признаки прогноза не входит.')
