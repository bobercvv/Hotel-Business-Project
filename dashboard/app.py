"""Read-only Moscow hotel dashboard. No fitting or ingestion."""
import sys
import hashlib
from io import BytesIO
from datetime import datetime, timedelta
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MART = ROOT/'data/mart'
TZ = ZoneInfo('Europe/Moscow')
OCC, ADR, REV = 'occupancy_pct', 'avg_room_price_rub', 'revpar_rub'
TITLES = {OCC:'Загрузка', ADR:'Цена проданного номера · ADR', REV:'Доход на доступный номер · RevPAR'}
MODELS = {'ridge':'Ridge', 'boost':'Градиентный бустинг', 'naive':'Сезонный прогноз'}
DAYS = ['Пн','Вт','Ср','Чт','Пт','Сб','Вс']
MONTHS = 'Янв Фев Мар Апр Май Июн Июл Авг Сен Окт Ноя Дек'.split()
INK, TEAL, ORANGE = '#284967', '#007d73', '#cf5b1e'
st.set_page_config(page_title='Гостиница · Москва', layout='wide', page_icon='🏨')
st.html("""<style>
    .stMainBlockContainer {padding-top: 3rem; max-width: 1440px}
    h1 {font-size: 2rem !important; padding: 0 !important}
    div[data-testid="stMetric"] {background: #f3f8f8; border-top: 3px solid #007d73}
    div[data-testid="stVerticalBlock"] {gap: .65rem}
</style>""")


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


@st.cache_data(max_entries=3, show_spinner=False)
def snapshot(folder, run_id, info, version):
    def checked(filename):
        payload = (folder/filename).read_bytes()
        if hashlib.sha256(payload).hexdigest() != info['files'][filename]:
            raise ValueError(f'Нарушена целостность файла {filename}')
        return payload

    facts = pd.read_csv(BytesIO(checked('facts.csv')), parse_dates=['date'])
    tables = {}
    if info['mode'] == 'refresh':
        for name in ('forecast','backtest','metrics'):
            tables[name] = pd.read_csv(BytesIO(checked(name+'.csv')),
                                       parse_dates=[] if name=='metrics' else ['origin_date','target_date'])
        if not tables['forecast'].run_id.eq(run_id).all():
            raise ValueError('Прогноз относится к другой версии витрины')
    return info, facts, json.loads(checked('eda_summary.json')), tables


def load_snapshot(folder, run_id):
    info = read(folder/'manifest.json')
    if info['run_id'] != run_id or info['mode'] not in ('mart','refresh'):
        raise ValueError('Версия витрины не совпадает с указателем')
    names = ['facts.csv','eda_summary.json']
    if info['mode'] == 'refresh':
        names.extend(['forecast.csv','metrics.csv','backtest.csv'])
    version = [(folder/name).stat().st_mtime_ns for name in names]
    return snapshot(folder, run_id, info, version)


def date(value):
    return pd.Timestamp(value).strftime('%d.%m.%Y')


def stamp(value):
    return pd.Timestamp(value).strftime('%d.%m.%Y %H:%M')


def model(value):
    return ' × '.join(MODELS.get(v, v) for v in value.split(' × '))


def number(value, t):
    return (f'{value:,.1f} %' if t == OCC else f'{value:,.0f} ₽').replace(',', ' ')


def chart(fig, unit, height=325):
    fig.update_layout(height=height, hovermode='x unified', margin=dict(l=8,r=12,t=12,b=10),
                      legend=dict(orientation='h', y=1.03, yanchor='bottom'), yaxis_title=unit,
                      font=dict(family='Segoe UI, sans-serif', size=13))
    fig.update_yaxes(gridcolor='rgba(120,140,155,.18)', zeroline=False)
    st.plotly_chart(fig, width='stretch', config={'displayModeBar':False})


def timeline(fact, fc, t):
    fig = go.Figure()
    if not fc.empty:
        for col in ('upper','lower'):
            fig.add_scatter(x=fc.target_date, y=fc[col], mode='lines', line_width=0,
                            fill='tonexty' if col=='lower' else None, fillcolor='rgba(215,106,38,.17)',
                            name='Эмпирический интервал 90 %', showlegend=col=='lower', hoverinfo='skip')
    fig.add_scatter(x=fact.date, y=fact[t], mode='lines+markers', name='Факт',
                    line_color=TEAL, marker_size=4)
    if not fc.empty:
        fig.add_scatter(x=fc.target_date, y=fc.prediction, mode='lines+markers',
                        name='Прогноз', line_color=ORANGE, marker_size=6)
    fig.update_xaxes(tickformat='%d.%m.%y', hoverformat='%d.%m.%Y')
    chart(fig, '%' if t == OCC else '₽')


def overview(d, t, tables, info):
    if not d.empty:
        st.caption('Показатели на '+date(d.date.iloc[-1])+' · последний день выбранного периода и типа дня.')
    if not d.empty:
        for col, (key, title) in zip(st.columns(3), TITLES.items()):
            col.metric(title, number(d[key].iloc[-1], key), border=True)
    else:
        st.info('В выбранном периоде таких дней нет.')
    fc = tables.get('forecast', pd.DataFrame())
    if not fc.empty:
        fc = fc[fc.target.eq(t)]
    st.subheader(TITLES[t])
    st.caption('Факт зависит от периода и типа дня. Прогноз всегда охватывает все семь дат. Показатель общий.')
    timeline(d, fc, t)
    if fc.empty:
        st.info('Прогноз ещё не рассчитан.')
        return
    st.subheader('Семь дней после последнего факта')
    st.caption(f'Только выбранный показатель · {model(info["selected"][t])} · '
               'границы откалиброваны на последнем полном месяце. Покрытие 90 % не гарантировано.')
    frame = pd.DataFrame({'Дата':fc.target_date.dt.strftime('%d.%m.%Y'), 'День':fc.target_date.dt.weekday.map(dict(enumerate(DAYS)))})
    for key, name in [('prediction','Прогноз'),('lower','Нижняя граница'),('upper','Верхняя граница')]:
        frame[name] = fc[key].map(lambda v:number(v,t))
    st.dataframe(frame, hide_index=True, width='stretch')
    low, high = (fc.loc[getattr(fc.prediction, fun)()] for fun in ('idxmin','idxmax'))
    st.write(f'Минимум недели · {date(low.target_date)} — {number(low.prediction,t)}. '
             f'Максимум · {date(high.target_date)} — {number(high.prediction,t)}.')
    if t == REV:
        st.caption('RevPAR = ADR × загрузка / 100. Интервал рассчитан по ошибкам произведения.')


def demand(d, t, eda):
    st.subheader('Когда показатель выше?')
    st.caption('Оба профиля учитывают период, тип дня и показатель. Столбцы показывают средние дневные значения, n — число дней.')
    if d.empty:
        st.info('Выберите другой тип дня или период.')
    else:
        for col, labels, group in zip(st.columns(2), [DAYS, MONTHS], [d.date.dt.weekday, d.date.dt.month-1]):
            g = d.groupby(group)[t].agg(['mean','size'])
            with col:
                fig = go.Figure(go.Bar(x=[labels[i] for i in g.index], y=g['mean'], marker_color=TEAL,
                                       text=['n='+str(v) for v in g['size']], textposition='outside',
                                       cliponaxis=False, hovertemplate='%{y:.2f} · %{text}<extra></extra>'))
                fig.update_yaxes(range=[0, max(1,g['mean'].max()*1.18)])
                chart(fig, '%' if t==OCC else '₽', 270)
    st.subheader('С чем меняется спрос?')
    st.caption('Вся история, без фильтров · корреляция Пирсона в тот же день и после вычитания значений недельной давности.')
    factors = {'temperature_mean':'Температура', 'events_count':'Карточки Timepad', 'usd_rub':'Курс доллара'}
    corr = pd.DataFrame(eda['correlations'])
    rows = []
    for (key,factor), g in corr[corr.lag.eq(0) & corr.factor.isin(factors)].groupby(['target','factor']):
        pair = g.set_index('mode')
        rows.append({'Показатель':'ADR' if key==ADR else 'Загрузка', 'Фактор':factors[factor],
                     'Уровни':pair.at['levels','pearson'], 'n':pair.at['levels','n'],
                     'Изменения':pair.at['weekly_difference','pearson'], 'n пар':pair.at['weekly_difference','n']})
    st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width='stretch')
    st.caption('Общая сезонность может усиливать связь. Корреляция не доказывает причинность. '
               'Карточки Timepad не измеряют посещаемость и исключены из прогноза.')
    with st.expander('Полнота и необычные дни · вся история'):
        st.write(f'Дней в непрерывном ряду — {eda["days"]}. Флаги служат для диагностики, все дни сохранены.')
        for key, label in TITLES.items():
            n = next(r['missing'] for r in eda['missing'] if r['column']==key)
            flags = eda['flags'][key+'_mad28']
            st.write(f'{label} · пропусков {n}, за пределами 1,5 IQR — {eda["flags"][key+"_iqr"]["flagged"]}, '
                     f'флагов MAD за 28 дней — {flags["flagged"]} из {flags["n"]}.')


def score_table(frame, unit):
    labels = {'model_id':'Модель', 'category':'Тип дня', 'month':'Месяц', 'dates':'Дат',
              'n':'Прогнозов', 'horizons':'Горизонтов', 'mae':'MAE', 'rmse':'RMSE',
              'bias':'Bias', 'coverage':'Покрытие, %', 'mean_width':'Ширина',
              'improvement_pct':'Снижение MAE, %'}
    frame = frame.copy()
    if 'model_id' in frame:
        frame['model_id'] = frame.model_id.map(model)
    frame['coverage'] *= 100
    cols = [k for k in labels if k in frame]
    st.dataframe(frame[cols].rename(columns=labels).round(2), hide_index=True, width='stretch',
                 column_config={k:st.column_config.NumberColumn(help=f'В {unit}') for k in ('MAE','RMSE','Bias','Ширина')})


def observations(rows, unit):
    data = pd.DataFrame({'Дата':rows.target_date.dt.strftime('%d.%m.%Y'),
                         'Горизонт, дн.':rows.horizon, 'Прогноз':rows.prediction, 'Факт':rows.actual,
                         'Ошибка':rows.error, '|Ошибка|':rows.absolute, 'Нижняя':rows.lower,
                         'Верхняя':rows.upper, 'В интервале':rows.covered.map({True:'Да', False:'Нет'})})
    st.caption(f'Значения и границы в {unit} · ошибка = прогноз − факт. Границы включены.')
    st.dataframe(data.round(2), hide_index=True, width='stretch')


def quality(t, tables, info, facts):
    if not tables:
        st.info('Прогноз ещё не рассчитан.')
        return
    from src.decision_support import backtest_analysis as bt
    hold = info['holdout']
    unit = 'п. п.' if t == OCC else '₽'
    value_unit = '%' if t == OCC else '₽'
    st.subheader('Ретроспективная проверка')
    st.caption(f'Обучение по {date(hold["fit_end"])} · калибровка с {date(hold["calibration_start"])} '
               f'по {date(hold["calibration_end"])} · каждый день новый прогноз при фиксированной модели.')
    try:
        rows = bt.prepare(tables['backtest'], facts, t)
    except (ValueError, KeyError) as exc:
        st.error(f'Проверка недоступна. {exc}')
        return
    winner = info['selected'][t]
    names = [winner] + sorted(set(rows.model_id)-{winner})
    start, end = rows.target_date.min().date(), rows.target_date.max().date()
    a, b, c = st.columns([1.2, 1, 1])
    dates = a.date_input('Период по прогнозируемым датам', (start,end), min_value=start, max_value=end,
                         format='DD.MM.YYYY', key='holdout_'+info['run_id'])
    h = b.selectbox('Горизонт для сравнения', range(8),
                    format_func=lambda i:f'{i} дн.' if i else 'Среднее по горизонтам')
    name = c.selectbox('Модель для разбора', names, format_func=model, key='detail_'+t)
    if len(dates) != 2:
        st.info('Выберите обе границы периода.')
        return
    selected = rows[rows.model_id.eq(name)]
    window = bt.period(rows, *dates)
    sample = window[window.horizon.eq(h)] if h else window
    detail = sample[sample.model_id.eq(name)]
    st.caption(f'По исходной валидации выбрана модель {model(winner)}. Фильтры не меняют обученную модель. '
               f'Ошибки и ширина интервалов в {unit} Среднее даёт равный вес каждому доступному горизонту.')
    if detail.empty:
        st.warning('Для выбранного горизонта за этот период нет прогнозов. Расширьте период или смените горизонт.')
    else:
        summary = bt.compare(sample)
        s = summary[summary.model_id.eq(name)].iloc[0]
        if not h and s.horizons < 7:
            st.warning(f'В среднем учтено {int(s.horizons)} из 7 горизонтов. Для остальных пока нет прогнозов.')
        if s.dates < bt.MIN_DATES:
            st.warning(f'Меньше {bt.MIN_DATES} уникальных дат. Оценки могут сильно меняться из-за отдельных дней.')
        score_table(summary, unit)
        st.caption('Bias — средняя ошибка со знаком. Положительное значение означает завышение прогноза. '
                   + ('RevPAR оценивается только для выбранной пары моделей.' if t == REV else
                      'Снижение MAE рассчитано относительно сезонного метода. При нулевой базовой ошибке процент не определён.'))
        bias = round(s.bias, 2)
        direction = ('завышает прогноз' if bias > 0 else 'занижает прогноз') + f' на {abs(bias):.2f} {unit}'
        if not bias:
            direction = 'даёт среднюю ошибку со знаком около нуля'
        text = f'**{model(name)}** в среднем {direction}'.rstrip('.') + '. '
        if name != 'naive' and pd.notna(s.get('improvement_pct')):
            gain = round(s.improvement_pct, 2)
            text += (f'MAE {"ниже" if gain > 0 else "выше"} сезонной на {abs(gain):.2f} %. '
                     if gain else 'MAE совпадает с сезонной с точностью до 0,01 %. ')
        coverage = round(100*s.coverage, 2)
        text += f'Покрытие {coverage:.2f} % ' + ('ниже цели 90 %.' if coverage < 90 else 'достигает цели 90 %.')
        worst = detail.loc[detail.absolute.idxmax()]
        st.info(text + f' Наибольшая абсолютная ошибка — {worst.absolute:.2f} {unit} '
                f'на {date(worst.target_date)} при горизонте {int(worst.horizon)} дн.')
        st.subheader('Ошибки по месяцам и типам дней')
        st.caption('Учитываются выбранные модель, период и горизонт. Неполные месяцы включают только доступные даты.')
        score_table(bt.monthly_scores(detail), unit)
        calendar = bt.calendar_scores(detail)
        score_table(calendar, unit)
        st.caption('Праздничные и сокращённые дни могут входить и в другие строки. '
                   'Пустые метрики означают отсутствие наблюдений.')
        small = calendar.loc[calendar.dates.lt(bt.MIN_DATES), 'category']
        if not small.empty:
            st.warning(f'Менее {bt.MIN_DATES} дат в группах «' + '», «'.join(small)
                       + '». Для устойчивых выводов данных мало.')
        example = h or 1
        series = detail[detail.horizon.eq(example)]
        st.subheader(f'Прогноз и факт · {example} дн.')
        if not h:
            st.caption('Для графика и таблицы показан первый горизонт.')
        if not series.empty:
            timeline(series.rename(columns={'target_date':'date','actual':t}), series, t)
            with st.expander('Ошибки по датам'):
                observations(series, value_unit)

    scores = bt.by_horizon(window[window.model_id.eq(name)])
    if not scores.empty:
        st.subheader('Как меняется ошибка с горизонтом?')
        st.caption('Все доступные горизонты выбранной модели за указанный период.')
        fig = go.Figure()
        for key,color in [('mae',TEAL),('rmse',INK)]:
            fig.add_bar(x=scores.index, y=scores[key], name=key.upper(), marker_color=color)
        fig.update_xaxes(dtick=1)
        chart(fig, unit, 260)
        if len(scores) > 1:
            st.write(f'MAE на горизонте {scores.index[0]} дн. — {scores.mae.iloc[0]:.2f} {unit}, '
                     f'на горизонте {scores.index[-1]} дн. — {scores.mae.iloc[-1]:.2f} {unit.rstrip(".")}.')

    st.subheader('Прогноз на выбранную историческую дату')
    st.caption('Отдельный разбор выпуска за весь контрольный период. Учитываются показатель и модель. '
               'Период и горизонт выше не ограничивают эту таблицу.')
    origins = sorted(selected.origin_date.unique())
    full = selected.groupby('origin_date').size()
    default = full[full.eq(7)].index.max() if full.eq(7).any() else origins[-1]
    labels = [date(d) for d in origins]
    label = st.selectbox('Дата последнего известного факта', labels, index=labels.index(date(default)),
                         key='issue_'+info['run_id'])
    issue = bt.issuance(selected, origins[labels.index(label)])
    st.write(f'**{model(name)}** · с {date(issue.target_date.min())} по {date(issue.target_date.max())} · '
             f'в интервале {issue.covered.sum()} из {len(issue)} · MAE {issue.absolute.mean():.2f} {unit}')
    if len(issue) < 7:
        st.info(f'Для этого выпуска можно проверить {len(issue)} из 7 дней. Остальные даты за пределами проверки.')
    observations(issue, value_unit)


@st.fragment(run_every=60)
def page():
    if not (MART/'current.json').exists():
        st.info('Витрина ещё не опубликована. Запустите python src/run_analytics.py mart.')
        return
    state = read(MART/'current.json')
    if state['status']=='error':
        st.error(f'Обновление {stamp(state["updated_at"])} МСК не удалось. {state["error"]}')
    if not state['run_id']:
        return
    try:
        info, facts, eda, tables = load_snapshot(MART/'snapshots'/state['run_id'], state['run_id'])
    except (OSError, KeyError, ValueError, TypeError) as error:
        st.error(f'Не удалось проверить витрину. Расчёты и рекомендации отключены. {error}')
        return
    end = pd.Timestamp(info['end']).date()
    age = (datetime.now(TZ).date()-end).days
    origin = date(info['origin_date']) if tables else 'нет прогноза'
    st.markdown('**МОСКВА &nbsp; / &nbsp; ГОСТИНИЦА** &nbsp; · &nbsp; Синтетическая история', unsafe_allow_html=True)
    st.title('Загрузка и доходность номеров')
    st.write(f'Последний факт **{date(end)}** · давность **{age} дн.** · прогноз от **{origin}**')
    status = {'cached':'проверено без изменений','published':'обновлено','error':'предыдущий снимок'}[state['status']]
    st.caption(f'Публикация {stamp(info["published_at"])} МСК · {status} {stamp(state["updated_at"])} МСК · '
               'проверка витрины каждую минуту')
    if tables and age > 7:
        st.warning('Все семь прогнозных дат уже прошли. Расчёт привязан к последнему факту, а не к сегодняшней дате.')
    elif 'daily_update' in info:
        if age > 1:
            st.warning(f'До вчерашнего дня не хватает {age-1} дн. При следующем обновлении система догрузит пропуски.')
        elif tables:
            work = info['working']
            st.caption(f'Суточное обновление · история по вчера включительно · '
                       f'прогноз с {date(work["evaluation_start"])} по {date(work["evaluation_end"])}')
    views = ['Обзор','Аналитика спроса','Качество прогноза','Ценовые сценарии']
    view = st.segmented_control('Раздел', views, default=views[0], label_visibility='collapsed') or views[0]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    today = datetime.now(TZ).date()
    if view == views[3]:
        from dashboard.price_view import price_view
        from dashboard.manager_view import report
        try:
            config = read(ROOT/'config/synthetic_hotel.json')
            etas = [config['eta'], *config['eta_scenarios']]
            if not all(0 < e <= 20 for e in etas):
                raise ValueError('Некорректная чувствительность')
        except (OSError, KeyError, ValueError, TypeError):
            st.error('Проверьте параметры чувствительности в config/synthetic_hotel.json.')
            return
        data = report(facts, tables, info, today, state['status'], config) if tables else None
        price_view(tables, info, config, today, data)
        return
    cols = st.columns([1.25,1,1]) if view!=views[2] else [st]
    t = cols[0].selectbox('Показатель', list(TITLES), format_func=TITLES.get)
    if view == views[2]:
        quality(t, tables, info, facts)
    else:
        start = facts.date.min().date()
        initial = start if view==views[1] else max(start, end-timedelta(days=89))
        period = cols[1].date_input('Период истории', (initial,end), min_value=start, max_value=end,
                                    format='DD.MM.YYYY', key=view+info['end'])
        flags = {'Все дни':None,'Рабочие':'is_workday','Нерабочие':'is_day_off','Праздники':'is_holiday','Сокращённые':'is_short_day'}
        flag = cols[2].selectbox('Тип дня', list(flags))
        if len(period)!=2:
            st.info('Выберите обе границы периода.')
            return
        d = facts[facts.date.dt.date.between(*period)]
        if flags[flag]:
            d = d[d[flags[flag]].eq(1)]
        if view==views[0]:
            overview(d,t,tables,info)
            from dashboard.manager_view import overview_summary
            overview_summary(facts, tables, info, today, state['status'])
        else:
            demand(d,t,eda)
            from dashboard.explanation_view import explanation_view
            explanation_view(MART/'snapshots'/state['run_id'], info, tables, t, datetime.now(TZ).date())
    st.caption('Модельная гостиница · доступность данных ЦБ приближённая, для курса и ставки +1 день, '
               'для инфляции +2 месяца. Результаты нельзя переносить на реальный отель без проверки.')


page()
