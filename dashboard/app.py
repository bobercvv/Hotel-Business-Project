"""Read-only Moscow hotel dashboard. No project imports, fitting or ingestion."""
from datetime import datetime, timedelta
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

MART = Path(__file__).resolve().parents[1]/'data/mart'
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
def snapshot(run_id):
    folder = MART/'snapshots'/run_id
    info = read(folder/'manifest.json')
    facts = pd.read_csv(folder/'facts.csv', parse_dates=['date'])
    tables = {}
    if info['mode'] == 'refresh':
        for name in ('forecast','backtest','metrics'):
            tables[name] = pd.read_csv(folder/(name+'.csv'),
                                       parse_dates=[] if name=='metrics' else ['origin_date','target_date'])
    return info, facts, read(folder/'eda_summary.json'), tables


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


def quality(t, tables, info):
    if not tables:
        st.info('Прогноз ещё не рассчитан.')
        return
    hold = info['holdout']
    unit = 'п. п.' if t==OCC else '₽'
    st.subheader(f'Проверка с {date(hold["evaluation_start"])} по {date(hold["evaluation_end"])}')
    st.caption(f'Обучение по {date(hold["fit_end"])} · калибровка с {date(hold["calibration_start"])} '
               f'по {date(hold["calibration_end"])} · каждый день новый прогноз при фиксированной модели.')
    winner = info['selected'][t]
    m = tables['metrics'].query('target == @t')
    a,b = st.columns(2)
    h = a.selectbox('Горизонт для сравнения', range(8), format_func=lambda i:f'{i} дн.' if i else 'Среднее по 7 горизонтам')
    names = [winner] + sorted(set(m.model_id)-{winner})
    name = b.selectbox('Модель для разбора', names, format_func=model, key='detail_'+t)
    st.write(f'Выбор до финальной проверки · **{model(winner)}**')
    st.caption(f'Сравнение учитывает показатель и горизонт. Ошибки и ширина в {unit} '
               'Итог даёт равный вес каждому горизонту, n — общее число прогнозов.')
    summary = m[m.horizon.eq(h)].copy()
    summary['model_id'] = summary.model_id.map(model)
    summary['coverage'] *= 100
    columns = {'model_id':'Модель','n':'n','mae':'MAE','rmse':'RMSE','coverage':'Покрытие, %',
               'mean_width':'Ширина','improvement_pct':'Снижение MAE, %'}
    if t == REV:
        del columns['improvement_pct']
        st.caption('RevPAR оценивается только для выбранной пары. Интервал калибруется отдельно.')
    st.dataframe(summary[list(columns)].rename(columns=columns).round(2), hide_index=True, width='stretch')
    st.caption('Цель покрытия — 90 %. Снижение MAE считается от сезонного прогноза. Отрицательная величина означает рост ошибки.')
    detail = m[m.model_id.eq(name) & m.horizon.gt(0)]
    st.subheader('Как растёт ошибка с горизонтом?')
    st.caption('Модель и показатель · все горизонты, от 1 до 7 дней.')
    fig = go.Figure()
    for c,color in [('mae',TEAL),('rmse',INK)]:
        fig.add_bar(x=detail.horizon, y=detail[c], name=c.upper(), marker_color=color)
    fig.update_xaxes(dtick=1)
    chart(fig, unit, 260)
    example = h or 1
    st.subheader(f'Прогноз и факт · {example} дн.')
    st.caption('Модель, показатель и горизонт · при выборе среднего показан первый день.')
    bt = tables['backtest'].query('target == @t and model_id == @name and horizon == @example')
    timeline(bt.rename(columns={'target_date':'date','actual':t}), bt, t)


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
    info, facts, eda, tables = snapshot(state['run_id'])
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
    views = ['Обзор','Аналитика спроса','Качество прогноза']
    view = st.segmented_control('Раздел', views, default=views[0], label_visibility='collapsed') or views[0]
    cols = st.columns([1.25,1,1]) if view!=views[2] else [st]
    t = cols[0].selectbox('Показатель', list(TITLES), format_func=TITLES.get)
    if view == views[2]:
        quality(t, tables, info)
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
        else:
            demand(d,t,eda)
    st.caption('Модельная гостиница · доступность данных ЦБ приближённая, для курса и ставки +1 день, '
               'для инфляции +2 месяца. Результаты нельзя переносить на реальный отель без проверки.')


page()
