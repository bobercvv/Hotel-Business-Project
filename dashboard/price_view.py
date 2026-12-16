"""Interactive, read-only scenario analysis for the forecast week."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.decision_support.scenarios import OCC, ADR, REV, STEPS, forecast_week, grid, outcome, simulate

COLORS = ('#284967', '#007d73', '#cf5b1e')
LOW, HIGH = -20, 20


def fmt(value, signed=False):
    if value is None:
        return '—'
    if round(value, 2) == 0:
        return '0,00'
    return (f'{value:+,.2f}' if signed else f'{value:,.2f}').replace(',', ' ').replace('.', ',')


def compare(row, result, variants, eta):
    cols = st.columns(3)
    for col, label, base, value, unit, diff_unit in zip(
            cols, ('Загрузка', 'ADR', 'RevPAR'), (row[OCC], row[ADR], row[REV]),
            (result.occupancy, result.adr, result.revpar), ('%', '₽', '₽'), ('п. п.', '₽', '₽')):
        diff = fmt(value - base, True) + ' ' + diff_unit
        if label == 'RevPAR' and result.delta_pct is not None:
            diff += ' · ' + fmt(result.delta_pct, True) + ' %'
        col.metric(f'{label} · база {fmt(base)} {unit}', f'{fmt(value)} {unit}', diff,
                   delta_color='normal' if label == 'RevPAR' else 'off', border=True)

    gap = row[OCC] - result.threshold
    if result.threshold > 100:
        text = 'Даже при полной загрузке сохранить базовый RevPAR невозможно.'
    elif gap > 0:
        text = f'Допустимое снижение загрузки — **{fmt(gap)} п. п.**'
    elif gap < 0:
        text = f'Для сохранения доходности нужен прирост загрузки на **{fmt(-gap)} п. п.**'
    else:
        text = 'Для сохранения доходности достаточно исходной загрузки.'
    st.write(f'Порог сохранения RevPAR — **{fmt(result.threshold)} %**. ' + text)
    deltas = [s.delta for s in variants.values()]
    st.info(f'**{outcome(deltas)}** · изменение RevPAR от {fmt(min(deltas), True)} до '
            f'{fmt(max(deltas), True)} ₽ на доступный номер. '
            + ('Вывод зависит от реакции гостей на цену. ' if min(deltas) < 0 < max(deltas) else '')
            + 'Диапазон отражает только выбранные гипотезы о спросе.')
    st.dataframe(pd.DataFrame([{
        'Чувствительность': f'η = {e:g}' + (' · выбрана' if e == eta else ''),
        'Загрузка, %': s.occupancy, 'ADR, ₽': s.adr, 'RevPAR, ₽': s.revpar,
        'Δ RevPAR, ₽': s.delta, 'Δ RevPAR, %': s.delta_pct
    } for e, s in variants.items()]).round(2), hide_index=True, width='stretch')
    if not row[OCC]:
        st.caption('При нулевом базовом RevPAR относительное изменение не определено.')


def sensitivity(row, etas, eta, change):
    xs = list(range(LOW, HIGH + 1))
    curves = {e: [simulate(row[OCC], row[ADR], x, e) for x in xs] for e in etas}
    st.subheader('Как влияет изменение тарифа')
    st.caption('Пунктир по горизонтали показывает исходный прогноз, по вертикали — выбранное изменение цены.')
    for col, field, label, base in zip(st.columns(2), ('occupancy', 'revpar'),
                                        ('Загрузка, %', 'RevPAR, ₽'), (row[OCC], row[REV])):
        fig = go.Figure()
        for i, (e, series) in enumerate(curves.items()):
            fig.add_scatter(x=xs, y=[getattr(s, field) for s in series], mode='lines',
                            name=f'η = {e:g}', line=dict(color=COLORS[i % len(COLORS)],
                                                        width=4 if e == eta else 2),
                            hovertemplate='%{y:.2f}')
        fig.add_hline(y=base, line_dash='dot', line_color='#738598')
        fig.add_vline(x=change, line_dash='dash', line_color='#738598')
        fig.update_layout(height=310, hovermode='x unified', legend_orientation='h',
                          xaxis_title='Изменение тарифа, %', yaxis_title=label,
                          margin=dict(l=5, r=12, t=10, b=5))
        col.plotly_chart(fig, width='stretch', config={'displayModeBar': False})

    st.markdown('**Изменение RevPAR относительно базы, ₽**')
    st.caption('Зелёный — рост, оранжевый — снижение. В рамке отмечен выбранный сценарий.')
    steps = sorted(set(range(LOW, HIGH + 1, 5)) | {change})
    z = [[curves[e][x - LOW].delta for x in steps] for e in etas]
    bound = max(1, max(abs(value) for line in z for value in line))
    fig = go.Figure(go.Heatmap(
        x=[f'{x:+d}%' if x else '0%' for x in steps], y=[f'η = {e:g}' for e in etas],
        z=z, zmin=-bound, zmax=bound, showscale=False, xgap=3, ygap=3,
        colorscale=[[0, '#f2a271'], [.5, '#f5f8fa'], [1, '#53bbae']],
        text=[[fmt(v, True) for v in line] for line in z], texttemplate='%{text}',
        textfont=dict(size=12, color='#152f44'),
        hovertemplate='%{x} · %{y}<br>Δ RevPAR %{text} ₽<extra></extra>'))
    i, j = steps.index(change), etas.index(eta)
    fig.add_shape(type='rect', x0=i-.48, x1=i+.48, y0=j-.48, y1=j+.48,
                  line=dict(width=2, color=COLORS[0]))
    fig.update_xaxes(type='category', side='top')
    fig.update_yaxes(type='category', autorange='reversed')
    fig.update_layout(height=65 + 46 * len(etas), margin=dict(l=5, r=5, t=30, b=5))
    st.plotly_chart(fig, width='stretch', config={'displayModeBar': False})


def weekly(week, etas, change, eta):
    st.subheader('Сравнение за семь дней')
    st.caption('В каждой ячейке — минимальное и максимальное изменение RevPAR в рублях '
               'по всем уровням η. База каждого дня своя.')
    steps = sorted(set(STEPS) | {change})
    results = grid(week, etas, steps)
    summary, details = [], []
    for day, row in week.iterrows():
        item = {'Дата': day.strftime('%d.%m'), 'База, ₽': fmt(row[REV])}
        for x in steps:
            values = [results[day, x, e].delta for e in etas]
            low, high = min(values), max(values)
            label = f'{x:+d} %' if x else '0 %'
            item[label] = fmt(low, True) if low == high else f'{fmt(low, True)} … {fmt(high, True)}'
            for e in etas:
                s = results[day, x, e]
                details.append({'Дата': day.strftime('%d.%m.%Y'), 'Тариф, Δ %': x, 'η': e,
                                'Загрузка, %': s.occupancy, 'ADR, ₽': s.adr, 'RevPAR, ₽': s.revpar,
                                'Δ RevPAR, ₽': s.delta, 'Δ RevPAR, %': s.delta_pct, 'Порог, %': s.threshold})
        summary.append(item)
    st.dataframe(pd.DataFrame(summary), hide_index=True, width='stretch')
    st.markdown(f'**Выбранное изменение тарифа {change:+d} % · η = {eta:g}**')
    st.dataframe(pd.DataFrame([{
        'Дата': day.strftime('%d.%m.%Y'), 'База, %': row[OCC], 'Загрузка, %': s.occupancy,
        'Порог, %': s.threshold, 'ADR, ₽': s.adr, 'RevPAR, ₽': s.revpar,
        'Δ RevPAR, ₽': s.delta, 'Δ RevPAR, %': s.delta_pct,
        'Результат по всем η': outcome(results[day, change, e].delta for e in etas)
    } for day, row in week.iterrows() for s in [results[day, change, eta]]]).round(2),
        hide_index=True, width='stretch')
    with st.expander(f'Все расчёты · {len(details)} сценариев'):
        st.dataframe(pd.DataFrame(details).round(2), hide_index=True, width='stretch')


def price_view(tables, info, config, today, data):
    from dashboard.manager_view import advice, weekly_advice
    st.subheader('Ценовые сценарии')
    if not tables:
        st.info('Прогноз ещё не рассчитан. Для сценариев нужен прогноз на семь дней.')
        return
    try:
        week = forecast_week(tables['forecast'], info['run_id'], info['origin_date'])
    except (ValueError, TypeError, KeyError) as error:
        st.error(f'Сценарии недоступны. {error}')
        return
    etas = sorted(set(config['eta_scenarios']) | {config['eta']})
    dates = list(week.index)
    labels = [d.strftime('%d.%m.%Y') for d in dates]
    default = next((i for i, d in enumerate(dates) if d.date() >= today), 0)
    a, b, c = st.columns(3)
    selected = a.selectbox('Дата прогноза', labels, index=default, key='scenario_'+info['run_id'])
    change = b.slider('Изменение тарифа, %', LOW, HIGH, 5, format='%d%%')
    eta = c.selectbox('Чувствительность спроса', etas, index=etas.index(config['eta']),
                      format_func=lambda e: f'η = {e:g}' + (' · базовая' if e == config['eta'] else ''))
    day = dates[labels.index(selected)]
    if day.date() < today:
        st.warning('Дата уже прошла. Показан расчёт по сохранённому прогнозу для разбора сценария.')
    st.caption('Тариф и ADR меняются на одинаковый процент при прочих равных. Чем выше η, тем сильнее '
               'реакция спроса. Это допущения симуляции, данные реальных бронирований не использованы.')
    row = week.loc[day]
    variants = {e: simulate(row[OCC], row[ADR], change, e) for e in etas}
    compare(row, variants[eta], variants, eta)
    advice(data, day, change, etas, eta, variants)
    sensitivity(row, etas, eta, change)
    weekly(week, etas, change, eta)
    weekly_advice(data)
    with st.expander('Как устроен расчёт'):
        st.write('q — базовая загрузка в долях единицы, k — множитель тарифа, P — прогноз ADR. '
                 'Опорная цена и прочие условия фиксированы.')
        st.latex(r"q(k)=\frac{q}{q+(1-q)k^\eta},\quad ADR(k)=Pk,\quad RevPAR(k)=Pk\,q(k)")
        st.write('Порог сохранения RevPAR равен q/k. Интервалы исходного прогноза не описывают '
                 'эффект изменения тарифа. Сценарий не меняет прогноз или историю отеля.')
