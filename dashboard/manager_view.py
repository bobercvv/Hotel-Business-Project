"""Russian-language summaries for the overview and price simulator."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.decision_support.insights import NAMES, history, aggregate, analyze, freshness
from src.decision_support.recommendations import assess
from src.decision_support.scenarios import OCC, ADR, REV

ROOT = Path(__file__).resolve().parents[1]


def number(value, signed=False):
    if value is None:
        return '—'
    return (f'{value:+,.2f}' if signed else f'{value:,.2f}').replace(',', ' ').replace('.', ',')


def amount(value, key, delta=False):
    if value is None:
        return 'нет продаж'
    unit = ('п. п.' if delta else '%') if key == OCC else '₽'
    return f'{number(value, delta)} {unit}'


def change(value, base, key):
    return '—' if value is None or base is None else amount(value-base, key, True)


def report(facts, tables, info, today, status, config=None):
    if not tables:
        st.info('Для недельной сводки и ценовых решений нужен полный прогноз.')
        return None
    try:
        if config is None:
            config = json.loads((ROOT/'config/synthetic_hotel.json').read_text('utf-8'))
        settings = json.loads((ROOT/'config/decision_support.json').read_text('utf-8'))
        etas = sorted(set(config['eta_scenarios']) | {config['eta']})
        week, results, scores = analyze(facts, tables, info, settings, etas)
        reason = freshness(info['origin_date'], today, status)
        return week, results, scores, settings, reason
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
        st.warning(f'Ценовые рекомендации недоступны. Проверьте данные и настройки. {exc}')
        return None


def overview_summary(facts, tables, info, today, status):
    st.subheader('Сводка для менеджера')
    st.caption('Весь снимок без фильтров истории. Денежные показатели относятся к синтетическому отелю.')
    try:
        d = history(facts, info['end'])
    except (ValueError, KeyError) as exc:
        st.warning(str(exc))
        return
    last = d.iloc[-1]
    prior = aggregate(d.iloc[-8:-1])
    st.markdown(f'**Последний факт · {d.index[-1]:%d.%m.%Y}**')
    st.table(pd.DataFrame([{'Показатель':label, 'Значение':amount(last[k], k),
                            'За сутки':change(last[k], d.iloc[-2][k], k),
                            'К дню неделю назад':change(last[k], d.iloc[-8][k], k),
                            'К предыдущим 7 дням':change(last[k], prior[k], k)}
                           for k,label in NAMES.items()]).set_index('Показатель'))
    st.write('За сутки загрузка изменилась на ' + change(last[OCC], d.iloc[-2][OCC], OCC)
             + ', ADR на ' + change(last[ADR], d.iloc[-2][ADR], ADR)
             + '. Изменение RevPAR за сутки — ' + change(last[REV], d.iloc[-2][REV], REV) + '.')
    data = report(facts, tables, info, today, status)
    if not data:
        return
    week, results, scores, settings, reason = data
    if reason:
        st.warning(reason + ' Ниже приведён разбор сохранённой недели. Для актуальных решений обновите прогноз.')
    base, future = aggregate(d.tail(7)), aggregate(week)
    st.markdown(f'**Прогноз · {week.index[0]:%d.%m}–{week.index[-1]:%d.%m.%Y}**')
    st.table(pd.DataFrame([{'Показатель':label, 'Прошлые 7 дней':amount(base[k],k),
                            'Прогноз':amount(future[k],k), 'Изменение':change(future[k],base[k],k),
                            'Минимум':f'{week[k].idxmin():%d.%m} · {amount(week[k].min(),k)}',
                            'Максимум':f'{week[k].idxmax():%d.%m} · {amount(week[k].max(),k)}'}
                           for k,label in NAMES.items()]).set_index('Показатель'))
    st.caption('За период ADR взвешен по загрузке при постоянном номерном фонде. Для минимума и максимума показана первая дата.')
    delta = week[REV].to_numpy() - d.tail(7)[REV].to_numpy()
    i = abs(delta).argmax()
    st.write(f'Самое большое отклонение RevPAR от того же дня прошлой недели — '
             f'{week.index[i]:%d.%m} ({amount(delta[i],REV,True)}). '
             f'Минимум загрузки — {week[OCC].idxmin():%d.%m}, минимум RevPAR — {week[REV].idxmin():%d.%m}.')
    flagged = [f'{day:%d.%m} — ' + '. '.join(r['risks']) for day,r in results.items() if r['risks']]
    st.markdown('**Даты, требующие внимания**')
    if flagged:
        st.warning('\n\n'.join(flagged))
    else:
        st.write('По заданным порогам отклонений не обнаружено.')
    sensitive = [f'{day:%d.%m}' for day,r in results.items() if r['sensitive']]
    if sensitive:
        st.write('Знак эффекта хотя бы одного изменения тарифа зависит от η для дат '
                 + ', '.join(sensitive) + '. Варианты приведены в разделе «Ценовые сценарии».')
    st.caption(f'P{settings["low_percentile"]:g} — процентиль для того же дня недели в данном и соседних месяцах '
               f'за все доступные годы. Минимум {settings["minimum_comparable_days"]} дат. '
               f'Широкий интервал — от {settings["wide_revpar_pct"]:g} % прогноза RevPAR.')
    hold = info['holdout']
    st.markdown(f'**Точность на контрольном периоде {pd.Timestamp(hold["evaluation_start"]):%d.%m.%Y}–'
                f'{pd.Timestamp(hold["evaluation_end"]):%d.%m.%Y}**')
    for key, scores_t in scores.items():
        avg = scores_t.loc[0]
        name = info['selected'][key].replace('ridge','Ridge').replace('naive','Сезонный метод').replace('boost','Бустинг')
        comparison = ''
        if key != REV and info['selected'][key] != 'naive' and pd.notna(avg.improvement_pct):
            gain = avg.improvement_pct
            comparison = (f' Это на {number(abs(gain))} % {"лучше" if gain > 0 else "хуже"} сезонного метода.'
                          if gain else ' Ошибка равна сезонной.')
        unit = 'п. п.' if key == OCC else '₽.'
        st.write(f'**{NAMES[key]} · {name}**. MAE — {number(avg.mae)} {unit}'
                 + comparison + f' MAE от первого к седьмому дню — {number(scores_t.at[1,"mae"])} → '
                 f'{number(scores_t.at[7,"mae"])} {unit} '
                 f'Покрытие — {number(100*avg.coverage)} %, средняя ширина — '
                 f'{number(avg.mean_width)} {unit}')
    below = [NAMES[k] for k,v in scores.items() if v.at[0,'coverage'] < .9]
    if below:
        st.warning('Покрытие ниже цели 90 % для показателей ' + ', '.join(below)
                   + '. Факты выходили за границы чаще ожидаемого. Проверьте темп бронирований перед изменением цены.')
    st.caption('Метрики усреднены по семи горизонтам. Покрытие в прошлом не гарантирует попадания в интервал на конкретную дату.')


def describe(decision, retrospective):
    if decision is None:
        return 'Нет оценки'
    if retrospective:
        return {'Сохранить тариф':'База', 'Отклонить':'Снижение доходности',
                'Рассмотреть':f'Устойчивый рост при {decision.change:+d} %', 'Нет оценки':'Нет оценки'}[decision.verdict]
    if decision.verdict == 'Рассмотреть':
        return f'Рассмотреть изменение на {decision.change:+d} %'
    return decision.verdict


def advice(data, day, change_pct, etas, eta, variants):
    if not data:
        return
    week, results, scores, settings, reason = data
    row, r = week.loc[day], results[day]
    minimum = settings['minimum_gain_pct']
    if reason:
        st.warning(reason + ' Только ретроспективный разбор. Актуальные рекомендации отключены. Обновите прогноз через Ctrl+Shift+B.')
    if r['decision'] is None:
        st.warning('Мало сопоставимых дат. Ценовое решение не сформировано.')
        return
    decision = assess(row[OCC], row[ADR], change_pct, etas, r['lower'], r['upper'], minimum)
    heading = 'Оценка сохранённого сценария' if reason else 'Решение по выбранному сценарию'
    st.markdown(f'**{heading} · {day:%d.%m} · {describe(decision, bool(reason))}**')
    st.write(f'При η = {eta:g} изменение RevPAR составит {number(variants[eta].delta,True)} ₽. '
             + decision.reason + f' Интервал базовой загрузки — {number(r["lower"])}–{number(r["upper"])} %.')
    if r['risks']:
        st.write('Факторы риска · ' + ' · '.join(r['risks']))
    if r['coverage'] < .9:
        st.warning(f'Покрытие RevPAR на этом горизонте — {number(100*r["coverage"])} % при цели 90 %. '
                   'Без проверки темпа бронирований менять цену рискованно.')


def weekly_advice(data):
    if not data:
        return
    week, results, scores, settings, reason = data
    st.subheader('Разбор решений по сохранённой неделе' if reason else 'Рекомендации на семь дней')
    st.caption('Независимо от ползунка сравниваются −10 %, −5 %, 0 %, +5 % и +10 %. '
               f'Порог прироста RevPAR — {settings["minimum_gain_pct"]:g} % при всех η и на границах загрузки. '
               'Побеждает вариант с наибольшим минимальным приростом. При равенстве предпочтительнее меньший шаг.')
    items = []
    for day, r in results.items():
        decision = r['decision']
        items.append({'Дата':day.strftime('%d.%m'), 'База RevPAR, ₽':week.at[day,REV],
                      'Оценка' if reason else 'Рекомендация':describe(decision,bool(reason)),
                      'Причина':decision.reason if decision else 'Мало сопоставимых дат',
                      'Мин. Δ, %':decision.worst_pct if decision else None,
                      'Покрытие, %':100*r['coverage'],
                      'Смена знака':', '.join(r['sensitive']) or '—',
                      'Дат':r['peers']})
    st.dataframe(pd.DataFrame(items).round(2), hide_index=True, width='stretch',
                 column_config={'Причина':st.column_config.TextColumn(width=315),
                                'Дат':st.column_config.NumberColumn(help='Сопоставимые исторические даты'),
                                'Смена знака':st.column_config.TextColumn(help='Шаги тарифа, при которых знак эффекта зависит от η')},
                 row_height=76, height=580)
    st.caption('При покрытии ниже 90 % нужна дополнительная проверка бронирований. '
               'Минимум рассчитан для выбранного варианта в рамках симуляции. Это не гарантия выручки. '
               'Реальные тарифы не меняются.')
