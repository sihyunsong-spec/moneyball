# -*- coding: utf-8 -*-
"""
MoneyballAI — 적은 돈으로 더 많은 득점을 사는 AI 스카우팅 플랫폼 (Streamlit 웹앱)
실행: streamlit run app.py   (data/ 폴더에 batting.csv, salary.csv, player.csv)
비밀번호: kmis
"""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import core

st.set_page_config(page_title='MoneyballAI', page_icon='⚾', layout='wide', initial_sidebar_state='expanded')

GREEN, CLAY, GOLD, INK, MUTED = '#1F4D3A', '#C8553D', '#D9A441', '#1B2B22', '#5C6B63'

st.markdown(f"""
<style>
.block-container {{padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1250px;}}
h1, h2, h3 {{color: {INK}; letter-spacing: -0.3px;}}
.hero {{background: linear-gradient(120deg, {GREEN} 0%, #2E6B52 100%); color: #fff; border-radius: 18px;
        padding: 28px 32px; margin-bottom: 18px;}}
.hero h1 {{color: #fff; margin: 0 0 6px 0; font-size: 2.1rem;}}
.hero p {{color: #E3EFE8; margin: 0; font-size: 1.02rem;}}
.kpi {{background: #fff; border: 1px solid #E3E8E5; border-radius: 14px; padding: 16px 18px; height: 100%;}}
.kpi .v {{font-size: 1.75rem; font-weight: 800; color: {GREEN}; line-height: 1.2;}}
.kpi .l {{font-size: 0.86rem; color: {MUTED}; margin-top: 4px;}}
.kpi.accent .v {{color: {CLAY};}}
.card {{background: #fff; border: 1px solid #E3E8E5; border-radius: 14px; padding: 18px 20px; margin-bottom: 12px;}}
.step {{display: flex; gap: 12px; align-items: flex-start; margin-bottom: 10px;}}
.step .n {{background: {CLAY}; color: #fff; border-radius: 50%; width: 28px; height: 28px; min-width: 28px;
           display: flex; align-items: center; justify-content: center; font-weight: 700;}}
.tag {{display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 0.82rem; font-weight: 700;}}
.tag.under {{background: #E5F2EA; color: {GREEN};}}
.tag.over {{background: #FBE9E5; color: {CLAY};}}
.tag.fair {{background: #F1F1EC; color: {MUTED};}}
.small {{font-size: 0.86rem; color: {MUTED};}}
section[data-testid="stSidebar"] {{background: #F3F6F4;}}
</style>
""", unsafe_allow_html=True)


# ================================================================ 로그인 (과제 요구: 비밀번호 kmis)
def login():
    st.markdown('<div style="height:8vh"></div>', unsafe_allow_html=True)
    _, mid, _ = st.columns([1, 1.3, 1])
    with mid:
        st.markdown(f"""<div class="hero" style="text-align:center"><h1>⚾ MoneyballAI</h1>
        <p>적은 돈으로 더 많은 득점을 사는 AI 스카우팅 플랫폼</p></div>""", unsafe_allow_html=True)
        pw = st.text_input('비밀번호', type='password', placeholder='비밀번호를 입력하세요')
        if st.button('입장하기', type='primary', use_container_width=True):
            if pw == 'kmis':
                st.session_state['auth'] = True
                st.rerun()
            else:
                st.error('비밀번호가 올바르지 않습니다.')
        st.caption('AI Business Challenge 2027 · 데이터: Lahman Baseball Database (Kaggle)')


if not st.session_state.get('auth', False):
    login()
    st.stop()


# ================================================================ 데이터 · 모델 (최초 1회 계산 후 캐시)
@st.cache_resource(show_spinner='데이터를 읽고 AI 모델을 학습하는 중입니다...')
def load():
    return core.run_all('data')


R = load()
D, MODELS, BAND = R['df'], R['models'], R['band']
YEARS = sorted(D['year'].unique())[::-1]


def money(x):
    return f'${x / 1e6:,.2f}M'


def kpi(col, value, label, accent=False):
    col.markdown(f'<div class="kpi {"accent" if accent else ""}"><div class="v">{value}</div>'
                 f'<div class="l">{label}</div></div>', unsafe_allow_html=True)


def tag(verdict):
    cls = {'저평가': 'under', '고평가': 'over'}.get(verdict, 'fair')
    return f'<span class="tag {cls}">{verdict}</span>'


def money_table(t, cols, rename):
    out = t[cols].copy()
    for c in ['salary', 'fair_salary', 'surplus']:
        if c in out:
            out[c] = out[c] / 1e6
    for c in ['OPS', 'value_ratio', 'RC']:
        if c in out:
            out[c] = out[c].round(3 if c == 'OPS' else 2)
    return out.rename(columns=rename)


MCFG = {'실제 연봉($M)': st.column_config.NumberColumn(format='%.2f'),
        '적정 연봉($M)': st.column_config.NumberColumn(format='%.2f'),
        '잉여가치($M)': st.column_config.NumberColumn(format='%.2f'),
        '가치비율(배)': st.column_config.NumberColumn(format='%.2f')}
RN = {'year': '시즌', 'name': '선수', 'team_id': '팀', 'EXP': '경력', 'AGE': '나이', 'PA': '타석', 'OPS': 'OPS',
      'HR': '홈런', 'SB': '도루', 'RC': '득점생산(RC)', 'salary': '실제 연봉($M)', 'fair_salary': '적정 연봉($M)',
      'value_ratio': '가치비율(배)', 'surplus': '잉여가치($M)', 'verdict': '판정'}


@st.cache_data(show_spinner='최적 타선을 계산하는 중...')
def run_optimizer(year, budget, slots, fa_only):
    pool = D[D['year'] == year]
    if fa_only:
        pool = pool[pool['EXP'] >= core.FA_EXP]
    return (core.optimize_lineup(pool, budget, slots), core.star_lineup(pool, budget, slots),
            core.random_lineup(pool, budget, slots), len(pool))


# ================================================================ 사이드바
with st.sidebar:
    st.markdown('## ⚾ MoneyballAI')
    page = st.radio('메뉴', ['🏠 홈', '🔎 저평가 스카우팅', '🧾 AI 선수 리포트', '💰 예산 최적 타선',
                           '⚖️ 선수 비교', '🏟️ 구단 연봉 효율', '🧮 연봉 협상 시뮬레이터', '📊 모델과 데이터'],
                    label_visibility='collapsed')
    st.divider()
    st.caption(f"데이터 {D['year'].min()}–{D['year'].max()} 시즌 · 주전 타자 {len(D):,}건 · 선수 {D['player_id'].nunique():,}명")
    st.caption(f"AI 모델 검증 R² {R['metrics'].loc[core.MODEL_KR['ensemble'], 'R2']:.2f} (시간순 검증 {R['cut']}–{D['year'].max()})")
    if st.button('로그아웃', use_container_width=True):
        st.session_state['auth'] = False
        st.rerun()


# ================================================================ 🏠 홈
if page == '🏠 홈':
    st.markdown("""<div class="hero"><h1>같은 연봉으로, 더 많은 득점을.</h1>
    <p>MoneyballAI는 성적에 비해 싸게 계약된 타자를 찾고, 한정된 예산으로 가장 많은 득점을 만드는 타선을 설계합니다.</p></div>""",
                unsafe_allow_html=True)
    bt = R['opt_bt']
    last = D['year'].max()
    c = st.columns(4)
    kpi(c[0], f"{R['metrics'].loc[core.MODEL_KR['ensemble'], 'R2']:.2f}", '적정 연봉 예측 정확도 (검증 R²)')
    kpi(c[1], f"{len(core.scouting_table(D, last)):,}명", f'{last} 시즌 저평가 FA 후보')
    kpi(c[2], f"{bt['AI ÷ 스타'].mean():.1f}배", '같은 예산, 스타 중심 대비 실제 득점 (백테스트 평균)', accent=True)
    kpi(c[3], f"{bt['AI ÷ 무작위'].mean():.1f}배", '같은 예산, 무작위 영입 대비 실제 득점', accent=True)

    st.write('')
    left, right = st.columns([1.15, 1])
    with left:
        st.markdown('#### 문제')
        st.markdown('구단의 연봉 예산은 한정돼 있는데, 선수 연봉은 성적보다 **경력·이름값·협상력**에 크게 좌우됩니다. '
                    '성적에 비해 비싼 선수를 사면 예산이 새고, 싸게 계약된 좋은 선수를 놓치면 경쟁에서 밀립니다.')
        st.markdown('#### MoneyballAI가 하는 일')
        for n, t in [('1', '**적정 연봉 계산** — 직전 시즌 성적·경력·나이로 "이 선수가 받아야 할 연봉"을 AI 앙상블로 예측'),
                     ('2', '**저평가 선수 발굴** — 적정 연봉과 실제 연봉의 차이(잉여가치)로 영입 후보 순위'),
                     ('3', '**예산 최적 타선** — 예산 안에서 득점생산(RC) 합이 최대인 9명을 수학적 최적화로 설계'),
                     ('4', '**협상 근거 제공** — 비슷한 선수 사례와 적정 연봉 범위로 연봉 협상 지원')]:
            st.markdown(f'<div class="step"><div class="n">{n}</div><div>{t}</div></div>', unsafe_allow_html=True)
    with right:
        st.markdown('#### 같은 예산, 다른 결과 (AI 타선 백테스트)')
        m = bt.melt(id_vars=['시즌', '예산($M)'], value_vars=['AI 타선 실제 RC', '무작위 평균 실제 RC', '스타 중심 실제 RC'],
                    var_name='전략', value_name='실제 득점생산')
        m['예산'] = m['예산($M)'].astype(int).astype(str) + 'M'
        chart = alt.Chart(m[m['시즌'] == m['시즌'].max()]).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
            x=alt.X('예산:N', title=f"{m['시즌'].max()} 시즌 예산", sort=['30M', '60M', '100M']),
            xOffset=alt.XOffset('전략:N', sort=['AI 타선 실제 RC', '무작위 평균 실제 RC', '스타 중심 실제 RC']),
            y=alt.Y('실제 득점생산:Q', title='그 시즌 실제 득점생산(RC)'),
            color=alt.Color('전략:N', sort=['AI 타선 실제 RC', '무작위 평균 실제 RC', '스타 중심 실제 RC'],
                            scale=alt.Scale(range=[GREEN, '#9BB8A8', CLAY]), legend=alt.Legend(orient='bottom', title=None)),
            tooltip=['전략', '예산', alt.Tooltip('실제 득점생산:Q', format='.0f')]).properties(height=300)
        st.altair_chart(chart, use_container_width=True)
        st.caption('시즌 시작 전 정보(직전 시즌 성적)로만 타선을 짠 뒤, 그 시즌 실제 성적으로 채점한 결과입니다. FA 자격 선수만 사용.')

    st.markdown('#### 고객과 수익 모델')
    c = st.columns(3)
    for col, (h, b) in zip(c, [('🎯 고객', '구단 프런트(단장·스카우트·전력분석), 선수 에이전트, 야구 미디어·판타지 리그'),
                               ('💡 제공 가치', 'FA·트레이드 후보 명단, 예산 최적 타선, 연봉 협상 근거 리포트를 클릭 몇 번으로'),
                               ('💰 수익 구조', '구단 대상 시즌 구독(SaaS) + 맞춤 리포트 건당 과금 + 미디어 데이터 라이선스')]):
        col.markdown(f'<div class="card"><b>{h}</b><br><span class="small">{b}</span></div>', unsafe_allow_html=True)

# ================================================================ 🔎 저평가 스카우팅
elif page == '🔎 저평가 스카우팅':
    st.title('🔎 저평가 선수 스카우팅')
    st.markdown('**가치비율 = 적정 연봉 ÷ 실제 연봉**, **잉여가치 = 적정 연봉 − 실제 연봉**. 잉여가치가 큰 선수일수록 같은 돈으로 더 많은 가치를 삽니다.')
    c = st.columns([1, 1.4, 1, 1])
    year = c[0].selectbox('시즌', YEARS)
    ratio = c[1].slider('가치비율 기준 (배 이상)', 1.0, 4.0, core.UNDERVALUE_RATIO, 0.1)
    min_pa = c[2].number_input('직전 시즌 최소 타석', 200, 700, 300, 50)
    only_fa = c[3].toggle('FA 자격(7년+)만', value=True, help='최저연봉권 선수는 제도 때문에 싸 보이므로 시장 가격이 형성되는 FA 자격 선수끼리 비교')
    t = core.scouting_table(D, year, only_fa, ratio, min_pa)

    k = st.columns(4)
    kpi(k[0], f'{len(t)}명', '저평가 후보')
    kpi(k[1], money(t['surplus'].sum()) if len(t) else '-', '후보 전체 잉여가치 합', accent=True)
    kpi(k[2], f"{t['OPS'].median():.3f}" if len(t) else '-', '후보 OPS 중앙값')
    kpi(k[3], money(t['salary'].median()) if len(t) else '-', '후보 연봉 중앙값')
    st.write('')

    tab1, tab2 = st.tabs(['📋 후보 명단', '📈 연봉 지도'])
    with tab1:
        show = money_table(t, ['name', 'team_id', 'EXP', 'AGE', 'OPS', 'HR', 'RC', 'salary', 'fair_salary', 'surplus', 'value_ratio'], RN)
        st.dataframe(show, hide_index=True, use_container_width=True, column_config=MCFG, height=420)
        st.download_button('📥 후보 명단 CSV 내려받기', t.to_csv(index=False).encode('utf-8-sig'), f'moneyball_scouting_{year}.csv')
    with tab2:
        pool = D[D['year'] == year].copy()
        if only_fa:
            pool = pool[pool['EXP'] >= core.FA_EXP]
        pool['구분'] = np.where(pool.index.isin(t.index), '저평가 후보', '기타')
        pool['actual_m'], pool['fair_m'] = pool['salary'] / 1e6, pool['fair_salary'] / 1e6
        pool = pool[['name', 'team_id', 'OPS', 'actual_m', 'fair_m', '구분']]
        mx = float(max(pool['actual_m'].max(), pool['fair_m'].max()))
        pts = alt.Chart(pool).mark_circle(size=70, opacity=0.75).encode(
            x=alt.X('actual_m:Q', title='실제 연봉 ($M)'), y=alt.Y('fair_m:Q', title='AI 적정 연봉 ($M)'),
            color=alt.Color('구분:N', scale=alt.Scale(domain=['저평가 후보', '기타'], range=[CLAY, '#A9B8AF']), legend=alt.Legend(orient='bottom', title=None)),
            tooltip=['name', 'team_id', alt.Tooltip('OPS:Q', format='.3f'), alt.Tooltip('actual_m:Q', title='실제($M)', format='.2f'), alt.Tooltip('fair_m:Q', title='적정($M)', format='.2f')])
        diag = alt.Chart(pd.DataFrame({'x': [0, mx], 'y': [0, mx]})).mark_line(strokeDash=[5, 4], color=MUTED).encode(x='x', y='y')
        st.altair_chart((diag + pts).properties(height=440), use_container_width=True)
        st.caption('점선 위쪽 = 받는 돈보다 성적 가치가 큰 선수(저평가). 점선에서 멀리 위에 있을수록 가성비가 좋습니다.')

    if len(t):
        st.markdown('#### 🧾 선택 선수 빠른 리포트')
        pick = st.selectbox('선수 선택', t.index, format_func=lambda i: D.loc[i, 'name'])
        row = D.loc[pick]
        for line in core.scouting_report(row, core.percentiles(D, row), BAND):
            st.markdown(line)
    else:
        st.info('조건에 맞는 후보가 없습니다. 가치비율 기준이나 최소 타석을 낮춰 보세요.')
    st.caption('⚠️ 모델은 타격 성적만 봅니다. 수비·포지션·부상 이력은 스카우트가 2차로 검증해야 합니다.')

# ================================================================ 🧾 AI 선수 리포트
elif page == '🧾 AI 선수 리포트':
    st.title('🧾 AI 선수 리포트')
    c = st.columns([1, 2])
    year = c[0].selectbox('시즌', YEARS)
    pool = D[D['year'] == year].sort_values('name')
    pick = c[1].selectbox('선수', pool.index, format_func=lambda i: f"{D.loc[i, 'name']} ({D.loc[i, 'team_id']})")
    row = D.loc[pick]
    pct = core.percentiles(D, row)

    st.markdown(f"### {row['name']} &nbsp;{tag(row['verdict'])}", unsafe_allow_html=True)
    k = st.columns(5)
    kpi(k[0], money(row['salary']), '실제 연봉')
    kpi(k[1], money(row['fair_salary']), 'AI 적정 연봉')
    kpi(k[2], money(row['surplus']), '잉여가치 (적정 − 실제)', accent=row['surplus'] > 0)
    kpi(k[3], f"{row['OPS']:.3f}", '직전 시즌 OPS')
    kpi(k[4], f"{row['RC']:.0f}", '직전 시즌 득점생산(RC)')
    st.write('')

    left, right = st.columns([1, 1.1])
    with left:
        st.markdown('#### 자동 스카우팅 리포트')
        st.markdown('<div class="card">' + '<br>'.join(core.scouting_report(row, pct, BAND)).replace('**', '') + '</div>',
                    unsafe_allow_html=True)
        lo, hi = BAND
        st.caption(f'적정 연봉 범위는 검증 기간 예측 오차의 10~90% 구간(×{lo:.2f} ~ ×{hi:.2f})입니다.')
    with right:
        st.markdown(f'#### {year} 시즌 주전 타자 중 백분위')
        p = pd.DataFrame({'지표': list(pct.keys()), '백분위': list(pct.values())})
        bars = alt.Chart(p).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X('백분위:Q', scale=alt.Scale(domain=[0, 100]), title='백분위 (높을수록 상위)'),
            y=alt.Y('지표:N', sort=list(pct.keys()), title=None),
            color=alt.condition(alt.datum['백분위'] >= 50, alt.value(GREEN), alt.value('#B9C7BF')),
            tooltip=['지표', alt.Tooltip('백분위:Q', format='.0f')])
        rule = alt.Chart(pd.DataFrame({'x': [50]})).mark_rule(strokeDash=[4, 4], color=MUTED).encode(x='x')
        st.altair_chart((bars + rule).properties(height=260), use_container_width=True)

    st.markdown('#### 🤝 비슷한 선수 (k-NN 사례기반 추론) — 연봉 협상 비교 사례')
    sim = core.similar_players(D, pick, n=6)
    st.dataframe(money_table(sim, ['year', 'name', 'team_id', 'EXP', 'AGE', 'OPS', 'HR', 'salary', 'fair_salary'], RN),
                 hide_index=True, use_container_width=True, column_config=MCFG)
    st.markdown(f"비슷한 선수 6명의 실제 연봉 중앙값 **{money(sim['salary'].median())}** · "
                f"이 선수 실제 연봉 **{money(row['salary'])}**")

    hist = D[D['player_id'] == row['player_id']].sort_values('year')
    if len(hist) > 1:
        st.markdown('#### 📅 연봉 이력: 실제 vs AI 적정')
        h = hist.melt(id_vars='year', value_vars=['salary', 'fair_salary'], var_name='구분', value_name='연봉')
        h['구분'] = h['구분'].map({'salary': '실제 연봉', 'fair_salary': 'AI 적정 연봉'})
        h['salary_m'] = h['연봉'] / 1e6
        st.altair_chart(alt.Chart(h).mark_line(point=True, strokeWidth=3).encode(
            x=alt.X('year:O', title='시즌'), y=alt.Y('salary_m:Q', title='연봉 ($M)'),
            color=alt.Color('구분:N', scale=alt.Scale(range=[GREEN, CLAY]), legend=alt.Legend(orient='bottom', title=None)),
            tooltip=['year', '구분', alt.Tooltip('salary_m:Q', title='연봉($M)', format='.2f')]).properties(height=280), use_container_width=True)

# ================================================================ 💰 예산 최적 타선
elif page == '💰 예산 최적 타선':
    st.title('💰 예산 최적 타선 설계')
    st.markdown('예산과 인원을 정하면, **연봉 합계가 예산 이하**이면서 **직전 시즌 득점생산(RC) 합계가 최대**인 선수 조합을 '
                '동적계획법(0-1 냅색 최적화)으로 찾습니다. 비교를 위해 "연봉 높은 스타부터 영입"과 "무작위 영입(300회 평균)" 전략도 계산합니다.')
    c = st.columns([1, 1.6, 1, 1])
    year = c[0].selectbox('시즌', YEARS)
    budget = c[1].slider('타선 예산 ($M)', 10, 150, 60, 5) * 1e6
    slots = c[2].number_input('영입 인원', 5, 12, 9)
    fa_only = c[3].toggle('FA 자격 선수만', value=True, help='실제로 시장에서 영입 가능한 선수만 대상으로 합니다.')
    opt, star, rnd, n_pool = run_optimizer(year, budget, int(slots), fa_only)

    if len(opt) == 0:
        st.warning('이 예산으로는 인원을 채울 수 없습니다. 예산을 늘리거나 인원을 줄여 보세요.')
    else:
        so, ss = core.lineup_summary(opt), core.lineup_summary(star)
        k = st.columns(4)
        kpi(k[0], f"{so['예상 득점생산(RC)']:.0f}", 'AI 타선 예상 득점생산')
        kpi(k[1], f"{so['실제 득점생산(RC)']:.0f}", f'AI 타선 {year} 시즌 실제 득점생산', accent=True)
        kpi(k[2], money(so['총연봉']), f'사용 연봉 (예산 {money(budget)})')
        kpi(k[3], f"${so['득점 1점당 비용'] / 1e3:,.0f}K", '득점 1점당 비용')
        st.write('')

        rows = [('🤖 AI 최적 타선', so), ('⭐ 스타 중심', ss)]
        if rnd:
            rows.append(('🎲 무작위 영입 평균', rnd))
        comp = pd.DataFrame([{'전략': n, '총연봉($M)': s['총연봉'] / 1e6, '예상 RC': s['예상 득점생산(RC)'],
                              f'{year} 실제 RC': s['실제 득점생산(RC)'], '득점 1점당 비용($K)': s['득점 1점당 비용'] / 1e3}
                             for n, s in rows]).round(1)
        left, right = st.columns([1, 1])
        with left:
            st.markdown('#### 전략 비교')
            st.dataframe(comp, hide_index=True, use_container_width=True)
            if ss['실제 득점생산(RC)'] > 0:
                st.success(f"같은 예산으로 AI 타선은 스타 중심 타선보다 {year} 시즌에 실제로 "
                           f"**{so['실제 득점생산(RC)'] / ss['실제 득점생산(RC)']:.1f}배** 많은 득점을 만들었습니다.")
        with right:
            cm = comp.melt(id_vars='전략', value_vars=['예상 RC', f'{year} 실제 RC'], var_name='구분', value_name='RC')
            st.altair_chart(alt.Chart(cm).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                x=alt.X('전략:N', title=None, sort=list(comp['전략'])), xOffset='구분:N',
                y=alt.Y('RC:Q', title='득점생산(RC)'),
                color=alt.Color('구분:N', scale=alt.Scale(range=['#9BB8A8', GREEN]), legend=alt.Legend(orient='bottom', title=None)),
                tooltip=['전략', '구분', alt.Tooltip('RC:Q', format='.0f')]).properties(height=300), use_container_width=True)

        st.markdown('#### 🤖 AI 추천 타선')
        lu = opt.copy()
        lu['RC_now'] = lu['RC_now'].round(1)
        st.dataframe(money_table(lu, ['name', 'team_id', 'EXP', 'AGE', 'OPS', 'HR', 'RC', 'RC_now', 'salary', 'fair_salary', 'verdict'],
                                 {**RN, 'RC': '예상 RC(직전 시즌)', 'RC_now': '실제 RC(해당 시즌)'}),
                     hide_index=True, use_container_width=True, column_config=MCFG)
        st.caption(f'후보 {n_pool}명 중 선택. 예상 RC는 직전 시즌 기준이라 실제 RC보다 높게 나오는 경향(평균 회귀)이 있습니다. '
                   '포지션·수비는 고려하지 않으므로 최종 구성은 전력분석팀이 조정합니다.')
        with st.expander('⭐ 스타 중심 타선 보기'):
            st.dataframe(money_table(star, ['name', 'team_id', 'EXP', 'OPS', 'HR', 'RC', 'salary'], RN),
                         hide_index=True, use_container_width=True, column_config=MCFG)

    with st.expander('📊 전체 백테스트 결과 (검증 시즌 × 예산 30·60·100M, FA 자격 선수)'):
        st.dataframe(R['opt_bt'], hide_index=True, use_container_width=True)
        st.caption('9개 경우 모두 AI 타선이 스타 중심·무작위 영입보다 그 시즌 실제 득점생산이 많았습니다.')

# ================================================================ ⚖️ 선수 비교
elif page == '⚖️ 선수 비교':
    st.title('⚖️ 선수 비교')
    year = st.selectbox('시즌', YEARS)
    pool = D[D['year'] == year].sort_values('salary', ascending=False)
    fmt = lambda i: f"{D.loc[i, 'name']} ({D.loc[i, 'team_id']}, {money(D.loc[i, 'salary'])})"
    c = st.columns(2)
    a = c[0].selectbox('선수 A', pool.index, index=0, format_func=fmt)
    b = c[1].selectbox('선수 B', pool.index, index=min(1, len(pool) - 1), format_func=fmt)
    ra, rb = D.loc[a], D.loc[b]
    for col, r in zip(c, [ra, rb]):
        with col:
            st.markdown(f"<div class='card'><h3 style='margin:0'>{r['name']} {tag(r['verdict'])}</h3>"
                        f"<span class='small'>{r['team_id']} · 경력 {int(r['EXP'])}년 · {int(r['AGE'])}세</span><br><br>"
                        f"실제 연봉 <b>{money(r['salary'])}</b> · AI 적정 <b>{money(r['fair_salary'])}</b><br>"
                        f"OPS <b>{r['OPS']:.3f}</b> · 홈런 <b>{int(r['HR'])}</b> · 득점생산 <b>{r['RC']:.0f}</b><br>"
                        f"득점 1점당 비용 <b>${r['cost_per_run'] / 1e3:,.0f}K</b></div>", unsafe_allow_html=True)
    pa, pb = core.percentiles(D, ra), core.percentiles(D, rb)
    cmp_df = pd.DataFrame({'지표': list(pa) * 2, '백분위': list(pa.values()) + list(pb.values()),
                           '선수': [ra['name']] * len(pa) + [rb['name'] + ' '] * len(pb)})
    st.altair_chart(alt.Chart(cmp_df).mark_bar(cornerRadiusEnd=3).encode(
        y=alt.Y('지표:N', sort=list(pa), title=None), yOffset='선수:N', x=alt.X('백분위:Q', scale=alt.Scale(domain=[0, 100])),
        color=alt.Color('선수:N', scale=alt.Scale(range=[GREEN, CLAY]), legend=alt.Legend(orient='bottom', title=None)),
        tooltip=['선수', '지표', alt.Tooltip('백분위:Q', format='.0f')]).properties(height=340), use_container_width=True)
    cheaper = ra if ra['cost_per_run'] < rb['cost_per_run'] else rb
    other = rb if cheaper is ra else ra
    st.info(f"득점 1점을 사는 비용은 **{cheaper['name']}** 쪽이 ${cheaper['cost_per_run'] / 1e3:,.0f}K로 "
            f"{other['name']}(${other['cost_per_run'] / 1e3:,.0f}K)보다 {other['cost_per_run'] / cheaper['cost_per_run']:.1f}배 효율적입니다.")

# ================================================================ 🏟️ 구단 연봉 효율
elif page == '🏟️ 구단 연봉 효율':
    st.title('🏟️ 구단 연봉 효율')
    st.markdown('구단 연봉 총액 ÷ 타선 득점생산(RC) = **득점 1점을 사는 데 쓴 돈**. 낮을수록 돈을 효율적으로 쓴 구단입니다. '
                '(연봉 총액에는 투수가 포함되므로 구단 간 상대 비교용 지표)')
    T = R['teams']
    year = st.selectbox('시즌', sorted(T['year'].unique())[::-1])
    ty = T[T['year'] == year].copy()
    ty['payroll_m'] = ty['payroll'] / 1e6
    ty['cpr_k'] = ty['cost_per_run'] / 1e3
    best, worst = ty.nsmallest(1, 'cost_per_run').iloc[0], ty.nlargest(1, 'cost_per_run').iloc[0]
    k = st.columns(3)
    kpi(k[0], best['team_id'], f"가장 효율적 (${best['cpr_k']:,.0f}K/득점, 연봉 {int(best['payroll_rank'])}위)")
    kpi(k[1], worst['team_id'], f"가장 비효율적 (${worst['cpr_k']:,.0f}K/득점)", accent=True)
    kpi(k[2], f"{worst['cost_per_run'] / best['cost_per_run']:.1f}배", '최고·최저 구단의 득점 1점당 비용 차이')
    st.write('')
    med_x, med_y = ty['payroll_m'].median(), ty['team_RC'].median()
    pts = alt.Chart(ty).mark_circle(size=160, opacity=0.85, color=GREEN).encode(
        x=alt.X('payroll_m:Q', title='연봉 총액 ($M)', scale=alt.Scale(zero=False)),
        y=alt.Y('team_RC:Q', title='타선 득점생산 (RC)', scale=alt.Scale(zero=False)),
        tooltip=['team_id', alt.Tooltip('payroll_m:Q', format='.1f'), alt.Tooltip('team_RC:Q', format='.0f'), alt.Tooltip('cpr_k:Q', format='.0f')])
    lbl = pts.mark_text(dy=-12, fontSize=11, color=INK).encode(text='team_id')
    vx = alt.Chart(pd.DataFrame({'x': [med_x]})).mark_rule(strokeDash=[4, 4], color=MUTED).encode(x='x')
    hy = alt.Chart(pd.DataFrame({'y': [med_y]})).mark_rule(strokeDash=[4, 4], color=MUTED).encode(y='y')
    st.altair_chart((pts + lbl + vx + hy).properties(height=460), use_container_width=True)
    st.caption('왼쪽 위 = 적게 쓰고 많이 득점한 구단(머니볼형), 오른쪽 아래 = 많이 쓰고 적게 득점한 구단.')
    st.dataframe(ty.sort_values('cost_per_run')[['team_id', 'payroll_m', 'team_RC', 'cpr_k', 'payroll_rank', 'efficiency_rank']]
                 .rename(columns={'team_id': '구단', 'payroll_m': '연봉 총액($M)', 'team_RC': '득점생산(RC)', 'cpr_k': '득점 1점당($K)',
                                  'payroll_rank': '연봉 순위', 'efficiency_rank': '효율 순위'}).round(1),
                 hide_index=True, use_container_width=True)

# ================================================================ 🧮 연봉 협상 시뮬레이터
elif page == '🧮 연봉 협상 시뮬레이터':
    st.title('🧮 연봉 협상 시뮬레이터')
    st.markdown('성적과 경력을 넣으면 AI가 **적정 연봉과 범위**를 계산하고, 성적이 가장 비슷한 실제 선수들의 연봉을 근거로 보여 줍니다.')
    c1, c2, c3 = st.columns(3)
    ops = c1.slider('직전 시즌 OPS', 0.550, 1.100, 0.790, 0.005)
    hr = c1.slider('직전 시즌 홈런', 0, 50, 20)
    sb = c2.slider('직전 시즌 도루', 0, 50, 5)
    pa = c2.slider('직전 시즌 타석', 200, 750, 560, 10)
    exp = c3.slider('빅리그 경력(년)', 1, 20, 7)
    age = c3.slider('나이', 21, 41, 29)
    year = st.select_slider('기준 시즌(리그 연봉 수준)', options=sorted(D['year'].unique()), value=D['year'].max())
    med = float(D.loc[D['year'] == year, 'league_median'].iloc[0])
    fair = core.simulate(MODELS, med, OPS=ops, HR=hr, SB=sb, PA=pa, EXP=exp, AGE=age)
    lo, hi = BAND
    k = st.columns(3)
    kpi(k[0], money(fair), 'AI 적정 연봉', accent=True)
    kpi(k[1], f'{money(fair * lo)} ~ {money(fair * hi)}', '적정 연봉 범위 (10~90%)')
    kpi(k[2], money(med), f'{year} MLB 연봉 중앙값')
    st.write('')
    probe = pd.DataFrame([{'OPS': ops, 'HR': hr, 'SB': sb, 'PA': pa, 'EXP': exp, 'AGE': age}])
    cols = ['OPS', 'HR', 'SB', 'PA', 'EXP', 'AGE']
    base = D[D['year'] == year]
    z = (base[cols] - D[cols].mean()) / D[cols].std()
    zp = (probe[cols].iloc[0] - D[cols].mean()) / D[cols].std()
    near = base.assign(dist=np.sqrt(((z - zp) ** 2).sum(axis=1))).nsmallest(5, 'dist')
    st.markdown(f'#### 🤝 {year} 시즌에 가장 비슷했던 실제 선수 5명')
    st.dataframe(money_table(near, ['name', 'team_id', 'EXP', 'AGE', 'OPS', 'HR', 'SB', 'PA', 'salary'], RN),
                 hide_index=True, use_container_width=True, column_config=MCFG)
    st.markdown(f"비교 선수 실제 연봉 중앙값 **{money(near['salary'].median())}** → 협상 시작점 제안: "
                f"**{money((fair + near['salary'].median()) / 2)}** (AI 적정가와 시장 사례의 평균)")
    if not (D['OPS'].min() <= ops <= D['OPS'].max()) or exp > D['EXP'].max():
        st.warning('입력값이 학습 데이터 범위를 벗어났습니다(외삽). 결과를 참고용으로만 보세요.')

# ================================================================ 📊 모델과 데이터
else:
    st.title('📊 모델과 데이터')
    tab1, tab2, tab3, tab4 = st.tabs(['데이터 설계', '탐색(EDA)', '모델 성능', '검증·한계'])
    with tab1:
        st.markdown(f"""
- **출처:** Kaggle "The History of Baseball" (Sean Lahman Baseball Database) — batting, salary, player
- **분석 단위:** 선수 1명의 한 시즌 계약 (행 1개) · {len(D):,}건 · 선수 {D['player_id'].nunique():,}명 · {D['year'].min()}–{D['year'].max()}
- **입력(X):** 직전 시즌 OPS·홈런·도루·타석, 빅리그 경력(+경력²), 나이 → 계약 시점에 알 수 있는 정보만(누수 방지)
- **목표(Y):** log(연봉 ÷ 그 해 MLB 연봉 중앙값) — 해마다 오르는 연봉 수준을 제거
- **전처리:** 시즌 중 이적 기록 합산, 연봉 0 제거, 나이 결측은 중앙값, 직전 시즌 200타석 이상 주전급만, 2000년 이후
- **파생 지표:** 득점생산 RC = (안타+볼넷) × 루타 ÷ (타수+볼넷) (Bill James), 잉여가치 = 적정 연봉 − 실제 연봉
- **분할:** {R['cut']}년 이전 학습 · {R['cut']}–{D['year'].max()} 검증 (시간순, 미래로 과거를 맞히지 않도록)""")
    with tab2:
        c = st.columns(2)
        med = D.groupby('year')['league_median'].first().reset_index()
        med['median_m'] = med['league_median'] / 1e6
        c[0].markdown('**MLB 연봉 중앙값 추이**')
        c[0].altair_chart(alt.Chart(med).mark_line(point=True, color=GREEN, strokeWidth=3).encode(
            x=alt.X('year:O', title=None), y=alt.Y('median_m:Q', title='연봉 중앙값 ($M)')).properties(height=260), use_container_width=True)
        c[1].markdown('**경력 단계별 연봉 (로그 축)**')
        c[1].altair_chart(alt.Chart(D[['stage', 'salary']].astype({'stage': str})).mark_boxplot(color=GREEN).encode(
            x=alt.X('stage:N', title=None, sort=['최저연봉권(0~3년)', '연봉조정(4~6년)', 'FA 자격(7년+)']),
            y=alt.Y('salary:Q', scale=alt.Scale(type='log'), title='연봉($)')).properties(height=260), use_container_width=True)
        corr = D[core.FEATURES + ['RC', 'y']].corr()['y'].drop('y').rename(index={**core.FEATURE_KR, 'RC': '득점생산(RC)'}).round(3)
        st.markdown('**목표변수와의 상관계수** (상관은 인과가 아니므로 다중회귀·앙상블로 다른 변수를 고정한 효과를 봄)')
        st.dataframe(corr.to_frame('r'), use_container_width=True)
    with tab3:
        st.markdown(f"**검증 기간({R['cut']}–{D['year'].max()}) 성능** — 기준선은 모든 선수에게 학습 평균을 예측")
        st.dataframe(R['metrics'], use_container_width=True)
        c = st.columns(2)
        c[0].markdown('**모델 선택: 학습 기간 내부검증 R²** (검증 데이터는 선택에 쓰지 않음)')
        c[0].dataframe(R['inner'].to_frame('R²'), use_container_width=True)
        c[0].caption(f"앙상블(회귀+나무+신경망 평균)이 내부검증에서 가장 높아 서비스 엔진으로 채택. k-NN의 k={R['k']}도 내부검증으로 선택.")
        coef = R['coefs'].rename(index=core.FEATURE_KR).reset_index()
        coef.columns = ['변수', '표준화 계수']
        c[1].markdown('**선형회귀 표준화 계수 (해석용)**')
        c[1].altair_chart(alt.Chart(coef).mark_bar().encode(
            x='표준화 계수:Q', y=alt.Y('변수:N', sort='-x', title=None),
            color=alt.condition(alt.datum['표준화 계수'] > 0, alt.value(GREEN), alt.value(CLAY))).properties(height=260),
            use_container_width=True)
        tt = R['test'].copy()
        tt['예측'] = core.predict(MODELS, tt)
        st.markdown('**예측 vs 실제 (검증 기간, 로그 상대연봉)**')
        lim = [float(min(tt['y'].min(), tt['예측'].min())), float(max(tt['y'].max(), tt['예측'].max()))]
        st.altair_chart((alt.Chart(pd.DataFrame({'x': lim, 'y': lim})).mark_line(strokeDash=[5, 4], color=MUTED).encode(x='x', y='y') +
                         alt.Chart(tt[['예측', 'y', 'name', 'year']]).mark_circle(size=28, opacity=0.45, color=GREEN).encode(
                             x=alt.X('예측:Q', title='예측'), y=alt.Y('y:Q', title='실제'), tooltip=['name', 'year'])).properties(height=340),
                        use_container_width=True)
    with tab4:
        st.markdown('**백테스트 ① 저평가 후보의 연봉은 다음 시즌 실제로 올랐나?**')
        st.dataframe(R['backtest'], use_container_width=True)
        st.caption('후보는 리그 대비 상대연봉이 유지된 반면 나머지는 줄었습니다 → 시장이 나중에 가치를 일부 인정. 단, 후보 수가 적어 추가 검증 필요.')
        st.markdown('**백테스트 ② AI 타선은 그 시즌 실제로 더 많은 득점을 만들었나?**')
        st.dataframe(R['opt_bt'], hide_index=True, use_container_width=True)
        st.markdown('**한계와 다음 단계**')
        st.markdown('- 타격만 반영: 수비·포지션·부상·투수 미반영 → 수비 지표·투수 모델 추가\n'
                    f"- 연봉 데이터가 {D['year'].max()}년까지 → 최신 시즌·KBO 데이터로 확장\n"
                    '- 예측 범위가 넓음(개인 협상·시장 상황 영향) → 계약 기간·옵션, 에이전트 정보 반영\n'
                    '- 실제 도입 시 일부 구단·시즌에 먼저 적용해 영입 성과를 A/B 비교')
