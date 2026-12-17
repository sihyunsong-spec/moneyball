# -*- coding: utf-8 -*-
"""
MoneyballAI — 분석 엔진
성적 대비 저평가 타자를 찾고, 한정된 예산으로 가장 많은 득점을 만드는 타선을 설계한다.

데이터: Sean Lahman Baseball Database (Kaggle "The History of Baseball")
  batting.csv(타격), salary.csv(연봉), player.csv(이름·출생연도)
  Kaggle 버전(소문자 열)과 원본(playerID, yearID, 2B ...)을 모두 읽는다.

분석 흐름 (강의 순서)
  3장 전처리 → 4장 상관 → 5장 회귀 → 6장 평가 → 7장 의사결정나무 → 10장 k-NN → 11장 신경망·시간순 분할
비즈니스 기능
  저평가 스카우팅 · 잉여가치($) · 예산 최적 타선(냅색 최적화) · 구단 연봉 효율 · 협상 시뮬레이터 · 자동 스카우팅 리포트
"""
import glob
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsRegressor, NearestNeighbors
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

# ---------------------------------------------------------------- 설정
MIN_PA = 200              # 직전 시즌 200타석 이상 = 주전급 타자
START_YEAR = 2000         # 현대 연봉 체계
TEST_YEARS = 3            # 마지막 3개 시즌 = 검증용 (시간순 분할)
FEATURES = ['OPS', 'HR', 'SB', 'PA', 'EXP', 'AGE']
FEATURE_KR = {'OPS': '직전 시즌 OPS', 'HR': '직전 시즌 홈런', 'SB': '직전 시즌 도루',
              'PA': '직전 시즌 타석', 'EXP': '빅리그 경력', 'AGE': '나이', 'EXP2': '경력²(곡선 효과)'}
UNDERVALUE_RATIO = 1.5    # 적정 연봉이 실제의 1.5배 이상 → 저평가
FA_EXP = 7                # 경력 7년 이상 = FA 시장 가격으로 비교 가능
MODEL_KR = {'linear': '다중 선형회귀', 'tree': '의사결정나무', 'knn': 'k-NN 회귀',
            'mlp': '인공신경망', 'ensemble': '앙상블(회귀+나무+신경망)'}

RENAME = {'playerid': 'player_id', 'yearid': 'year', 'teamid': 'team_id', 'lgid': 'league_id',
          '2b': 'double', '3b': 'triple', 'gidp': 'g_idp', 'birthyear': 'birth_year',
          'namefirst': 'name_first', 'namelast': 'name_last'}
NUM = ['g', 'ab', 'r', 'h', 'double', 'triple', 'hr', 'rbi', 'sb', 'cs', 'bb', 'so', 'ibb', 'hbp', 'sh', 'sf']


# ================================================================ 1. 데이터 읽기
def _find(folder, *keys):
    for f in sorted(glob.glob(os.path.join(folder, '*.csv'))):
        name = os.path.basename(f).lower()
        if any(name.startswith(k) for k in keys) and 'post' not in name:
            return f
    return None


def _read(path):
    df = pd.read_csv(path, low_memory=False)
    df.columns = [c.strip().lower() for c in df.columns]
    return df.rename(columns=RENAME)


def load_raw(folder='data'):
    b, s = _find(folder, 'batting'), _find(folder, 'salar')
    p = _find(folder, 'player', 'people', 'master')
    if b is None or s is None:
        raise FileNotFoundError(f"'{folder}' 폴더에 batting.csv 와 salary.csv 가 있어야 합니다.")
    return _read(b), _read(s), (_read(p) if p else None)


# ================================================================ 2. 전처리 · 특성
def batting_season(batting):
    """선수-시즌 단위 타격 기록 (시즌 중 이적 합산) + 비율 지표 + 득점생산(Runs Created)"""
    bat = batting.copy()
    for c in NUM:
        if c not in bat.columns:
            bat[c] = 0
        bat[c] = pd.to_numeric(bat[c], errors='coerce').fillna(0)
    g = bat.groupby(['player_id', 'year'], as_index=False)[NUM].sum()
    g['PA'] = g['ab'] + g['bb'] + g['hbp'] + g['sf'] + g['sh']
    g['TB'] = g['h'] + g['double'] + 2 * g['triple'] + 3 * g['hr']
    g['AVG'] = g['h'] / g['ab'].replace(0, np.nan)
    g['OBP'] = (g['h'] + g['bb'] + g['hbp']) / (g['ab'] + g['bb'] + g['hbp'] + g['sf']).replace(0, np.nan)
    g['SLG'] = g['TB'] / g['ab'].replace(0, np.nan)
    g['OPS'] = g['OBP'] + g['SLG']
    # Bill James Runs Created: 선수 한 명이 만들어 낸 득점 추정치 (머니볼의 핵심 지표)
    g['RC'] = (g['h'] + g['bb']) * g['TB'] / (g['ab'] + g['bb']).replace(0, np.nan)
    return g.rename(columns={'hr': 'HR', 'sb': 'SB', 'rbi': 'RBI'})


def build_dataset(batting, salary, people=None):
    """행 1개 = 선수 1명의 한 시즌 계약. 입력은 '직전 시즌' 성적(계약 시점에 알 수 있는 정보만)."""
    g = batting_season(batting)
    first_year = batting.groupby('player_id')['year'].min().rename('debut')

    prev = g[['player_id', 'year', 'PA', 'AVG', 'OBP', 'SLG', 'OPS', 'HR', 'SB', 'RBI', 'RC']].copy()
    prev['year'] = prev['year'] + 1
    cur = g[['player_id', 'year', 'PA', 'OPS', 'RC']].rename(
        columns={'PA': 'PA_now', 'OPS': 'OPS_now', 'RC': 'RC_now'})        # 계약 시즌의 실제 성적 (백테스트용)

    sal = salary[['player_id', 'year', 'team_id', 'salary']].copy()
    sal['salary'] = pd.to_numeric(sal['salary'], errors='coerce')
    sal = sal[sal['salary'] > 0]
    sal = sal.groupby(['player_id', 'year'], as_index=False).agg(salary=('salary', 'sum'), team_id=('team_id', 'last'))
    med = sal.groupby('year')['salary'].median()

    df = (sal.merge(prev, on=['player_id', 'year'], how='inner')
             .merge(cur, on=['player_id', 'year'], how='left')
             .merge(first_year, on='player_id', how='left'))
    df['EXP'] = df['year'] - df['debut']

    if people is not None and 'birth_year' in people.columns:
        cols = ['player_id', 'birth_year'] + [c for c in ['name_first', 'name_last'] if c in people.columns]
        df = df.merge(people[cols], on='player_id', how='left')
        df['AGE'] = df['year'] - df['birth_year']
        df['name'] = (df.get('name_first', pd.Series('', index=df.index)).fillna('') + ' ' +
                      df.get('name_last', pd.Series('', index=df.index)).fillna('')).str.strip()
    else:
        df['AGE'] = np.nan
        df['name'] = df['player_id']
    df['AGE'] = df['AGE'].fillna(df['AGE'].median() if df['AGE'].notna().any() else 28)
    df.loc[df['name'].eq(''), 'name'] = df['player_id']

    df = df[(df['year'] >= START_YEAR) & (df['PA'] >= MIN_PA)].dropna(subset=['OPS']).copy()
    df['league_median'] = df['year'].map(med)
    df['y'] = np.log(df['salary'] / df['league_median'])       # 목표: 그 해 MLB 연봉 중앙값 대비 연봉(로그)

    nxt = sal[['player_id', 'year', 'salary']].copy()
    nxt['year'] = nxt['year'] - 1
    nxt['next_y'] = np.log(nxt['salary'] / (nxt['year'] + 1).map(med))
    df = df.merge(nxt[['player_id', 'year', 'next_y']], on=['player_id', 'year'], how='left')

    df['stage'] = pd.cut(df['EXP'], [-1, 3, 6, 100], labels=['최저연봉권(0~3년)', '연봉조정(4~6년)', 'FA 자격(7년+)'])
    df['label'] = df['name'] + ' · ' + df['year'].astype(str) + ' · ' + df['team_id'].astype(str)
    return df.reset_index(drop=True)


# ================================================================ 3. 모델
def split_by_time(df):
    cut = df['year'].max() - TEST_YEARS + 1
    return df[df['year'] < cut].copy(), df[df['year'] >= cut].copy(), cut


def design(df):
    X = df[FEATURES].astype(float).copy()
    X['EXP2'] = X['EXP'] ** 2                     # 경력 효과는 초반 급등 후 둔화하는 곡선
    return X


def train_models(train, k=15):
    X, y = design(train), train['y']
    sc = StandardScaler().fit(X)                  # 학습 데이터에만 fit (누수 방지)
    Xs = sc.transform(X)
    m = {'scaler': sc, 'baseline': float(y.mean()),
         'linear': LinearRegression().fit(Xs, y),
         'tree': DecisionTreeRegressor(max_depth=6, min_samples_leaf=30, random_state=42).fit(Xs, y),
         'knn': KNeighborsRegressor(n_neighbors=k).fit(Xs, y),
         'mlp': MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1.0, max_iter=2000, random_state=42).fit(Xs, y)}
    return m


def predict(models, df, which='ensemble'):
    Xs = models['scaler'].transform(design(df))
    if which == 'ensemble':
        return np.mean([models[w].predict(Xs) for w in ('linear', 'tree', 'mlp')], axis=0)
    return models[which].predict(Xs)


def fair_salary(models, df, which='ensemble'):
    return np.exp(predict(models, df, which)) * df['league_median'].values


def evaluate(models, test):
    y, sal, med = test['y'].values, test['salary'].values, test['league_median'].values
    rows = {}
    for w in ['baseline', 'linear', 'tree', 'knn', 'mlp', 'ensemble']:
        p = np.full(len(y), models['baseline']) if w == 'baseline' else predict(models, test, w)
        rows['기준선(평균)' if w == 'baseline' else MODEL_KR[w]] = {
            'R2': r2_score(y, p), 'RMSE(log)': float(np.sqrt(mean_squared_error(y, p))),
            'MAE(백만$)': mean_absolute_error(sal, np.exp(p) * med) / 1e6}
    return pd.DataFrame(rows).T.round(3)


def inner_validation(train, k=15):
    """모델 선택은 검증 기간이 아니라 학습 기간 안의 마지막 2개 시즌으로 (시간순 내부검증)"""
    years = sorted(train['year'].unique())
    a, b = train[train['year'] < years[-2]], train[train['year'] >= years[-2]]
    m = train_models(a, k=k)
    return pd.Series({MODEL_KR[w]: r2_score(b['y'], predict(m, b, w)) for w in
                      ['linear', 'tree', 'knn', 'mlp', 'ensemble']}).round(3)


def best_k(train, ks=(5, 10, 15, 20, 30, 50)):
    years = sorted(train['year'].unique())
    a, b = train[train['year'] < years[-2]], train[train['year'] >= years[-2]]
    out = []
    for k in ks:
        X = design(a); sc = StandardScaler().fit(X)
        knn = KNeighborsRegressor(n_neighbors=k).fit(sc.transform(X), a['y'])
        out.append((k, r2_score(b['y'], knn.predict(sc.transform(design(b))))))
    return pd.DataFrame(out, columns=['k', 'R2(내부검증)']).round(3)


def standardized_coefs(models):
    return pd.Series(models['linear'].coef_, index=FEATURES + ['EXP2']).round(3)


def error_band(models, test):
    """예측구간: 검증 기간 오차(실제/적정 비율)의 10%·90% 분위 → '적정 연봉 범위'로 표시"""
    r = np.exp(test['y'].values - predict(models, test))
    return float(np.quantile(r, 0.1)), float(np.quantile(r, 0.9))


# ================================================================ 4. 비즈니스 기능
def enrich(models, df):
    """모든 선수-시즌에 적정 연봉, 가치비율, 잉여가치($), 득점 1점당 비용을 붙인다."""
    d = df.copy()
    d['fair_salary'] = fair_salary(models, d)
    d['value_ratio'] = d['fair_salary'] / d['salary']
    d['surplus'] = d['fair_salary'] - d['salary']                  # +면 싸게 계약(구단 이득)
    d['cost_per_run'] = d['salary'] / d['RC'].clip(lower=1)
    d['verdict'] = np.select([d['value_ratio'] >= UNDERVALUE_RATIO, d['value_ratio'] <= 1 / UNDERVALUE_RATIO],
                             ['저평가', '고평가'], '적정')
    return d


def scouting_table(d, year=None, only_fa=True, ratio=UNDERVALUE_RATIO, min_pa=MIN_PA):
    t = d.copy()
    if year is not None:
        t = t[t['year'] == year]
    if only_fa:
        t = t[t['EXP'] >= FA_EXP]       # 최저연봉권은 제도상 싸 보이므로 FA 시장끼리 비교
    t = t[(t['value_ratio'] >= ratio) & (t['PA'] >= min_pa)]
    return t.sort_values('surplus', ascending=False)


def backtest(models, test, ratio=UNDERVALUE_RATIO):
    """저평가 후보의 상대연봉이 다음 시즌 실제로 더 올랐나 (시장이 나중에 가치를 인정했나)"""
    d = test[(test['EXP'] >= FA_EXP) & test['next_y'].notna()].copy()
    d['value_ratio'] = fair_salary(models, d) / d['salary']
    d['group'] = np.where(d['value_ratio'] >= ratio, '저평가 후보', '나머지')
    d['change'] = np.exp(d['next_y'] - d['y'])
    out = d.groupby('group')['change'].agg(['count', 'median', 'mean']).round(3)
    out.columns = ['선수 수', '다음 시즌 상대연봉 변화(중앙값, 배)', '평균(배)']
    return out


def optimize_lineup(pool, budget, slots=9, unit=50_000):
    """예산 최적 타선: 연봉 합계 ≤ 예산, 선수 수 = slots, 직전 시즌 득점생산(RC) 합계 최대
    0-1 냅색 + 인원 제약 동적계획법 (예산을 5만 달러 단위로 이산화)"""
    p = pool.dropna(subset=['RC']).reset_index(drop=True)
    cost = np.ceil(p['salary'].values / unit).astype(int)
    val = p['RC'].values.astype(float)
    B = int(budget // unit)
    NEG = -1e18
    dp = np.full((slots + 1, B + 1), NEG); dp[0, :] = 0.0
    take = np.zeros((len(p), slots + 1, B + 1), dtype=bool)
    for i in range(len(p)):
        c, v = cost[i], val[i]
        if c > B:
            continue
        for s in range(slots, 0, -1):
            cand = dp[s - 1, :B + 1 - c] + v
            better = cand > dp[s, c:]
            dp[s, c:] = np.where(better, cand, dp[s, c:])
            take[i, s, c:] = better
    if dp[slots, B] <= NEG / 2:
        return p.iloc[[]]
    s, b, chosen = slots, B, []
    for i in range(len(p) - 1, -1, -1):
        if s > 0 and take[i, s, b]:
            chosen.append(i); b -= cost[i]; s -= 1
    return p.iloc[chosen[::-1]].sort_values('RC', ascending=False)


def star_lineup(pool, budget, slots=9):
    """비교용 '스타 중심' 전략: 연봉 높은 선수부터 예산 안에서 채운다 (이름값 위주 영입)"""
    p = pool.dropna(subset=['RC']).sort_values('salary', ascending=False)
    chosen, spent = [], 0.0
    for idx, r in p.iterrows():
        rest = slots - len(chosen) - 1
        cheapest_rest = p.loc[~p.index.isin(chosen + [idx]), 'salary'].nsmallest(rest).sum() if rest > 0 else 0
        if spent + r['salary'] + cheapest_rest <= budget:
            chosen.append(idx); spent += r['salary']
        if len(chosen) == slots:
            break
    return p.loc[chosen]


def random_lineup(pool, budget, slots=9, trials=300, seed=42):
    """비교용 '평균적 구단' 전략: 선수를 무작위 순서로 보면서 예산이 허락하면 영입 (300번 반복 평균)"""
    p = pool.dropna(subset=['RC']).reset_index(drop=True)
    sal, rc, rc_now = p['salary'].values, p['RC'].values, p['RC_now'].fillna(0).values
    rng = np.random.default_rng(seed)
    res = []
    for _ in range(trials):
        chosen, spent = [], 0.0
        for i in rng.permutation(len(p)):
            rest = slots - len(chosen) - 1
            others = np.delete(sal, chosen + [i])
            need = np.sort(others)[:rest].sum() if rest > 0 else 0
            if spent + sal[i] + need <= budget:
                chosen.append(i); spent += sal[i]
            if len(chosen) == slots:
                break
        if len(chosen) == slots:
            res.append((sal[chosen].sum(), rc[chosen].sum(), rc_now[chosen].sum()))
    if not res:
        return None
    a = np.array(res).mean(axis=0)
    return {'선수 수': slots, '총연봉': a[0], '예상 득점생산(RC)': a[1], '실제 득점생산(RC)': a[2],
            '득점 1점당 비용': a[0] / max(a[1], 1)}


def optimizer_backtest(d, years, budgets=(30e6, 60e6, 100e6), slots=9):
    """검증: 시즌 시작 전 정보로 짠 AI 타선이 그 시즌 실제로 득점을 더 만들었나"""
    rows = []
    for yr in years:
        pool = d[(d['year'] == yr) & (d['EXP'] >= FA_EXP)]
        for b in budgets:
            o, s, r = lineup_summary(optimize_lineup(pool, b, slots)), lineup_summary(star_lineup(pool, b, slots)), random_lineup(pool, b, slots)
            rows.append({'시즌': yr, '예산($M)': b / 1e6, 'AI 타선 실제 RC': o['실제 득점생산(RC)'],
                         '스타 중심 실제 RC': s['실제 득점생산(RC)'], '무작위 평균 실제 RC': r['실제 득점생산(RC)'] if r else np.nan})
    out = pd.DataFrame(rows)
    out['AI ÷ 스타'] = out['AI 타선 실제 RC'] / out['스타 중심 실제 RC']
    out['AI ÷ 무작위'] = out['AI 타선 실제 RC'] / out['무작위 평균 실제 RC']
    return out.round(2)


def lineup_summary(lu):
    if len(lu) == 0:
        return {'선수 수': 0, '총연봉': 0, '예상 득점생산(RC)': 0, '실제 득점생산(RC)': 0, '득점 1점당 비용': np.nan}
    return {'선수 수': len(lu), '총연봉': lu['salary'].sum(), '예상 득점생산(RC)': lu['RC'].sum(),
            '실제 득점생산(RC)': lu['RC_now'].fillna(0).sum(),
            '득점 1점당 비용': lu['salary'].sum() / max(lu['RC'].sum(), 1)}


def team_efficiency(batting, salary):
    """구단별 시즌 연봉 총액 vs 타선 득점생산(RC) → 득점 1점을 사는 데 쓴 돈"""
    bat = batting.copy()
    for c in ['ab', 'h', 'double', 'triple', 'hr', 'bb']:
        bat[c] = pd.to_numeric(bat[c], errors='coerce').fillna(0)
    t = bat.groupby(['team_id', 'year'], as_index=False)[['ab', 'h', 'double', 'triple', 'hr', 'bb']].sum()
    tb = t['h'] + t['double'] + 2 * t['triple'] + 3 * t['hr']
    t['team_RC'] = (t['h'] + t['bb']) * tb / (t['ab'] + t['bb'])
    s = salary.copy()
    s['salary'] = pd.to_numeric(s['salary'], errors='coerce')
    pay = s.groupby(['team_id', 'year'], as_index=False)['salary'].sum().rename(columns={'salary': 'payroll'})
    out = t.merge(pay, on=['team_id', 'year'])
    out = out[out['year'] >= START_YEAR].copy()
    out['cost_per_run'] = out['payroll'] / out['team_RC']
    out['payroll_rank'] = out.groupby('year')['payroll'].rank(ascending=False)
    out['efficiency_rank'] = out.groupby('year')['cost_per_run'].rank()
    return out[['team_id', 'year', 'payroll', 'team_RC', 'cost_per_run', 'payroll_rank', 'efficiency_rank']]


def similar_players(df, row_index, n=5):
    """k-NN 사례기반 추론: 성적·경력·나이가 가장 비슷한 선수들 (연봉 협상의 비교 사례)"""
    cols = ['OPS', 'HR', 'SB', 'PA', 'EXP', 'AGE']
    sc = StandardScaler().fit(df[cols])
    nn = NearestNeighbors(n_neighbors=n + 1).fit(sc.transform(df[cols]))
    dist, idx = nn.kneighbors(sc.transform(df.loc[[row_index], cols]))
    res = df.iloc[idx[0]].copy()
    res['distance'] = dist[0]
    return res[res.index != row_index].head(n)


def percentiles(d, row):
    """같은 시즌 주전 타자 중 백분위 (높을수록 상위)"""
    pool = d[d['year'] == row['year']]
    out = {}
    for c, kr in [('OPS', 'OPS'), ('HR', '홈런'), ('SB', '도루'), ('PA', '출전(타석)'), ('RC', '득점생산'),
                  ('value_ratio', '가성비')]:
        out[kr] = float((pool[c] < row[c]).mean() * 100)
    return out


def scouting_report(row, pct, band):
    """규칙 기반 자동 스카우팅 리포트 (숫자를 문장으로 바꿔 주는 기능)"""
    lo, hi = band
    money = lambda x: f'${x / 1e6:,.2f}M'
    lines = [f"**{row['name']}** ({int(row['year'])} 시즌, {row['team_id']}, 경력 {int(row['EXP'])}년, {int(row['AGE'])}세)"]
    strong = [k for k, v in pct.items() if v >= 75 and k != '가성비']
    weak = [k for k, v in pct.items() if v <= 25 and k != '가성비']
    if strong:
        lines.append('강점: 같은 시즌 주전 타자 중 ' + ', '.join(f'{k}(상위 {100 - pct[k]:.0f}%)' for k in strong) + '.')
    if weak:
        lines.append('약점: ' + ', '.join(f'{k}(하위 {max(pct[k], 1):.0f}%)' for k in weak) + '.')
    lines.append(f"성적으로 본 적정 연봉은 {money(row['fair_salary'])} (범위 {money(row['fair_salary'] * lo)} ~ "
                 f"{money(row['fair_salary'] * hi)}), 실제 연봉은 {money(row['salary'])}.")
    if row['verdict'] == '저평가':
        rec = f"✅ 영입 추천 — 적정가 대비 {row['value_ratio']:.1f}배 싸게 계약되어 약 {money(row['surplus'])}의 잉여가치."
    elif row['verdict'] == '고평가':
        rec = f"⚠️ 주의 — 성적 대비 {1 / row['value_ratio']:.1f}배 비싸게 계약. 트레이드·재계약 시 감액 협상 근거."
    else:
        rec = '➖ 적정 — 성적과 연봉이 대체로 맞음. 가격보다 팀 필요(포지션·좌우)에 따라 판단.'
    if row['EXP'] < FA_EXP and row['verdict'] == '저평가':
        rec += ' 단, 경력 7년 미만이라 제도상 연봉이 낮은 영향이 큼(FA 시장가 아님).'
    lines.append(rec)
    return lines


def simulate(models, league_median, **stats):
    one = pd.DataFrame([stats])[FEATURES]
    one['league_median'] = league_median
    return float(fair_salary(models, one)[0])


# ================================================================ 5. 한 번에 실행
def run_all(folder='data'):
    batting, salary, people = load_raw(folder)
    df = build_dataset(batting, salary, people)
    train, test, cut = split_by_time(df)
    ks = best_k(train)
    k = int(ks.sort_values('R2(내부검증)', ascending=False).iloc[0]['k'])
    inner = inner_validation(train, k=k)
    models = train_models(train, k=k)
    d = enrich(models, df)
    return {'df': d, 'train': train, 'test': test, 'cut': cut, 'k_table': ks, 'k': k, 'inner': inner,
            'models': models, 'metrics': evaluate(models, test), 'coefs': standardized_coefs(models),
            'band': error_band(models, test), 'backtest': backtest(models, test),
            'teams': team_efficiency(batting, salary),
            'opt_bt': optimizer_backtest(d, list(range(cut, int(df['year'].max()) + 1)))}


if __name__ == '__main__':
    import sys
    r = run_all(sys.argv[1] if len(sys.argv) > 1 else 'data')
    d = r['df']
    print('행:', len(d), '선수:', d['player_id'].nunique(), '학습:', len(r['train']), '검증:', len(r['test']), 'cut', r['cut'])
    print('\n[k]\n', r['k_table'], '\n[내부검증 R2]\n', r['inner'], '\n[검증]\n', r['metrics'])
    print('\n[계수]\n', r['coefs'], '\n[예측구간]', r['band'], '\n[백테스트]\n', r['backtest'])
    print('\n[저평가 2015]\n', scouting_table(d, 2015)[['name', 'team_id', 'EXP', 'OPS', 'salary', 'fair_salary', 'value_ratio', 'surplus']].head(8))
    pool = d[d['year'] == 2015]
    for bud in [30e6, 60e6, 100e6]:
        opt, star = optimize_lineup(pool, bud), star_lineup(pool, bud)
        print(bud, 'OPT', lineup_summary(opt), '\n     STAR', lineup_summary(star))
    print(r['opt_bt'])
    t = r['teams']
    print(t[t.year == 2015].sort_values('cost_per_run').head(5))
    row = d.loc[scouting_table(d, 2015).index[0]]
    print('\n'.join(scouting_report(row, percentiles(d, row), r['band'])))
