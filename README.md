# ⚾ MoneyballAI — 적은 돈으로 더 많은 득점을 사는 AI 스카우팅 플랫폼
AI Business Challenge 2027 · Streamlit 웹앱 · 비밀번호 **kmis**

## 폴더 구성
```
moneyball/
├─ app.py                 # 웹앱 화면 (8개 메뉴)
├─ core.py                # 분석 엔진 (전처리·모델·최적화·리포트)
├─ requirements.txt       # 설치할 라이브러리
├─ .streamlit/config.toml # 화면 색상 테마
└─ data/                  # batting.csv, salary.csv, player.csv (Kaggle "The History of Baseball")
```
> `.streamlit` 폴더는 점(.)으로 시작해서 윈도우·맥에서 숨김 폴더로 보일 수 있습니다. 없어도 앱은 동작합니다(색 테마만 기본값).

## 웹에 배포해서 링크 만들기 (무료, 약 10분)
1. **github.com** 로그인 → 오른쪽 위 **+ → New repository** → 이름 `moneyball-ai` → **Public** → **Create repository**
2. 새 저장소 화면에서 **uploading an existing file** 클릭 → 압축을 푼 `moneyball` 폴더 **안의 내용물**(app.py, core.py, requirements.txt, data 폴더, .streamlit 폴더)을 끌어다 놓기 → **Commit changes**
   - 저장소 첫 화면에 app.py가 바로 보여야 합니다(moneyball 폴더째 올리면 경로가 한 단계 깊어짐).
3. **share.streamlit.io** → GitHub 계정으로 로그인 → **Create app → Deploy a public app from GitHub**
   - Repository: `내아이디/moneyball-ai`, Branch: `main`, Main file path: `app.py`
   - **Advanced settings → Python version: 3.12** 선택
   - App URL은 원하는 이름으로 (예: `moneyball-ai-학번`)
4. **Deploy** → 2~4분 뒤 `https://....streamlit.app` 주소가 열리면 비밀번호 `kmis`로 입장 → 이 링크를 제출

### 자주 나는 문제
- **FileNotFoundError (data 폴더)**: data 폴더와 CSV 3개가 저장소 최상위에 있는지 확인
- **설치 오류(requirements)**: Advanced settings에서 Python 3.12인지 확인 → 앱 메뉴 **Manage app → Reboot**
- **처음 열 때 느림**: 첫 실행에만 모델 학습(약 10초), 이후 캐시되어 빠름

## 내 컴퓨터에서 실행 (선택)
```
pip install -r requirements.txt
streamlit run app.py
python core.py data      # 분석 결과를 터미널에 출력
```
