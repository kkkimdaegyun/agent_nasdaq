import pandas as pd
import yfinance as yf
import pandas_datareader.data as web
import datetime
import requests
import streamlit as st

st.set_page_config(page_title="Macro & Market Agent Dashboard", layout="wide", page_icon="📈")

st.markdown("""
<style>
    /* 전체 배경색 및 폰트 설정 */
    .stApp {
        background-color: #0e1117;
        color: #fafafa;
        font-family: 'Pretendard', 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    /* 서브헤더(h2) 스타일 */
    h2 {
        color: #00d2ff !important;
        text-align: center;
        padding-bottom: 20px;
        font-weight: 700;
        text-shadow: 1px 1px 4px rgba(0, 0, 0, 0.5);
    }
    /* 데이터프레임 컨테이너 스타일 */
    [data-testid="stDataFrame"] {
        border-radius: 15px;
        overflow: hidden;
        box-shadow: 0 4px 15px rgba(0, 210, 255, 0.1);
        border: 1px solid #333;
    }
    /* 스피너 텍스트 스타일 */
    .stSpinner > div > div {
        color: #00d2ff !important;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 1. Truflation 데이터 수집 함수 (공식 API 활용)
# ==========================================
def get_truflation_data():
    """
    Truflation의 경우 웹 API를 통해 최신 인플레이션 수치를 가져옵니다.
    """
    try:
        # Truflation 오픈 API 엔드포인트 (현재 US YoY 기준)
        url = "https://api.truflation.com/current/us/yoy"
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            return float(response.text)
    except Exception as e:
        print(f"Truflation 데이터 로드 실패: {e}")
    return None # 실패 시 None 반환

# ==========================================
# 2. 미국 세금 납부 시즌 플래그 생성기 (에이전트 시그널용)
# ==========================================
def is_us_tax_season(current_date):
    """
    에이전트에게 유동성 축소 경고를 주기 위한 세금 납부 시즌(4월 15일 주변) 및 
    분기별 예정일(Estimated Tax: 4/15, 6/15, 9/15, 1/15) 판별 함수.
    """
    month = current_date.month
    day = current_date.day
    
    # 4월 중순 대규모 세금 납부일 (유동성 흡수 구간)
    if month == 4 and 10 <= day <= 20:
        return 1.0 # 강력한 유동성 축소 시그널
    
    # 분기별 예정납부일 부근
    if (month == 6 and 10 <= day <= 20) or \
       (month == 9 and 10 <= day <= 20) or \
       (month == 1 and 10 <= day <= 20):
        return 0.5 # 중간 강도의 시그널
        
    return 0.0 # 평시

# ==========================================
# 3. 에이전트를 위한 매크로 & 마켓 데이터 통합 로더
# ==========================================
@st.cache_data(ttl=3600) # 1시간마다 갱신
def load_agent_environment_data():
    end_date = datetime.datetime.now()
    start_date = end_date - datetime.timedelta(days=365) # 1년치 데이터
    
    # 1. yfinance 마켓 데이터 로드
    # NQ=F (나스닥 선물), BTC-USD (비트코인), CL=F (WTI 원유 선물), DX-Y.NYB (달러 인덱스)
    tickers = {"NASDAQ": "NQ=F", "BTC": "BTC-USD", "WTI": "CL=F", "DXY": "DX-Y.NYB"}
    df_market = pd.DataFrame()
    
    for name, ticker in tickers.items():
        temp_df = yf.download(ticker, start=start_date, end=end_date, progress=False)
        if isinstance(temp_df.columns, pd.MultiIndex): 
            temp_df.columns = temp_df.columns.get_level_values(0)
        df_market[name] = temp_df['Close']
        
    df_market.index = df_market.index.tz_localize(None)

    # 2. FRED 매크로 유동성 데이터 로드 (TGA, RRP)
    # WTREGEN (TGA: 재무부 일반계정), RRPONTSYD (역레포)
    df_macro = web.DataReader(['WTREGEN', 'RRPONTSYD'], 'fred', start_date, end_date)
    df_macro.index = pd.to_datetime(df_macro.index)
    
    # 3. 데이터 병합 (마켓 데이터 인덱스 기준)
    df_agent_state = df_market.join(df_macro, how='left')
    
    # 주말 등 휴장일 데이터 결측치 처리 (앞선 날짜 데이터로 채움)
    df_agent_state.ffill(inplace=True)
    df_agent_state.dropna(inplace=True) # 초기 결측치 제거
    
    # 4. 파생 피처 및 이벤트 플래그 추가
    # 에이전트가 변화율(Momentum)을 인지하도록 Diff 또는 Pct_change 추가
    df_agent_state['TGA_Diff'] = df_agent_state['WTREGEN'].diff()
    df_agent_state['RRP_Diff'] = df_agent_state['RRPONTSYD'].diff()
    df_agent_state['DXY_Roc'] = df_agent_state['DXY'].pct_change() * 100
    df_agent_state['WTI_Roc'] = df_agent_state['WTI'].pct_change() * 100
    
    # 세금 시즌 플래그 벡터화 추가
    df_agent_state['Tax_Season_Flag'] = [is_us_tax_season(d) for d in df_agent_state.index]
    
    # Truflation 최신 데이터 추가 (단일값 형태이므로 최근 row 근처에 사용)
    current_truflation = get_truflation_data()
    df_agent_state['Truflation'] = current_truflation if current_truflation else 0.0

    df_agent_state.dropna(inplace=True)
    
    return df_agent_state

# ==========================================
# 4. Streamlit 적용 테스트
# ==========================================
st.subheader("🤖 Agent State (Observation Space) Data")
with st.spinner("에이전트 환경 데이터를 구축 중입니다..."):
    agent_df = load_agent_environment_data()
    st.dataframe(agent_df.tail(10)) # 최근 10일치 상태값 확인