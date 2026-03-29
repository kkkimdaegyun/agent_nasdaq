import csv
import math
import os
import random
from collections import deque

import joblib
import numpy as np
import pandas as pd
import ta
import torch
import torch.nn as nn
import torch.optim as optim
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset

# ==========================================
# 0. 설정 (M4 맥북 MPS 자동 인식 적용)
# ==========================================
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

CONFIG = {
    "tickers": ["NVDA", "TSLA"], 
    "horizons": [5, 30, 60],  # 5분, 30분, 60분 뒤 예측
    "data_dir": "./data",
    "window_size": 60,
    "d_model": 128,         
    "dropout": 0.2,
    "batch_size": 64,
    "lr_teacher": 0.001,
    "epochs_teacher": 3,
    "lr_student": 0.0001,
    "gamma": 0.95,
    "epsilon_start": 0.7,   
    "epsilon_min": 0.01,
    "memory_size": 3000,
    "device": DEVICE
}

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    
set_seed()
if not os.path.exists(CONFIG["data_dir"]): os.makedirs(CONFIG["data_dir"])

# ==========================================
# 1. Feature Engineering
# ==========================================
def add_features(df):
    if len(df) < 60: return df
    
    # yfinance 버전 차이로 인한 에러 방지 (Adj Close 제거)
    if 'Adj Close' in df.columns:
        df = df.drop(columns=['Adj Close'])
        
    c = df['Close'].squeeze(); h = df['High'].squeeze()
    l = df['Low'].squeeze(); v = df['Volume'].squeeze()
    
    # Trend
    df['SMA_20'] = ta.trend.sma_indicator(c, window=20)
    df['EMA_20'] = ta.trend.ema_indicator(c, window=20)
    df['MACD'] = ta.trend.macd(c)
    df['MACD_Sig'] = ta.trend.macd_signal(c)
    df['CCI'] = ta.trend.cci(h, l, c, window=20)
    df['VWAP'] = ta.volume.volume_weighted_average_price(h, l, c, v, window=14)
    # Momentum
    df['RSI'] = ta.momentum.rsi(c, window=14)
    df['Stoch_K'] = ta.momentum.stoch(h, l, c, window=14)
    df['Stoch_D'] = ta.momentum.stoch_signal(h, l, c, window=14)
    df['ROC'] = ta.momentum.roc(c, window=10)
    df['WillR'] = ta.momentum.williams_r(h, l, c, lbp=14)
    # Volatility
    bb = ta.volatility.BollingerBands(c, window=20, window_dev=2)
    df['BB_High'] = bb.bollinger_hband()
    df['BB_Low'] = bb.bollinger_lband()
    df['ATR'] = ta.volatility.average_true_range(h, l, c, window=14)
    # Volume
    df['OBV'] = ta.volume.on_balance_volume(c, v)
    df['CMF'] = ta.volume.chaikin_money_flow(h, l, c, v, window=20)
    
    df.dropna(inplace=True)
    return df

def get_data_pipeline(ticker):
    print(f"🔄 [Data] Collecting Data for {ticker}...")
    
    # 1. Teacher (2년치 1시간봉)
    path_1h = f"{CONFIG['data_dir']}/{ticker}_1h.csv"
    if os.path.exists(path_1h): 
        df_1h = pd.read_csv(path_1h, index_col=0)
    else:
        df_1h = yf.download(ticker, period="2y", interval="1h", progress=False)
        if isinstance(df_1h.columns, pd.MultiIndex): df_1h.columns = df_1h.columns.get_level_values(0)
        if 'Adj Close' in df_1h.columns: df_1h.drop(columns=['Adj Close'], inplace=True)
        df_1h = add_features(df_1h)
        df_1h.to_csv(path_1h)
        
    # 2. RL (5일치 1분봉)
    path_1m = f"{CONFIG['data_dir']}/{ticker}_1m.csv"
    if os.path.exists(path_1m): 
        df_1m = pd.read_csv(path_1m, index_col=0)
    else:
        try:
            df_1m = yf.download(ticker, period="5d", interval="1m", progress=False)
            if isinstance(df_1m.columns, pd.MultiIndex): df_1m.columns = df_1m.columns.get_level_values(0)
            if 'Adj Close' in df_1m.columns: df_1m.drop(columns=['Adj Close'], inplace=True)
            df_1m = add_features(df_1m)
            df_1m.to_csv(path_1m)
        except: 
            return None, None, None, None

    # 피쳐 불일치 방지 로직 (컬럼 순서 및 개수 통일)
    feature_cols = list(df_1h.columns)
    if list(df_1m.columns) != feature_cols:
        df_1m = df_1m.reindex(columns=feature_cols).dropna()

    # Scaling
    scaler = MinMaxScaler()
    scaled_1h = scaler.fit_transform(df_1h[feature_cols].values)
    joblib.dump(scaler, f"scaler_{ticker}.pkl")
    
    scaled_1m = scaler.transform(df_1m[feature_cols].values)
    
    # 종가(Close)의 정확한 인덱스 찾기
    close_idx = feature_cols.index('Close')
    
    return scaled_1h, scaled_1m, len(feature_cols), close_idx

# ==========================================
# 2. Model Classes
# ==========================================
class TransformerEncoder(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.embedding = nn.Linear(input_dim, 128)
        self.pos_encoder = nn.Parameter(torch.randn(1, 1000, 128))
        encoder_layer = nn.TransformerEncoderLayer(d_model=128, nhead=4, batch_first=True, dropout=0.2)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
    def forward(self, x):
        x = self.embedding(x) + self.pos_encoder[:, :x.size(1), :]
        out = self.transformer(x)
        return out[:, -1, :]

class LSTMEncoder(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, 128, num_layers=2, batch_first=True, dropout=0.2)
    def forward(self, x):
        out, _ = self.lstm(x)
        return out[:, -1, :]

class GRUEncoder(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.gru = nn.GRU(input_dim, 128, num_layers=2, batch_first=True, dropout=0.2)
    def forward(self, x):
        out, _ = self.gru(x)
        return out[:, -1, :]

class ClassificationHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1), nn.Sigmoid())
    def forward(self, x): return self.fc(x)

class QValueHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 2))
    def forward(self, x): return self.fc(x)

class EnsembleAgent:
    def __init__(self, input_dim, device):
        self.device = device
        self.models = {
            'trans': nn.Sequential(TransformerEncoder(input_dim), QValueHead()).to(device),
            'lstm': nn.Sequential(LSTMEncoder(input_dim), QValueHead()).to(device),
            'gru': nn.Sequential(GRUEncoder(input_dim), QValueHead()).to(device)
        }
        self.optims = {
            'trans': optim.Adam(self.models['trans'].parameters(), lr=CONFIG["lr_student"]),
            'lstm': optim.Adam(self.models['lstm'].parameters(), lr=CONFIG["lr_student"]),
            'gru': optim.Adam(self.models['gru'].parameters(), lr=CONFIG["lr_student"])
        }
        self.loss_fn = nn.MSELoss()

    def act(self, state, epsilon):
        if random.random() < epsilon: return random.randint(0, 1)
        q_sum = torch.zeros(1, 2).to(self.device)
        with torch.no_grad():
            for model in self.models.values(): q_sum += model(state)
        return torch.argmax(q_sum / 3).item()

    def train_step(self, batch, gamma):
        states = torch.cat([x[0] for x in batch])
        actions = torch.tensor([x[1] for x in batch]).unsqueeze(1).to(self.device)
        rewards = torch.tensor([x[2] for x in batch], dtype=torch.float32).to(self.device)
        next_states = torch.cat([x[3] for x in batch])
        dones = torch.tensor([x[4] for x in batch], dtype=torch.float32).to(self.device) # done 처리 추가
        
        total_loss = 0
        for name, model in self.models.items():
            self.optims[name].zero_grad()
            with torch.no_grad():
                next_q = model(next_states).max(1)[0]
                # done이 True면 다음 상태의 Q값을 0으로 처리 (정석적인 RL 방식)
                target = rewards + gamma * next_q * (1 - dones)
            curr_q = model(states).gather(1, actions).squeeze()
            loss = self.loss_fn(curr_q, target)
            loss.backward()
            self.optims[name].step()
            total_loss += loss.item()
        return total_loss / 3
    
    def save(self, path):
        torch.save({k: v.state_dict() for k, v in self.models.items()}, path)

# ==========================================
# 3. Main Training Logic
# ==========================================
def create_dataset(data, predict_step, close_idx):
    X, Y = [], []
    for i in range(len(data) - CONFIG["window_size"] - predict_step):
        X.append(data[i : i + CONFIG["window_size"]])
        # 동적으로 찾은 종가 인덱스 사용
        curr = data[i + CONFIG["window_size"] - 1, close_idx] 
        fut = data[i + CONFIG["window_size"] + predict_step - 1, close_idx]
        Y.append(1.0 if fut > curr else 0.0)
    return torch.FloatTensor(np.array(X)), torch.FloatTensor(np.array(Y)).unsqueeze(1)

def run_training(ticker):
    print(f"\n🚀 Start Project for [{ticker}]")
    data_1h, data_1m, input_dim, close_idx = get_data_pipeline(ticker)
    if data_1h is None: 
        print(f"⚠️ {ticker} 데이터 다운로드 실패")
        return

    print(f"🎓 [{ticker}] Pre-training Base Experts...")
    X_train, Y_train = create_dataset(data_1h, predict_step=1, close_idx=close_idx)
    loader = DataLoader(TensorDataset(X_train, Y_train), batch_size=CONFIG["batch_size"], shuffle=True)
    
    teachers = {
        'trans': nn.Sequential(TransformerEncoder(input_dim), ClassificationHead()).to(CONFIG["device"]),
        'lstm': nn.Sequential(LSTMEncoder(input_dim), ClassificationHead()).to(CONFIG["device"]),
        'gru': nn.Sequential(GRUEncoder(input_dim), ClassificationHead()).to(CONFIG["device"])
    }
    criterion = nn.BCELoss()
    for name, model in teachers.items():
        opt = optim.Adam(model.parameters(), lr=CONFIG["lr_teacher"])
        model.train()
        for ep in range(CONFIG["epochs_teacher"]):
            for x, y in loader:
                x, y = x.to(CONFIG["device"]), y.to(CONFIG["device"])
                opt.zero_grad()
                loss = criterion(model(x), y)
                loss.backward()
                opt.step()
    
    pretrained_weights = {k: v[0].state_dict() for k, v in teachers.items()}
    print("✅ Pre-training Complete.")

    for horizon in CONFIG["horizons"]:
        print(f"\n⏰ [{ticker}] Training for {horizon} min horizon...")
        
        agent = EnsembleAgent(input_dim, CONFIG["device"])
        for name, model in agent.models.items():
            model[0].load_state_dict(pretrained_weights[name]) 
        
        X_env, Y_real = create_dataset(data_1m, predict_step=horizon, close_idx=close_idx)
        
        memory = deque(maxlen=CONFIG["memory_size"])
        epsilon = CONFIG["epsilon_start"]
        total_reward = 0
        
        for t in range(len(X_env) - 1):
            state = X_env[t].unsqueeze(0).to(CONFIG["device"])
            action = agent.act(state, epsilon)
            
            actual_move = int(Y_real[t].item())
            if action == 1: reward = 1.0 if actual_move == 1 else -1.0
            else: reward = 0.1 if actual_move == 0 else -0.1
                
            total_reward += reward
            next_state = X_env[t+1].unsqueeze(0).to(CONFIG["device"])
            done = (t == len(X_env) - 2)
            memory.append((state, action, reward, next_state, done))
            
            if len(memory) > 64:
                batch = random.sample(memory, 64)
                agent.train_step(batch, CONFIG["gamma"])
            
            if epsilon > CONFIG["epsilon_min"]: epsilon *= 0.995
            
        print(f"   Reward Sum ({horizon}m): {total_reward:.1f}")
        
        save_name = f"model_{ticker}_{horizon}m.pth"
        agent.save(save_name)
        print(f"   💾 Saved: {save_name}")

def main():
    print(f"🔥 Hardware: {CONFIG['device']}")
    for ticker in CONFIG["tickers"]:
        try: 
            run_training(ticker)
        except Exception as e: 
            print(f"⚠️ Error {ticker}: {e}")

if __name__ == "__main__":
    main()