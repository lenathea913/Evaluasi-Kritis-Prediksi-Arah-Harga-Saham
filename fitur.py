import pandas as pd
import numpy as np
from feature_config import FEATURES


def compute_rsi(close, period=14):
    delta = close.diff()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)
    average_gain = gains.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    average_loss = losses.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    relative_strength = average_gain / average_loss
    rsi = 100 - (100 / (1 + relative_strength))
    rsi = rsi.mask((average_loss == 0) & (average_gain > 0), 100)
    return rsi.mask((average_loss == 0) & (average_gain == 0), 50)


# Tiga baris pertama CSV berisi metadata dan nama kolom.
df = pd.read_csv(
    'data/saham_bca.csv',
    skiprows=3,
    names=['Date', 'Close', 'High', 'Low', 'Open', 'Volume'],
    parse_dates=['Date'],
)
df = df.sort_values('Date')

next_close = df['Close'].shift(-1)
df['arah_t+1'] = np.where(
    next_close.notna(),
    (next_close > df['Close']).astype(int),
    np.nan,
)

df['return_1h'] = df['Close'].pct_change()
df['ma5'] = df['Close'].rolling(5).mean()
df['ma20'] = df['Close'].rolling(20).mean()
df['ma5_rel'] = df['Close'] / df['ma5'] - 1
df['ma20_rel'] = df['Close'] / df['ma20'] - 1
df['vol_10'] = df['Close'].pct_change().rolling(10).std()
df['rsi-14'] = compute_rsi(df['Close'], 14)
df['volume_rel'] = df['Volume'] / df['Volume'].rolling(20).mean()

df = df.dropna().copy()
df['arah_t+1'] = df['arah_t+1'].astype(int)

missing_features = [feature for feature in FEATURES if feature not in df.columns]
if missing_features:
    raise ValueError(f'Fitur model tidak ditemukan: {missing_features}')

df.to_csv('data/fitur_bca.csv', index=False)
print('Fitur berhasil dibuat dan disimpan di data/fitur_bca.csv')


