import json
from pathlib import Path

import pandas as pd


output_dir = Path('hasil')
output_dir.mkdir(parents=True, exist_ok=True)

predictions = pd.read_csv(
    output_dir / 'prediksi.csv', parse_dates=['Date']
).sort_values('Date')
prices = pd.read_csv(
    'data/saham_bca.csv',
    skiprows=3,
    names=['Date', 'Close', 'High', 'Low', 'Open', 'Volume'],
    parse_dates=['Date'],
).sort_values('Date')
prices['Next_Date'] = prices['Date'].shift(-1)
prices['Next_Close'] = prices['Close'].shift(-1)

if predictions.empty:
    raise ValueError('hasil/prediksi.csv tidak berisi prediksi untuk diuji.')
if predictions['Date'].duplicated().any():
    raise ValueError('hasil/prediksi.csv memiliki tanggal duplikat.')
if not predictions['y_pred'].isin([0, 1]).all():
    raise ValueError('Kolom y_pred harus berisi 0 atau 1.')

prices['Next_Date'] = prices['Date'].shift(-1)
prices['Next_Close'] = prices['Close'].shift(-1)
trades = predictions.merge(
    prices[['Date', 'Close', 'Next_Date', 'Next_Close']],
    on='Date',
    how='left',
    validate='one_to_one',
)
if trades[['Close', 'Next_Date', 'Next_Close']].isna().any().any():
    raise ValueError(
        'Sebagian prediksi tidak memiliki harga penutupan hari berikutnya '
        'di data/saham_bca.csv.'
    )

trades['Signal'] = trades['y_pred'].eq(1)
trades['Gross_Return'] = trades['Next_Close'] / trades['Close'] - 1
buy_hold_return = trades['Next_Close'].iloc[-1] / trades['Close'].iloc[0] - 1
fees = [0.0, 0.002, 0.004]
summary = []
strategy_curves = {}

for fee in fees:
    daily_returns = pd.Series(0.0, index=trades.index)
    daily_returns.loc[trades['Signal']] = (
        (1 + trades.loc[trades['Signal'], 'Gross_Return']) * (1 - fee) - 1
    )
    equity = (1 + daily_returns).cumprod()
    fee_label = f'{fee * 100:.1f}%'
    strategy_curves[f'Strategy_{fee_label}_fee'] = [1.0] + equity.tolist()
    summary.append({
        'Biaya_per_putaran': fee,
        'Return_Strategi': float(equity.iloc[-1] - 1),
        'Return_Buy_Hold': float(buy_hold_return),
        'Total_Transaksi': int(trades['Signal'].sum()),
        'Tanggal_Mulai': trades['Date'].iloc[0].date().isoformat(),
        'Tanggal_Akhir': trades['Next_Date'].iloc[-1].date().isoformat(),
    })

curve_data = {
    'Date': [trades['Date'].iloc[0]] + trades['Next_Date'].to_list(),
    'Close': [trades['Close'].iloc[0]] + trades['Next_Close'].to_list(),
    'Buy_and_Hold': [1.0] + (
        trades['Next_Close'] / trades['Close'].iloc[0]
    ).to_list(),
}
curve_data.update(strategy_curves)
equity_curve = pd.DataFrame(curve_data)
equity_curve.to_csv(output_dir / 'equity_curve.csv', index=False)
pd.DataFrame(summary).to_csv(output_dir / 'backtest_hasil.csv', index=False)
with (output_dir / 'metrics.json').open('w', encoding='utf-8') as file:
    json.dump({'scenarios': summary}, file, indent=2)

for result in summary:
    print(
        f"Biaya {result['Biaya_per_putaran']:.1%}: "
        f"strategi {result['Return_Strategi']:.2%}, "
        f"buy-and-hold {result['Return_Buy_Hold']:.2%}, "
        f"transaksi {result['Total_Transaksi']}"
    )
