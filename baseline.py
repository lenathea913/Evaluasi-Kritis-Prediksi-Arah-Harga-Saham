import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score

df = pd.read_csv('data/fitur_bca.csv')
df['Date'] = pd.to_datetime(df['Date'])
y = df['arah_t+1']

# Split kronologis; keluarkan label latih yang targetnya melewati batas 2021.
cutoff = pd.Timestamp('2021-01-01')
next_date = df['Date'].shift(-1)
train = (df['Date'] < cutoff) & (next_date < cutoff)
test = df['Date'] >= cutoff

y_train, y_test = y.loc[train], y.loc[test]

# Baseline 1: Mayoritas
majoritas = y_train.mode()[0]
prediksi_majoritas = [majoritas] * len(y_test)
akurasi_majoritas = accuracy_score(y_test, prediksi_majoritas)

# Baseline 2: prediksi arah besok sama dengan arah pergerakan hari ini.
pred_naif = y.shift(1).loc[y_test.index]
valid = pred_naif.notna()
akurasi_naif = accuracy_score(
    y_test.loc[valid],
    pred_naif.loc[valid].astype(int),
)

# Menampilkan hasil.
print(f'Hasil Baseline Mayoritas: {akurasi_majoritas:.4f}')
print(f'Hasil Baseline Naif: {akurasi_naif:.4f}')

output_dir = Path('hasil')
output_dir.mkdir(parents=True, exist_ok=True)
with (output_dir / 'baseline.json').open('w', encoding='utf-8') as file:
    json.dump({
        'cutoff': cutoff.date().isoformat(),
        'jumlah_test': int(len(y_test)),
        'akurasi_majoritas': float(akurasi_majoritas),
        'akurasi_naif': float(akurasi_naif),
    }, file, indent=2)
