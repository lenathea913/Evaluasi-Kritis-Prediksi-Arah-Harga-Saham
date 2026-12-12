import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from feature_config import FEATURES

df = pd.read_csv('data/fitur_bca.csv', parse_dates=['Date']).sort_values('Date')
missing_features = [feature for feature in FEATURES if feature not in df.columns]
if missing_features:
    raise ValueError(f'Fitur model tidak ditemukan: {missing_features}')

next_date = df['Date'].shift(-1)
results = []
predictions = []
first_test_year = 2021
last_test_year = int(df['Date'].max().year)

for test_year in range(first_test_year, last_test_year + 1):
    test_start = pd.Timestamp(f'{test_year}-01-01')
    test_end = pd.Timestamp(f'{test_year + 1}-01-01')
    train_mask = (df['Date'] < test_start) & (next_date < test_start)
    test_mask = (df['Date'] >= test_start) & (df['Date'] < test_end)
    train = df.loc[train_mask]
    test = df.loc[test_mask]

    if len(train) < 252 or test.empty:
        continue

    model = make_pipeline(
        StandardScaler(),
        SVC(C=1, gamma='scale', kernel='rbf', random_state=42),
    )
    model.fit(train[list(FEATURES)], train['arah_t+1'])
    y_pred = model.predict(test[list(FEATURES)])
    accuracy = accuracy_score(test['arah_t+1'], y_pred)

    fold_predictions = test[['Date', 'arah_t+1']].rename(
        columns={'arah_t+1': 'y_true'}
    ).copy()
    fold_predictions['y_pred'] = y_pred
    fold_predictions['test_year'] = test_year
    predictions.append(fold_predictions)

    results.append({
        'train_mulai': int(train['Date'].min().year),
        'train_akhir': int(train['Date'].max().year),
        'test_mulai': test_year,
        'test_akhir': int(test['Date'].max().year),
        'jumlah_train': len(train),
        'jumlah_test': len(test),
        'akurasi': accuracy,
    })
    print(
        f"Fold train {train['Date'].min().date()} to {train['Date'].max().date()} "
        f"-> test {test_year}: akurasi = {accuracy:.4f}"
    )

if not results:
    raise RuntimeError('Tidak ada fold walk-forward yang dapat dievaluasi.')

output_dir = Path('hasil')
output_dir.mkdir(parents=True, exist_ok=True)
pd.concat(predictions, ignore_index=True).to_csv(
    output_dir / 'prediksi.csv', index=False
)
with (output_dir / 'svm_walk_forward.json').open('w', encoding='utf-8') as file:
    json.dump(results, file, indent=2)

average_accuracy = sum(result['akurasi'] for result in results) / len(results)
print(f'Rata-rata akurasi walk-forward: {average_accuracy:.4f}')
print(f"Prediksi out-of-fold disimpan di {output_dir / 'prediksi.csv'}")
