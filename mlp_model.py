import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from feature_config import FEATURES

df = pd.read_csv('data/fitur_bca.csv', parse_dates=['Date']).sort_values('Date')
missing_features = [feature for feature in FEATURES if feature not in df.columns]
if missing_features:
    raise ValueError(f'Fitur model tidak ditemukan: {missing_features}')

next_date = df['Date'].shift(-1)
predictions = []
fold_results = []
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
        MLPClassifier(
            hidden_layer_sizes=(16,),
            max_iter=500,
            early_stopping=False,
            random_state=42,
        ),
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
    fold_results.append({
        'test_year': test_year,
        'jumlah_train': len(train),
        'jumlah_test': len(test),
        'akurasi': accuracy,
    })
    print(f'Fold MLP {test_year}: akurasi = {accuracy:.4f}')

if not fold_results:
    raise RuntimeError('Tidak ada fold walk-forward MLP yang dapat dievaluasi.')

output_dir = Path('hasil')
output_dir.mkdir(parents=True, exist_ok=True)
pd.concat(predictions, ignore_index=True).to_csv(
    output_dir / 'mlp_predictions.csv', index=False
)
average_accuracy = sum(result['akurasi'] for result in fold_results) / len(fold_results)
with (output_dir / 'mlp_metrics.json').open('w', encoding='utf-8') as file:
    json.dump({
        'akurasi_rata_rata': average_accuracy,
        'folds': fold_results,
    }, file, indent=2)

final_model = make_pipeline(
    StandardScaler(),
    MLPClassifier(
        hidden_layer_sizes=(16,),
        max_iter=500,
        early_stopping=False,
        random_state=42,
    ),
)
final_model.fit(df[list(FEATURES)], df['arah_t+1'])
model_dir = Path('model')
model_dir.mkdir(parents=True, exist_ok=True)
joblib.dump(final_model, model_dir / 'mlp_model.pkl')
print(f'Akurasi rata-rata MLP walk-forward: {average_accuracy:.4f}')
