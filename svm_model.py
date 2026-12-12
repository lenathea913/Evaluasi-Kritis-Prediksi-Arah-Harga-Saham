import pandas as pd
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
import joblib
from pathlib import Path

from feature_config import FEATURES

df = pd.read_csv('data/fitur_bca.csv')
df['Date'] = pd.to_datetime(df['Date'])
X = df[list(FEATURES)]
y = df['arah_t+1']

# Split kronologis; keluarkan label latih yang targetnya melewati batas 2021.
cutoff = pd.Timestamp('2021-01-01')
next_date = df['Date'].shift(-1)
train = (df['Date'] < cutoff) & (next_date < cutoff)
test = df['Date'] >= cutoff

X_train, y_train = X.loc[train], y.loc[train]
X_test, y_test = X.loc[test], y.loc[test]

# Grid search dengan validasi silang berurutan dan normalisasi per fold.
param_grid = {
    'svc__C': [0.1, 1, 10],
    'svc__gamma': ['scale', 'auto', 0.01, 0.1],
}
model = make_pipeline(
    StandardScaler(),
    SVC(kernel='rbf', class_weight='balanced'),
)
cv = TimeSeriesSplit(n_splits=3, gap=1)
grid = GridSearchCV(
    model,
    param_grid,
    cv=cv,
    scoring='balanced_accuracy',
    n_jobs=-1,
)
grid.fit(X_train, y_train)

best_svm = grid.best_estimator_
pred = best_svm.predict(X_test)
akurasi = accuracy_score(y_test, pred)

print(
    f'SVM terbaik: C={grid.best_params_["svc__C"]}, '
    f'gamma={grid.best_params_["svc__gamma"]}'
)
print(f'Akurasi: {akurasi:.4f}')
print(f'Balanced accuracy: {balanced_accuracy_score(y_test, pred):.4f}')
print(f'Confusion Matrix:\n{confusion_matrix(y_test, pred)}')

# Menyimpan model SVM terbaik.
output_dir = Path('model')
output_dir.mkdir(parents=True, exist_ok=True)
joblib.dump(best_svm, output_dir / 'svm_model.pkl')