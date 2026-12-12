import json
from pathlib import Path

import streamlit as st
import pandas as pd

st.set_page_config(page_title="UAS: Prediksi Saham", layout="wide")

required_outputs = [
    'hasil/svm_walk_forward.json',
    'hasil/backtest_hasil.csv',
    'hasil/baseline.json',
    'hasil/mlp_metrics.json',
    'hasil/equity_curve.csv',
]
missing_outputs = [path for path in required_outputs if not Path(path).is_file()]
if missing_outputs:
    st.error(f"File hasil belum tersedia: {', '.join(missing_outputs)}")
    st.info(
        'Jalankan berurutan: python fitur.py, python baseline.py, '
        'python walk_forward.py, python mlp_model.py, lalu python backtest.py.'
    )
    st.stop()

features = pd.read_csv('data/fitur_bca.csv', parse_dates=['Date'])
df_results = pd.read_json('hasil/svm_walk_forward.json')
backtest = pd.read_csv('hasil/backtest_hasil.csv')
with open('hasil/baseline.json', encoding='utf-8') as file:
    baseline = json.load(file)
with open('hasil/mlp_metrics.json', encoding='utf-8') as file:
    mlp_metrics = json.load(file)
equity_curve = pd.read_csv('hasil/equity_curve.csv', parse_dates=['Date'])
avg_akurasi = df_results['akurasi'].mean()
fee_04 = backtest.loc[(backtest['Biaya_per_putaran'] - 0.004).abs() < 1e-9].iloc[0]
return_model = fee_04['Return_Strategi']
return_buy_hold = fee_04['Return_Buy_Hold']

# ===== HALAMAN 1: Ringkasan =====
st.title("📈 Evaluasi Kritis: Prediksi Arah Harga Saham")
st.markdown("> *Alat evaluasi akademik, bukan nasihat investasi*")

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Akurasi rata-rata SVM", f"{avg_akurasi:.2%}")
with col2:
    st.metric("Return Strategi (biaya 0,4%)", f"{return_model:.2%}")
with col3:
    st.metric("Strategi vs Buy-and-hold", f"{return_model - return_buy_hold:.2%}")

st.divider()

# ===== HALAMAN 2: Data & Fitur =====
st.header("2. Data & Fitur")
st.write(
    f"Data: BBCA.JK, {features['Date'].min():%Y-%m-%d} "
    f"sampai {features['Date'].max():%Y-%m-%d}"
)
st.write(f"Total baris usable: {len(features)}")
st.write("Fitur model: return harian, jarak relatif MA5/MA20, volatilitas, RSI, volume relatif")
st.info("Fitur model ditentukan secara eksplisit; harga mentah dan label target tidak digunakan sebagai input.")

# ===== HALAMAN 3: Hasil Model =====
st.header("3. Hasil Model vs Baseline")
st.write(f"Rata-rata akurasi walk-forward SVM: **{avg_akurasi:.2%}**")
st.write(
    f"Baseline mayoritas: **{baseline['akurasi_majoritas']:.2%}** · "
    f"baseline naif: **{baseline['akurasi_naif']:.2%}** · "
    f"MLP walk-forward: **{mlp_metrics['akurasi_rata_rata']:.2%}**"
)
st.dataframe(df_results, width='stretch')

# ===== HALAMAN 4: Equity Curve =====
st.header("4. Equity Curve")
st.write("Kurva ekuitas out-of-fold dibandingkan pada tiga tingkat biaya transaksi.")
import plotly.graph_objects as go
fig = go.Figure()
fig.add_trace(go.Scatter(
    x=equity_curve['Date'], y=equity_curve['Buy_and_Hold'],
    name='Buy-and-hold', line=dict(color='black'),
))
for fee, color in [(0.0, 'green'), (0.002, 'orange'), (0.004, 'blue')]:
    label = f'Strategy_{fee * 100:.1f}%_fee'
    fig.add_trace(go.Scatter(
        x=equity_curve['Date'], y=equity_curve[label],
        name=f'Strategi (biaya {fee:.1%})',
        line=dict(color=color),
    ))
st.plotly_chart(fig, width='stretch')
st.dataframe(backtest, width='stretch')

# ===== HALAMAN 5: Toggle Biaya & Disclaimer =====
st.divider()
st.header("5. Biaya Transaksi & Disclaimer")
st.write("Backtest membandingkan biaya 0%, 0,2%, dan 0,4% per putaran.")
st.caption("Disclaimer: Alat evaluasi akademik, bukan nasihat investasi. Data sintetis jika digunakan akan diumumkan.")

# Jalankan: streamlit run app.py

