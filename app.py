import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Belanja Pelanggan", page_icon="🛒")
MODEL_PATH = "model_belanja.pkl"


@st.cache_resource
def muat_model(path):
    return joblib.load(path)


try:
    model = muat_model(MODEL_PATH)
except FileNotFoundError:
    st.error(f"File model '{MODEL_PATH}' tidak ditemukan.")
    st.stop()
except Exception as e:
    st.error(f"Model gagal dimuat: {e}")
    st.stop()

info = model.info_
st.title("🛒 Prediksi Total Belanja Pelanggan")

kiri, kanan = st.columns(2)
with kiri:
    income = st.number_input("Pendapatan per tahun", 0, 200000, 50000, step=1000)
    usia = st.number_input("Usia", 18, 90, 45)
    anak = st.number_input("Jumlah anak kecil di rumah", 0, 3, 0)
    remaja = st.number_input("Jumlah remaja di rumah", 0, 3, 0)
    recency = st.number_input("Hari sejak pembelian terakhir", 0, 99, 49)
with kanan:
    katalog = st.number_input("Jumlah pembelian via katalog", 0, 30, 2)
    toko = st.number_input("Jumlah pembelian di toko", 0, 20, 5)
    pendidikan = st.selectbox("Pendidikan", ["Basic", "2n Cycle", "Graduation", "Master", "PhD"], index=2)
    status = st.selectbox("Status pernikahan", ["Single", "Married", "Together", "Divorced", "Widow"])

if st.button("Prediksi"):
    data = {"Income": income, "Usia": usia, "Kidhome": anak, "Teenhome": remaja,
            "Recency": recency, "NumCatalogPurchases": katalog,
            "NumStorePurchases": toko, "Education": pendidikan, "Marital_Status": status}
    if income <= 0:
        st.error("Pendapatan harus lebih dari 0.")
    else:
        luar = [k for k, (a, b) in info["rentang"].items() if not a <= data[k] <= b]
        if luar:
            st.warning("Di luar rentang data latih: " + ", ".join(luar) + ". Prediksi kurang reliable.")
        try:
            hasil = max(float(model.predict(pd.DataFrame([data]))[0]), 0.0)
        except Exception as e:
            st.error(f"Prediksi gagal: {e}")
        else:
            st.metric("Prediksi total belanja (2 tahun)", f"{hasil:,.0f}")

with st.expander("Informasi model"):
    m = info["metrik"]
    st.write(f"Algoritma: Regresi Linear Berganda. Dataset: marketing_campaign.csv ({info['jumlah_data']} data).")
    st.write(f"MAE: {m['MAE']:.2f} | RMSE: {m['RMSE']:.2f} | R²: {m['R2']:.3f}")