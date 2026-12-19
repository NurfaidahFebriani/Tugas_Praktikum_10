import joblib
import pandas as pd
import streamlit as st

# ==========================================
# 1. KONFIGURASI APLIKASI
# ==========================================

st.set_page_config(
    page_title="Prediksi Belanja Pelanggan",
    page_icon="🛒",
    layout="centered"
)

MODEL_PATH = "model_belanja_pipeline.pkl"


# ==========================================
# 2. MEMUAT MODEL DENGAN CACHING
# ==========================================

@st.cache_resource
def muat_model(path):
    return joblib.load(path)


try:
    model = muat_model(MODEL_PATH)

except FileNotFoundError:
    st.error(
        f"File model '{MODEL_PATH}' tidak ditemukan. "
        "Pastikan file model berada satu folder dengan app.py."
    )
    st.stop()

except Exception as e:
    st.error(f"Model gagal dimuat: {e}")
    st.stop()


# ==========================================
# 3. INFORMASI MODEL
# ==========================================

info = getattr(model, "info_", {})

st.title("🛒 Prediksi Total Belanja Pelanggan")

st.write(
    "Aplikasi ini digunakan untuk memprediksi "
    "total belanja pelanggan selama 2 tahun "
    "berdasarkan karakteristik dan aktivitas pembelian pelanggan."
)


# ==========================================
# 4. INPUT DATA PELANGGAN
# ==========================================

kiri, kanan = st.columns(2)

with kiri:

    income = st.number_input(
        "Pendapatan per tahun",
        min_value=0,
        max_value=200000,
        value=50000,
        step=1000
    )

    usia = st.number_input(
        "Usia",
        min_value=18,
        max_value=90,
        value=45
    )

    anak = st.number_input(
        "Jumlah anak kecil di rumah",
        min_value=0,
        max_value=3,
        value=0
    )

    remaja = st.number_input(
        "Jumlah remaja di rumah",
        min_value=0,
        max_value=3,
        value=0
    )

    recency = st.number_input(
        "Hari sejak pembelian terakhir",
        min_value=0,
        max_value=99,
        value=49
    )


with kanan:

    katalog = st.number_input(
        "Jumlah pembelian via katalog",
        min_value=0,
        max_value=30,
        value=2
    )

    toko = st.number_input(
        "Jumlah pembelian di toko",
        min_value=0,
        max_value=20,
        value=5
    )

    pendidikan = st.selectbox(
        "Pendidikan",
        ["Basic", "2n Cycle", "Graduation", "Master", "PhD"],
        index=2
    )

    status = st.selectbox(
        "Status pernikahan",
        ["Single", "Married", "Together", "Divorced", "Widow"]
    )


# ==========================================
# 5. PROSES PREDIKSI DAN VALIDASI
# ==========================================

if st.button("Prediksi", type="primary"):

    data = {
        "Income": income,
        "Usia": usia,
        "Kidhome": anak,
        "Teenhome": remaja,
        "Recency": recency,
        "NumCatalogPurchases": katalog,
        "NumStorePurchases": toko,
        "Education": pendidikan,
        "Marital_Status": status
    }

    # Validasi pendapatan
    if income <= 0:

        st.error("Pendapatan harus lebih dari 0.")

    else:

        # Membuat DataFrame
        df_input = pd.DataFrame([data])

        # Memeriksa rentang data latih jika tersedia
        luar = []

        rentang = info.get("rentang", {})

        for kolom, nilai in rentang.items():

            if kolom in data:

                batas_bawah, batas_atas = nilai

                if not batas_bawah <= data[kolom] <= batas_atas:
                    luar.append(kolom)

        if luar:

            st.warning(
                "Di luar rentang data latih: "
                + ", ".join(luar)
                + ". Hasil prediksi kurang reliable."
            )

        # Melakukan prediksi
        try:

            hasil = float(model.predict(df_input)[0])

            hasil = max(hasil, 0.0)

            st.subheader("Hasil Prediksi")

            st.metric(
                "Prediksi total belanja (2 tahun)",
                f"{hasil:,.0f}"
            )

            st.success("Prediksi berhasil dilakukan.")

            # ==================================
            # VISUALISASI HASIL PREDIKSI
            # ==================================

            if "metrik" in info:

                mae = info["metrik"]["MAE"]

                grafik = pd.DataFrame(
                    {
                        "Total belanja": [
                            max(hasil - mae, 0),
                            hasil,
                            hasil + mae
                        ]
                    },
                    index=[
                        "1. Perkiraan bawah",
                        "2. Prediksi",
                        "3. Perkiraan atas"
                    ]
                )

                st.bar_chart(grafik)

                st.caption(
                    "Perkiraan bawah dan atas = prediksi ± MAE "
                    f"({mae:.0f})."
                )

        except Exception as e:

            st.error(f"Prediksi gagal: {e}")


# ==========================================
# 6. INFORMASI MODEL
# ==========================================

with st.expander("Informasi model"):

    st.write("**Algoritma:** Regresi Linear Berganda")

    st.write("**Dataset:** marketing_campaign.csv")

    if "jumlah_data" in info:

        st.write(
            f"**Jumlah data:** {info['jumlah_data']} data"
        )

    if "metrik" in info:

        m = info["metrik"]

        st.write(f"**MAE:** {m['MAE']:.2f}")

        st.write(f"**RMSE:** {m['RMSE']:.2f}")

        st.write(f"**R²:** {m['R2']:.3f}")

    else:

        st.info(
            "Informasi metrik evaluasi belum tersedia "
            "pada metadata model."
        )