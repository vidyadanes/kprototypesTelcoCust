"""Segmentasi Pelanggan Telco dengan K-Prototypes (Streamlit).

Jalankan: streamlit run app.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from kmodes.kprototypes import KPrototypes
from sklearn.preprocessing import StandardScaler

NUMERIK = ["tenure", "MonthlyCharges", "TotalCharges"]

KATEGORIK = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]

KOLOM_WAJIB = ["customerID", "Churn"] + NUMERIK + KATEGORIK

# Dipakai otomatis bila file ada di folder yang sama dengan app.py
FILE_LOKAL = [
    "WA_Fn-UseC_-Telco-Customer-Churn.csv",
    "WA_Fn-UseC_-Telco-Customer-Churn (1).csv",
]

st.set_page_config(page_title="K-Prototypes Telco Churn", page_icon="📊", layout="wide")


# ---------------------------------------------------------------- fungsi data
@st.cache_data
def muat_data(sumber):
    return pd.read_csv(sumber)


@st.cache_data
def bersihkan_data(data_mentah):
    data = data_mentah.copy()
    data["TotalCharges"] = pd.to_numeric(
        data["TotalCharges"].astype(str).str.strip(), errors="coerce"
    )
    return data.dropna()


@st.cache_data
def siapkan_data_cluster(data):
    data_bersih = data.drop(columns=["customerID", "Churn"]).copy()
    scaler = StandardScaler()
    data_bersih[NUMERIK] = scaler.fit_transform(data_bersih[NUMERIK])
    return data_bersih[NUMERIK + KATEGORIK], scaler


def indeks_kategorik():
    return list(range(len(NUMERIK), len(NUMERIK) + len(KATEGORIK)))


@st.cache_data(show_spinner="Menghitung Elbow Method (bisa memakan beberapa menit)...")
def hitung_elbow(data_cluster, k_maks):
    cost = []
    for k in range(1, k_maks + 1):
        model = KPrototypes(n_clusters=k, random_state=42, max_iter=20)
        model.fit(data_cluster, categorical=indeks_kategorik())
        cost.append(model.cost_)
    return cost


@st.cache_data(show_spinner="Menjalankan K-Prototypes...")
def jalankan_clustering(data_cluster, k, random_state):
    model = KPrototypes(n_clusters=k, random_state=random_state)
    label = model.fit_predict(data_cluster, categorical=indeks_kategorik())
    centroid = pd.DataFrame(model.cluster_centroids_, columns=data_cluster.columns)
    centroid[NUMERIK] = centroid[NUMERIK].astype(float)
    centroid.index.name = "Cluster"
    return label, centroid, model.cost_


def tampilkan_plot(fig):
    st.pyplot(fig)
    plt.close(fig)


# ---------------------------------------------------------------- sidebar
st.title("📊 Segmentasi Pelanggan Telco dengan K-Prototypes")
st.caption("Clustering data campuran (numerik dan kategorik) pada dataset Telco Customer Churn")

with st.sidebar:
    st.header("Pengaturan")
    unggahan = st.file_uploader("Unggah dataset CSV", type="csv")
    k = st.slider("Jumlah cluster (K)", min_value=2, max_value=6, value=3)
    random_state = st.number_input("Random state", min_value=0, value=412, step=1)

folder = Path(__file__).parent
lokal = next((folder / f for f in FILE_LOKAL if (folder / f).exists()), None)
sumber = unggahan if unggahan is not None else lokal

if sumber is None:
    st.info("Silakan unggah file **WA_Fn-UseC_-Telco-Customer-Churn.csv** melalui sidebar.")
    st.stop()

data_mentah = muat_data(sumber)

kolom_hilang = [c for c in KOLOM_WAJIB if c not in data_mentah.columns]
if kolom_hilang:
    st.error(f"Kolom berikut tidak ditemukan pada dataset: {', '.join(kolom_hilang)}")
    st.stop()

data = bersihkan_data(data_mentah)
data_cluster, scaler = siapkan_data_cluster(data)

tab_data, tab_eda, tab_prep, tab_cluster, tab_eval, tab_simpul = st.tabs(
    ["Data", "EDA", "Preprocessing", "Clustering", "Evaluasi", "Kesimpulan"]
)

# ---------------------------------------------------------------- data
with tab_data:
    st.subheader("Data Awal")
    st.dataframe(data_mentah.head())

    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah baris", data_mentah.shape[0])
    c2.metric("Jumlah kolom", data_mentah.shape[1])
    c3.metric("Baris setelah dibersihkan", data.shape[0])

    st.subheader("Informasi Kolom")
    st.dataframe(
        pd.DataFrame({
            "Tipe data": data_mentah.dtypes.astype(str),
            "Non-null": data_mentah.notnull().sum(),
        })
    )

    st.subheader("Data Cleaning")
    st.write(
        "`TotalCharges` dibersihkan dari spasi lalu diubah ke numerik. "
        "Baris dengan missing value kemudian dihapus."
    )
    data_cek = data_mentah.copy()
    data_cek["TotalCharges"] = pd.to_numeric(
        data_cek["TotalCharges"].astype(str).str.strip(), errors="coerce"
    )
    st.dataframe(data_cek.isnull().sum().rename("Missing value"))

# ---------------------------------------------------------------- EDA
with tab_eda:
    st.subheader("Statistik Deskriptif")
    st.dataframe(data.describe())

    st.subheader("Distribusi Data Numerik")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, kolom in zip(axes, NUMERIK):
        sns.histplot(data[kolom], kde=True, ax=ax)
        ax.set_title(f"Distribusi {kolom}")
    fig.tight_layout()
    tampilkan_plot(fig)

    st.subheader("Distribusi Data Kategorik")
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for ax, kolom in zip(axes, ["Contract", "InternetService", "PaymentMethod"]):
        sns.countplot(data=data, x=kolom, ax=ax)
        ax.set_title(f"Distribusi {kolom}")
        ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    tampilkan_plot(fig)

    st.subheader("Distribusi Customer Churn")
    kiri, kanan = st.columns([2, 1])
    with kiri:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.countplot(data=data, x="Churn", ax=ax)
        ax.set_title("Distribusi Customer Churn")
        ax.set_ylabel("Jumlah Pelanggan")
        tampilkan_plot(fig)
    with kanan:
        st.dataframe(data["Churn"].value_counts())

# ---------------------------------------------------------------- preprocessing
with tab_prep:
    st.subheader("Variabel yang Tidak Digunakan")
    st.write(
        "`customerID` hanya berfungsi sebagai identitas pelanggan. `Churn` tidak "
        "dimasukkan dalam pembentukan cluster karena dipakai untuk analisis "
        "karakteristik cluster setelah clustering selesai."
    )

    c1, c2 = st.columns(2)
    c1.metric("Variabel numerik", len(NUMERIK))
    c2.metric("Variabel kategorik", len(KATEGORIK))

    st.subheader("Data Siap Clustering")
    st.write("Variabel numerik distandardisasi agar memiliki skala yang sama.")
    st.dataframe(data_cluster.head())
    st.write("Indeks variabel kategorik:", str(indeks_kategorik()))

# ---------------------------------------------------------------- clustering
label, centroid, cost = jalankan_clustering(data_cluster, k, int(random_state))

data_evaluasi = data.copy()
data_evaluasi["Cluster"] = label
jumlah = data_evaluasi["Cluster"].value_counts().sort_index()

with tab_cluster:
    st.subheader("Elbow Method")
    k_maks = st.slider("K maksimum untuk Elbow", min_value=3, max_value=10, value=6)
    if st.toggle("Hitung Elbow Method"):
        daftar_cost = hitung_elbow(data_cluster, k_maks)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(range(1, k_maks + 1), daftar_cost, marker="o")
        ax.set_xlabel("Jumlah Cluster (K)")
        ax.set_ylabel("Cost")
        ax.set_title("Elbow Method K-Prototypes")
        tampilkan_plot(fig)
        st.write(
            "Pilih K pada titik ketika penurunan cost mulai melambat. "
            "Pada analisis awal, titik tersebut berada di **K = 3**."
        )

    st.subheader(f"Hasil Clustering (K = {k})")
    st.metric("Cost model", f"{cost:,.2f}")
    hasil = data_cluster.assign(Cluster=label)
    st.dataframe(hasil.head())

    st.subheader("Centroid")
    st.write("Nilai numerik dalam skala standar:")
    st.dataframe(centroid)
    st.write("Nilai numerik dalam skala asli:")
    centroid_asli = pd.DataFrame(
        scaler.inverse_transform(centroid[NUMERIK]),
        columns=NUMERIK,
        index=centroid.index,
    )
    st.dataframe(centroid_asli.round(2))

    st.subheader("Jumlah Anggota Cluster")
    kiri, kanan = st.columns([2, 1])
    with kiri:
        fig, ax = plt.subplots(figsize=(7, 4))
        jumlah.plot(kind="bar", ax=ax)
        ax.set_title("Jumlah Anggota Setiap Cluster")
        ax.set_xlabel("Cluster")
        ax.set_ylabel("Jumlah Pelanggan")
        ax.tick_params(axis="x", rotation=0)
        tampilkan_plot(fig)
    with kanan:
        st.dataframe(jumlah)

# ---------------------------------------------------------------- evaluasi
rata_numerik = data_evaluasi.groupby("Cluster")[NUMERIK].mean().round(2)
modus_kategorik = data_evaluasi.groupby("Cluster")[KATEGORIK].agg(lambda x: x.mode()[0])
persen_churn = (
    pd.crosstab(data_evaluasi["Cluster"], data_evaluasi["Churn"], normalize="index")
    .mul(100)
    .round(1)
)

with tab_eval:
    st.subheader("Rata-rata Variabel Numerik")
    st.dataframe(rata_numerik)

    st.subheader("Modus Variabel Kategorik")
    st.dataframe(modus_kategorik.astype(str))

    st.subheader("Persentase Churn per Cluster")
    kiri, kanan = st.columns([2, 1])
    with kiri:
        fig, ax = plt.subplots(figsize=(7, 4))
        persen_churn.plot(kind="bar", stacked=True, ax=ax)
        ax.set_xlabel("Cluster")
        ax.set_ylabel("Persentase (%)")
        ax.tick_params(axis="x", rotation=0)
        ax.legend(title="Churn", bbox_to_anchor=(1.02, 1), loc="upper left")
        tampilkan_plot(fig)
    with kanan:
        st.dataframe(persen_churn)

    st.download_button(
        "⬇️ Unduh data beserta label cluster",
        data_evaluasi.to_csv(index=False).encode("utf-8"),
        file_name="hasil_clustering_telco.csv",
        mime="text/csv",
    )

# ---------------------------------------------------------------- kesimpulan
with tab_simpul:
    st.subheader("Kesimpulan")
    st.write(
        f"K-Prototypes mengelompokkan **{len(data_evaluasi):,} pelanggan** ke dalam "
        f"**{k} cluster** berdasarkan kombinasi variabel numerik dan kategorik."
    )
    for c in jumlah.index:
        churn = persen_churn.loc[c].get("Yes", 0.0)
        st.markdown(
            f"**Cluster {c}**: {jumlah[c]:,} pelanggan. "
            f"Rata-rata lama berlangganan {rata_numerik.loc[c, 'tenure']:.1f} bulan, "
            f"biaya bulanan {rata_numerik.loc[c, 'MonthlyCharges']:.2f}, "
            f"total biaya {rata_numerik.loc[c, 'TotalCharges']:,.2f}. "
            f"Kontrak dominan: {modus_kategorik.loc[c, 'Contract']}; "
            f"layanan internet dominan: {modus_kategorik.loc[c, 'InternetService']}. "
            f"Churn: **{churn:.1f}%**."
        )

    if "Yes" in persen_churn.columns:
        tertinggi = persen_churn["Yes"].idxmax()
        st.warning(
            f"Cluster {tertinggi} memiliki persentase churn tertinggi "
            f"({persen_churn.loc[tertinggi, 'Yes']:.1f}%) sehingga perlu diprioritaskan "
            "dalam strategi mempertahankan pelanggan."
        )
