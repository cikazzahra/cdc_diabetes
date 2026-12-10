import streamlit as st
from ml_engine import load_dataset, compute_eda_stats, train_and_evaluate_models
import pages_view as pv

st.set_page_config(
    page_title="Klasifikasi Diabetes - CDC BRFSS",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS Tema Medical Teal & Blue
st.markdown("""
<style>
    .hero-banner {
        background: linear-gradient(90deg, #0f766e 0%, #0284c7 60%, #1d4ed8 100%);
        padding: 2rem 2.2rem;
        border-radius: 14px;
        color: white;
        margin-bottom: 1.2rem;
        box-shadow: 0 4px 15px rgba(2, 132, 199, 0.18);
    }
    .hero-banner h1 {
        color: white !important;
        font-size: 2.1rem;
        font-weight: 700;
        margin: 0 0 0.4rem 0;
    }
    .hero-banner p {
        color: #e0f2fe;
        font-size: 1rem;
        margin: 0;
    }
    .accent-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 5px solid #0d9488;
        border-radius: 10px;
        padding: 1.1rem 1.2rem;
        margin-bottom: 1rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    .metric-label {
        font-size: 0.85rem;
        color: #64748b;
        font-weight: 500;
        margin-bottom: 0.25rem;
    }
    .metric-value {
        font-size: 1.85rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.2;
    }
    .metric-delta {
        font-size: 0.8rem;
        font-weight: 600;
        margin-top: 0.35rem;
        background: #f0fdfa;
        display: inline-block;
        padding: 2px 8px;
        border-radius: 999px;
    }
    .callout-box {
        background-color: #f0fdfa;
        border: 1px solid #ccfbf1;
        border-left: 5px solid #0d9488;
        border-radius: 10px;
        padding: 1.1rem 1.3rem;
        margin: 1rem 0 1.5rem 0;
    }
    .callout-title {
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        color: #0f766e;
        margin-bottom: 0.35rem;
    }
    .callout-text {
        font-size: 0.95rem;
        color: #1e293b;
        line-height: 1.5;
    }
    .flow-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-top: 3px solid #0284c7;
        border-radius: 10px;
        padding: 1rem;
        min-height: 118px;
        margin-bottom: 0.8rem;
    }
    .flow-title {
        font-weight: 700;
        font-size: 0.98rem;
        color: #0f172a;
        margin-bottom: 0.35rem;
    }
    .flow-desc {
        font-size: 0.84rem;
        color: #64748b;
        line-height: 1.4;
    }
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    uploaded_file = st.file_uploader(
        "📂 Unggah CSV (Opsional)",
        type=["csv"],
        help="Otomatis membaca diabetes_binary_health_indicators_BRFSS2015.csv jika tersedia di folder."
    )

df, is_dummy = load_dataset(uploaded_file)

kolom_wajib = {'Diabetes_binary', 'BMI', 'HighBP', 'Age', 'Sex'}
if not kolom_wajib.issubset(df.columns):
    st.error("❌ Format file CSV tidak sesuai! Pastikan dataset memiliki kolom standar CDC Diabetes.")
    st.stop()

if is_dummy:
    st.warning("⚠️ File `diabetes_binary_health_indicators_BRFSS2015.csv` tidak ditemukan di folder lokal. Saat ini menggunakan **data simulasi**.")

stats = compute_eda_stats(df)
ml_res = train_and_evaluate_models(df)

pages = {
    "Pengantar": [
        st.Page(lambda: pv.page_beranda(df, stats, ml_res), title="Beranda", icon="🏠", url_path="beranda", default=True),
        st.Page(lambda: pv.page_dataset(df, stats), title="Tentang Dataset", icon="🗄️", url_path="dataset"),
        st.Page(lambda: pv.page_eda(df, stats), title="Eksplorasi Data (EDA)", icon="📊", url_path="eda"),
    ],
    "Pengolahan & Model": [
        st.Page(lambda: pv.page_preprocessing(df, stats, ml_res), title="Preprocessing", icon="⚙️", url_path="preprocessing"),
        st.Page(lambda: pv.page_pca(ml_res), title="Reduksi Dimensi (PCA)", icon="🧬", url_path="pca"),
        st.Page(lambda: pv.page_optimasi(ml_res), title="Teknik Optimasi (LR)", icon="🪄", url_path="optimasi"),
        st.Page(lambda: pv.page_modelling(ml_res), title="Modelling & Evaluasi", icon="🤖", url_path="modelling"),
    ],
    "Penerapan": [
        st.Page(lambda: pv.page_prediksi_tunggal(ml_res), title="Prediksi Satu Pasien", icon="🩺", url_path="prediksi-pasien"),
        st.Page(lambda: pv.page_prediksi_massal(df, ml_res), title="Prediksi Massal (CSV)", icon="📄", url_path="prediksi-massal"),
        st.Page(lambda: pv.page_kesimpulan(stats, ml_res), title="Kesimpulan & Saran", icon="✅", url_path="kesimpulan"),
    ]
}

pg = st.navigation(pages)

with st.sidebar:
    st.divider()
    st.caption("Tugas Machine Learning\nKlasifikasi Diabetes - CDC BRFSS")
    st.markdown("**Disusun oleh:**\nKelompok 3\nAzahra Cika Fasya (241011400544)")

pg.run()