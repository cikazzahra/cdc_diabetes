import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from ml_engine import FEATURE_DESCRIPTIONS, AGE_LABELS

def render_hero(title, subtitle):
    st.markdown(f"""
    <div class="hero-banner">
        <h1>{title}</h1>
        <p>{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)

def metric_card(label, value, delta=None, delta_color="#16a34a"):
    delta_html = f'<div class="metric-delta" style="color: {delta_color};">{delta}</div>' if delta else ""
    st.markdown(f"""
    <div class="accent-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        {delta_html}
    </div>
    """, unsafe_allow_html=True)

# ==========================================
# 1. BERANDA
# ==========================================
def page_beranda(df, stats, ml_res):
    render_hero(
        "Klasifikasi Risiko Diabetes (CDC BRFSS)",
        "Optimasi, EDA, PCA, dan Modelling pada dataset CDC Diabetes Health Indicators: Tidak Diabetes (0) vs Diabetes (1)"
    )
    st.caption("Disusun oleh: **Kelompok 3** • Azahra Cika Fasya (241011400544)")
    
    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("Sampel Responden", f"{stats['n_rows']:,}".replace(",", "."))
    with c2: metric_card("Fitur Kesehatan", f"{stats['n_features']}")
    with c3: metric_card("Missing Value", f"{stats['missing']}")
    with c4: metric_card("Rasio Sehat : Diabetes", f"{str(stats['ratio']).replace('.', ',')} : 1")
    
    st.markdown("### Tentang Proyek")
    st.write(
        "Website ini merangkum seluruh pengerjaan Machine Learning Kelompok 3 pada dataset "
        "**CDC Diabetes Health Indicators (`BRFSS2015`)**: mulai dari pengenalan struktur data, "
        "analisis kualitas dan distribusi BMI/outlier (EDA), penanganan ketidakseimbangan kelas dengan "
        "`class_weight='balanced'`, reduksi dimensi dengan PCA, optimasi *hyperparameter* menggunakan `GridSearchCV`, "
        "hingga perbandingan tiga algoritma klasifikasi (**Logistic Regression**, **K-Nearest Neighbors**, dan **Decision Tree**). "
        "Seluruh angka dihitung langsung dari dataset."
    )
    
    st.markdown(f"""
    <div class="callout-box">
        <div class="callout-title">MASALAH UTAMA</div>
        <div class="callout-text">
            Dataset memiliki ketidakseimbangan kelas ekstrem (<b>{stats['pct0']}%</b> tidak diabetes vs <b>{stats['pct1']}%</b> diabetes). 
            Dalam skrining kesehatan, <b>kasus diabetes yang terlewat (False Negative)</b> jauh lebih berisiko daripada prediksi positif keliru. 
            Karena itu <b>Recall</b>, <b>F1-Score</b>, dan <b>Balanced Accuracy</b> menjadi metrik prioritas, bukan Accuracy saja.
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### Alur Pengerjaan (Pekan 1 – Pekan 5)")
    steps = [
        ("1. Dataset", "Profil 253.680 responden, 21 indikator kesehatan & target biner"),
        ("2. EDA & Kualitas", "Cek 24.206 duplikat, distribusi BMI, deteksi outlier & uji VIF"),
        ("3. Preprocessing", "Split 80/20 stratified, StandardScaler tanpa kebocoran data"),
        ("4. Reduksi PCA", f"Reduksi 21 fitur menjadi {ml_res['pca'].n_components_} komponen utama ({ml_res['pca'].explained_variance_ratio_.sum()*100:.2f}% varians)"),
        ("5. Optimasi", "GridSearchCV pada Logistic Regression (C=0.1, class_weight=balanced)"),
        ("6. Modelling", "Evaluasi Logistic Regression, K-NN, dan Decision Tree (+ & - PCA)"),
        ("7. Prediksi", "Simulasi prediksi risiko untuk satu pasien atau unggah CSV massal"),
        ("8. Kesimpulan", "Temuan utama, trade-off metrik, keterbatasan, dan saran lanjutan")
    ]
    
    row1 = st.columns(4)
    for idx in range(4):
        with row1[idx]:
            st.markdown(f"""
            <div class="flow-card">
                <div class="flow-title">{steps[idx][0]}</div>
                <div class="flow-desc">{steps[idx][1]}</div>
            </div>
            """, unsafe_allow_html=True)
            
    row2 = st.columns(4)
    for idx in range(4, 8):
        with row2[idx - 4]:
            st.markdown(f"""
            <div class="flow-card">
                <div class="flow-title">{steps[idx][0]}</div>
                <div class="flow-desc">{steps[idx][1]}</div>
            </div>
            """, unsafe_allow_html=True)
            
    st.markdown("### Hasil Utama")
    lr_opt = ml_res['eval_no_pca']['Logistic Regression']
    lr_def = ml_res['opt_comparison']['Default (Tanpa Balancing)']
    delta_rec = round(lr_opt['Recall'] - lr_def['Recall'], 2)
    delta_f1 = round(lr_opt['F1-Score'] - lr_def['F1-Score'], 2)
    fn_opt = int(lr_opt['CM'][1][0])
    fn_def = int(lr_def['CM'][1][0])
    
    h1, h2, h3 = st.columns(3)
    with h1:
        metric_card("Recall Logistic Regression (Optimasi)", f"{lr_opt['Recall']:.2f}%", f"↑ +{delta_rec:.2f} poin vs default")
    with h2:
        metric_card("F1-Score Logistic Regression", f"{lr_opt['F1-Score']:.2f}%", f"↑ +{delta_f1:.2f} poin vs default")
    with h3:
        metric_card("False Negative (Data Uji)", f"{fn_opt:,} kasus", f"↓ -{fn_def - fn_opt:,} kasus terlewat")
        
    st.warning("⚠️ **Catatan Akademik:** Proyek ini disusun untuk tujuan pembelajaran Machine Learning dan bukan merupakan alat diagnosis medis klinis.")

# ==========================================
# 2. TENTANG DATASET
# ==========================================
def page_dataset(df, stats):
    render_hero("Tentang Dataset CDC BRFSS", "Struktur 22 kolom, deskripsi 21 fitur indikator gaya hidup & kesehatan, serta eksplorasi data mentah")
    
    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("Total Baris", f"{stats['n_rows']:,}")
    with c2: metric_card("Total Kolom", f"{stats['n_cols']}")
    with c3: metric_card("Variabel Fitur", f"{stats['n_features']}")
    with c4: metric_card("Variabel Target", "Diabetes_binary")
    
    st.markdown("### Kamus 21 Fitur & Variabel Target")
    dict_rows = [{'Kolom': 'Diabetes_binary', 'Deskripsi': 'Target Klasifikasi (0 = Tidak Diabetes, 1 = Prediabetes/Diabetes)', 'Tipe / Skala': 'Biner (Target)'}]
    for k, v in FEATURE_DESCRIPTIONS.items():
        dict_rows.append({'Kolom': k, 'Deskripsi': v[0], 'Tipe / Skala': v[1]})
    st.dataframe(pd.DataFrame(dict_rows), use_container_width=True, hide_index=True)
    
    st.markdown("### Pratinjau & Paginasi Data Mentah")
    rows_per_page = st.selectbox("Tampilkan baris per halaman:", [25, 50, 100, 500], index=1)
    total_pages = max(1, (len(df) - 1) // rows_per_page + 1)
    page = st.number_input(f"Halaman (1 s/d {total_pages:,}):", min_value=1, max_value=total_pages, value=1)
    start_idx = (page - 1) * rows_per_page
    st.dataframe(df.iloc[start_idx:start_idx + rows_per_page], use_container_width=True)

# ==========================================
# 3. EKSPLORASI DATA (EDA)
# ==========================================
def page_eda(df, stats):
    render_hero("Eksplorasi Data (EDA)", "Analisis ketidakseimbangan kelas, skewness distribusi BMI, deteksi outlier, korelasi, dan uji VIF")
    
    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("Kelas 0 (Sehat)", f"{stats['pct0']}%", f"{stats['c0']:,} baris", "#475569")
    with c2: metric_card("Kelas 1 (Diabetes)", f"{stats['pct1']}%", f"{stats['c1']:,} baris", "#db2777")
    with c3: metric_card("Baris Duplikat", f"{stats['duplicates']:,}", f"{stats['duplicates']/stats['n_rows']*100:.2f}% dari data", "#d97706")
    with c4: metric_card("Skewness BMI Awal", f"{stats['bmi_skew_raw']}", f"Log1p: {stats['bmi_skew_log']} (lebih simetris)")
    
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### Proporsi Target (`Diabetes_binary`)")
        prop_df = pd.DataFrame({
            'Status': ['Tidak Diabetes (0)', 'Diabetes (1)'],
            'Jumlah': [stats['c0'], stats['c1']]
        })
        fig_donut = px.pie(
            prop_df, names='Status', values='Jumlah', hole=0.45,
            color_discrete_sequence=['#7c3aed', '#e11d48']
        )
        fig_donut.update_traces(textinfo='percent+label')
        st.plotly_chart(fig_donut, use_container_width=True)
        
    with col_b:
        st.markdown("#### Distribusi BMI vs Transformasi Log")
        bmi_sample = df['BMI'].sample(min(15000, len(df)), random_state=42)
        mode_bmi = st.radio("Pilih Skala Distribusi BMI:", ["BMI Asli (Skew = 2,122)", "Transformasi Log1p (Skew = 0,721)"], horizontal=True)
        vals = bmi_sample if "Asli" in mode_bmi else np.log1p(bmi_sample)
        fig_hist = px.histogram(
            x=vals, nbins=40,
            labels={'x': 'Nilai BMI' if "Asli" in mode_bmi else 'log1p(BMI)', 'y': 'Frekuensi'},
            color_discrete_sequence=['#0d9488']
        )
        st.plotly_chart(fig_hist, use_container_width=True)
        
    st.divider()
    col_c, col_d = st.columns(2)
    with col_c:
        st.markdown("#### Deteksi Kandidat Outlier & Hubungan BMI")
        st.markdown(f"""
        - **Metode IQR (1.5 × IQR):** `{stats['iqr_outliers']:,}` kandidat outlier BMI
        - **Metode Modified Z-Score (|Z| > 3.5):** `{stats['mod_z_outliers']:,}` kandidat outlier BMI
        - **Korelasi Pearson (BMI vs Target):** `{stats['pearson']}`
        - **Korelasi Spearman (BMI vs Target):** `{stats['spearman']}`
        - **Mutual Information (BMI vs Target):** `{stats['mi']}`
        """)
        st.info("Nilai ekstrem BMI dipertahankan karena dalam data medis nilai BMI tinggi memang merepresentasikan kondisi obesitas klinis yang berkaitan dengan diabetes.")
        
    with col_d:
        st.markdown("#### Uji Multikolinearitas (VIF pada 6 Fitur Numerik/Ordinal)")
        st.dataframe(stats['vif_df'], use_container_width=True, hide_index=True)
        st.caption("Seluruh nilai VIF berada di kisaran 1,03 – 1,35 (jauh di bawah ambang batas 5 atau 10), sehingga tidak terdapat multikolinearitas tinggi.")

    st.markdown("#### Eksplorasi Faktor Risiko & Kelompok Usia")
    df_viz = df.copy()
    df_viz['Status'] = df_viz['Diabetes_binary'].map({0: 'Tidak Diabetes', 1: 'Diabetes'})
    df_viz['Kelompok_Usia'] = df_viz['Age'].map(AGE_LABELS)
    age_grp = df_viz.groupby(['Age', 'Kelompok_Usia', 'Status']).size().reset_index(name='Jumlah').sort_values('Age')
    fig_age = px.bar(
        age_grp, x='Kelompok_Usia', y='Jumlah', color='Status', barmode='group',
        color_discrete_sequence=['#7c3aed', '#e11d48']
    )
    st.plotly_chart(fig_age, use_container_width=True)

# ==========================================
# 4. PREPROCESSING
# ==========================================
def page_preprocessing(df, stats, ml_res):
    render_hero("Preprocessing Data", "Pembagian data stratified 80/20, pencegahan data leakage, standardisasi, dan strategi class balancing")
    
    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("Data Training (80%)", f"{ml_res['train_size']:,}")
    with c2: metric_card("Data Testing (20%)", f"{ml_res['test_size']:,}")
    with c3: metric_card("Duplikat Dipertahankan", f"{stats['duplicates']:,}")
    with c4: metric_card("Strategi Imbalance", "Balanced Weight")
    
    st.markdown("### Tahapan Pipeline Preprocessing Kelompok 3")
    st.markdown("""
    1. **Penanganan Duplikat (`24.206` baris):** Dalam survei kesehatan berbasis kuesioner biner/skala (BRFSS), kombinasi jawaban yang identik antar responden berbeda merupakan hal yang wajar secara populasi sehingga tidak dihapus agar distribusi prevalensi alami tetap terjaga.
    2. **Stratified Train-Test Split (80% : 20%):** Dataset dibagi dengan `stratify=y` dan `random_state=42` agar proporsi kelas diabetes (`13,93%`) tetap identik pada data latih (`202.944` baris) maupun data uji (`50.736` baris).
    3. **StandardScaler Tanpa Kebocoran Data (*No Data Leakage*):** Parameter rata-rata ($\mu$) dan standar deviasi ($\sigma$) hanya dihitung (`fit`) dari **data training**, lalu diterapkan (`transform`) ke data testing.
    4. **Penanganan Ketidakseimbangan Kelas (`class_weight='balanced'`):** Memberikan bobot penalti lebih besar pada kesalahan prediksi kelas minoritas (Diabetes = 1) sehingga model tidak bias ke kelas mayoritas.
    """)

# ==========================================
# 5. REDUKSI DIMENSI (PCA)
# ==========================================
def page_pca(ml_res):
    render_hero("Reduksi Dimensi (PCA)", "Principal Component Analysis untuk merangkum 21 fitur menjadi komponen utama dengan ≥95% varians")
    
    pca = ml_res['pca']
    n_comp = pca.n_components_
    total_var = round(float(pca.explained_variance_ratio_.sum() * 100), 2)
    
    c1, c2, c3 = st.columns(3)
    with c1: metric_card("Fitur Awal", "21 Fitur")
    with c2: metric_card("Komponen Terpilih", f"{n_comp} Komponen")
    with c3: metric_card("Varians Dipertahankan", f"{total_var}%")
    
    var_ratio = pca.explained_variance_ratio_ * 100
    cum_var = np.cumsum(var_ratio)
    pca_df = pd.DataFrame({
        'Komponen': [f"PC{i+1}" for i in range(n_comp)],
        'Varians Individual (%)': np.round(var_ratio, 2),
        'Varians Kumulatif (%)': np.round(cum_var, 2)
    })
    
    fig_pca = go.Figure()
    fig_pca.add_trace(go.Bar(x=pca_df['Komponen'], y=pca_df['Varians Individual (%)'], name='Varians Individual (%)', marker_color='#db2777'))
    fig_pca.add_trace(go.Scatter(x=pca_df['Komponen'], y=pca_df['Varians Kumulatif (%)'], name='Varians Kumulatif (%)', mode='lines+markers', line=dict(color='#7c3aed', width=3)))
    fig_pca.add_hline(y=95, line_dash="dash", line_color="green", annotation_text="Target 95% Varians")
    fig_pca.update_layout(title="Scree Plot & Varians Kumulatif PCA", xaxis_title="Principal Component", yaxis_title="Persentase Varians (%)")
    st.plotly_chart(fig_pca, use_container_width=True)
    
    st.info(f"Karena sebagian besar fitur survei BRFSS bersifat biner dan memiliki korelasi rendah satu sama lain, dibutuhkan **{n_comp} komponen utama** dari 21 fitur untuk mempertahankan **{total_var}%** informasi varians data.")

# ==========================================
# 6. TEKNIK OPTIMASI
# ==========================================
def page_optimasi(ml_res):
    render_hero("Teknik Optimasi Model", "Tuning hyperparameter GridSearchCV (C=0.1) dan penerapan class_weight='balanced' pada Logistic Regression")
    
    res_def = ml_res['opt_comparison']['Default (Tanpa Balancing)']
    res_opt = ml_res['opt_comparison']['Optimasi (C=0.1, Balanced)']
    
    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("Parameter Terbaik", "C = 0.1", "GridSearchCV + Balanced")
    with c2: metric_card("Accuracy", f"{res_opt['Accuracy']}%", f"{res_opt['Accuracy'] - res_def['Accuracy']:+.2f} poin vs default", "#dc2626")
    with c3: metric_card("Recall (Diabetes)", f"{res_opt['Recall']}%", f"{res_opt['Recall'] - res_def['Recall']:+.2f} poin vs default", "#16a34a")
    with c4: metric_card("Balanced Accuracy", f"{res_opt['Balanced Accuracy']}%", f"{res_opt['Balanced Accuracy'] - res_def['Balanced Accuracy']:+.2f} poin vs default", "#16a34a")
    
    comp_df = pd.DataFrame([
        {'Skenario Model': 'Logistic Regression Default', **{k: v for k, v in res_def.items() if k != 'CM'}},
        {'Skenario Model': 'Logistic Regression Optimasi (C=0.1, Balanced)', **{k: v for k, v in res_opt.items() if k != 'CM'}}
    ])
    st.markdown("### Perbandingan Sebelum vs Sesudah Optimasi")
    st.dataframe(comp_df, use_container_width=True, hide_index=True)
    
    melted = comp_df.melt(id_vars='Skenario Model', var_name='Metrik', value_name='Skor (%)')
    fig_opt = px.bar(
        melted, x='Metrik', y='Skor (%)', color='Skenario Model', barmode='group',
        text='Skor (%)', color_discrete_sequence=['#94a3b8', '#c026d3']
    )
    st.plotly_chart(fig_opt, use_container_width=True)
    
    st.write(
        "**Interpretasi Trade-off:** Pada model *default*, Accuracy terlihat tinggi (`86,21%`) hanya karena model menebak mayoritas pasien sebagai tidak diabetes, "
        "namun gagal mendeteksi sebagian besar penderita diabetes (Recall sangat rendah). Setelah optimasi dengan `C=0.1` dan `class_weight='balanced'`, "
        "**Recall melonjak drastis** dan **Balanced Accuracy meningkat** jauh lebih seimbang."
    )

# ==========================================
# 7. MODELLING & EVALUASI
# ==========================================
def page_modelling(ml_res):
    render_hero("Modelling & Evaluasi Algoritma", "Perbandingan Logistic Regression, K-Nearest Neighbors, dan Decision Tree (Tanpa PCA vs Dengan PCA)")
    
    mode = st.radio("Pilih Skenario Fitur:", ["Tanpa PCA (21 Fitur Asli Terstandardisasi)", "Dengan PCA (19 Komponen Utama)"], horizontal=True)
    eval_dict = ml_res['eval_no_pca'] if "Tanpa PCA" in mode else ml_res['eval_with_pca']
    
    rows = []
    for model_name, metrics in eval_dict.items():
        row = {'Algoritma': model_name}
        row.update({k: v for k, v in metrics.items() if k != 'CM'})
        rows.append(row)
    df_eval = pd.DataFrame(rows)
    
    st.markdown("### Tabel Perbandingan Performa Model (%)")
    st.dataframe(df_eval, use_container_width=True, hide_index=True)
    
    melted = df_eval.melt(id_vars='Algoritma', var_name='Metrik', value_name='Nilai (%)')
    fig_comp = px.bar(
        melted, x='Metrik', y='Nilai (%)', color='Algoritma', barmode='group',
        text='Nilai (%)', color_discrete_sequence=['#e11d48', '#7c3aed', '#0284c7']
    )
    st.plotly_chart(fig_comp, use_container_width=True)
    
    st.markdown("### Confusion Matrix Tiap Algoritma (Data Uji)")
    cols = st.columns(3)
    for idx, (model_name, metrics) in enumerate(eval_dict.items()):
        with cols[idx]:
            cm = metrics['CM']
            fig_cm = px.imshow(
                cm,
                text_auto=True,
                x=['Pred: Sehat (0)', 'Pred: Diabetes (1)'],
                y=['Aktual: Sehat (0)', 'Aktual: Diabetes (1)'],
                color_continuous_scale='Teal',
                title=model_name
            )
            fig_cm.update_layout(coloraxis_showscale=False, height=340)
            st.plotly_chart(fig_cm, use_container_width=True)
            st.caption(f"Diabetes Terdeteksi (TP): **{cm[1][1]:,}** | Terlewat (FN): **{cm[1][0]:,}**")

# ==========================================
# 8. PREDIKSI SATU PASIEN
# ==========================================
def page_prediksi_tunggal(ml_res):
    render_hero("Prediksi Risiko Satu Pasien", "Simulasi klasifikasi risiko diabetes menggunakan model terbaik (Logistic Regression Optimasi)")
    
    with st.form("form_pasien"):
        st.markdown("#### Masukkan Indikator Kesehatan & Gaya Hidup")
        c1, c2, c3 = st.columns(3)
        
        with c1:
            high_bp = st.selectbox("Tekanan Darah Tinggi (HighBP)", [0, 1], format_func=lambda x: "Ya (1)" if x == 1 else "Tidak (0)")
            high_chol = st.selectbox("Kolesterol Tinggi (HighChol)", [0, 1], format_func=lambda x: "Ya (1)" if x == 1 else "Tidak (0)")
            chol_check = st.selectbox("Cek Kolesterol 5 Thn Terakhir", [1, 0], format_func=lambda x: "Ya (1)" if x == 1 else "Tidak (0)")
            bmi = st.number_input("BMI (Indeks Massa Tubuh)", min_value=10.0, max_value=80.0, value=28.0, step=0.5)
            smoker = st.selectbox("Perokok (Smoker)", [0, 1], format_func=lambda x: "Ya (1)" if x == 1 else "Tidak (0)")
            stroke = st.selectbox("Riwayat Stroke", [0, 1], format_func=lambda x: "Ya (1)" if x == 1 else "Tidak (0)")
            heart = st.selectbox("Penyakit Jantung / Serangan Jantung", [0, 1], format_func=lambda x: "Ya (1)" if x == 1 else "Tidak (0)")
            
        with c2:
            phys_act = st.selectbox("Aktivitas Fisik Rutin", [1, 0], format_func=lambda x: "Ya (1)" if x == 1 else "Tidak (0)")
            fruits = st.selectbox("Konsumsi Buah Harian", [1, 0], format_func=lambda x: "Ya (1)" if x == 1 else "Tidak (0)")
            veggies = st.selectbox("Konsumsi Sayur Harian", [1, 0], format_func=lambda x: "Ya (1)" if x == 1 else "Tidak (0)")
            alcohol = st.selectbox("Konsumsi Alkohol Berat", [0, 1], format_func=lambda x: "Ya (1)" if x == 1 else "Tidak (0)")
            healthcare = st.selectbox("Memiliki Asuransi Kesehatan", [1, 0], format_func=lambda x: "Ya (1)" if x == 1 else "Tidak (0)")
            nodoc = st.selectbox("Kendala Biaya ke Dokter", [0, 1], format_func=lambda x: "Ya (1)" if x == 1 else "Tidak (0)")
            diff_walk = st.selectbox("Kesulitan Berjalan / Naik Tangga", [0, 1], format_func=lambda x: "Ya (1)" if x == 1 else "Tidak (0)")
            
        with c3:
            gen_hlth = st.slider("Kesehatan Umum (1=Sangat Baik, 5=Buruk)", 1, 5, 3)
            ment_hlth = st.slider("Hari Kesehatan Mental Buruk (0-30 hari)", 0, 30, 0)
            phys_hlth = st.slider("Hari Kesehatan Fisik Buruk (0-30 hari)", 0, 30, 0)
            sex = st.selectbox("Jenis Kelamin", [0, 1], format_func=lambda x: "Laki-laki (1)" if x == 1 else "Perempuan (0)")
            age = st.selectbox("Kelompok Usia", list(AGE_LABELS.keys()), index=6, format_func=lambda x: f"{x} ({AGE_LABELS[x]} th)")
            edu = st.slider("Tingkat Pendidikan (1-6)", 1, 6, 4)
            income = st.slider("Tingkat Pendapatan (1-8)", 1, 8, 5)
            
        submitted = st.form_submit_button("🔍 Prediksi Risiko Diabetes", use_container_width=True)
        
    if submitted:
        input_data = pd.DataFrame([[
            high_bp, high_chol, chol_check, bmi, smoker, stroke, heart,
            phys_act, fruits, veggies, alcohol, healthcare, nodoc,
            gen_hlth, ment_hlth, phys_hlth, diff_walk, sex, age, edu, income
        ]], columns=ml_res['feature_names'])
        
        input_sc = ml_res['scaler'].transform(input_data)
        model = ml_res['models_no_pca']['Logistic Regression']
        pred = model.predict(input_sc)[0]
        prob = model.predict_proba(input_sc)[0][1] * 100
        
        st.divider()
        if pred == 1:
            st.error(f"### Hasil Prediksi: BERISIKO DIABETES / PREDIABETES (Kelas 1)\nProbabilitas Risiko: **{prob:.2f}%**")
        else:
            st.success(f"### Hasil Prediksi: TIDAK BERISIKO DIABETES (Kelas 0)\nProbabilitas Risiko: **{prob:.2f}%**")

# ==========================================
# 9. PREDIKSI MASSAL (CSV)
# ==========================================
def page_prediksi_massal(df, ml_res):
    render_hero("Prediksi Massal (Unggah CSV)", "Lakukan prediksi batch untuk banyak data pasien sekaligus dan unduh hasilnya")
    
    sample_csv = df.drop(columns=['Diabetes_binary']).head(20).to_csv(index=False).encode('utf-8')
    st.download_button(
        "📥 Unduh Contoh Format CSV (20 Baris)",
        data=sample_csv,
        file_name="template_prediksi_diabetes.csv",
        mime="text/csv"
    )
    
    batch_file = st.file_uploader("Unggah file CSV pasien (harus memiliki 21 kolom fitur)", type=["csv"])
    model_choice = st.selectbox("Pilih Algoritma Prediksi:", list(ml_res['models_no_pca'].keys()))
    
    if batch_file is not None:
        batch_df = pd.read_csv(batch_file)
        req_cols = set(ml_res['feature_names'])
        if not req_cols.issubset(batch_df.columns):
            missing = req_cols - set(batch_df.columns)
            st.error(f"❌ Kolom fitur tidak lengkap! Kolom yang kurang: {', '.join(missing)}")
            return
            
        X_batch = batch_df[ml_res['feature_names']]
        X_batch_sc = ml_res['scaler'].transform(X_batch)
        model = ml_res['models_no_pca'][model_choice]
        
        preds = model.predict(X_batch_sc)
        res_df = batch_df.copy()
        res_df['Prediksi_Kelas'] = preds.astype(int)
        res_df['Keterangan'] = res_df['Prediksi_Kelas'].map({0: 'Tidak Diabetes', 1: 'Berisiko Diabetes'})
        if hasattr(model, "predict_proba"):
            res_df['Probabilitas_Diabetes (%)'] = np.round(model.predict_proba(X_batch_sc)[:, 1] * 100, 2)
            
        st.success(f"✅ Berhasil memprediksi **{len(res_df):,}** data pasien menggunakan **{model_choice}**.")
        st.dataframe(res_df.head(100), use_container_width=True)
        
        out_csv = res_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            "💾 Unduh Hasil Prediksi (CSV)",
            data=out_csv,
            file_name="hasil_prediksi_diabetes.csv",
            mime="text/csv"
        )

# ==========================================
# 10. KESIMPULAN & SARAN
# ==========================================
def page_kesimpulan(stats, ml_res):
    render_hero("Kesimpulan & Saran", "Rangkuman temuan eksperimen Pekan 1 hingga Pekan 5 serta rekomendasi pengembangan model")
    
    st.markdown("""
    ### Kesimpulan Utama
    1. **Karakteristik & Kualitas Data:** Dataset CDC Diabetes Health Indicators berisi **253.680 baris** dengan **0 missing value**, namun memiliki **24.206 baris duplikat** dan ketidakseimbangan kelas **6,18 : 1** (`86,07%` kelas 0 vs `13,93%` kelas 1).
    2. **Temuan EDA:** Distribusi fitur `BMI` miring ke kanan (*skewness* `2,122`, turun menjadi `0,721` setelah transformasi log) dengan `9.847` kandidat outlier (IQR) dan `8.181` (Modified Z-Score). Uji VIF pada 6 fitur berada di kisaran `1,03 – 1,35` (bebas multikolinearitas tinggi).
    3. **Dampak Optimasi & Class Balancing:** Optimasi Logistic Regression menggunakan `GridSearchCV` (`C=0.1`) dan `class_weight='balanced'` meningkatkan **Recall** dan **F1-Score** secara signifikan sehingga lebih banyak kasus diabetes terdeteksi, meskipun Accuracy keseluruhan turun karena meningkatnya *False Positive*.
    4. **Efektivitas PCA:** Reduksi dimensi menggunakan PCA mempertahankan **95,64% varians** dengan **19 komponen utama**, namun metrik klasifikasi sedikit menurun dibanding penggunaan 21 fitur asli.
    5. **Perbandingan Tiga Algoritma:** **Logistic Regression** meraih **Recall dan F1-Score tertinggi**, menjadikannya kandidat terbaik untuk skrining awal risiko diabetes dibandingkan K-NN (Accuracy tinggi namun Recall rendah) maupun Decision Tree.
    
    ### Saran Pengembangan Lanjutan
    - Eksplorasi teknik *resampling* seperti **SMOTE** atau **Random Undersampling** sebagai pembanding metode pembobotan kelas.
    - Mencoba algoritma berbasis *ensemble boosting* (seperti **XGBoost** atau **LightGBM**) serta penyesuaian *classification threshold* probabilitas untuk menyeimbangkan rasio *False Positive* dan *False Negative*.
    """)