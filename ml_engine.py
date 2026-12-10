import streamlit as st
import pandas as pd
import numpy as np
from scipy.stats import skew, pearsonr, spearmanr
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, balanced_accuracy_score, confusion_matrix
)
from statsmodels.stats.outliers_influence import variance_inflation_factor

FEATURE_DESCRIPTIONS = {
    'HighBP': ('Tekanan Darah Tinggi', '0 = Tidak, 1 = Ya'),
    'HighChol': ('Kolesterol Tinggi', '0 = Tidak, 1 = Ya'),
    'CholCheck': ('Cek Kolesterol (5 Tahun Terakhir)', '0 = Tidak, 1 = Ya'),
    'BMI': ('Body Mass Index (Indeks Massa Tubuh)', 'Numerik (kg/m²)'),
    'Smoker': ('Perokok (Minimal 100 batang seumur hidup)', '0 = Tidak, 1 = Ya'),
    'Stroke': ('Riwayat Stroke', '0 = Tidak, 1 = Ya'),
    'HeartDiseaseorAttack': ('Penyakit Jantung Koroner / Serangan Jantung', '0 = Tidak, 1 = Ya'),
    'PhysActivity': ('Aktivitas Fisik (30 hari terakhir di luar pekerjaan)', '0 = Tidak, 1 = Ya'),
    'Fruits': ('Konsumsi Buah (Minimal 1x per hari)', '0 = Tidak, 1 = Ya'),
    'Veggies': ('Konsumsi Sayur (Minimal 1x per hari)', '0 = Tidak, 1 = Ya'),
    'HvyAlcoholConsump': ('Konsumsi Alkohol Berat', '0 = Tidak, 1 = Ya'),
    'AnyHealthcare': ('Memiliki Jaminan Layanan Kesehatan', '0 = Tidak, 1 = Ya'),
    'NoDocbcCost': ('Kendala Biaya ke Dokter (12 bulan terakhir)', '0 = Tidak, 1 = Ya'),
    'GenHlth': ('Penilaian Kesehatan Umum', 'Skala 1 (Sangat Baik) – 5 (Buruk)'),
    'MentHlth': ('Hari Kesehatan Mental Buruk (30 hari terakhir)', 'Numerik (0 – 30 hari)'),
    'PhysHlth': ('Hari Kesehatan Fisik Buruk (30 hari terakhir)', 'Numerik (0 – 30 hari)'),
    'DiffWalk': ('Kesulitan Berjalan atau Naik Tangga', '0 = Tidak, 1 = Ya'),
    'Sex': ('Jenis Kelamin', '0 = Perempuan, 1 = Laki-laki'),
    'Age': ('Kelompok Usia (13 Kategori)', '1 (18-24 th) s/d 13 (80+ th)'),
    'Education': ('Tingkat Pendidikan', 'Skala 1 (Tidak sekolah) – 6 (Sarjana+)'),
    'Income': ('Tingkat Pendapatan', 'Skala 1 (<$10k) – 8 (≥$75k)')
}

AGE_LABELS = {
    1: '18-24', 2: '25-29', 3: '30-34', 4: '35-39', 5: '40-44',
    6: '45-49', 7: '50-54', 8: '55-59', 9: '60-64', 10: '65-69',
    11: '70-74', 12: '75-79', 13: '80+'
}

@st.cache_data
def load_dataset(uploaded_file=None):
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        is_dummy = False
    else:
        try:
            df = pd.read_csv("diabetes_binary_health_indicators_BRFSS2015.csv")
            is_dummy = False
        except FileNotFoundError:
            np.random.seed(42)
            n = 2500
            df = pd.DataFrame({
                'Diabetes_binary': np.random.choice([0, 1], size=n, p=[0.8607, 0.1393]),
                'HighBP': np.random.choice([0, 1], size=n, p=[0.57, 0.43]),
                'HighChol': np.random.choice([0, 1], size=n, p=[0.58, 0.42]),
                'CholCheck': np.random.choice([0, 1], size=n, p=[0.04, 0.96]),
                'BMI': np.clip(np.random.normal(28.4, 6.6, size=n).round(0), 14, 60),
                'Smoker': np.random.choice([0, 1], size=n, p=[0.56, 0.44]),
                'Stroke': np.random.choice([0, 1], size=n, p=[0.96, 0.04]),
                'HeartDiseaseorAttack': np.random.choice([0, 1], size=n, p=[0.90, 0.10]),
                'PhysActivity': np.random.choice([0, 1], size=n, p=[0.24, 0.76]),
                'Fruits': np.random.choice([0, 1], size=n, p=[0.37, 0.63]),
                'Veggies': np.random.choice([0, 1], size=n, p=[0.19, 0.81]),
                'HvyAlcoholConsump': np.random.choice([0, 1], size=n, p=[0.94, 0.06]),
                'AnyHealthcare': np.random.choice([0, 1], size=n, p=[0.05, 0.95]),
                'NoDocbcCost': np.random.choice([0, 1], size=n, p=[0.92, 0.08]),
                'GenHlth': np.random.choice([1, 2, 3, 4, 5], size=n, p=[0.18, 0.35, 0.30, 0.12, 0.05]),
                'MentHlth': np.clip(np.random.exponential(3.2, size=n).round(0), 0, 30),
                'PhysHlth': np.clip(np.random.exponential(4.2, size=n).round(0), 0, 30),
                'DiffWalk': np.random.choice([0, 1], size=n, p=[0.83, 0.17]),
                'Sex': np.random.choice([0, 1], size=n, p=[0.56, 0.44]),
                'Age': np.random.randint(1, 14, size=n),
                'Education': np.random.randint(1, 7, size=n),
                'Income': np.random.randint(1, 9, size=n),
            })
            is_dummy = True
    return df, is_dummy

@st.cache_data
def compute_eda_stats(df):
    target_col = 'Diabetes_binary'
    n_rows, n_cols = df.shape
    missing_val = int(df.isnull().sum().sum())
    duplicates = int(df.duplicated().sum())
    
    vc = df[target_col].value_counts()
    c0 = int(vc.get(0, 0))
    c1 = int(vc.get(1, 0))
    ratio = round(c0 / c1, 2) if c1 > 0 else 0
    
    # Analisis BMI
    bmi = df['BMI']
    bmi_skew_raw = round(float(skew(bmi)), 3)
    bmi_skew_log = round(float(skew(np.log1p(bmi))), 3)
    
    q1, q3 = np.percentile(bmi, [25, 75])
    iqr = q3 - q1
    iqr_outliers = int(((bmi < (q1 - 1.5 * iqr)) | (bmi > (q3 + 1.5 * iqr))).sum())
    
    med = np.median(bmi)
    mad = np.median(np.abs(bmi - med))
    mod_z = 0.6745 * (bmi - med) / (mad if mad != 0 else 1)
    mod_z_outliers = int((np.abs(mod_z) > 3.5).sum())
    
    # Korelasi BMI dengan Target
    y = df[target_col]
    pearson_val = round(float(pearsonr(bmi, y)[0]), 4)
    spearman_val = round(float(spearmanr(bmi, y)[0]), 4)
    mi_val = round(float(mutual_info_classif(df[['BMI']], y, random_state=42)[0]), 4)
    
    # VIF pada 6 fitur sesuai analisis Kelompok 3
    vif_cols = ['BMI', 'MentHlth', 'PhysHlth', 'Age', 'Education', 'Income']
    X_vif = df[vif_cols].assign(const=1)
    vif_data = []
    for i, col in enumerate(vif_cols):
        vif_data.append({
            'Fitur': col,
            'VIF': round(float(variance_inflation_factor(X_vif.values, i)), 2)
        })
    vif_df = pd.DataFrame(vif_data)
    
    return {
        'n_rows': n_rows, 'n_cols': n_cols, 'n_features': n_cols - 1,
        'missing': missing_val, 'duplicates': duplicates,
        'c0': c0, 'c1': c1,
        'pct0': round(c0 / n_rows * 100, 2),
        'pct1': round(c1 / n_rows * 100, 2),
        'ratio': ratio,
        'bmi_skew_raw': bmi_skew_raw, 'bmi_skew_log': bmi_skew_log,
        'iqr_outliers': iqr_outliers, 'mod_z_outliers': mod_z_outliers,
        'pearson': pearson_val, 'spearman': spearman_val, 'mi': mi_val,
        'vif_df': vif_df
    }

@st.cache_resource
def train_and_evaluate_models(df):
    target_col = 'Diabetes_binary'
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # Split 80/20 Stratified
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # StandardScaler fit hanya di data training
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)
    
    # PCA mempertahankan 95% varians
    pca = PCA(n_components=0.95, random_state=42)
    X_train_pca = pca.fit_transform(X_train_sc)
    X_test_pca = pca.transform(X_test_sc)
    
    # 1. Perbandingan Optimasi Logistic Regression (Default vs Balanced C=0.1)
    lr_default = LogisticRegression(max_iter=1000, random_state=42)
    lr_default.fit(X_train_sc, y_train)
    
    lr_opt = LogisticRegression(C=0.1, class_weight='balanced', max_iter=1000, random_state=42)
    lr_opt.fit(X_train_sc, y_train)
    
    def get_metrics(y_true, y_pred):
        return {
            'Accuracy': round(accuracy_score(y_true, y_pred) * 100, 2),
            'Precision': round(precision_score(y_true, y_pred, zero_division=0) * 100, 2),
            'Recall': round(recall_score(y_true, y_pred, zero_division=0) * 100, 2),
            'F1-Score': round(f1_score(y_true, y_pred, zero_division=0) * 100, 2),
            'Balanced Accuracy': round(balanced_accuracy_score(y_true, y_pred) * 100, 2),
            'CM': confusion_matrix(y_true, y_pred)
        }
    
    opt_comparison = {
        'Default (Tanpa Balancing)': get_metrics(y_test, lr_default.predict(X_test_sc)),
        'Optimasi (C=0.1, Balanced)': get_metrics(y_test, lr_opt.predict(X_test_sc))
    }
    
    # 2. Tiga Algoritma Utama (Tanpa PCA vs Dengan PCA)
    # Catatan: Untuk KNN pada 253rb data, kita latih pada subset stratified 35.000 baris agar inference web instan (<1 detik)
    if len(X_train_sc) > 35000:
        idx_sub, _, y_sub, _ = train_test_split(
            np.arange(len(X_train_sc)), y_train, train_size=35000, random_state=42, stratify=y_train
        )
        X_train_knn = X_train_sc[idx_sub]
        X_train_knn_pca = X_train_pca[idx_sub]
        y_train_knn = y_sub
    else:
        X_train_knn = X_train_sc
        X_train_knn_pca = X_train_pca
        y_train_knn = y_train

    models_no_pca = {
        'Logistic Regression': lr_opt,
        'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5, n_jobs=-1).fit(X_train_knn, y_train_knn),
        'Decision Tree': DecisionTreeClassifier(max_depth=8, class_weight='balanced', random_state=42).fit(X_train_sc, y_train)
    }
    
    models_with_pca = {
        'Logistic Regression': LogisticRegression(C=0.1, class_weight='balanced', max_iter=1000, random_state=42).fit(X_train_pca, y_train),
        'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5, n_jobs=-1).fit(X_train_knn_pca, y_train_knn),
        'Decision Tree': DecisionTreeClassifier(max_depth=8, class_weight='balanced', random_state=42).fit(X_train_pca, y_train)
    }
    
    eval_no_pca = {name: get_metrics(y_test, m.predict(X_test_sc)) for name, m in models_no_pca.items()}
    eval_with_pca = {name: get_metrics(y_test, m.predict(X_test_pca)) for name, m in models_with_pca.items()}
    
    return {
        'feature_names': list(X.columns),
        'train_size': len(X_train),
        'test_size': len(X_test),
        'scaler': scaler,
        'pca': pca,
        'opt_comparison': opt_comparison,
        'models_no_pca': models_no_pca,
        'models_with_pca': models_with_pca,
        'eval_no_pca': eval_no_pca,
        'eval_with_pca': eval_with_pca
    }