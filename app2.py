import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as imbPipeline

st.set_page_config(
    page_title="Dashboard Analisis Sentimen DPR",
    page_icon="📊",
    layout="wide"
)

# =========================
# STYLE
# =========================
st.markdown(
    """
    <style>
    .main-title {
        font-size: 34px;
        font-weight: 800;
        color: #12355B;
        margin-bottom: 0px;
    }
    .sub-title {
        font-size: 17px;
        color: #555;
        margin-top: 0px;
    }
    .metric-card {
        background-color: #F7F9FC;
        padding: 18px;
        border-radius: 14px;
        border: 1px solid #E5E7EB;
    }
    .positive-box {
        background-color: #EAF8EF;
        padding: 14px;
        border-radius: 12px;
        border-left: 5px solid #2EAD5B;
    }
    .negative-box {
        background-color: #FCECEC;
        padding: 14px;
        border-radius: 12px;
        border-left: 5px solid #D64545;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# =========================
# HELPER FUNCTIONS
# =========================
@st.cache_data
def load_csv(file):
    return pd.read_csv(file)


def normalize_columns(df):
    """Menyesuaikan nama kolom agar bisa membaca beberapa format CSV."""
    df = df.copy()
    rename_map = {}

    for col in df.columns:
        lower = col.lower().strip()
        if lower in ["stopword removal", "stopword_removal", "komentar", "comment", "text", "teks"]:
            rename_map[col] = "komentar"
        elif lower in ["actual", "label_aktual", "sentimen", "label"]:
            rename_map[col] = "label_aktual"
        elif lower in ["predicted_svm", "prediksi_svm", "svm"]:
            rename_map[col] = "prediksi_svm"
        elif lower in ["predicted_nb", "prediksi_nb", "naive_bayes", "nb"]:
            rename_map[col] = "prediksi_nb"

    df = df.rename(columns=rename_map)
    return df


@st.cache_resource
def train_models(df, text_col="komentar", label_col="label_aktual"):
    """Melatih ulang model sesuai penelitian: TF-IDF + SMOTE + SVM RBF dan Multinomial NB."""
    data = df[[text_col, label_col]].dropna().copy()
    data[text_col] = data[text_col].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        data[text_col],
        data[label_col],
        test_size=0.2,
        random_state=42,
        stratify=data[label_col]
    )

    tfidf_svm = TfidfVectorizer(max_features=3000, ngram_range=(1, 1))
    tfidf_nb = TfidfVectorizer(max_features=3000, ngram_range=(1, 1))

    svm_model = imbPipeline([
        ("tfidf", tfidf_svm),
        ("smote", SMOTE(random_state=42, k_neighbors=3)),
        ("svm", SVC(kernel="rbf", C=10, gamma=0.1, class_weight="balanced", probability=True))
    ])

    nb_model = imbPipeline([
        ("tfidf", tfidf_nb),
        ("smote", SMOTE(random_state=42, k_neighbors=3)),
        ("nb", MultinomialNB(alpha=1.0))
    ])

    svm_model.fit(X_train, y_train)
    nb_model.fit(X_train, y_train)

    y_pred_svm = svm_model.predict(X_test)
    y_pred_nb = nb_model.predict(X_test)

    hasil = pd.DataFrame({
        "komentar": X_test.reset_index(drop=True),
        "label_aktual": y_test.reset_index(drop=True),
        "prediksi_svm": y_pred_svm,
        "prediksi_nb": y_pred_nb
    })

    return svm_model, nb_model, hasil


def make_report(y_true, y_pred):
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    report_df = pd.DataFrame(report).T.reset_index().rename(columns={"index": "kelas/metrik"})
    return report_df

def calculate_metrics(y_true, y_pred):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(
            y_true,
            y_pred,
            average="weighted",
            zero_division=0
        ),
        "Recall": recall_score(
            y_true,
            y_pred,
            average="weighted",
            zero_division=0
        ),
        "F1 Score": f1_score(
            y_true,
            y_pred,
            average="weighted",
            zero_division=0
        )
    }


def show_comment_card(row, selected_model):
    pred_col = "prediksi_svm" if selected_model == "SVM" else "prediksi_nb"
    pred = str(row[pred_col]).lower()
    label = row.get("label_aktual", "-")
    komentar = row.get("komentar", "")
    is_positive = pred == "positive"
    box_class = "positive-box" if is_positive else "negative-box"
    icon = "✅" if is_positive else "🚨"

    st.markdown(
        f"""
        <div class="{box_class}">
            <b>{icon} Prediksi {selected_model}: {str(row[pred_col]).upper()}</b><br>
            <small>Label aktual: {label}</small><br><br>
            {komentar}
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================
# HEADER
# =========================
st.markdown('<p class="main-title">Dashboard Hasil Prediksi Analisis Sentimen</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-title">Isu “Bubarkan DPR” menggunakan model SVM RBF dan Multinomial Naive Bayes berbasis Python Streamlit.</p>',
    unsafe_allow_html=True
)
st.divider()

# =========================
# SIDEBAR
# =========================
st.sidebar.title("⚙️ Pengaturan")
mode = st.sidebar.radio(
    "Pilih sumber data:",
    [
        "Upload hasil prediksi CSV",
        "Upload data berlabel lalu latih model"
    ]
)

st.sidebar.info(
    "Format yang disarankan: `hasil_prediksi_sentimen.csv` dengan kolom komentar/stopword removal, actual, predicted_svm, predicted_nb."
)

uploaded_file = st.sidebar.file_uploader("Upload file CSV", type=["csv"])

if uploaded_file is None:
    st.warning("Silakan upload file CSV terlebih dahulu. Gunakan file `hasil_prediksi_sentimen.csv` dari notebook kamu.")
    st.stop()

try:
    raw_df = load_csv(uploaded_file)
    raw_df = normalize_columns(raw_df)
except Exception as e:
    st.error(f"File CSV gagal dibaca: {e}")
    st.stop()

if mode == "Upload data berlabel lalu latih model":
    required = {"komentar", "label_aktual"}
    if not required.issubset(raw_df.columns):
        st.error("Untuk mode latih model, CSV harus memiliki kolom teks dan label. Contoh: `stopword removal` dan `sentimen`.")
        st.stop()

    with st.spinner("Melatih model SVM dan Naive Bayes sesuai skenario penelitian..."):
        svm_model, nb_model, df = train_models(raw_df)
    st.success("Model berhasil dilatih dan hasil prediksi data uji berhasil dibuat.")
else:
    df = raw_df.copy()

# Validasi kolom hasil prediksi
if "komentar" not in df.columns:
    st.error("Kolom komentar tidak ditemukan. Pastikan CSV memiliki kolom `stopword removal`, `komentar`, `comment`, atau `text`.")
    st.stop()

available_models = []
if "prediksi_svm" in df.columns:
    available_models.append("SVM")
if "prediksi_nb" in df.columns:
    available_models.append("Naive Bayes")

if not available_models:
    st.error("Kolom prediksi model tidak ditemukan. Pastikan ada kolom `predicted_svm`/`prediksi_svm` atau `predicted_nb`/`prediksi_nb`.")
    st.stop()

selected_model = st.sidebar.selectbox("Pilih model yang ditampilkan", available_models)
pred_col = "prediksi_svm" if selected_model == "SVM" else "prediksi_nb"

menu = st.sidebar.radio(
    "Menu",
    ["Dashboard Perbandingan Model","Dashboard Tiap Model", "Tabel Komentar", "Contoh Komentar", "Evaluasi Model"]
)

# =========================
# FILTER
# =========================
st.sidebar.divider()
st.sidebar.subheader("Filter Data")

sentiment_options = ["Semua"] + sorted(df[pred_col].dropna().astype(str).unique().tolist())
selected_sentiment = st.sidebar.selectbox("Filter sentimen prediksi", sentiment_options)

search_keyword = st.sidebar.text_input("Cari kata pada komentar")

filtered_df = df.copy()
if selected_sentiment != "Semua":
    filtered_df = filtered_df[filtered_df[pred_col].astype(str) == selected_sentiment]

if search_keyword.strip():
    filtered_df = filtered_df[
        filtered_df["komentar"].astype(str).str.contains(search_keyword, case=False, na=False)
    ]

# ============================================
# MENU : DASBHBOARD PERBANDINGAN MODEL
# ============================================

if menu == "Dashboard Perbandingan Model":

    st.markdown("## 📊 Perbandingan Model Klasifikasi")
    st.caption("Support Vector Machine (SVM) vs Multinomial Naive Bayes")

    if "label_aktual" not in df.columns:
        st.warning("Menu ini membutuhkan kolom label aktual.")
        st.stop()

    svm_metrics = calculate_metrics(
        df["label_aktual"],
        df["prediksi_svm"]
    )

    nb_metrics = calculate_metrics(
        df["label_aktual"],
        df["prediksi_nb"]
    )

    selisih = (svm_metrics["Accuracy"]-nb_metrics["Accuracy"])*100

    c1,c2,c3,c4 = st.columns(4)

    c1.metric(
        "Total Data",
        len(df)
    )

    c2.metric(
        "Accuracy SVM",
        f"{svm_metrics['Accuracy']*100:.2f}%"
    )

    c3.metric(
        "Accuracy NB",
        f"{nb_metrics['Accuracy']*100:.2f}%"
    )

    c4.metric(
        "Selisih",
        f"{selisih:.2f}%"
    )

    st.divider()

    st.subheader("Perbandingan Metrik")

    compare = pd.DataFrame({
        "Metrik":[
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score"
        ],

        "Support Vector Machine":[
            svm_metrics["Accuracy"],
            svm_metrics["Precision"],
            svm_metrics["Recall"],
            svm_metrics["F1 Score"]
        ],

        "Naive Bayes":[
            nb_metrics["Accuracy"],
            nb_metrics["Precision"],
            nb_metrics["Recall"],
            nb_metrics["F1 Score"]
        ]
    })

    compare["Support Vector Machine"] = (
        compare["Support Vector Machine"]*100
    ).round(2)

    compare["Naive Bayes"] = (
        compare["Naive Bayes"]*100
    ).round(2)

    st.dataframe(compare,use_container_width=True)

    st.subheader("Grafik Perbandingan")

    chart = compare.melt(
        id_vars="Metrik",
        var_name="Model",
        value_name="Nilai"
    )

    fig = px.bar(
        chart,
        x="Metrik",
        y="Nilai",
        color="Model",
        barmode="group",
        text_auto=".2f"
    )

    fig.update_layout(
        yaxis_title="Persentase (%)",
        legend_title="Model"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Confusion Matrix")

    kiri,kanan = st.columns(2)

    with kiri:

        cm = confusion_matrix(
            df["label_aktual"],
            df["prediksi_svm"]
        )

        fig = px.imshow(
            cm,
            text_auto=True,
            color_continuous_scale="Blues",
            title="Support Vector Machine"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with kanan:

        cm = confusion_matrix(
            df["label_aktual"],
            df["prediksi_nb"]
        )

        fig = px.imshow(
            cm,
            text_auto=True,
            color_continuous_scale="Reds",
            title="Naive Bayes"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Distribusi Prediksi Sentimen")

    kiri,kanan = st.columns(2)

    with kiri:

        svm_count = (
            df["prediksi_svm"]
            .value_counts()
            .reset_index()
        )

        svm_count.columns=["Sentimen","Jumlah"]

        fig = px.pie(
            svm_count,
            names="Sentimen",
            values="Jumlah",
            hole=.45,
            title="Distribusi SVM"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with kanan:

        nb_count = (
            df["prediksi_nb"]
            .value_counts()
            .reset_index()
        )

        nb_count.columns=["Sentimen","Jumlah"]

        fig = px.pie(
            nb_count,
            names="Sentimen",
            values="Jumlah",
            hole=.45,
            title="Distribusi Naive Bayes"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.divider()

    if svm_metrics["Accuracy"] > nb_metrics["Accuracy"]:

        model_terbaik = "Support Vector Machine (SVM)"
        warna = "🟢"

    else:

        model_terbaik = "Multinomial Naive Bayes"
        warna = "🔵"

    st.success(
        f"""
### 🏆 Kesimpulan Perbandingan

Berdasarkan hasil evaluasi model, **{model_terbaik}**
menunjukkan performa terbaik.

- Accuracy SVM : **{svm_metrics['Accuracy']*100:.2f}%**
- Accuracy Naive Bayes : **{nb_metrics['Accuracy']*100:.2f}%**
- Selisih Accuracy : **{selisih:.2f}%**

{warna} Model yang direkomendasikan untuk penelitian ini adalah
**{model_terbaik}**, karena memperoleh nilai Accuracy, Precision,
Recall, dan F1-Score yang lebih baik dibandingkan model lainnya.
"""
    )

# =========================
# MENU: DASHBOARD TIAP MODEL
# =========================
elif menu == "Dashboard Tiap Model":
    total_data = len(filtered_df)
    positive_count = (filtered_df[pred_col].astype(str).str.lower() == "positive").sum()
    negative_count = (filtered_df[pred_col].astype(str).str.lower() == "negative").sum()

    if "label_aktual" in filtered_df.columns:
        accuracy = accuracy_score(filtered_df["label_aktual"], filtered_df[pred_col]) if total_data > 0 else 0
    else:
        accuracy = None

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Komentar", f"{total_data:,}")
    col2.metric("Prediksi Positive", f"{positive_count:,}")
    col3.metric("Prediksi Negative", f"{negative_count:,}")
    if accuracy is not None:
        col4.metric("Akurasi", f"{accuracy * 100:.2f}%")
    else:
        col4.metric("Akurasi", "-" )

    st.divider()

    c1, c2 = st.columns([1, 1])

    with c1:
        st.subheader(f"Distribusi Sentimen - {selected_model}")
        count_df = filtered_df[pred_col].value_counts().reset_index()
        count_df.columns = ["Sentimen", "Jumlah"]
        fig = px.bar(
            count_df,
            x="Sentimen",
            y="Jumlah",
            text="Jumlah",
            title="Jumlah Komentar Berdasarkan Prediksi Sentimen"
        )
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.subheader("Persentase Sentimen")
        if len(filtered_df) > 0:
            pie_df = filtered_df[pred_col].value_counts().reset_index()
            pie_df.columns = ["Sentimen", "Jumlah"]
            fig_pie = px.pie(
                pie_df,
                names="Sentimen",
                values="Jumlah",
                title="Proporsi Komentar Positive dan Negative",
                hole=0.35
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        else:
            st.info("Tidak ada data sesuai filter.")

    st.subheader("Preview Data")
    st.dataframe(filtered_df.head(20), use_container_width=True)

# =========================
# MENU: TABEL KOMENTAR
# =========================
elif menu == "Tabel Komentar":
    st.subheader("Tabel Komentar Hasil Prediksi")

    show_cols = ["komentar"]
    if "label_aktual" in filtered_df.columns:
        show_cols.append("label_aktual")
    show_cols.append(pred_col)

    if "label_aktual" in filtered_df.columns:
        filtered_df = filtered_df.copy()
        filtered_df["status_prediksi"] = np.where(
            filtered_df["label_aktual"].astype(str) == filtered_df[pred_col].astype(str),
            "Benar",
            "Salah"
        )
        status_filter = st.selectbox("Filter status prediksi", ["Semua", "Benar", "Salah"])
        if status_filter != "Semua":
            filtered_df = filtered_df[filtered_df["status_prediksi"] == status_filter]
        show_cols.append("status_prediksi")

    st.dataframe(filtered_df[show_cols], use_container_width=True, height=520)

    csv_download = filtered_df[show_cols].to_csv(index=False, encoding="utf-8-sig")
    st.download_button(
        "⬇️ Download hasil filter CSV",
        data=csv_download,
        file_name=f"hasil_filter_{selected_model.lower().replace(' ', '_')}.csv",
        mime="text/csv"
    )

# =========================
# MENU: CONTOH KOMENTAR
# =========================
elif menu == "Contoh Komentar":
    st.subheader("Contoh Komentar Berdasarkan Hasil Prediksi")
    jumlah = st.slider("Jumlah komentar yang ditampilkan", 5, 50, 10)

    tab1, tab2 = st.tabs(["Komentar Positive", "Komentar Negative"])

    with tab1:
        pos_df = filtered_df[filtered_df[pred_col].astype(str).str.lower() == "positive"].head(jumlah)
        if len(pos_df) == 0:
            st.info("Tidak ada komentar positive pada filter ini.")
        for _, row in pos_df.iterrows():
            show_comment_card(row, selected_model)
            st.write("")

    with tab2:
        neg_df = filtered_df[filtered_df[pred_col].astype(str).str.lower() == "negative"].head(jumlah)
        if len(neg_df) == 0:
            st.info("Tidak ada komentar negative pada filter ini.")
        for _, row in neg_df.iterrows():
            show_comment_card(row, selected_model)
            st.write("")

# =========================
# MENU: EVALUASI MODEL
# =========================
elif menu == "Evaluasi Model":
    st.subheader(f"Evaluasi Model {selected_model}")

    if "label_aktual" not in filtered_df.columns:
        st.warning("Evaluasi membutuhkan kolom label aktual, misalnya `actual`, `label_aktual`, atau `sentimen`.")
        st.stop()

    if len(filtered_df) == 0:
        st.info("Tidak ada data sesuai filter.")
        st.stop()

    acc = accuracy_score(filtered_df["label_aktual"], filtered_df[pred_col])
    st.metric("Akurasi", f"{acc * 100:.2f}%")

    st.write("### Classification Report")
    report_df = make_report(filtered_df["label_aktual"], filtered_df[pred_col])
    st.dataframe(report_df, use_container_width=True)

    st.write("### Confusion Matrix")
    labels = sorted(list(set(filtered_df["label_aktual"].astype(str)) | set(filtered_df[pred_col].astype(str))))
    cm = confusion_matrix(filtered_df["label_aktual"], filtered_df[pred_col], labels=labels)
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
    fig_cm = px.imshow(
        cm_df,
        text_auto=True,
        labels=dict(x="Prediksi", y="Aktual", color="Jumlah"),
        title=f"Confusion Matrix - {selected_model}"
    )
    st.plotly_chart(fig_cm, use_container_width=True)


