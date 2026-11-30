"""Dashboard prediksi churn pelanggan (Telco) - Decision Tree vs SVM.

Jalankan dari folder proyek:  streamlit run app/app.py
Model dilatih otomatis di komputer ini saat pertama kali dijalankan (sekitar 20-60 detik),
sehingga tidak ada masalah beda versi library dengan Google Colab.
"""
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# ----------------------------------------------------------------------------
# Konfigurasi (harus sama dengan notebook Perbandingan_DT_vs_SVM)
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
CSV_NAME = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
RANDOM_STATE = 42
TEST_SIZE = 0.2
NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
MODEL_NAMES = ["DecisionTree", "SVM"]
MODEL_LABEL = {"DecisionTree": "Decision Tree", "SVM": "SVM (RBF)"}

# Hyperparameter hasil tuning di notebook (ganti kalau hasil tuning kelompokmu berbeda)
TUNED = {
    "DecisionTree": dict(criterion="gini", max_depth=12, min_samples_leaf=54,
                         min_samples_split=33, ccp_alpha=0.0001),
    "SVM": dict(kernel="rbf", C=0.40897, gamma=0.00375),
}
# Threshold hasil notebook (OOF data train). Bisa ditimpa oleh models/config.json jika ada.
DEFAULT_THR = {"DecisionTree": {"cost": 0.25, "f1": 0.35},
               "SVM": {"cost": 0.19, "f1": 0.28}}

st.set_page_config(page_title="Prediksi Churn Pelanggan", page_icon="📉", layout="wide")


# ----------------------------------------------------------------------------
# Data dan model
# ----------------------------------------------------------------------------
def find_csv():
    for p in [ROOT / "data" / "raw" / CSV_NAME, ROOT / CSV_NAME, Path(__file__).parent / CSV_NAME]:
        if p.exists():
            return p
    return None


@st.cache_data(show_spinner=False)
def load_data():
    path = find_csv()
    if path is None:
        return None
    df = pd.read_csv(path).drop(columns=["customerID"])
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df["Churn"] = (df["Churn"] == "Yes").astype(int)
    return df


def make_pipeline(name, cat_cols):
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False), cat_cols),
    ])
    if name == "DecisionTree":
        clf = DecisionTreeClassifier(random_state=RANDOM_STATE, **TUNED[name])
    else:
        clf = SVC(probability=True, cache_size=500, random_state=RANDOM_STATE, **TUNED[name])
    return Pipeline([("prep", prep), ("clf", clf)])


@st.cache_resource(show_spinner=False)
def get_models():
    df = load_data()
    X, y = df.drop(columns="Churn"), df["Churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    cat_cols = [c for c in X.columns if c not in NUM_COLS]

    cache_dir = ROOT / "models_local"
    cache_dir.mkdir(exist_ok=True)
    meta_file = cache_dir / "meta.json"
    version_ok = meta_file.exists() and json.loads(meta_file.read_text()).get("sklearn") == sklearn.__version__

    models = {}
    for n in MODEL_NAMES:
        f = cache_dir / f"{n}.joblib"
        model = None
        if version_ok and f.exists():
            try:
                model = joblib.load(f)
            except Exception:
                model = None
        if model is None:
            model = make_pipeline(n, cat_cols).fit(X_train, y_train)
            joblib.dump(model, f)
        models[n] = model
    meta_file.write_text(json.dumps({"sklearn": sklearn.__version__}))

    thr = {n: dict(v) for n, v in DEFAULT_THR.items()}
    cfg = ROOT / "models" / "config.json"
    if cfg.exists():
        try:
            c = json.loads(cfg.read_text())
            for n in MODEL_NAMES:
                thr[n]["cost"] = c["models"][n]["threshold_cost"]
                thr[n]["f1"] = c["models"][n]["threshold_f1"]
        except Exception:
            pass
    return {"models": models, "thr": thr, "X_train": X_train, "X_test": X_test,
            "y_train": y_train, "y_test": y_test, "cat_cols": cat_cols, "columns": list(X.columns)}


# ----------------------------------------------------------------------------
# Fungsi bantu
# ----------------------------------------------------------------------------
def net_benefit(y_true, proba, thr, r, c_offer, c_loss):
    y_true = np.asarray(y_true)
    pred = proba >= thr
    tp = np.sum(pred & (y_true == 1))
    fp = np.sum(pred & (y_true == 0))
    return tp * (r * c_loss - c_offer) - fp * c_offer


def yesno(v):
    return {"Yes": "Ya", "No": "Tidak"}.get(v, v)


def tree_path(model, row, cat_cols):
    """Jalur keputusan Decision Tree untuk satu pelanggan, dalam bahasa yang bisa dibaca."""
    prep, clf = model.named_steps["prep"], model.named_steps["clf"]
    Xt = prep.transform(row)
    names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
    scaler = prep.named_transformers_["num"]
    tr = clf.tree_
    nodes = clf.decision_path(Xt).indices
    steps = []
    for node in nodes:
        if tr.children_left[node] == tr.children_right[node]:
            break
        f, t = tr.feature[node], tr.threshold[node]
        went_left = Xt[0, f] <= t
        name = names[f]
        if name in NUM_COLS:
            i = NUM_COLS.index(name)
            raw_thr = t * scaler.scale_[i] + scaler.mean_[i]
            steps.append(f"{name} {'≤' if went_left else '>'} {raw_thr:.1f}  (nilai pelanggan: {row.iloc[0][name]:.1f})")
        else:
            col = next((c for c in sorted(cat_cols, key=len, reverse=True) if name.startswith(c + "_")), name)
            cat = name[len(col) + 1:]
            steps.append(f"{col} {'≠' if went_left else '='} {cat}")
    return steps


# ----------------------------------------------------------------------------
# Muat data dan model
# ----------------------------------------------------------------------------
st.title("📉 Prediksi Churn Pelanggan Telekomunikasi")
st.caption("Proyek Akhir Data Mining | Perbandingan Decision Tree vs SVM | Dataset: Telco Customer Churn (IBM, via Kaggle)")

if load_data() is None:
    st.error(f"File **{CSV_NAME}** tidak ditemukan. Taruh di folder `data/raw/` lalu muat ulang halaman.")
    st.stop()

with st.spinner("Menyiapkan model (pertama kali sekitar 20-60 detik, setelah itu instan)..."):
    S = get_models()
models, thr_cfg = S["models"], S["thr"]
cat_cols, columns = S["cat_cols"], S["columns"]
df_all = load_data()
DEFAULT_C_LOSS = float(12 * df_all["MonthlyCharges"].mean())

# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Pengaturan")
    mode = st.radio("Model yang ditampilkan", ["Keduanya (bandingkan)", "Decision Tree", "SVM (RBF)"])
    shown = MODEL_NAMES if mode.startswith("Keduanya") else (["DecisionTree"] if mode == "Decision Tree" else ["SVM"])

    thr_mode = st.radio("Threshold keputusan",
                        ["Biaya-optimal (disarankan)", "F1-optimal", "Default 0,5", "Kustom"])
    custom_thr = st.slider("Threshold kustom", 0.05, 0.95, 0.30, 0.01) if thr_mode == "Kustom" else None

    def threshold_for(n):
        if thr_mode.startswith("Biaya"):
            return float(thr_cfg[n]["cost"])
        if thr_mode == "F1-optimal":
            return float(thr_cfg[n]["f1"])
        if thr_mode.startswith("Default"):
            return 0.5
        return float(custom_thr)

    st.markdown("---")
    st.caption("**Threshold** adalah batas probabilitas: pelanggan dengan probabilitas churn di atas batas ini "
               "dianggap berisiko dan layak ditawari program retensi. Threshold biaya-optimal dihitung di notebook "
               "dari data latih berdasarkan asumsi biaya (lihat tab *Analisis biaya*).")

tab_pred, tab_cmp, tab_cost, tab_about = st.tabs(
    ["🔮 Prediksi", "📊 Perbandingan model", "💰 Analisis biaya", "ℹ️ Tentang"])

# ----------------------------------------------------------------------------
# Tab 1: Prediksi
# ----------------------------------------------------------------------------
with tab_pred:
    st.subheader("Masukkan profil pelanggan")
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("**Profil pelanggan**")
        gender = st.selectbox("Gender", ["Female", "Male"], index=1)
        senior = st.selectbox("Lansia (≥ 65 tahun)?", [0, 1], format_func=lambda v: "Ya" if v else "Tidak")
        partner = st.selectbox("Punya pasangan?", ["Yes", "No"], index=1, format_func=yesno)
        dependents = st.selectbox("Punya tanggungan?", ["Yes", "No"], index=1, format_func=yesno)
        tenure = st.slider("Lama berlangganan (bulan)", 0, 72, 5)

    with c2:
        st.markdown("**Layanan**")
        phone = st.selectbox("Layanan telepon", ["Yes", "No"], format_func=yesno)
        if phone == "No":
            multiple = "No phone service"
            st.caption("Multiple lines otomatis: *No phone service*")
        else:
            multiple = st.selectbox("Multiple lines", ["No", "Yes"], format_func=yesno)
        internet = st.selectbox("Layanan internet", ["DSL", "Fiber optic", "No"], index=1,
                                format_func=lambda v: "Tidak ada" if v == "No" else v)
        addons = {}
        add_labels = {"OnlineSecurity": "Online security", "OnlineBackup": "Online backup",
                      "DeviceProtection": "Device protection", "TechSupport": "Tech support",
                      "StreamingTV": "Streaming TV", "StreamingMovies": "Streaming movies"}
        if internet == "No":
            for k in add_labels:
                addons[k] = "No internet service"
            st.caption("Layanan tambahan internet otomatis: *No internet service*")
        else:
            for k, lab in add_labels.items():
                addons[k] = st.selectbox(lab, ["Yes", "No"], index=1, format_func=yesno)

    with c3:
        st.markdown("**Kontrak dan tagihan**")
        contract = st.selectbox("Kontrak", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Tagihan tanpa kertas", ["Yes", "No"], format_func=yesno)
        payment = st.selectbox("Metode pembayaran", [
            "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
        monthly = st.number_input("Tagihan bulanan (MonthlyCharges)", 15.0, 130.0, 85.0, 0.5)
        st.caption("Isi sesuai paket. Rentang umum di data: tanpa internet 18-27, DSL 23-95 (median 56), "
                   "Fiber optic 68-119 (median 92). Nilai yang tidak wajar untuk paketnya bisa membuat prediksi menyesatkan.")
        auto_total = st.checkbox("Hitung TotalCharges otomatis (lama berlangganan x tagihan bulanan)", value=True)
        total = tenure * monthly if auto_total else st.number_input("TotalCharges", 0.0, 10000.0, 400.0, 10.0)

    values = {"gender": gender, "SeniorCitizen": int(senior), "Partner": partner, "Dependents": dependents,
              "tenure": tenure, "PhoneService": phone, "MultipleLines": multiple, "InternetService": internet,
              **addons, "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": payment,
              "MonthlyCharges": float(monthly), "TotalCharges": float(total)}
    row = pd.DataFrame([values])[columns]

    valid = not (phone == "No" and internet == "No")
    if not valid:
        st.markdown("---")
        st.warning("Kombinasi ini tidak valid: pelanggan harus punya minimal satu layanan (telepon atau internet). "
                   "Kombinasi tanpa keduanya tidak ada di data pelatihan, sehingga prediksinya tidak bermakna. "
                   "Ubah salah satu layanan.")
    else:
        st.markdown("---")
        st.subheader("Hasil prediksi")
        cols = st.columns(len(shown))
        probs = {}
        for col, n in zip(cols, shown):
            p = float(models[n].predict_proba(row)[0, 1])
            probs[n] = p
            t = threshold_for(n)
            with col:
                st.markdown(f"#### {MODEL_LABEL[n]}")
                st.metric("Probabilitas churn", f"{p:.1%}", help=f"Threshold yang dipakai: {t:.2f}")
                st.progress(min(max(p, 0.0), 1.0))
                if p >= t:
                    st.error(f"⚠️ **BERISIKO CHURN** (probabilitas ≥ threshold {t:.2f}). Layak ditawari program retensi.")
                else:
                    st.success(f"✅ **Relatif aman** (probabilitas < threshold {t:.2f}).")

        if len(shown) == 2:
            a, b = probs["DecisionTree"], probs["SVM"]
            flag_a, flag_b = a >= threshold_for("DecisionTree"), b >= threshold_for("SVM")
            if flag_a == flag_b:
                st.info("Kedua model **sepakat** pada keputusan untuk pelanggan ini.")
            else:
                st.warning("Kedua model **berbeda keputusan**. Ini kasus abu-abu, pertimbangkan tinjauan manual.")

        with st.expander("🔎 Mengapa? Jalur keputusan Decision Tree", expanded=False):
            steps = tree_path(models["DecisionTree"], row, cat_cols)
            st.write("Decision Tree memutuskan lewat serangkaian aturan berikut (dari akar ke daun):")
            for i, s_ in enumerate(steps, 1):
                st.markdown(f"{i}. {s_}")
            st.caption("Catatan: SVM adalah model kotak hitam sehingga tidak punya aturan yang bisa dibaca. "
                       "Penjelasan ini hanya berlaku untuk Decision Tree, dan menunjukkan asosiasi, bukan sebab-akibat.")

        with st.expander("🧪 Simulasi: bagaimana jika jenis kontraknya berbeda?", expanded=True):
            sim = {}
            for n in shown:
                sim[MODEL_LABEL[n]] = []
                for ct in ["Month-to-month", "One year", "Two year"]:
                    r2 = row.copy()
                    r2["Contract"] = ct
                    sim[MODEL_LABEL[n]].append(float(models[n].predict_proba(r2)[0, 1]))
            sim_df = pd.DataFrame(sim, index=["Month-to-month", "One year", "Two year"])
            st.dataframe(sim_df.style.format("{:.1%}"))
            st.caption("Semua fitur lain dibiarkan sama. Ini simulasi model (asosiasi dari data), bukan jaminan "
                       "bahwa mengubah kontrak akan menurunkan churn pelanggan yang sebenarnya.")

# ----------------------------------------------------------------------------
# Tab 2: Perbandingan model
# ----------------------------------------------------------------------------
with tab_cmp:
    st.subheader("Performa pada data uji (20% data, tidak dipakai saat pelatihan atau tuning)")
    Xte, yte = S["X_test"], S["y_test"]
    rows = []
    P = {n: models[n].predict_proba(Xte)[:, 1] for n in MODEL_NAMES}
    for n in MODEL_NAMES:
        t = threshold_for(n)
        pred = P[n] >= t
        rows.append({"Model": MODEL_LABEL[n], "Threshold": round(t, 2),
                     "ROC-AUC": roc_auc_score(yte, P[n]), "PR-AUC": average_precision_score(yte, P[n]),
                     "Precision": precision_score(yte, pred, zero_division=0),
                     "Recall": recall_score(yte, pred), "F1": f1_score(yte, pred),
                     "Pelanggan ditawari": int(pred.sum())})
    st.dataframe(pd.DataFrame(rows).set_index("Model").style.format(
        {"ROC-AUC": "{:.3f}", "PR-AUC": "{:.3f}", "Precision": "{:.3f}", "Recall": "{:.3f}", "F1": "{:.3f}"}))
    st.caption(f"Jumlah data uji: {len(yte):,} pelanggan, proporsi churn {yte.mean():.1%}. "
               "ROC-AUC dan PR-AUC tidak bergantung threshold, sedangkan Precision/Recall/F1 mengikuti threshold di sidebar.")

    st.markdown("#### Ringkasan dari notebook (validasi silang 5x5 pada data latih)")
    st.markdown(
        "- PR-AUC rata-rata: Decision Tree **0,626**, SVM **0,652**. Uji corrected resampled t-test: selisih 0,026, "
        "p = 0,008 (signifikan).\n"
        "- ROC-AUC rata-rata: Decision Tree 0,832, SVM 0,838. Selisih **tidak signifikan** (p = 0,19).\n"
        "- Pada data uji kedua model hampir identik, jadi perbedaan praktisnya kecil.\n"
        "- Menyesuaikan threshold (dari 0,5 ke biaya-optimal) menaikkan keuntungan retensi simulasi sekitar 33-40%."
    )
    st.caption("Angka di atas dikutip dari notebook Perbandingan_DT_vs_SVM. Jalankan ulang notebook dan perbarui "
               "teks ini bila hasil kelompokmu berbeda.")

    st.markdown("#### Kurva ROC dan Precision-Recall (data uji)")
    from sklearn.metrics import precision_recall_curve, roc_curve
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for n, colr in zip(MODEL_NAMES, ["#E45756", "#4C78A8"]):
        fpr, tpr, _ = roc_curve(yte, P[n]); ax[0].plot(fpr, tpr, label=MODEL_LABEL[n], color=colr)
        pr, rc, _ = precision_recall_curve(yte, P[n]); ax[1].plot(rc, pr, label=MODEL_LABEL[n], color=colr)
    ax[0].plot([0, 1], [0, 1], "k:", lw=1); ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate")
    ax[0].set_title("ROC"); ax[0].legend()
    ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision"); ax[1].set_title("Precision-Recall"); ax[1].legend()
    plt.tight_layout(); st.pyplot(fig)

# ----------------------------------------------------------------------------
# Tab 3: Analisis biaya
# ----------------------------------------------------------------------------
with tab_cost:
    st.subheader("Simulasi keuntungan program retensi")
    st.markdown(
        "Pelanggan yang diprediksi churn ditawari program retensi. **Keuntungan bersih** = "
        "TP x (R x C_LOSS − C_OFFER) − FP x C_OFFER, dengan TP = churner yang ditawari dan FP = bukan churner yang ditawari.")
    k1, k2, k3 = st.columns(3)
    c_loss = k1.slider("Nilai pelanggan C_LOSS", 200, 2000, int(round(DEFAULT_C_LOSS)), 10,
                       help="Asumsi awal: 12 bulan x rata-rata tagihan bulanan")
    c_offer = k2.slider("Biaya penawaran C_OFFER", 10, 300, 50, 5)
    r_succ = k3.slider("Peluang berhasil R", 0.05, 0.90, 0.30, 0.05)
    p_star = c_offer / (r_succ * c_loss)
    st.info(f"Threshold impas teoretis p* = C_OFFER / (R x C_LOSS) = **{p_star:.2f}**. "
            "Menawari pelanggan dengan probabilitas di bawah p* secara rata-rata merugi.")

    grid = np.linspace(0.01, 0.99, 99)
    fig, ax = plt.subplots(figsize=(9, 4))
    summ = []
    for n, colr in zip(MODEL_NAMES, ["#E45756", "#4C78A8"]):
        curve = [net_benefit(yte, P[n], t, r_succ, c_offer, c_loss) for t in grid]
        ax.plot(grid, curve, label=MODEL_LABEL[n], color=colr)
        i = int(np.argmax(curve))
        ax.scatter([grid[i]], [curve[i]], color=colr, zorder=5)
        summ.append({"Model": MODEL_LABEL[n], "Threshold optimal (data uji)": round(float(grid[i]), 2),
                     "Keuntungan maks.": curve[i],
                     "Keuntungan @ threshold sidebar": net_benefit(yte, P[n], threshold_for(n), r_succ, c_offer, c_loss),
                     "Keuntungan @ 0,5": net_benefit(yte, P[n], 0.5, r_succ, c_offer, c_loss)})
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel("Threshold"); ax.set_ylabel("Keuntungan bersih (data uji)")
    ax.set_title("Keuntungan vs threshold (titik = maksimum)"); ax.legend()
    st.pyplot(fig)
    st.dataframe(pd.DataFrame(summ).set_index("Model").style.format(
        {"Keuntungan maks.": "{:,.0f}", "Keuntungan @ threshold sidebar": "{:,.0f}", "Keuntungan @ 0,5": "{:,.0f}"}))
    st.warning("Angka biaya adalah **asumsi simulasi**, bukan data perusahaan. Kurva ini dihitung pada data uji hanya "
               "untuk ilustrasi. Pada notebook, threshold dipilih dari data latih (out-of-fold) sehingga data uji tetap murni.")

# ----------------------------------------------------------------------------
# Tab 4: Tentang
# ----------------------------------------------------------------------------
with tab_about:
    st.subheader("Tentang proyek")
    st.markdown(
        f"""
**Tujuan:** memprediksi pelanggan yang berisiko berhenti berlangganan (*churn*) agar bisa ditawari program retensi.

**Data:** Telco Customer Churn (IBM sample data, via Kaggle), {len(df_all):,} pelanggan, 19 fitur, proporsi churn {df_all['Churn'].mean():.1%}.

**Metode:**
- Preprocessing: scaling untuk fitur numerik dan one-hot untuk kategorikal, di dalam pipeline.
- Algoritma: Decision Tree dan SVM (kernel RBF), dituning dengan RandomizedSearchCV (metrik PR-AUC).
- Evaluasi: Stratified K-Fold, uji signifikansi (corrected resampled t-test), data uji dikunci.
- Keputusan: threshold dipilih dari probabilitas out-of-fold dan analisis biaya.

**Keterbatasan:**
- Model menangkap **asosiasi**, bukan sebab-akibat.
- Satu dataset publik; belum diuji pada data perusahaan nyata.
- Asumsi biaya adalah simulasi.
- Pelanggan baru (tenure kecil) punya data historis terbatas, sehingga prediksinya lebih tidak pasti.

**Versi library:** scikit-learn {sklearn.__version__}. Model dilatih otomatis di komputer ini.
"""
    )
