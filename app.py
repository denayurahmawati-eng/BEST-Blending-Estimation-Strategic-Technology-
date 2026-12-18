# =========================================================
# APLIKASI WEB OPTIMASI BLENDING BATUBARA
# METODE: LINEAR PROGRAMMING (LP) & NON-LINEAR PROGRAMMING (NLP)
# =========================================================

import io
import streamlit as st
import numpy as np
import pandas as pd
import pulp
from scipy.optimize import minimize
import plotly.express as px

# =========================================================
# KONFIGURASI HALAMAN
# =========================================================
st.set_page_config(
    page_title="BEST - Coal Blending Optimization",
    layout="wide",
    page_icon="⚡",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #050816 0%, #0b1120 45%, #111827 100%);
    color: white;
}
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

.hero-title {
    font-size: 60px;
    font-weight: 800;
    background: linear-gradient(90deg, #ffffff, #60a5fa, #38bdf8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1.1;
    margin-bottom: 15px;
}
.hero-subtitle {
    color: #94a3b8;
    font-size: 18px;
    margin-bottom: 40px;
}
.metric-card {
    background: rgba(255,255,255,0.05);
    border-radius: 22px;
    padding: 25px;
    text-align: center;
    backdrop-filter: blur(14px);
    border: 1px solid rgba(255,255,255,0.08);
    transition: 0.3s;
}
.metric-card:hover {
    transform: translateY(-6px);
    box-shadow: 0 0 25px rgba(56,189,248,0.25);
}
.metric-value {
    font-size: 34px;
    font-weight: 700;
    color: #38bdf8;
}
.metric-label {
    color: #94a3b8;
    font-size: 14px;
}
.stButton > button {
    background: linear-gradient(90deg, #2563eb, #38bdf8);
    color: white;
    border: none;
    border-radius: 14px;
    height: 3.3em;
    width: 100%;
    font-size: 18px;
    font-weight: 700;
}
.stButton > button:hover {
    box-shadow: 0 0 20px rgba(56,189,248,0.4);
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero-title">
BEST<br>
Blending Estimation Strategic Technology
</div>
<div class="hero-subtitle">
Advanced Coal Blending Optimization System using
Linear Programming (LP) and Non-Linear Programming (NLP)
</div>
""", unsafe_allow_html=True)

# =========================================================
# 1. INPUT DATA
# =========================================================
st.subheader("📋 Data Kualitas Batubara")

default_data = pd.DataFrame({
    "Jenis": ["A", "B", "C", "D"],
    "Kalori (ar)": [4528.0, 4449.0, 5010.0, 5026.0],
    "TM (%)": [27.87, 28.96, 27.75, 27.78],
    "Ash (%)": [5.15, 5.66, 4.83, 4.14],
    "TS (%)": [0.62, 0.55, 0.64, 0.65],
    "Stok (ton)": [255100.0, 305900.0, 194850.0, 200950.0]
})

df = st.data_editor(
    default_data,
    num_rows="dynamic",
    use_container_width=True,
    column_config={
        "Jenis": st.column_config.TextColumn("Jenis", required=True),
        "Kalori (ar)": st.column_config.NumberColumn("Kalori (ar)", min_value=0.0, format="%.0f", required=True),
        "TM (%)": st.column_config.NumberColumn("TM (%)", min_value=0.0, max_value=100.0, format="%.2f", required=True),
        "Ash (%)": st.column_config.NumberColumn("Ash (%)", min_value=0.0, max_value=100.0, format="%.2f", required=True),
        "TS (%)": st.column_config.NumberColumn("TS (%)", min_value=0.0, max_value=10.0, format="%.2f", required=True),
        "Stok (ton)": st.column_config.NumberColumn("Stok (ton)", min_value=0.0, format="%.0f", required=True),
    }
)

# Kartu Metrik Ringkas
m1, m2, m3, m4 = st.columns(4)
with m1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{len(df)}</div>
        <div class="metric-label">Coal Sources</div>
    </div>
    """, unsafe_allow_html=True)
with m2:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-value">Accurate</div>
        <div class="metric-label">Target Tonnage</div>
    </div>
    """, unsafe_allow_html=True)
with m3:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-value">Client</div>
        <div class="metric-label">Target CV</div>
    </div>
    """, unsafe_allow_html=True)
with m4:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-value">Easy</div>
        <div class="metric-label">Optimization Engine</div>
    </div>
    """, unsafe_allow_html=True)

# Validasi awal tabel
if len(df) == 0:
    st.warning("⚠️ Tambahkan minimal 1 sumber batubara.")
    st.stop()

if df.isnull().values.any() or (df["Jenis"].astype(str).str.strip() == "").any():
    st.warning("⚠️ Data belum lengkap. Pastikan tidak ada sel yang kosong.")
    st.stop()

# =========================================================
# 2. TARGET BLENDING
# =========================================================
st.subheader("🎯 Target Spesifikasi")

col1, col2, col3 = st.columns(3)

with col1:
    Target_CV_min = float(st.number_input("Target Kalori Minimum", 3500, 9000, 4800))
    Total_ton = float(st.number_input("Total Tonase (ton)", 10000, 500000, 55000))

with col2:
    Target_TM_max = float(st.number_input("TM Maksimum (%)", 20.0, 40.0, 28.0))
    Target_Ash_max = float(st.number_input("Ash Maksimum (%)", 2.0, 15.0, 8.0))

with col3:
    Target_TS_max = float(st.number_input("TS Maksimum (%)", 0.2, 2.0, 0.8))
    min_fraction = float(st.slider("Fraksi Minimum LP (%)", 0, 100, 10)) / 100.0

# =========================================================
# FUNGSI BANTU TAMPILAN & EXPORT
# =========================================================
def build_result_tables(x, names, CV, TM, Ash, TS, total_ton, method_label):
    res_df = pd.DataFrame({
        "Metode": method_label,
        "Jenis": names,
        "Tonase (ton)": np.round(x, 2),
        "Persentase (%)": np.round(x / total_ton * 100, 2)
    })

    cv_val = float(np.sum(CV * x) / total_ton)
    tm_val = float(np.sum(TM * x) / total_ton)
    ash_val = float(np.sum(Ash * x) / total_ton)
    ts_val = float(np.sum(TS * x) / total_ton)

    quality_df = pd.DataFrame({
        "Metode": method_label,
        "Parameter": ["Kalori (ar)", "TM (%)", "Ash (%)", "TS (%)"],
        "Nilai": [round(cv_val, 2), round(tm_val, 2), round(ash_val, 2), round(ts_val, 2)]
    })
    return res_df, quality_df, cv_val, tm_val, ash_val, ts_val

def render_results(title, method_label, x, names, CV, TM, Ash, TS, total_ton):
    st.markdown(f"### {title}")

    res_df, quality_df, cv_val, tm_val, ash_val, ts_val = build_result_tables(
        x, names, CV, TM, Ash, TS, total_ton, method_label
    )

    st.dataframe(res_df[["Jenis", "Tonase (ton)", "Persentase (%)"]], use_container_width=True, hide_index=True)

    st.write(f"**Kualitas Campuran {method_label}**")
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Kalori (ar)", f"{cv_val:,.2f}")
    q2.metric("TM (%)", f"{tm_val:.2f}")
    q3.metric("Ash (%)", f"{ash_val:.2f}")
    q4.metric("TS (%)", f"{ts_val:.2f}")

    # Pie Chart
    fig_pie = px.pie(
        values=x,
        names=names,
        title=f"Komposisi Blending {method_label}",
        hole=0.45
    )
    fig_pie.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="white"
    )
    st.plotly_chart(fig_pie, use_container_width=True)

    # Bar Chart
    fig_bar = px.bar(
        quality_df,
        x="Parameter",
        y="Nilai",
        title=f"Kualitas Hasil Blending {method_label}"
    )
    fig_bar.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="white"
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    return res_df, quality_df

def create_excel_bytes(sheets_dict):
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for sheet_name, sheet_df in sheets_dict.items():
            sheet_df.to_excel(writer, index=False, sheet_name=sheet_name)
    buffer.seek(0)
    return buffer.getvalue()

# =========================================================
# 3. PROSES OPTIMASI
# =========================================================
if st.button("🚀 Jalankan Optimasi"):

    CV = df["Kalori (ar)"].astype(float).values
    TM = df["TM (%)"].astype(float).values
    Ash = df["Ash (%)"].astype(float).values
    TS = df["TS (%)"].astype(float).values
    Stock = df["Stok (ton)"].astype(float).values
    names = df["Jenis"].astype(str).values
    n = len(df)

    if float(np.sum(Stock)) < Total_ton:
        st.error(
            f"❌ Total stok tersedia ({np.sum(Stock):,.0f} ton) kurang dari "
            f"target tonase ({Total_ton:,.0f} ton)."
        )
        st.stop()

    min_ton_each = min_fraction * Total_ton
    lp_feasible_check = True
    lp_warning_msg = ""

    if min_fraction * n > 1.0:
        lp_feasible_check = False
        lp_warning_msg = (
            f"Fraksi minimum LP ({min_fraction*100:.0f}%) × {n} sumber "
            f"= {min_fraction*n*100:.0f}% (melebihi 100%). Turunkan Fraksi Minimum LP."
        )
    elif np.any(Stock < min_ton_each):
        lp_feasible_check = False
        lp_warning_msg = (
            f"Ada sumber batubara dengan stok di bawah batas minimum LP "
            f"({min_ton_each:,.0f} ton). Turunkan Fraksi Minimum LP atau tambah stok."
        )

    # =====================================================
    # A. NON-LINEAR PROGRAMMING (NLP)
    # =====================================================
    def objective_nlp(x):
        total_cv = np.sum(CV * x) / np.sum(x)
        penalty = 0.10 * np.sum((x - np.mean(x)) ** 2)
        return -(total_cv - penalty)

    constraints_nlp = [
        {"type": "eq", "fun": lambda x: np.sum(x) - Total_ton},
        {"type": "ineq", "fun": lambda x: Target_TM_max - np.sum(TM * x) / np.sum(x)},
        {"type": "ineq", "fun": lambda x: Target_Ash_max - np.sum(Ash * x) / np.sum(x)},
        {"type": "ineq", "fun": lambda x: Target_TS_max - np.sum(TS * x) / np.sum(x)},
        {"type": "ineq", "fun": lambda x: np.sum(CV * x) / np.sum(x) - Target_CV_min},
    ]

    bounds_nlp = [(0.0, float(Stock[i])) for i in range(n)]
    x0 = np.array([Total_ton / n] * n, dtype=float)

    result_nlp = minimize(
        objective_nlp,
        x0,
        bounds=bounds_nlp,
        constraints=constraints_nlp,
        method="SLSQP"
    )

    # =====================================================
    # B. LINEAR PROGRAMMING (LP)
    # =====================================================
    lp_solved = False
    if lp_feasible_check:
        model_lp = pulp.LpProblem("Blending_Batubara_LP", pulp.LpMaximize)
        x_lp = [pulp.LpVariable(f"x_{i}") for i in range(n)]

        for i in range(n):
            model_lp += x_lp[i] >= float(min_ton_each)
            model_lp += x_lp[i] <= float(Stock[i])

        model_lp += pulp.lpSum(x_lp[i] * float(CV[i]) for i in range(n))
        model_lp += pulp.lpSum(x_lp) == Total_ton
        model_lp += pulp.lpSum(x_lp[i] * float(TM[i]) for i in range(n)) <= Target_TM_max * Total_ton
        model_lp += pulp.lpSum(x_lp[i] * float(Ash[i]) for i in range(n)) <= Target_Ash_max * Total_ton
        model_lp += pulp.lpSum(x_lp[i] * float(TS[i]) for i in range(n)) <= Target_TS_max * Total_ton
        model_lp += pulp.lpSum(x_lp[i] * float(CV[i]) for i in range(n)) >= Target_CV_min * Total_ton

        model_lp.solve(pulp.PULP_CBC_CMD(msg=0))
        lp_solved = pulp.LpStatus[model_lp.status] == "Optimal"

    # =====================================================
    # 4. OUTPUT
    # =====================================================
    st.subheader("📊 Hasil Optimasi")
    colA, colB = st.columns(2)

    all_comp = []
    all_qual = []
    excel_sheets = {"Input Data": df}

    with colA:
        if result_nlp.success:
            res_nlp, qual_nlp = render_results(
                "🔵 NLP (Non-Linear Programming)", "NLP", result_nlp.x, names, CV, TM, Ash, TS, Total_ton
            )
            all_comp.append(res_nlp)
            all_qual.append(qual_nlp)
            excel_sheets["Komposisi NLP"] = res_nlp
            excel_sheets["Kualitas NLP"] = qual_nlp
        else:
            st.markdown("### 🔵 NLP (Non-Linear Programming)")
            st.error("NLP tidak menemukan solusi. Coba longgarkan target spesifikasi atau tambah stok.")

    with colB:
        if not lp_feasible_check:
            st.markdown("### 🟢 LP (Linear Programming)")
            st.warning(f"⚠️ {lp_warning_msg}")
        elif lp_solved:
            x_sol = np.array([float(v.value()) for v in x_lp])
            res_lp, qual_lp = render_results(
                "🟢 LP (Linear Programming)", "LP", x_sol, names, CV, TM, Ash, TS, Total_ton
            )
            all_comp.append(res_lp)
            all_qual.append(qual_lp)
            excel_sheets["Komposisi LP"] = res_lp
            excel_sheets["Kualitas LP"] = qual_lp
        else:
            st.markdown("### 🟢 LP (Linear Programming)")
            st.error("LP tidak menemukan solusi. Coba longgarkan target spesifikasi atau turunkan Fraksi Minimum LP.")

    # =====================================================
    # 5. DOWNLOAD HASIL OPTIMASI
    # =====================================================
    if all_comp:
        st.subheader("📥 Download Hasil Optimasi")
        combined_comp = pd.concat(all_comp, ignore_index=True)
        combined_qual = pd.concat(all_qual, ignore_index=True)

        excel_sheets["Ringkasan Komposisi"] = combined_comp
        excel_sheets["Ringkasan Kualitas"] = combined_qual

        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                label="📄 Download Hasil (CSV)",
                data=combined_comp.to_csv(index=False).encode("utf-8"),
                file_name="hasil_optimasi_blending.csv",
                mime="text/csv",
                use_container_width=True
            )
        with dl2:
            st.download_button(
                label="📊 Download Hasil (Excel .xlsx)",
                data=create_excel_bytes(excel_sheets),
                file_name="hasil_optimasi_blending.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True
            )
