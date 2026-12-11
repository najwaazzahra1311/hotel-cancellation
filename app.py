import numpy as np
import pandas as pd
import joblib
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="Early Warning Pembatalan Hotel", layout="wide")


# ===================== MUAT MODEL DAN DATA =====================
@st.cache_resource
def muat_artefak():
    return joblib.load("artefak_model.joblib")


@st.cache_data
def muat_data():
    return pd.read_csv("data_dashboard.csv", parse_dates=["tgl_kedatangan"])


A = muat_artefak()
DF = muat_data()
RF = A["rf_final"]
KAL = A["kal_final"]
KM = A["km_final"]
SCALER = A["scaler_seg"]
COLS_B = A["cols_B"]
FITUR_NUM = A["fitur_num"]
NAMA_SEGMEN = A["nama_segmen"]
PB = A["param_biaya"]
KAT_SEG = [str(x) for x in A["kategori"]["market_segment_type"]]
KAT_MEAL = [str(x) for x in A["kategori"]["type_of_meal_plan"] if str(x) != "Other"]
URUT_SEG = ["S1 Kritis", "S2 Bernilai Tinggi", "S3 Bernilai Rendah", "S4 Aman"]
AKSI = {
    "S1 Kritis": "Konfirmasi ulang bertahap sebelum kedatangan; tawarkan deposit atau tarif non-refundable; pertimbangkan buffer overbooking.",
    "S2 Bernilai Tinggi": "Kontak personal dan pemenuhan permintaan khusus; pantau bila risikonya naik.",
    "S3 Bernilai Rendah": "Pengingat otomatis berbiaya rendah (email atau pesan singkat).",
    "S4 Aman": "Tidak perlu tindakan khusus.",
}
WAJIB = ["no_of_weekend_nights", "no_of_week_nights", "type_of_meal_plan",
         "required_car_parking_space", "lead_time", "arrival_year", "arrival_month",
         "arrival_date", "market_segment_type", "repeated_guest",
         "avg_price_per_room", "no_of_special_requests"]


# ===================== FUNGSI =====================
def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def buat_fitur(df_in):
    kat = ["market_segment_type", "type_of_meal_plan", "arrival_dayofweek"]
    d = pd.get_dummies(df_in[FITUR_NUM + kat].copy(), columns=kat, dtype=int)
    return d.reindex(columns=COLS_B, fill_value=0)


def prediksi_proba(df_in):
    p_raw = RF.predict_proba(buat_fitur(df_in))[:, 1]
    return KAL.predict_proba(logit(p_raw).reshape(-1, 1))[:, 1]


def tentukan_segmen(p, revenue, lead_time):
    z = SCALER.transform(np.column_stack([p, np.log1p(revenue), np.log1p(lead_time)]))
    return pd.Series(KM.predict(z)).map(NAMA_SEGMEN).values


def biaya_total(y, flag, L, c, s):
    y = np.asarray(y)
    flag = np.asarray(flag).astype(bool)
    return float((flag * c + (y == 1) * flag * (1 - s) * L + (y == 1) * (~flag) * L).sum())


def hemat_pct(y, flag, L, c, s):
    c0 = biaya_total(y, np.zeros(len(y), dtype=bool), L, c, s)
    return 100 * (c0 - biaya_total(y, flag, L, c, s)) / c0 if c0 > 0 else 0.0


def fmt(x):
    return f"{x:,.0f}"


def bar_batal(d, kolom, judul):
    t = d.groupby(kolom, observed=True)["is_canceled"].agg(["mean", "size"]).reset_index()
    t.columns = [kolom, "tingkat_batal", "n"]
    t[kolom] = t[kolom].astype(str)
    fig = px.bar(t, x=kolom, y="tingkat_batal", text=t["n"].map("n={:,}".format), title=judul)
    fig.update_yaxes(tickformat=".0%", title="Tingkat batal")
    fig.add_hline(y=d["is_canceled"].mean(), line_dash="dash", annotation_text="rata-rata")
    return fig


def proses_unggahan(berkas):
    try:
        d = pd.read_csv(berkas, sep=None, engine="python")
    except Exception as e:
        st.error(f"File tidak dapat dibaca: {e}")
        return
    d.columns = [c.strip() for c in d.columns]
    hilang = [c for c in WAJIB if c not in d.columns]
    if hilang:
        st.error("Kolom berikut tidak ditemukan: " + ", ".join(hilang))
        return
    if "Booking_ID" not in d.columns:
        d["Booking_ID"] = np.arange(1, len(d) + 1).astype(str)

    d["total_nights"] = d["no_of_weekend_nights"] + d["no_of_week_nights"]
    tgl = pd.to_datetime(dict(year=d["arrival_year"], month=d["arrival_month"],
                              day=d["arrival_date"]), errors="coerce")
    d["arrival_dayofweek"] = tgl.dt.dayofweek
    d["type_of_meal_plan"] = d["type_of_meal_plan"].replace({"Meal Plan 3": "Other"})
    valid = tgl.notna() & (d["total_nights"] >= 1) & (d["avg_price_per_room"] > 0)
    n_buang = int((~valid).sum())
    d = d[valid].copy()
    if n_buang:
        st.warning(f"{n_buang} baris diabaikan (tanggal tidak valid, total malam = 0, atau harga = 0), "
                   "sesuai aturan pembersihan data latih.")
    if d.empty:
        st.error("Tidak ada baris yang valid.")
        return
    d["arrival_dayofweek"] = d["arrival_dayofweek"].astype(int)

    d["p_batal"] = prediksi_proba(d)
    d["revenue_total"] = d["avg_price_per_room"] * d["total_nights"]
    d["RaR"] = d["p_batal"] * LOSS * d["revenue_total"]
    d["tandai"] = (d["p_batal"] * S * LOSS * d["revenue_total"]) > C
    d["segmen"] = tentukan_segmen(d["p_batal"].values, d["revenue_total"].values,
                                  d["lead_time"].astype(float).values)

    m = st.columns(4)
    m[0].metric("Reservasi dianalisis", f"{len(d):,}")
    m[1].metric("Ditandai untuk intervensi", f"{int(d['tandai'].sum()):,}")
    m[2].metric("Total Revenue-at-Risk", fmt(d["RaR"].sum()))
    m[3].metric("RaR pada reservasi ditandai", fmt(d.loc[d["tandai"], "RaR"].sum()))

    n_top = st.slider("Tampilkan N reservasi dengan RaR tertinggi", 5, 500, 50)
    kolom = ["Booking_ID", "segmen", "p_batal", "revenue_total", "RaR", "tandai",
             "lead_time", "market_segment_type"]
    hasil = d.sort_values("RaR", ascending=False)[kolom].round(3)
    st.dataframe(hasil.head(n_top), hide_index=True)
    st.download_button("Unduh seluruh hasil (CSV)", hasil.to_csv(index=False).encode("utf-8"),
                       "hasil_prediksi.csv", "text/csv")
    st.plotly_chart(px.histogram(d, x="segmen", color="segmen",
                                 category_orders={"segmen": URUT_SEG},
                                 title="Jumlah reservasi menurut segmen"))


# ===================== SIDEBAR =====================
st.sidebar.title("Early Warning System")
halaman = st.sidebar.radio("Halaman", ["Ringkasan", "Prediksi Booking", "Segmentasi RaR",
                                       "Simulator Biaya", "Metodologi dan Keterbatasan"])
st.sidebar.divider()
st.sidebar.subheader("Asumsi biaya")
LOSS = st.sidebar.slider("Bagian pendapatan yang hilang bila batal", 0.5, 1.0,
                         float(PB["LOSS_RATE"]), 0.05)
C = st.sidebar.slider("Biaya intervensi per reservasi (C)", 0, 200, int(PB["C_INT"]), 5)
S = st.sidebar.slider("Peluang intervensi berhasil (S)", 0.1, 0.9, float(PB["S_RETENSI"]), 0.05)
st.sidebar.caption("Parameter ini adalah asumsi, bukan data. Satuan uang mengikuti dataset "
                   "(mata uang tidak dijelaskan). Reservasi ditandai bila P x S x L > C, "
                   "dengan L = pendapatan reservasi x bagian pendapatan yang hilang.")


# ===================== HALAMAN =====================
if halaman == "Ringkasan":
    st.title("Early Warning System Pembatalan Reservasi Hotel")
    st.caption("Cost-sensitive Random Forest dan segmentasi Revenue-at-Risk (K-Means) pada "
               "Hotel Reservations Dataset, kedatangan Juli 2017 sampai Desember 2018.")
    d = DF.copy()
    d["RaR"] = d["p_batal"] * LOSS * d["revenue_total"]
    m = st.columns(5)
    m[0].metric("Jumlah reservasi", f"{len(d):,}")
    m[1].metric("Tingkat batal aktual", f"{d['is_canceled'].mean():.1%}")
    m[2].metric("Total pendapatan reservasi", fmt(d["revenue_total"].sum()))
    m[3].metric("Pendapatan reservasi batal", fmt((d["revenue_total"] * d["is_canceled"]).sum()))
    m[4].metric("Total Revenue-at-Risk", fmt(d["RaR"].sum()))
    st.caption("Revenue-at-Risk = probabilitas batal x pendapatan reservasi x bagian pendapatan "
               "yang hilang. Probabilitas pada halaman ini berasal dari validasi silang, bukan dari "
               "model yang melihat label reservasi itu sendiri.")

    d["lead_grup"] = pd.cut(d["lead_time"], [-1, 7, 30, 90, 180, 500],
                            labels=["0-7", "8-30", "31-90", "91-180", ">180"])
    d["permintaan_khusus"] = d["no_of_special_requests"].clip(upper=3).astype(str).replace({"3": "3+"})
    k1, k2 = st.columns(2)
    k1.plotly_chart(bar_batal(d, "lead_grup", "Tingkat batal menurut lead time (hari)"))
    k2.plotly_chart(bar_batal(d, "market_segment_type", "Tingkat batal menurut segmen pasar"))
    k3, k4 = st.columns(2)
    k3.plotly_chart(bar_batal(d, "permintaan_khusus", "Tingkat batal menurut jumlah permintaan khusus"))
    k4.plotly_chart(bar_batal(d, "repeated_guest", "Tingkat batal: tamu berulang (1) vs baru (0)"))

    bln = d.groupby(d["tgl_kedatangan"].dt.to_period("M")).agg(
        n=("is_canceled", "size"), tingkat=("is_canceled", "mean")).reset_index()
    bln["tgl_kedatangan"] = bln["tgl_kedatangan"].dt.to_timestamp()
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=bln["tgl_kedatangan"], y=bln["n"], name="Jumlah reservasi",
                         opacity=0.4), secondary_y=False)
    fig.add_trace(go.Scatter(x=bln["tgl_kedatangan"], y=bln["tingkat"], name="Tingkat batal",
                             mode="lines+markers"), secondary_y=True)
    fig.update_yaxes(tickformat=".0%", secondary_y=True)
    fig.update_layout(title="Jumlah reservasi dan tingkat batal per bulan kedatangan")
    st.plotly_chart(fig)
    st.caption("Tingkat batal berubah tajam antar periode. Lihat halaman Metodologi dan Keterbatasan.")

elif halaman == "Prediksi Booking":
    st.title("Prediksi Risiko Pembatalan")
    tab1, tab2 = st.tabs(["Satu reservasi", "Unggah CSV"])

    with tab1:
        st.caption("Hasil diperbarui otomatis saat isian diubah. Pendapatan dihitung sebagai "
                   "harga per malam x total malam (asumsi 1 kamar).")
        k1, k2, k3 = st.columns(3)
        seg = k1.selectbox("Segmen pasar", KAT_SEG,
                           index=KAT_SEG.index("Online") if "Online" in KAT_SEG else 0)
        meal = k1.selectbox("Paket makan", KAT_MEAL)
        tgl = k1.date_input("Tanggal kedatangan")
        lead = k2.number_input("Lead time (hari dari pemesanan ke kedatangan)",
                               min_value=0, max_value=450, value=60, step=1)
        harga = k2.number_input("Harga rata-rata per kamar per malam",
                                min_value=1.0, max_value=600.0, value=100.0, step=1.0)
        malam = k2.number_input("Total malam menginap", min_value=1, max_value=30, value=3, step=1)
        req = k3.number_input("Jumlah permintaan khusus", min_value=0, max_value=5, value=0, step=1)
        parkir = k3.checkbox("Membutuhkan tempat parkir")
        ulang = k3.checkbox("Tamu berulang")

        row = pd.DataFrame([{
            "market_segment_type": seg, "type_of_meal_plan": meal,
            "arrival_dayofweek": int(pd.Timestamp(tgl).dayofweek),
            "lead_time": int(lead), "avg_price_per_room": float(harga),
            "no_of_special_requests": int(req), "total_nights": int(malam),
            "required_car_parking_space": int(parkir), "repeated_guest": int(ulang)}])
        p = float(prediksi_proba(row)[0])
        rev = float(harga) * int(malam)
        L1 = LOSS * rev
        batas = C / (S * L1) if S * L1 > 0 else np.inf
        tandai = p * S * L1 > C
        segmen = str(tentukan_segmen(np.array([p]), np.array([rev]), np.array([float(lead)]))[0])

        st.divider()
        r = st.columns(4)
        r[0].metric("Probabilitas batal", f"{p:.1%}")
        r[1].metric("Pendapatan reservasi", fmt(rev))
        r[2].metric("Revenue-at-Risk", fmt(p * L1))
        r[3].metric("Segmen", segmen)
        st.progress(min(max(p, 0.0), 1.0), text=f"Probabilitas batal {p:.1%}")
        if tandai:
            st.error(f"Tandai untuk intervensi: perkiraan kerugian yang dapat dicegah "
                     f"(P x S x L = {p * S * L1:,.0f}) lebih besar daripada biaya intervensi (C = {C}).")
        else:
            st.success(f"Tidak perlu intervensi: perkiraan kerugian yang dapat dicegah "
                       f"(P x S x L = {p * S * L1:,.0f}) tidak melebihi biaya intervensi (C = {C}).")
        if batas >= 1:
            st.caption("Untuk reservasi ini, intervensi tidak menguntungkan berapa pun tingkat risikonya.")
        else:
            st.caption(f"Reservasi ini ditandai bila probabilitas batal di atas {batas:.1%}.")
        st.info(f"Usulan tindakan untuk {segmen}: {AKSI.get(segmen, '-')} "
                "(usulan berbasis logika bisnis; efektivitasnya belum diuji dengan data).")

        grid = np.arange(0, 451, 10)
        df_grid = row.loc[row.index.repeat(len(grid))].reset_index(drop=True)
        df_grid["lead_time"] = grid
        kurva = pd.DataFrame({"lead_time": grid, "p_batal": prediksi_proba(df_grid)})
        fig = px.line(kurva, x="lead_time", y="p_batal",
                      labels={"lead_time": "Lead time (hari)", "p_batal": "Probabilitas batal"},
                      title="Perubahan probabilitas bila hanya lead time yang diubah")
        fig.update_yaxes(tickformat=".0%", range=[0, 1])
        fig.add_vline(x=int(lead), line_dash="dot")
        if batas < 1:
            fig.add_hline(y=batas, line_dash="dash", annotation_text="ambang intervensi")
        st.plotly_chart(fig)

    with tab2:
        st.write("Unggah CSV dengan kolom seperti dataset Hotel Reservations (tanpa booking_status). "
                 "Pemisah koma atau titik koma dikenali otomatis.")
        st.download_button("Unduh contoh CSV",
                           DF[["Booking_ID"] + WAJIB].head(20).to_csv(index=False).encode("utf-8"),
                           "contoh_reservasi.csv", "text/csv")
        berkas = st.file_uploader("Pilih file CSV", type=["csv"])
        if berkas is not None:
            proses_unggahan(berkas)

elif halaman == "Segmentasi RaR":
    st.title("Segmentasi Revenue-at-Risk (K-Means)")
    d = DF.copy()
    d["RaR"] = d["p_batal"] * LOSS * d["revenue_total"]
    profil = d.groupby("segmen").agg(
        n=("p_batal", "size"), P_rata2=("p_batal", "mean"), batal_aktual=("is_canceled", "mean"),
        revenue_rata2=("revenue_total", "mean"), lead_median=("lead_time", "median"),
        permintaan_khusus=("no_of_special_requests", "mean"), RaR_total=("RaR", "sum"))
    profil = profil.reindex([s for s in URUT_SEG if s in profil.index])
    profil.index.name = "segmen"
    profil["porsi_booking_%"] = 100 * profil["n"] / profil["n"].sum()
    profil["porsi_RaR_%"] = 100 * profil["RaR_total"] / profil["RaR_total"].sum()
    st.dataframe(profil.round(2))

    samp = d.sample(min(6000, len(d)), random_state=1)
    fig = px.scatter(samp, x="p_batal", y="revenue_total", color="segmen", log_y=True,
                     opacity=0.6, category_orders={"segmen": URUT_SEG},
                     hover_data=["Booking_ID", "lead_time"],
                     labels={"p_batal": "Probabilitas batal", "revenue_total": "Pendapatan (skala log)"},
                     title="Sebaran reservasi menurut probabilitas batal dan pendapatan")
    st.plotly_chart(fig)

    porsi = profil[["porsi_booking_%", "porsi_RaR_%"]].reset_index().melt(
        id_vars="segmen", var_name="ukuran", value_name="persen")
    st.plotly_chart(px.bar(porsi, x="segmen", y="persen", color="ukuran", barmode="group",
                           title="Porsi reservasi vs porsi Revenue-at-Risk per segmen"))

    st.subheader("Usulan tindakan per segmen")
    st.caption("Usulan berbasis logika bisnis. Dataset tidak memuat data efektivitas intervensi.")
    st.dataframe(pd.DataFrame({"Segmen": list(AKSI.keys()), "Usulan tindakan": list(AKSI.values())}),
                 hide_index=True)

    st.subheader("Daftar reservasi prioritas")
    pilih = st.multiselect("Segmen", URUT_SEG, default=["S1 Kritis"])
    n_top = st.slider("Jumlah baris", 5, 500, 50)
    tabel = (d[d["segmen"].isin(pilih)].sort_values("RaR", ascending=False).head(n_top)
             [["Booking_ID", "segmen", "p_batal", "revenue_total", "RaR", "lead_time",
               "market_segment_type", "no_of_special_requests", "booking_status"]].round(3))
    st.dataframe(tabel, hide_index=True)
    st.download_button("Unduh daftar (CSV)", tabel.to_csv(index=False).encode("utf-8"),
                       "reservasi_prioritas.csv", "text/csv")
    st.caption("Kolom booking_status hanya untuk perbandingan pada data historis.")

elif halaman == "Simulator Biaya":
    st.title("Simulator Biaya dan Kapasitas Intervensi")
    st.caption("Ubah asumsi biaya di sidebar. Probabilitas berasal dari validasi silang. Pada validasi "
               "temporal, nilai tambah model terhadap menandai semua reservasi lebih kecil "
               "(0,2 sampai 3,0 poin pada skenario dasar).")
    d = DF
    y = d["is_canceled"].to_numpy().astype(int)
    p = d["p_batal"].to_numpy()
    Lv = LOSS * d["revenue_total"].to_numpy()
    flag = (p * S * Lv) > C
    h_model = hemat_pct(y, flag, Lv, C, S)
    h_semua = hemat_pct(y, np.ones(len(y), dtype=bool), Lv, C, S)
    m = st.columns(4)
    m[0].metric("Hemat biaya: model", f"{h_model:.1f}%")
    m[1].metric("Hemat biaya: tandai semua", f"{h_semua:.1f}%")
    m[2].metric("Nilai tambah model (poin)", f"{h_model - h_semua:.1f}")
    m[3].metric("Reservasi ditandai", f"{flag.mean():.1%}")
    m2 = st.columns(2)
    m2[0].metric("Precision", f"{(y[flag].mean() if flag.sum() else 0):.1%}")
    m2[1].metric("Recall", f"{(y[flag].sum() / y.sum()):.1%}")

    grid_c = np.arange(5, 155, 5)
    kurva = pd.DataFrame({
        "C": grid_c,
        "Model (aturan berbasis biaya)": [hemat_pct(y, (p * S * Lv) > c, Lv, c, S) for c in grid_c],
        "Tandai semua": [hemat_pct(y, np.ones(len(y), dtype=bool), Lv, c, S) for c in grid_c]})
    fig = px.line(kurva, x="C", y=["Model (aturan berbasis biaya)", "Tandai semua"],
                  labels={"value": "Hemat biaya (%)", "variable": "Strategi", "C": "Biaya intervensi (C)"},
                  title="Hemat biaya menurut biaya intervensi (S dan bagian pendapatan hilang sesuai sidebar)")
    fig.add_vline(x=C, line_dash="dash")
    st.plotly_chart(fig)

    st.subheader("Bila kapasitas intervensi terbatas")
    K = st.slider("Persentase reservasi yang dapat dihubungi (K)", 1, 50, 10)
    n = int(len(d) * K / 100)
    tot = float((Lv * y).sum())

    def tangkap(skor):
        idx = np.argsort(-skor)[:n]
        return 100 * float((Lv[idx] * y[idx]).sum()) / tot

    t = st.columns(3)
    t[0].metric("Pemilihan acak (nilai harapan)", f"{K:.0f}%")
    t[1].metric("Urut probabilitas batal", f"{tangkap(p):.1f}%")
    t[2].metric("Urut Revenue-at-Risk", f"{tangkap(p * Lv):.1f}%")
    st.caption("Angka = persentase pendapatan reservasi yang akhirnya batal yang tercakup oleh K% reservasi teratas.")

else:
    st.title("Metodologi dan Keterbatasan")
    st.markdown("""
**Data.** Hotel Reservations Dataset (36.275 reservasi; kedatangan Juli 2017 sampai Desember 2018).
Setelah pembersihan tersisa 35.693 reservasi: dibuang 37 tanggal tidak valid (29 Februari 2018),
78 reservasi dengan total malam 0, dan 545 dengan harga 0 (582 baris setelah digabung).

**Model.** Random Forest (300 pohon, min_samples_leaf = 2, max_features = 0,4) dengan 9 variabel
tanpa bulan kedatangan, probabilitas dikalibrasi (sigmoid). Keputusan intervensi memakai aturan berbasis
biaya: tandai bila P x S x L > C. Pembanding: Logistic Regression dan Decision Tree.

**Validasi.** Validasi silang 5-lipat berkelompok (baris kembar tidak dipisahkan) dan validasi temporal
pada tiga jendela waktu. Pada validasi temporal terakhir (latih sebelum September 2018, uji September
sampai Desember 2018), ROC-AUC model 0,892 dan penghematan biaya 38,9% dibandingkan 35,9% bila seluruh
reservasi ditandai.

**Segmentasi.** K-Means (K = 4) pada probabilitas batal, log pendapatan, dan log lead time.

**Keterbatasan.**
- Parameter biaya (C, S, bagian pendapatan hilang) adalah asumsi, bukan data. Nilai model sangat bergantung padanya.
- Pendapatan = harga per malam x total malam, dengan asumsi 1 kamar per reservasi.
- Tingkat batal bergeser tajam antar periode, termasuk perubahan mendadak antara September dan Oktober 2017
  dan 0% pada reservasi yang dibuat Desember 2018. Penyebabnya tidak dapat dipastikan dari data
  (kemungkinan perubahan kebijakan atau pencatatan, atau data tersensor). Kalibrasi dari periode lampau
  dapat meleset dan perlu diperbarui berkala.
- Jumlah permintaan khusus dapat bertambah setelah pemesanan; menghapus fitur ini menaikkan biaya secara signifikan.
- Data hanya 18 bulan tanpa informasi tipe hotel, lokasi, atau deposit, sehingga generalisasi terbatas.
- Struktur klaster lemah (silhouette sekitar 0,32); K-Means dipakai sebagai alat partisi untuk prioritisasi.
- Usulan tindakan per segmen belum diuji efektivitasnya.
""")
