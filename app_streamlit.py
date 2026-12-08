import json
import os
import pickle
from collections import Counter
from itertools import combinations

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

# ==============================================================================
# KONFIGURASI HALAMAN STREAMLIT (SIDE QUEST: DASBOR PEMANTAUAN BISNIS UMKM)
# ==============================================================================
st.set_page_config(
    page_title="Dashboard Bisnis UMKM Tujuan Semata",
    page_icon="☕",
    layout="wide",
    initial_sidebar_state="expanded",
)

sns.set_style("whitegrid")

LABEL_HARI = {
    "Monday": "Senin",
    "Tuesday": "Selasa",
    "Wednesday": "Rabu",
    "Thursday": "Kamis",
    "Friday": "Jumat",
    "Saturday": "Sabtu",
    "Sunday": "Minggu",
}
URUTAN_HARI = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
URUTAN_LEVEL = ["Non-Member", "Bronze", "Silver", "Gold"]
WARNA_LEVEL = {
    "Non-Member": "#8C8C8C",
    "Bronze": "#CD7F32",
    "Silver": "#A8A9AD",
    "Gold": "#D4AF37",
}
WARNA_SENTIMEN = {
    "positif": "#10B981",
    "netral": "#F59E0B",
    "negatif": "#EF4444",
}


# ==============================================================================
# 1. HELPER PATH & PEMUATAN DATA (MENDUKUNG REPO GITHUB & UNGGAHAN FILE)
# ==============================================================================
def cari_path_file(nama_file, folder_tambahan=None):
    """Mencari file secara otomatis di struktur repo Data-Science atau direktori aktif."""
    kandidat = [
        nama_file,
        os.path.join("data", "processed", nama_file),
        os.path.join("..", "data", "processed", nama_file),
    ]
    if folder_tambahan:
        for folder in folder_tambahan:
            kandidat.append(os.path.join(folder, nama_file))
            kandidat.append(os.path.join("..", folder, nama_file))
    for path in kandidat:
        if os.path.exists(path):
            return path
    return None


def format_rupiah_teks(nilai):
    """Format angka integer/float menjadi teks Rupiah ringkas."""
    if pd.isna(nilai):
        return "Rp0"
    if abs(nilai) >= 1e6:
        return f"Rp{nilai / 1e6:,.2f} jt"
    return f"Rp{nilai:,.0f}"


def format_sumbu_rupiah(ax, sumbu="y"):
    """Format sumbu grafik menjadi Rp... rb atau Rp... jt."""
    fmt = mtick.FuncFormatter(
        lambda v, _: f"Rp{v / 1e6:.1f} jt" if abs(v) >= 1e6 else f"Rp{v / 1e3:.0f} rb"
    )
    (ax.xaxis if sumbu == "x" else ax.yaxis).set_major_formatter(fmt)


@st.cache_data
def muat_katalog(uploaded_file=None):
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        path = cari_path_file("katalog_menu_tujuan_semata.csv")
        if path is None:
            return None
        df = pd.read_csv(path)
    df["Kode_Menu_Join"] = df["Kode_Menu"].astype(str).str.replace("-", "", regex=False)
    for col_bool in ["Badge_Menu_Baru", "Indikasi_Terlaris", "Mengandung_Esens_Rum", "Ramah_Anak"]:
        if col_bool in df.columns:
            df[col_bool] = df[col_bool].astype(bool)
    return df


@st.cache_data
def muat_transaksi(uploaded_file=None):
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file, parse_dates=["Tgl_Order", "Waktu_Transaksi"])
    else:
        path = cari_path_file("transaksi_member_clean.csv")
        if path is None:
            return None
        df = pd.read_csv(path, parse_dates=["Tgl_Order", "Waktu_Transaksi"])
    df["Hari"] = pd.Categorical(
        df["Tgl_Order"].dt.day_name().map(LABEL_HARI),
        categories=URUTAN_HARI,
        ordered=True,
    )
    df["Is_Member"] = df["Is_Member"].astype(bool)
    df["Is_Pesanan_Bermasalah"] = df["Is_Pesanan_Bermasalah"].astype(bool)
    return df


@st.cache_data
def muat_ulasan(uploaded_file=None):
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file, parse_dates=["Tanggal_Masuk"])
    else:
        path = cari_path_file("ulasan_dan_chat_tujuan_semata.csv")
        if path is None:
            return None
        df = pd.read_csv(path, parse_dates=["Tanggal_Masuk"])
    return df


@st.cache_resource
def muat_model_sentimen():
    """Memuat pasangan model sentimen hasil Notebook 04 jika tersedia."""
    vec_path = cari_path_file("sentiment_tfidf_vectorizer.pkl", folder_tambahan=["models", "notebooks"])
    mdl_path = cari_path_file("sentiment_linear_svm_smote.pkl", folder_tambahan=["models", "notebooks"])
    if vec_path and mdl_path:
        try:
            with open(vec_path, "rb") as f:
                vec = pickle.load(f)
            with open(mdl_path, "rb") as f:
                mdl = pickle.load(f)
            return vec, mdl, (vec_path, mdl_path)
        except Exception:
            return None, None, None
    return None, None, None


def gabungkan_dataset(df_katalog, df_transaksi, df_ulasan):
    """Menggabungkan ketiga dataset mengikuti relasi pada Notebook 02."""
    kolom_katalog = [
        "Kode_Menu_Join",
        "Kategori_Menu",
        "Harga_Jual",
        "Karakter_Rasa",
        "Badge_Menu_Baru",
        "Indikasi_Terlaris",
        "Ramah_Anak",
        "Mengandung_Esens_Rum",
        "Segmen_Pelanggan",
    ]
    kolom_ada = [c for c in kolom_katalog if c in df_katalog.columns]
    df_gabung = (
        df_transaksi.merge(
            df_katalog[kolom_ada],
            left_on="Kode_Menu_Pesanan",
            right_on="Kode_Menu_Join",
            how="left",
        )
        .merge(
            df_ulasan,
            left_on="No_Nota_Transaksi",
            right_on="Ref_Nota_Transaksi",
            how="left",
        )
    )
    return df_gabung


# ==============================================================================
# 2. SIDEBAR: PEMBARUAN DATA (FILE UPLOADER) & FILTER GLOBAL
# ==============================================================================
st.sidebar.title("☕ Tujuan Semata")
st.sidebar.caption("Capstone A26-CS259 — SKS Syndicate")

with st.sidebar.expander("📂 Pembaruan Data (Unggah CSV)", expanded=False):
    st.caption("Unggah CSV terbaru untuk memperbarui seluruh grafik dan KPI secara dinamis.")
    up_katalog = st.file_uploader("Dataset 1: Katalog Menu (Primer)", type=["csv"], key="up_kat")
    up_transaksi = st.file_uploader("Dataset 2: Transaksi & Member", type=["csv"], key="up_trx")
    up_ulasan = st.file_uploader("Dataset 3: Ulasan & Log Chat", type=["csv"], key="up_ula")

df_katalog = muat_katalog(up_katalog)
df_transaksi = muat_transaksi(up_transaksi)
df_ulasan = muat_ulasan(up_ulasan)

if df_katalog is None or df_transaksi is None or df_ulasan is None:
    st.error(
        "Dataset bersih belum lengkap. Pastikan `katalog_menu_tujuan_semata.csv`, "
        "`transaksi_member_clean.csv`, dan `ulasan_dan_chat_tujuan_semata.csv` berada di folder "
        "`data/processed/` atau unggah melalui panel **Pembaruan Data** di sidebar."
    )
    st.stop()

df_gabung_all = gabungkan_dataset(df_katalog, df_transaksi, df_ulasan)

st.sidebar.subheader("🔍 Filter Bisnis Global")

min_tgl = df_transaksi["Tgl_Order"].min().date()
max_tgl = df_transaksi["Tgl_Order"].max().date()
rentang_tgl = st.sidebar.date_input(
    "Periode Transaksi",
    value=(min_tgl, max_tgl),
    min_value=min_tgl,
    max_value=max_tgl,
)
if isinstance(rentang_tgl, tuple) and len(rentang_tgl) == 2:
    tgl_mulai, tgl_akhir = rentang_tgl
else:
    tgl_mulai, tgl_akhir = min_tgl, max_tgl

pilih_level = st.sidebar.multiselect(
    "Level Member",
    options=URUTAN_LEVEL,
    default=URUTAN_LEVEL,
)
pilih_situasi = st.sidebar.multiselect(
    "Situasi Kedai",
    options=sorted(df_transaksi["Situasi_Kedai"].dropna().unique().tolist()),
    default=sorted(df_transaksi["Situasi_Kedai"].dropna().unique().tolist()),
)
pilih_catat = st.sidebar.multiselect(
    "Jenis Pencatatan Kasir",
    options=sorted(df_transaksi["Jenis_Pencatatan"].dropna().unique().tolist()),
    default=sorted(df_transaksi["Jenis_Pencatatan"].dropna().unique().tolist()),
)
pilih_sentimen = st.sidebar.multiselect(
    "Sentimen Ulasan",
    options=["positif", "netral", "negatif"],
    default=["positif", "netral", "negatif"],
)

# Terapkan Filter ke Dataset Transaksi, Ulasan, & Gabungan
mask_trx = (
    (df_transaksi["Tgl_Order"].dt.date >= tgl_mulai)
    & (df_transaksi["Tgl_Order"].dt.date <= tgl_akhir)
    & (df_transaksi["Level_Member"].isin(pilih_level))
    & (df_transaksi["Situasi_Kedai"].isin(pilih_situasi))
    & (df_transaksi["Jenis_Pencatatan"].isin(pilih_catat))
)
df_trx_f = df_transaksi[mask_trx].copy()

mask_gabung = (
    (df_gabung_all["Tgl_Order"].dt.date >= tgl_mulai)
    & (df_gabung_all["Tgl_Order"].dt.date <= tgl_akhir)
    & (df_gabung_all["Level_Member"].isin(pilih_level))
    & (df_gabung_all["Situasi_Kedai"].isin(pilih_situasi))
    & (df_gabung_all["Jenis_Pencatatan"].isin(pilih_catat))
    & (df_gabung_all["Label_Sentimen"].isin(pilih_sentimen))
)
df_gabung_f = df_gabung_all[mask_gabung].copy()

mask_ulasan = (
    (df_ulasan["Tanggal_Masuk"].dt.date >= tgl_mulai)
    & (df_ulasan["Tanggal_Masuk"].dt.date <= tgl_akhir)
    & (df_ulasan["Label_Sentimen"].isin(pilih_sentimen))
)
df_ula_f = df_ulasan[mask_ulasan].copy()


# ==============================================================================
# 3. HEADER UTAMA, CATATAN DATA PRIMER/DUMMY, & KPI CARDS
# ==============================================================================
st.title("☕ Dashboard Pemantauan UMKM Kedai Tujuan Semata")
st.info(
    "**Transparansi Sumber Data:** Katalog 120 menu (`katalog_menu_tujuan_semata.csv`) merupakan "
    "**data primer asli UMKM Kedai Tujuan Semata**. Data transaksi (`transaksi_member_clean.csv`) "
    "dan ulasan/chat (`ulasan_dan_chat_tujuan_semata.csv`) merupakan **data dummy simulasi** "
    f"(periode {min_tgl.strftime('%d %b %Y')} – {max_tgl.strftime('%d %b %Y')}) sehingga angka operasional bersifat ilustratif."
)

if df_trx_f.empty or df_ula_f.empty:
    st.warning("Tidak ada data yang cocok dengan kombinasi filter saat ini. Ubah filter di sidebar.")
    st.stop()

# Hitung Indikator Bisnis Utama (KPI)
total_nota = len(df_trx_f)
total_porsi = int(df_trx_f["Qty_Cup_Porsi"].sum())
total_omzet = float(df_trx_f["Total_Bayar_Kasir"].sum())
omzet_member = float(df_trx_f.loc[df_trx_f["Is_Member"], "Total_Bayar_Kasir"].sum())
porsi_member_pct = (omzet_member / total_omzet * 100) if total_omzet > 0 else 0.0
rata_rating = float(df_ula_f["Skor_Rating"].mean())
persen_bermasalah = float(df_trx_f["Is_Pesanan_Bermasalah"].mean() * 100)
total_menu_aktif = len(df_katalog)

kpi1, kpi2, kpi3, kpi4, kpi5, kpi6 = st.columns(6)
kpi1.metric("Menu Aktif (Primer)", f"{total_menu_aktif} menu", f"{df_katalog['Kategori_Menu'].nunique()} kategori")
kpi2.metric("Total Transaksi", f"{total_nota:,} nota", f"{total_porsi:,} porsi")
kpi3.metric("Total Omzet Bersih", format_rupiah_teks(total_omzet))
kpi4.metric("Kontribusi Member", f"{porsi_member_pct:.1f}%", "Bronze + Silver + Gold")
kpi5.metric("Rata-rata Rating", f"{rata_rating:.2f} / 5.00", f"{len(df_ula_f):,} ulasan")
kpi6.metric("Order Bermasalah", f"{persen_bermasalah:.1f}%", "Salah dengar / double")

# ==============================================================================
# 4. NAVIGASI TAB (SELARAS DENGAN 8 PERTANYAAN BISNIS NB 02 + MODEL NB 04)
# ==============================================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 Penjualan, Peak Hour & Menu Baru",
    "💎 Loyalitas Member & Pairing",
    "💬 Sentimen, Komplain & Chatbot",
    "📋 Katalog 120 Menu (Primer)",
    "🤖 Model Sentimen & Integrasi Web",
])

# ------------------------------------------------------------------------------
# TAB 1: BQ 1 (Menu Terlaris), BQ 2 (Peak Hours), & BQ 8 (Menu Baru vs Reguler)
# ------------------------------------------------------------------------------
with tab1:
    st.subheader("1. Performa Menu Terlaris & Omzet (BQ 1)")
    rekap_menu = (
        df_trx_f.groupby("Nama_Menu_Terjual")
        .agg(
            qty_terjual=("Qty_Cup_Porsi", "sum"),
            total_omzet=("Total_Bayar_Kasir", "sum"),
            harga_satuan=("Harga_Satuan", "mean"),
            jumlah_nota=("No_Nota_Transaksi", "count"),
        )
        .sort_values("qty_terjual", ascending=False)
    )

    col_a, col_b = st.columns([1.2, 1])
    with col_a:
        top10_qty = rekap_menu.head(10).reset_index()
        fig1, ax1 = plt.subplots(figsize=(7.5, 4.3), dpi=120)
        warna_bar = [
            "#1F77B4" if v == top10_qty["qty_terjual"].max() else "#93C5FD"
            for v in top10_qty["qty_terjual"]
        ]
        sns.barplot(
            data=top10_qty,
            y="Nama_Menu_Terjual",
            x="qty_terjual",
            hue="Nama_Menu_Terjual",
            palette=warna_bar,
            legend=False,
            ax=ax1,
        )
        ax1.set(title="Top-10 Menu Terlaris (Qty Cup/Porsi)", xlabel="Total Porsi Terjual", ylabel="")
        plt.tight_layout()
        st.pyplot(fig1)
        plt.close(fig1)

    with col_b:
        fig2, ax2 = plt.subplots(figsize=(6.5, 4.3), dpi=120)
        sns.scatterplot(
            data=rekap_menu,
            x="qty_terjual",
            y="total_omzet",
            hue="harga_satuan",
            size="harga_satuan",
            sizes=(35, 160),
            palette="viridis",
            ax=ax2,
        )
        ax2.axvline(rekap_menu["qty_terjual"].median(), color="#EF4444", linestyle="--", alpha=0.6)
        ax2.axhline(rekap_menu["total_omzet"].median(), color="#64748B", linestyle="--", alpha=0.6)
        ax2.set(title="Volume Penjualan vs Total Omzet Menu", xlabel="Total Porsi Terjual", ylabel="Total Omzet")
        format_sumbu_rupiah(ax2, sumbu="y")
        ax2.legend(title="Harga Satuan", fontsize=7.5)
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

    col_top, col_slow = st.columns(2)
    with col_top:
        st.caption("Top-5 Menu Penyumbang Omzet Tertinggi")
        st.dataframe(
            rekap_menu.sort_values("total_omzet", ascending=False).head(5),
            use_container_width=True,
        )
    with col_slow:
        st.caption("5 Menu Slow-Moving (Kandidat Paket Bundling)")
        st.dataframe(
            rekap_menu.sort_values("qty_terjual", ascending=True).head(5),
            use_container_width=True,
        )

    st.subheader("2. Jam Ramai (Peak Hours) & Durasi Penyajian (BQ 2)")
    col_h1, col_h2 = st.columns(2)
    with col_h1:
        tabel_hari_jam = pd.crosstab(df_trx_f["Hari"], df_trx_f["Jam"])
        fig3, ax3 = plt.subplots(figsize=(7.5, 4.0), dpi=120)
        sns.heatmap(
            tabel_hari_jam,
            annot=True,
            fmt="d",
            cmap="YlOrRd",
            cbar_kws={"label": "Jumlah Nota"},
            ax=ax3,
        )
        ax3.set(title="Heatmap Jumlah Transaksi: Hari vs Jam", xlabel="Jam Operasional", ylabel="")
        plt.tight_layout()
        st.pyplot(fig3)
        plt.close(fig3)

    with col_h2:
        waktu_jam = (
            df_gabung_f.groupby("Jam")
            .agg(
                rata_durasi_saji=("Durasi_Penyajian_Menit", "mean"),
                rata_waktu_tunggu=("Estimasi_Waktu_Tunggu_Menit", "mean"),
            )
            .round(2)
        )
        fig4, ax4 = plt.subplots(figsize=(7.0, 4.0), dpi=120)
        ax4.plot(
            waktu_jam.index,
            waktu_jam["rata_durasi_saji"],
            marker="o",
            color="#2563EB",
            label="Durasi Penyajian Kasir (mnt)",
        )
        ax4.plot(
            waktu_jam.index,
            waktu_jam["rata_waktu_tunggu"],
            marker="s",
            color="#DC2626",
            label="Waktu Tunggu di Ulasan (mnt)",
        )
        ax4.set(
            title="Rata-rata Durasi Penyajian & Waktu Tunggu per Jam",
            xlabel="Jam Operasional",
            ylabel="Menit",
        )
        ax4.legend()
        plt.tight_layout()
        st.pyplot(fig4)
        plt.close(fig4)

    st.subheader("3. Performa Menu Baru vs Menu Reguler (BQ 8)")
    df_status = df_gabung_f.dropna(subset=["Badge_Menu_Baru"]).copy()
    if not df_status.empty:
        df_status["Status_Menu"] = np.where(df_status["Badge_Menu_Baru"], "Menu Baru", "Menu Reguler")
        performa_status = (
            df_status.groupby("Status_Menu")
            .agg(
                jumlah_menu=("Kode_Menu_Join", "nunique"),
                jumlah_nota=("No_Nota_Transaksi", "count"),
                total_qty=("Qty_Cup_Porsi", "sum"),
                total_omzet=("Total_Bayar_Kasir", "sum"),
                rata_rating=("Skor_Rating", "mean"),
            )
            .round(2)
        )
        performa_status["rata_qty_per_menu"] = (
            performa_status["total_qty"] / performa_status["jumlah_menu"]
        ).round(1)

        c_st1, c_st2 = st.columns([1.1, 1])
        with c_st1:
            st.dataframe(performa_status, use_container_width=True)
        with c_st2:
            sent_status = (
                pd.crosstab(df_status["Status_Menu"], df_status["Label_Sentimen"], normalize="index")
                .mul(100)
                .round(1)
            )
            for lbl in ["positif", "netral", "negatif"]:
                if lbl not in sent_status.columns:
                    sent_status[lbl] = 0.0
            sent_status = sent_status[["positif", "netral", "negatif"]]
            fig5, ax5 = plt.subplots(figsize=(6.5, 3.2), dpi=120)
            sent_status.plot(
                kind="bar",
                stacked=True,
                ax=ax5,
                color=["#10B981", "#F59E0B", "#EF4444"],
            )
            ax5.set(title="Proporsi Sentimen: Menu Baru vs Reguler (%)", xlabel="", ylabel="%")
            ax5.tick_params(axis="x", rotation=0)
            ax5.legend(title="Sentimen", fontsize=8)
            plt.tight_layout()
            st.pyplot(fig5)
            plt.close(fig5)

# ------------------------------------------------------------------------------
# TAB 2: BQ 3 (Loyalitas Member) & BQ 4 (Pasangan Menu / Co-occurrence)
# ------------------------------------------------------------------------------
with tab2:
    st.subheader("1. Perbandingan Member vs Non-Member (BQ 3)")
    level_aktif = [lvl for lvl in URUTAN_LEVEL if lvl in df_trx_f["Level_Member"].unique()]
    ringkasan_member = (
        df_trx_f.groupby("Level_Member")
        .agg(
            jumlah_transaksi=("No_Nota_Transaksi", "count"),
            total_omzet=("Total_Bayar_Kasir", "sum"),
            rata_aov=("Total_Bayar_Kasir", "mean"),
            rata_kunjungan_bulan=("Kunjungan_Bulan_Ini", "mean"),
            rata_saldo_poin=("Saldo_Poin", "mean"),
        )
        .reindex(level_aktif)
        .round(1)
    )
    ringkasan_member["porsi_omzet_%"] = (
        ringkasan_member["total_omzet"] / ringkasan_member["total_omzet"].sum() * 100
    ).round(1)

    st.dataframe(ringkasan_member, use_container_width=True)

    col_m1, col_m2 = st.columns(2)
    with col_m1:
        fig6, ax6 = plt.subplots(figsize=(6.8, 3.8), dpi=120)
        sns.barplot(
            x=ringkasan_member.index,
            y=ringkasan_member["rata_kunjungan_bulan"],
            hue=ringkasan_member.index,
            palette=WARNA_LEVEL,
            legend=False,
            ax=ax6,
        )
        ax6.set(title="Rata-rata Frekuensi Kunjungan per Bulan", xlabel="", ylabel="Kunjungan / Bulan")
        plt.tight_layout()
        st.pyplot(fig6)
        plt.close(fig6)

    with col_m2:
        fig7, ax7 = plt.subplots(figsize=(6.8, 3.8), dpi=120)
        sns.barplot(
            x=ringkasan_member.index,
            y=ringkasan_member["rata_aov"],
            hue=ringkasan_member.index,
            palette=WARNA_LEVEL,
            legend=False,
            ax=ax7,
        )
        ax7.set(title="Rata-rata Nilai Belanja per Nota (AOV)", xlabel="", ylabel="Rupiah")
        format_sumbu_rupiah(ax7, sumbu="y")
        plt.tight_layout()
        st.pyplot(fig7)
        plt.close(fig7)

    st.caption(
        "💡 **Rekomendasi Ambang Reward Poin (Full-Stack):** Berdasarkan sebaran saldo poin "
        "(Bronze ~49 poin, Silver ~124 poin, Gold ~317 poin), terapkan penukaran bertingkat di **100 poin** "
        "(voucher minuman/camilan) dan **200 poin** (menu utama gratis)."
    )

    st.subheader("2. Pasangan Menu Sering Dibeli Member (Co-occurrence) & Karakter Rasa (BQ 4)")
    df_member_only = df_trx_f[df_trx_f["Is_Member"]]
    menu_per_member = (
        df_member_only.groupby("ID_Member_Pelanggan")["Nama_Menu_Terjual"]
        .apply(lambda s: sorted(set(s)))
    )
    hitung_pasangan = Counter()
    for daftar in menu_per_member:
        if len(daftar) >= 2:
            hitung_pasangan.update(combinations(daftar, 2))

    top_pasangan = pd.DataFrame(
        [(f"{m1} + {m2}", jml) for (m1, m2), jml in hitung_pasangan.most_common(10)],
        columns=["Pasangan_Menu", "Jumlah_Member"],
    )
    top_rasa = df_katalog["Karakter_Rasa"].value_counts().head(8).reset_index()
    top_rasa.columns = ["Karakter_Rasa", "Jumlah_Menu"]

    col_p1, col_p2 = st.columns(2)
    with col_p1:
        if not top_pasangan.empty:
            st.caption("Top-10 Pasangan Menu pada Riwayat Member")
            st.dataframe(top_pasangan, use_container_width=True, hide_index=True)
        else:
            st.info("Filter saat ini belum memiliki member dengan >= 2 transaksi menu berbeda.")

    with col_p2:
        fig8, ax8 = plt.subplots(figsize=(6.8, 4.0), dpi=120)
        sns.barplot(
            data=top_rasa,
            y="Karakter_Rasa",
            x="Jumlah_Menu",
            hue="Karakter_Rasa",
            palette="Oranges_r",
            legend=False,
            ax=ax8,
        )
        ax8.set(title="Top-8 Karakter Rasa pada Katalog 120 Menu", xlabel="Jumlah Menu", ylabel="")
        plt.tight_layout()
        st.pyplot(fig8)
        plt.close(fig8)

# ------------------------------------------------------------------------------
# TAB 3: BQ 5 (Komplain & Waktu Tunggu), BQ 6 (Dipuji vs Dikritik), BQ 7 (Chatbot)
# ------------------------------------------------------------------------------
with tab3:
    st.subheader("1. Penyebab Komplain & Pengaruh Waktu Tunggu ke Rating (BQ 5)")
    df_komplain = df_gabung_f[df_gabung_f["Catatan_Komplain"] != "Tidak Ada Keluhan"]
    ulasan_tunggu = df_ula_f[df_ula_f["Estimasi_Waktu_Tunggu_Menit"] > 0]

    col_k1, col_k2 = st.columns(2)
    with col_k1:
        if not df_komplain.empty:
            tab_komplain = pd.crosstab(df_komplain["Catatan_Komplain"], df_komplain["Jenis_Pencatatan"])
            fig9, ax9 = plt.subplots(figsize=(7.0, 4.0), dpi=120)
            tab_komplain.plot(kind="barh", stacked=True, ax=ax9, color=["#3B82F6", "#EF4444"])
            ax9.set(title="Kategori Komplain: Pencatatan Digital vs Manual", xlabel="Jumlah Komplain", ylabel="")
            ax9.legend(title="Pencatatan")
            plt.tight_layout()
            st.pyplot(fig9)
            plt.close(fig9)
        else:
            st.info("Tidak ada catatan komplain pada filter saat ini.")

    with col_k2:
        if len(ulasan_tunggu) > 2:
            kor = ulasan_tunggu["Estimasi_Waktu_Tunggu_Menit"].corr(ulasan_tunggu["Skor_Rating"])
            fig10, ax10 = plt.subplots(figsize=(6.8, 4.0), dpi=120)
            sns.boxplot(
                data=ulasan_tunggu,
                x="Skor_Rating",
                y="Estimasi_Waktu_Tunggu_Menit",
                hue="Skor_Rating",
                palette="Reds_r",
                legend=False,
                ax=ax10,
            )
            ax10.set(
                title=f"Waktu Tunggu vs Skor Rating (Korelasi r = {kor:.2f})",
                xlabel="Skor Rating",
                ylabel="Estimasi Waktu Tunggu (Menit)",
            )
            plt.tight_layout()
            st.pyplot(fig10)
            plt.close(fig10)
        else:
            st.info("Data ulasan dengan waktu tunggu > 0 terlalu sedikit pada filter ini.")

    st.subheader("2. Menu Paling Banyak Dipuji vs Dikritik (BQ 6)")
    ulasan_menu = df_ula_f[df_ula_f["Menu_Disebut_Ulasan"] != "Tidak Disebutkan"]
    col_u1, col_u2 = st.columns(2)
    with col_u1:
        top_pos = (
            ulasan_menu[ulasan_menu["Label_Sentimen"] == "positif"]["Menu_Disebut_Ulasan"]
            .value_counts()
            .head(8)
            .reset_index()
        )
        top_pos.columns = ["Nama_Menu", "Ulasan_Positif"]
        if not top_pos.empty:
            fig11, ax11 = plt.subplots(figsize=(6.8, 3.8), dpi=120)
            sns.barplot(data=top_pos, y="Nama_Menu", x="Ulasan_Positif", color="#10B981", ax=ax11)
            ax11.set(title="Top-8 Menu Paling Banyak Dipuji", xlabel="Jumlah Ulasan Positif", ylabel="")
            plt.tight_layout()
            st.pyplot(fig11)
            plt.close(fig11)

    with col_u2:
        top_neg = (
            ulasan_menu[ulasan_menu["Label_Sentimen"] == "negatif"]["Menu_Disebut_Ulasan"]
            .value_counts()
            .head(8)
            .reset_index()
        )
        top_neg.columns = ["Nama_Menu", "Ulasan_Negatif"]
        if not top_neg.empty:
            fig12, ax12 = plt.subplots(figsize=(6.8, 3.8), dpi=120)
            sns.barplot(data=top_neg, y="Nama_Menu", x="Ulasan_Negatif", color="#EF4444", ax=ax12)
            ax12.set(title="Top-8 Menu Paling Sering Disebut di Komplain", xlabel="Jumlah Ulasan Negatif", ylabel="")
            plt.tight_layout()
            st.pyplot(fig12)
            plt.close(fig12)

    st.subheader("3. Distribusi Intent Chatbot & Topik Sensitif Pelanggan (BQ 7)")
    col_c1, col_c2 = st.columns(2)
    with col_c1:
        dist_intent = df_ula_f["Label_Intent"].value_counts().reset_index()
        dist_intent.columns = ["Label_Intent", "Jumlah_Chat"]
        fig13, ax13 = plt.subplots(figsize=(6.8, 3.6), dpi=120)
        warna_int = ["#94A3B8" if k == "out_of_context" else "#2563EB" for k in dist_intent["Label_Intent"]]
        sns.barplot(
            data=dist_intent,
            y="Label_Intent",
            x="Jumlah_Chat",
            hue="Label_Intent",
            palette=warna_int,
            legend=False,
            ax=ax13,
        )
        ax13.set(title="Distribusi Intent Chat (Biru: Bisnis, Abu: Out of Context)", xlabel="Jumlah Chat", ylabel="")
        plt.tight_layout()
        st.pyplot(fig13)
        plt.close(fig13)

    with col_c2:
        kata_kunci = ["rekomendasi", "harga", "poin", "rum", "menu baru", "susu", "pedas", "ramah anak", "alkohol", "alergi", "halal"]
        teks_chat = df_ula_f["Pesan_Chat_NLP"].fillna("")
        df_kw = pd.DataFrame(
            [{"Kata_Kunci": k, "Jumlah_Chat": int(teks_chat.str.contains(k, case=False, regex=False).sum())} for k in kata_kunci]
        ).sort_values("Jumlah_Chat", ascending=False)
        fig14, ax14 = plt.subplots(figsize=(6.8, 3.6), dpi=120)
        sns.barplot(data=df_kw, y="Kata_Kunci", x="Jumlah_Chat", color="#7C3AED", ax=ax14)
        ax14.set(title="Frekuensi Kata Kunci Sensitif di Chat", xlabel="Jumlah Chat", ylabel="")
        plt.tight_layout()
        st.pyplot(fig14)
        plt.close(fig14)

# ------------------------------------------------------------------------------
# TAB 4: EKSPLORASI KATALOG 120 MENU (DATA PRIMER ASLI UMKM)
# ------------------------------------------------------------------------------
with tab4:
    st.subheader("📋 Katalog 120 Menu Aktif UMKM Kedai Tujuan Semata (Data Primer)")
    st.caption("Seluruh daftar menu, harga jual, varian ukuran, dan catatan owner di bawah ini bersumber langsung dari katalog asli UMKM.")

    fc1, fc2, fc3, fc4 = st.columns([1.3, 1.1, 1.1, 1.3])
    kat_opsi = sorted(df_katalog["Kategori_Menu"].dropna().unique().tolist())
    seg_opsi = sorted(df_katalog["Segmen_Pelanggan"].dropna().unique().tolist())

    pilih_kat = fc1.multiselect("Kategori Menu", options=kat_opsi, default=kat_opsi)
    pilih_seg = fc2.multiselect("Segmen Pelanggan", options=seg_opsi, default=seg_opsi)
    harga_min = int(df_katalog["Harga_Jual"].min())
    harga_max = int(df_katalog["Harga_Jual"].max())
    rentang_harga = fc3.slider("Rentang Harga Dasar (Rp)", harga_min, harga_max, (harga_min, harga_max), step=1000)

    with fc4:
        hanya_baru = st.checkbox("Hanya Menu Baru (Badge)", value=False)
        hanya_laris = st.checkbox("Hanya Best Seller", value=False)
        hanya_ramah_anak = st.checkbox("Hanya Ramah Anak (Bebas Esens Rum)", value=False)

    df_kat_f = df_katalog[
        (df_katalog["Kategori_Menu"].isin(pilih_kat))
        & (df_katalog["Segmen_Pelanggan"].isin(pilih_seg))
        & (df_katalog["Harga_Jual"].between(rentang_harga[0], rentang_harga[1]))
    ].copy()
    if hanya_baru:
        df_kat_f = df_kat_f[df_kat_f["Badge_Menu_Baru"]]
    if hanya_laris:
        df_kat_f = df_kat_f[df_kat_f["Indikasi_Terlaris"]]
    if hanya_ramah_anak:
        df_kat_f = df_kat_f[df_kat_f["Ramah_Anak"] & (~df_kat_f["Mengandung_Esens_Rum"])]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Menu Ditampilkan", f"{len(df_kat_f)} / {len(df_katalog)}")
    m2.metric("Menu Baru", f"{int(df_kat_f['Badge_Menu_Baru'].sum())}")
    m3.metric("Indikasi Terlaris", f"{int(df_kat_f['Indikasi_Terlaris'].sum())}")
    m4.metric("Ramah Anak", f"{int(df_kat_f['Ramah_Anak'].sum())}")

    kolom_tampil = [
        "Kode_Menu",
        "Nama_Menu",
        "Kategori_Menu",
        "Varian_Harga_Teks",
        "Karakter_Rasa",
        "Segmen_Pelanggan",
        "Badge_Menu_Baru",
        "Indikasi_Terlaris",
        "Ramah_Anak",
        "Catatan_Khusus_Owner",
    ]
    st.dataframe(df_kat_f[kolom_tampil], use_container_width=True, hide_index=True)

# ------------------------------------------------------------------------------
# TAB 5: SIMULATOR MODEL SENTIMEN (NB 04) & INTEGRASI WEB FULL-STACK
# ------------------------------------------------------------------------------
with tab5:
    st.subheader("🤖 Uji Prediksi Sentimen Ulasan Pelanggan (Model Notebook 04)")
    vec_model, clf_model, model_paths = muat_model_sentimen()

    if vec_model is not None and clf_model is not None:
        st.success(f"Model Linear SVM + SMOTE aktif dimuat dari `{model_paths[1]}`.")
    else:
        st.warning(
            "File `.pkl` (`sentiment_tfidf_vectorizer.pkl` & `sentiment_linear_svm_smote.pkl`) belum ditemukan "
            "di folder kerja atau `models/`. Simulator otomatis memakai mode fallback kata kunci sampai file `.pkl` ditambahkan."
        )

    c_sim1, c_sim2 = st.columns([2.2, 1])
    teks_input = c_sim1.text_input(
        "Masukkan teks ulasan pelanggan:",
        value="Kopi susu aren enak banget, pelayanan ramah dan cepat!",
    )
    menit_input = c_sim2.slider("Estimasi Waktu Tunggu (menit)", 0, 35, 6)

    if st.button("Prediksi Sentimen", type="primary"):
        if vec_model is not None and clf_model is not None:
            token_wait = (
                "wait_kritis_lama"
                if menit_input >= 12
                else ("wait_normal" if menit_input >= 4 else "wait_cepat")
            )
            fitur = vec_model.transform([f"{teks_input.lower()} {token_wait}"])
            hasil_pred = clf_model.predict(fitur)[0]
            sumber_pred = "Model LinearSVC + SMOTE (Notebook 04)"
        else:
            t_low = teks_input.lower()
            kata_neg = ["lama", "salah", "double", "kecewa", "kurang", "antre", "antri", "basi", "mahal"]
            kata_pos = ["enak", "ramah", "cepat", "mantap", "suka", "nyaman", "favorit", "rekomendasi"]
            if menit_input >= 15 or any(k in t_low for k in kata_neg):
                hasil_pred = "negatif"
            elif any(k in t_low for k in kata_pos):
                hasil_pred = "positif"
            else:
                hasil_pred = "netral"
            sumber_pred = "Fallback Kata Kunci (File .pkl belum dimuat)"

        warna_badge = WARNA_SENTIMEN.get(hasil_pred, "#3B82F6")
        st.markdown(
            f"**Hasil Prediksi:** <span style='background-color:{warna_badge};color:white;"
            f"padding:4px 12px;border-radius:6px;font-weight:bold;'>{hasil_pred.upper()}</span> "
            f"&nbsp; *(Sumber: {sumber_pred})*",
            unsafe_allow_html=True,
        )

    st.subheader("🌐 Integrasi Dashboard ke Aplikasi Web (Tim Full-Stack)")
    ringkasan_json = {
        "umkm": "Kedai Tujuan Semata",
        "periode_filter": {"mulai": str(tgl_mulai), "akhir": str(tgl_akhir)},
        "catatan_data": "Katalog 120 menu = Data Primer UMKM; Transaksi & Ulasan = Data Dummy Simulasi",
        "kpi": {
            "total_menu_aktif": total_menu_aktif,
            "total_transaksi": total_nota,
            "total_porsi_terjual": total_porsi,
            "total_omzet_bersih_rp": int(total_omzet),
            "kontribusi_omzet_member_persen": round(porsi_member_pct, 1),
            "rata_rata_rating": round(rata_rating, 2),
            "persen_order_bermasalah": round(persen_bermasalah, 1),
        },
        "distribusi_sentimen": df_ula_f["Label_Sentimen"].value_counts().to_dict(),
        "top_5_menu_terlaris": (
            df_trx_f.groupby("Nama_Menu_Terjual")["Qty_Cup_Porsi"]
            .sum()
            .sort_values(ascending=False)
            .head(5)
            .to_dict()
        ),
        "rekomendasi_ambang_poin_member": [100, 200],
    }

    col_fs1, col_fs2 = st.columns(2)
    with col_fs1:
        st.caption("1. Ekspor Ringkasan KPI dalam Format JSON (untuk API / Panel Admin Web)")
        json_str = json.dumps(ringkasan_json, indent=2, ensure_ascii=False)
        st.download_button(
            label="⬇️ Unduh Ringkasan KPI (.json)",
            data=json_str,
            file_name="ringkasan_kpi_tujuan_semata.json",
            mime="application/json",
        )
        st.json(ringkasan_json)

    with col_fs2:
        st.caption("2. Kode Embed Iframe (Setelah Deploy ke Streamlit Community Cloud)")
        st.code(
            '<iframe\n'
            '  src="https://tujuan-semata-dashboard.streamlit.app/?embed=true"\n'
            '  width="100%"\n'
            '  height="900"\n'
            '  style="border:none;border-radius:12px;"\n'
            '  title="Dashboard Bisnis UMKM Tujuan Semata"\n'
            '></iframe>',
            language="html",
        )
        st.caption(
            "Tambahkan parameter `?embed=true` pada URL Streamlit Community Cloud agar tampilan "
            "header bawaan Streamlit tersembunyi rapi di dalam halaman Admin Web tim Full-Stack."
        )
