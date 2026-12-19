import io
import geopandas as gpd
import folium
import matplotlib.pyplot as plt
import streamlit as st
from streamlit_folium import st_folium

from grid import create_analysis_grid
from indices import generate_demo_area_and_features, attach_features_hybrid
from osm_fetcher import fetch_osm_facilities, FACILITY_FILTERS
from sentinel_fetcher import fetch_satellite_layers
from scoring import (
    compute_scores,
    select_top_k_spaced,
    evaluate_justice_impact,
    priority_label,
    walking_minutes,
    describe_cell_reasons,
)

st.set_page_config(page_title="Mekânsal Adalet Analiz Motoru", layout="wide")


@st.cache_data(show_spinner=False)
def cached_osm_fetch(boundary_geojson_str: str, facility_type: str) -> tuple[str | None, str | None]:
    try:
        b_gdf = gpd.read_file(io.StringIO(boundary_geojson_str))
        fac_gdf = fetch_osm_facilities(b_gdf, facility_type=facility_type)
        return fac_gdf.to_json(), None
    except Exception as exc:
        return None, str(exc)


@st.cache_data(show_spinner=False)
def cached_satellite_fetch(boundary_geojson_str: str) -> tuple[dict | None, dict | None, str | None]:
    try:
        b_gdf = gpd.read_file(io.StringIO(boundary_geojson_str))
        rasters, meta = fetch_satellite_layers(b_gdf)
        return rasters, meta, None
    except Exception as exc:
        return None, None, str(exc)


with st.sidebar:
    st.header("Görünüm Dili")
    lang_mode = st.radio(
        "Anlatım Seviyesi",
        ["Sade Görünüm (Vatandaş)", "Teknik Görünüm (CBS / Akademik)"],
    )
    is_simple = lang_mode.startswith("Sade")

    st.header("1. Veri Kaynağı")
    mode = st.radio("Çalışma Modu", ["Demo Verisi (Hızlı Test)", "Kendi Sınır GeoJSON'ımı Yükle"])

    boundary_file = None
    facilities_file = None
    fac_source = "OpenStreetMap'ten Otomatik Çek"
    facility_type = "Park / Yeşil Alan"

    if mode == "Kendi Sınır GeoJSON'ımı Yükle":
        boundary_file = st.file_uploader("Çalışma Alanı Sınırı (.geojson)", type=["geojson", "json"])
        fac_source = st.radio("Mevcut Tesis Kaynağı", ["OpenStreetMap'ten Otomatik Çek", "GeoJSON Olarak Yükle"])
        if fac_source == "OpenStreetMap'ten Otomatik Çek":
            facility_type = st.selectbox("Tesis Türü", list(FACILITY_FILTERS.keys()))
        else:
            facilities_file = st.file_uploader("Mevcut Tesisler (.geojson)", type=["geojson", "json"])

    auto_satellite = st.checkbox(
        "Gerçek Uydu Verisini Otomatik Çek (Sentinel-2 & Landsat)",
        value=False,
        help="Microsoft Planetary Computer üzerinden güncel bulutsuz NDVI, NDBI ve LST verilerini indirir.",
    )

    with st.expander("Uydu / AI Raster Katmanları (Manuel .tif)"):
        ndvi_tif = st.file_uploader("NDVI Raster (.tif)", type=["tif", "tiff"])
        ndbi_tif = st.file_uploader("NDBI Raster (.tif)", type=["tif", "tiff"])
        lst_tif = st.file_uploader("Yüzey Sıcaklığı / LST (.tif)", type=["tif", "tiff"])
        ai_mask_tif = st.file_uploader("Uygun Boş Alan - AI Maskesi (.tif)", type=["tif", "tiff"])

    st.header("2. Analiz Parametreleri")
    cell_size = st.slider(
        "Harita Kare Boyutu (metre)" if is_simple else "Izgara Hücre Boyutu (metre)",
        100, 600, 250, step=50,
    )
    top_k = st.slider("Önerilecek Yeni Tesis Sayısı", 1, 10, 5)
    min_spacing = st.slider("Yeni Tesisler Arası Min. Mesafe (m)", 150, 1500, 500, step=50)

    st.header("3. Öncelik Ağırlıkları" if is_simple else "3. Adalet Modeli Ağırlıkları")
    weights = {
        "ndvi_deficit": st.slider("Yeşil Alan Azlığı" if is_simple else "Yeşil Alan Eksikliği (1 - NDVI)", 0.0, 1.0, 0.30),
        "ndbi": st.slider("Betonlaşma ve Bina Yoğunluğu" if is_simple else "Yapı Yoğunluğu (NDBI)", 0.0, 1.0, 0.25),
        "lst": st.slider("Yaz Sıcaklığı ve Gölge İhtiyacı" if is_simple else "Yüzey Sıcaklığı / Isı Adası (LST)", 0.0, 1.0, 0.15),
        "distance": st.slider("Mevcut Park/Tesise Uzaklık" if is_simple else "Mevcut Tesise Uzaklık (m)", 0.0, 1.0, 0.20),
        "suitability": st.slider("Yapım İçin Uygun Boş Alan" if is_simple else "Uygun Boş Alan (AI Katmanı)", 0.0, 1.0, 0.10),
    }

st.title("Sosyal Alan & Park İhtiyaç Haritası" if is_simple else "Mekânsal Adalet & Sosyal Donatı Yer Seçimi Motoru")
status_box = st.empty()

# Veri yükleme
if mode == "Demo Verisi (Hızlı Test)":
    boundary_gdf, facilities_gdf = generate_demo_area_and_features()
    fac_status_label = "Demo"
else:
    if boundary_file is None:
        status_box.info("Devam etmek için sol panelden bir çalışma alanı sınırı (.geojson) yükleyin.")
        st.stop()

    boundary_gdf = gpd.read_file(io.BytesIO(boundary_file.getvalue()))
    if boundary_gdf.crs is None:
        boundary_gdf = boundary_gdf.set_crs(epsg=4326)

    if fac_source == "OpenStreetMap'ten Otomatik Çek":
        with status_box:
            with st.spinner("OpenStreetMap'ten mevcut tesisler çekiliyor..."):
                fac_json, osm_err = cached_osm_fetch(boundary_gdf.to_crs(epsg=4326).to_json(), facility_type)
        status_box.empty()
        if osm_err is None:
            facilities_gdf = gpd.read_file(io.StringIO(fac_json))
            fac_status_label = f"Gerçek OSM ({len(facilities_gdf)} adet)"
        else:
            st.warning(f"OSM sunucusu şu an yanıt vermedi ({osm_err}). Harita mevcut tesis olmadan gösteriliyor.")
            facilities_gdf = gpd.GeoDataFrame({"name": [], "type": [], "geometry": []}, crs="EPSG:4326")
            fac_status_label = "OSM Alınamadı (0 adet)"
    else:
        if facilities_file is None:
            status_box.info("Mevcut tesisler için GeoJSON dosyasını yükleyin.")
            st.stop()
        status_box.empty()
        facilities_gdf = gpd.read_file(io.BytesIO(facilities_file.getvalue()))
        fac_status_label = f"Yüklenen GeoJSON ({len(facilities_gdf)} adet)"

# Otomatik Sentinel-2 & Landsat çekimi
sat_rasters: dict[str, bytes | None] = {"ndvi": None, "ndbi": None, "lst_norm": None}
sat_meta: dict[str, str] = {}
if auto_satellite:
    with status_box:
        with st.spinner("Sentinel-2 (NDVI/NDBI) ve Landsat (LST) uydu verileri çekiliyor..."):
            fetched_rasters, fetched_meta, sat_err = cached_satellite_fetch(boundary_gdf.to_crs(epsg=4326).to_json())
    status_box.empty()
    if sat_err is None and fetched_rasters is not None:
        sat_rasters = fetched_rasters
        sat_meta = fetched_meta or {}
    else:
        st.warning(f"Uydu verisi otomatik çekilemedi ({sat_err}). Simülasyon katmanları kullanılıyor.")

if len(facilities_gdf) == 0:
    st.warning("Bu sınır içinde seçilen türde kayıtlı mevcut tesis bulunamadı; tüm alan tesissiz (yüksek ihtiyaçlı) kabul edildi.")

# Grid & Hibrit Özellik Çıkarımı
grid_utm = create_analysis_grid(boundary_gdf, cell_size_m=cell_size)
if len(grid_utm) == 0:
    st.error("Seçilen ızgara boyutu bu çalışma alanı için çok büyük. Sol panelden 'Harita Kare Boyutu' değerini küçültün.")
    st.stop()

facilities_utm = facilities_gdf.to_crs(grid_utm.crs) if len(facilities_gdf) > 0 else gpd.GeoDataFrame(geometry=[], crs=grid_utm.crs)

raster_map = {
    "ndvi": ndvi_tif.getvalue() if ndvi_tif else sat_rasters.get("ndvi"),
    "ndbi": ndbi_tif.getvalue() if ndbi_tif else sat_rasters.get("ndbi"),
    "lst_norm": lst_tif.getvalue() if lst_tif else sat_rasters.get("lst_norm"),
    "suitable_land_ratio": ai_mask_tif.getvalue() if ai_mask_tif else None,
}
grid_utm, source_status = attach_features_hybrid(grid_utm, facilities_utm, raster_bytes_map=raster_map)
scored_utm = compute_scores(grid_utm, weights)

st.caption(
    f"**Aktif Veri Kaynakları:** Tesisler: `{fac_status_label}` | "
    f"NDVI: `{source_status['ndvi']}` | NDBI: `{source_status['ndbi']}` | "
    f"LST: `{source_status['lst_norm']}` | AI Uygun Alan: `{source_status['suitable_land_ratio']}`"
)
if sat_meta:
    s2_txt = sat_meta.get("sentinel2", "Bulunamadı")
    ls_txt = sat_meta.get("landsat", "Bulunamadı")
    st.caption(f"**Uydu Çekim Bilgisi:** Sentinel-2: `{s2_txt}` | Landsat-8/9: `{ls_txt}`")

top_biased = select_top_k_spaced(scored_utm, "score_biased", k=top_k, min_spacing_m=min_spacing)
top_fair = select_top_k_spaced(scored_utm, "score_fair", k=top_k, min_spacing_m=min_spacing)

if len(facilities_utm) > 0:
    impact_biased = evaluate_justice_impact(scored_utm, facilities_utm, top_biased)
    impact_fair = evaluate_justice_impact(scored_utm, facilities_utm, top_fair)

    c1, c2, c3, c4 = st.columns(4)
    if is_simple:
        walk_before = walking_minutes(impact_fair["mean_dist_before_m"])
        walk_after = walking_minutes(impact_fair["mean_dist_after_m"])
        c1.metric("Başlangıçta 10 Dk Yürüme Kapsaması", f"%{impact_fair['coverage_before_pct']:.0f}")
        c2.metric(
            "Rant Odaklı Yaklaşım Kapsaması",
            f"%{impact_biased['coverage_after_pct']:.0f}",
            delta=f"{impact_biased['coverage_after_pct'] - impact_fair['coverage_before_pct']:+.0f} puan",
        )
        c3.metric(
            "İhtiyaç Odaklı (Adil) Kapsama",
            f"%{impact_fair['coverage_after_pct']:.0f}",
            delta=f"{impact_fair['coverage_after_pct'] - impact_fair['coverage_before_pct']:+.0f} puan",
        )
        c4.metric(
            "Ortalama Yürüme Süresi",
            f"~{walk_after} dk",
            delta=f"{walk_after - walk_before:+d} dk",
            delta_color="inverse",
        )
    else:
        c1.metric("Başlangıç Erişim Gini", f"{impact_fair['gini_before']:.3f}")
        c2.metric(
            "Mod A (Yanlı) Erişim Gini",
            f"{impact_biased['gini_after']:.3f}",
            delta=f"{impact_biased['gini_after'] - impact_biased['gini_before']:+.3f}",
            delta_color="inverse",
        )
        c3.metric(
            "Mod B (Adaletli) Erişim Gini",
            f"{impact_fair['gini_after']:.3f}",
            delta=f"{impact_fair['gini_after'] - impact_fair['gini_before']:+.3f}",
            delta_color="inverse",
        )
        c4.metric(
            "Mod B Ort. Mesafe",
            f"{impact_fair['mean_dist_after_m']:.0f} m",
            delta=f"{impact_fair['mean_dist_after_m'] - impact_fair['mean_dist_before_m']:+.0f} m",
            delta_color="inverse",
        )
else:
    impact_fair = None
    impact_biased = None

# Harita Katmanı Seçimi
fair_label = "İhtiyaç Odaklı (Adil Dağılım)" if is_simple else "Mod B: Mekânsal Adalet Skoru (0-100)"
biased_label = "Mevcut Yaklaşım (Rant/Değer Odaklı)" if is_simple else "Mod A: Yanlı / Statüko Skoru (0-100)"

view_col = st.radio("Haritada Gösterilecek Analiz", [fair_label, biased_label], horizontal=True)
is_fair_view = view_col == fair_label
score_field = "score_fair_100" if is_fair_view else "score_biased_100"
selected_sites = top_fair if is_fair_view else top_biased

scored_wgs = scored_utm.to_crs(epsg=4326)
fac_wgs = facilities_utm.to_crs(epsg=4326) if len(facilities_utm) > 0 else facilities_utm
sites_wgs = selected_sites.to_crs(epsg=4326)

utm_centroids = scored_utm.geometry.centroid.to_crs(epsg=4326)
center = [utm_centroids.y.mean(), utm_centroids.x.mean()]
m = folium.Map(location=center, zoom_start=13, tiles="OpenStreetMap")
folium.TileLayer(
    tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    attr="Esri",
    name="Uydu Görüntüsü (Esri)",
).add_to(m)

folium.Choropleth(
    geo_data=scored_wgs.to_json(),
    data=scored_wgs,
    columns=["cell_id", score_field],
    key_on="feature.properties.cell_id",
    fill_color="YlOrRd" if is_fair_view else "PuBu",
    fill_opacity=0.62,
    line_opacity=0.2,
    legend_name="İhtiyaç Puanı (0 - 100)" if is_fair_view else "Rant / Değer Puanı (0 - 100)",
).add_to(m)

for _, row in fac_wgs.iterrows():
    pt = row.geometry.centroid
    label = row["name"] if "name" in row and row["name"] else "Mevcut Tesis"
    folium.CircleMarker(
        [pt.y, pt.x],
        radius=6,
        color="green",
        fill=True,
        tooltip=f"Mevcut: {label}",
    ).add_to(m)

for rank, (_, row) in enumerate(sites_wgs.iterrows(), start=1):
    pt = row.geometry.centroid
    puan = row[score_field]
    seviye = priority_label(puan)
    dk = walking_minutes(row["dist_to_facility_m"])
    km_str = f"{row['dist_to_facility_m'] / 1000:.2f} km" if row["dist_to_facility_m"] >= 1000 else f"{row['dist_to_facility_m']:.0f} m"

    if is_simple:
        if is_fair_view:
            reason = describe_cell_reasons(row)
            body = (
                f"<b>{rank}. Öncelikli Nokta — {seviye} ({puan:.0f}/100)</b><br>"
                f"<b>Ulaşım:</b> ~{dk} dk yürüme ({km_str})<br>"
                f"<b>Durum:</b> {reason}"
            )
        else:
            body = (
                f"<b>{rank}. Rant Odaklı Öneri ({puan:.0f}/100)</b><br>"
                f"<b>Ulaşım:</b> Mevcut tesise ~{dk} dk ({km_str})<br>"
                f"<b>Neden:</b> Yüksek taşınmaz değeri ve mevcut yatırım yoğunluğu"
            )
    else:
        body = (
            f"<b>Öneri #{rank} | Skor: {puan:.1f}/100 ({seviye})</b><br>"
            f"NDVI: {row['ndvi']:.2f} | NDBI: {row['ndbi']:.2f} | LST: {row['lst_norm']:.2f}<br>"
            f"Mesafe: {row['dist_to_facility_m']:.0f} m (~{dk} dk) | Uygun Alan: %{row['suitable_land_ratio']*100:.0f}"
        )

    card_html = (
        "<div style='width:230px; max-width:230px; white-space:normal; "
        "word-wrap:break-word; font-size:12px; line-height:1.4;'>"
        f"{body}</div>"
    )
    short_tip = f"{rank}. Öncelikli Nokta ({puan:.0f}/100) — Detay için tıklayın"

    folium.Marker(
        [pt.y, pt.x],
        tooltip=short_tip,
        popup=folium.Popup(card_html, max_width=260),
        icon=folium.Icon(color="red" if is_fair_view else "blue", icon="star"),
    ).add_to(m)

folium.LayerControl().add_to(m)

col_map, col_chart = st.columns([2, 1])
with col_map:
    st_folium(m, width=None, height=540)

with col_chart:
    if impact_fair is not None:
        st.subheader("Yürüme Süresi Dağılımı" if is_simple else "Erişim Mesafesi Dağılımı")
        fig, ax = plt.subplots(figsize=(5, 4))
        if is_simple:
            ax.hist(impact_fair["dist_before"] / 80.0, bins=20, alpha=0.45, label="Başlangıç")
            ax.hist(impact_biased["dist_after"] / 80.0, bins=20, alpha=0.45, label="Rant Odaklı")
            ax.hist(impact_fair["dist_after"] / 80.0, bins=20, alpha=0.55, label="Adil Dağılım")
            ax.set_xlabel("En Yakın Tesise Yürüme Süresi (dk)")
            ax.set_ylabel("Bölge (Kare) Sayısı")
        else:
            ax.hist(impact_fair["dist_before"], bins=20, alpha=0.45, label="Başlangıç")
            ax.hist(impact_biased["dist_after"], bins=20, alpha=0.45, label="Mod A (Yanlı)")
            ax.hist(impact_fair["dist_after"], bins=20, alpha=0.55, label="Mod B (Adaletli)")
            ax.set_xlabel("En Yakın Tesise Mesafe (m)")
            ax.set_ylabel("Hücre Sayısı")
        ax.legend()
        st.pyplot(fig)

    export_cols = ["cell_id", "score_fair_100", "score_biased_100", "ndvi", "ndbi", "dist_to_facility_m", "geometry"]
    export_geojson = sites_wgs[export_cols].to_json()
    st.download_button(
        "Önerilen Noktaları GeoJSON İndir",
        data=export_geojson,
        file_name="onerilen_tesisler.geojson",
        mime="application/geo+json",
    )   