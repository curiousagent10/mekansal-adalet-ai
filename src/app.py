import io
from pathlib import Path
import geopandas as gpd
import folium
import matplotlib.pyplot as plt
import streamlit as st
import streamlit.components.v1 as components

from grid import create_analysis_grid
from indices import generate_demo_area_and_features, attach_features_hybrid
from osm_fetcher import fetch_osm_facilities, fetch_protected_green_areas, FACILITY_FILTERS
from pop_fetcher import (
    fetch_worldpop_layer,
    attach_population_to_grid,
    apply_population_weight,
    compute_population_impact,
)
from scoring import (
    compute_scores,
    select_top_k_spaced,
    evaluate_justice_impact,
    priority_label,
    walking_minutes,
    describe_cell_reasons,
)

st.set_page_config(page_title="Mekânsal Adalet Analiz Motoru", layout="wide")

dark_mode = st.sidebar.toggle("🌙 Karanlık Mod", value=True)

if dark_mode:
    bg_color = "#0B1120"
    sidebar_bg = "#111827"
    card_bg = "#1E293B"
    border_color = "#334155"
    text_color = "#F8FAFC"
    muted_color = "#94A3B8"
else:
    bg_color = "#F8FAFC"
    sidebar_bg = "#FFFFFF"
    card_bg = "#FFFFFF"
    border_color = "#E2E8F0"
    text_color = "#0F172A"
    muted_color = "#64748B"

st.markdown(f"""
<style>
    .stApp {{
        background-color: {bg_color} !important;
        color: {text_color} !important;
    }}
    header[data-testid="stHeader"] {{
        background-color: {bg_color} !important;
    }}
    .block-container {{
        padding-top: 1.2rem;
        padding-bottom: 1.5rem;
        max-width: 1440px;
    }}
    section[data-testid="stSidebar"] {{
        background-color: {sidebar_bg} !important;
        border-right: 1px solid {border_color};
    }}
    h1, h2, h3, h4, p, label, .stMarkdown, .stRadio label, .stCheckbox label {{
        color: {text_color} !important;
    }}
    div[data-testid="stCaptionContainer"] p {{
        color: {muted_color} !important;
    }}
    /* Modern KPI Kartları */
    div[data-testid="stMetric"] {{
        background-color: {card_bg} !important;
        border: 1px solid {border_color} !important;
        border-radius: 12px;
        padding: 14px 18px;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.12);
    }}
    div[data-testid="stMetricLabel"] p,
    div[data-testid="stMetricLabel"] div {{
        font-size: 0.82rem;
        color: {muted_color} !important;
        font-weight: 500;
    }}
    div[data-testid="stMetricValue"] div {{
        font-size: 1.55rem;
        font-weight: 700;
        color: {text_color} !important;
    }}
    div[data-testid="stExpander"] {{
        background-color: {card_bg} !important;
        border: 1px solid {border_color} !important;
        border-radius: 10px;
    }}
    button[data-testid="stBaseButton-secondary"],
    div[data-testid="stDownloadButton"] button {{
        background-color: {card_bg} !important;
        color: {text_color} !important;
        border: 1px solid {border_color} !important;
        border-radius: 8px;
    }}
    iframe {{
        border-radius: 12px;
        border: 1px solid {border_color};
    }}
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def _cached_osm_fetch_raw(boundary_geojson_str: str, facility_type: str) -> str:
    b_gdf = gpd.read_file(io.StringIO(boundary_geojson_str))
    fac_gdf = fetch_osm_facilities(b_gdf, facility_type=facility_type)
    if len(fac_gdf) == 0:
        return ""
    return fac_gdf.to_json()

def cached_osm_fetch(boundary_geojson_str: str, facility_type: str) -> tuple[str | None, str | None]:
    try:
        return _cached_osm_fetch_raw(boundary_geojson_str, facility_type), None
    except Exception as exc:
        return None, str(exc)


@st.cache_data(show_spinner=False)
def cached_satellite_fetch(boundary_geojson_str: str) -> tuple[dict | None, dict | None, str | None]:
    try:
        b_gdf = gpd.read_file(io.StringIO(boundary_geojson_str))
        from sentinel_fetcher import fetch_satellite_layers
        rasters, meta = fetch_satellite_layers(b_gdf)
        return rasters, meta, None
    except Exception as exc:
        return None, None, str(exc)


@st.cache_data(show_spinner=False)
def cached_worldpop_fetch(boundary_geojson_str: str) -> tuple[bytes | None, dict | None, str | None]:
    try:
        b_gdf = gpd.read_file(io.StringIO(boundary_geojson_str))
        pop_bytes, meta = fetch_worldpop_layer(b_gdf)
        return pop_bytes, meta, None
    except Exception as exc:
        return None, None, str(exc)


@st.cache_data(show_spinner=False)
def cached_ai_inference(rgb_bytes: bytes, model_path_str: str) -> tuple[bytes | None, str | None]:
    try:
        from infer_seg import predict_geotiff_bytes
        mask_bytes = predict_geotiff_bytes(rgb_bytes, model_path=Path(model_path_str))
        return mask_bytes, None
    except Exception as exc:
        return None, str(exc)


@st.cache_data(show_spinner=False)
def cached_protected_green(boundary_wkt: str):
    from shapely import wkt
    b_gdf = gpd.GeoDataFrame(geometry=[wkt.loads(boundary_wkt)], crs="EPSG:4326")
    return fetch_protected_green_areas(b_gdf)


@st.cache_data(show_spinner=False)
def cached_slope_fetch(boundary_wkt: str) -> tuple[bytes | None, dict | None, str | None]:
    try:
        from shapely import wkt
        b_gdf = gpd.GeoDataFrame(geometry=[wkt.loads(boundary_wkt)], crs="EPSG:4326")
        from dem_fetcher import fetch_copernicus_slope
        slope_bytes, meta = fetch_copernicus_slope(b_gdf)
        return slope_bytes, meta, None
    except Exception as exc:
        return None, None, str(exc)


@st.cache_data(show_spinner=False)
def cached_isochrones(
    boundary_wkt: str,
    points_wkt_list: tuple[str, ...],
    walk_minutes: float,
    slope_bytes: bytes | None,
) -> tuple[gpd.GeoDataFrame, dict, str | None]:
    try:
        from shapely import wkt
        b_gdf = gpd.GeoDataFrame(geometry=[wkt.loads(boundary_wkt)], crs="EPSG:4326")
        p_gdf = gpd.GeoDataFrame(
            geometry=[wkt.loads(p) for p in points_wkt_list],
            crs="EPSG:4326",
        )
        from network_isochrone import compute_top_k_isochrones
        iso_gdf, summary = compute_top_k_isochrones(
            b_gdf, p_gdf, walk_minutes=walk_minutes, slope_bytes=slope_bytes
        )
        return iso_gdf, summary, None
    except Exception as exc:
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326"), {}, str(exc)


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
    auto_worldpop = st.checkbox(
        "Gerçek Nüfus Verisini Çek (WorldPop 100m)",
        value=False,
        help="WorldPop 100m Türkiye veri setinden her karedeki tahmini kişi sayısını çeker.",
    )
    auto_ai_seg = st.checkbox(
        "AI ile Boş Alanları Otomatik Tara (PyTorch U-Net)",
        value=False,
        help="Eğitilmiş U-Net modelini Sentinel-2 RGB görüntüsü üzerinde çalıştırıp uygun boş alanları tespit eder.",
    )

    with st.expander("Uydu / Nüfus / AI Katmanları (Manuel .tif)"):
        ndvi_tif = st.file_uploader("NDVI Raster (.tif)", type=["tif", "tiff"])
        ndbi_tif = st.file_uploader("NDBI Raster (.tif)", type=["tif", "tiff"])
        lst_tif = st.file_uploader("Yüzey Sıcaklığı / LST (.tif)", type=["tif", "tiff"])
        pop_tif = st.file_uploader("Nüfus Raster (.tif)", type=["tif", "tiff"])
        ai_mask_tif = st.file_uploader("Uygun Boş Alan - AI Maskesi (.tif)", type=["tif", "tiff"])

    st.header("2. Analiz Parametreleri")
    min_open_pct = st.slider(
        "Min. Boş Alan Şartı (%)" if is_simple else "Min. Uygun Boş Alan Eşiği (%)",
        0, 60, 20, step=5,
        help="Bu oranın altında boş alana sahip (tamamen bina/sokak dolu) kareler yeni tesis adayı olarak önerilmez.",
    )
    max_slope_pct = st.slider(
        "Maks. Arazi Eğimi (%)",
        min_value=5,
        max_value=35,
        value=15,
        step=1,
        help="Copernicus DEM (30m) verisine göre bu eğimin üzerindeki dik yamaçlar yapılaşmaya/tesise kapalı sayılır.",
    )
    show_isochrones = st.checkbox(
        "Gerçek Yaya Ağı İzokronu (10 dk — OSM + Tobler)",
        value=False,
        help="Önerilen noktalar için kuş uçuşu yerine gerçek OSM yaya yol ağı ve DEM eğimine duyarlı 10 dakikalık erişim poligonu çizer.",
    )
    cell_size = st.slider(
        "Harita Kare Boyutu (metre)" if is_simple else "Izgara Hücre Boyutu (metre)",
        100, 600, 250, step=50,
    )
    top_k = st.slider("Önerilecek Yeni Tesis Sayısı", 1, 10, 5)
    min_spacing = st.slider("Yeni Tesisler Arası Min. Mesafe (m)", 150, 1500, 500, step=50)

    st.header("3. Öncelik Ağırlıkları" if is_simple else "3. Adalet Modeli Ağırlıkları")
    weights = {
        "ndvi_deficit": st.slider("Yeşil Alan Azlığı" if is_simple else "Yeşil Alan Eksikliği (1 - NDVI)", 0.0, 1.0, 0.25),
        "ndbi": st.slider("Betonlaşma ve Bina Yoğunluğu" if is_simple else "Yapı Yoğunluğu (NDBI)", 0.0, 1.0, 0.20),
        "lst": st.slider("Yaz Sıcaklığı ve Gölge İhtiyacı" if is_simple else "Yüzey Sıcaklığı / Isı Adası (LST)", 0.0, 1.0, 0.10),
        "distance": st.slider("Mevcut Park/Tesise Uzaklık" if is_simple else "Mevcut Tesise Uzaklık (m)", 0.0, 1.0, 0.20),
        "suitability": st.slider("Yapım İçin Uygun Boş Alan" if is_simple else "Uygun Boş Alan (AI Katmanı)", 0.0, 1.0, 0.10),
    }
    pop_weight = st.slider(
        "Yaşayan Nüfus Yoğunluğu" if is_simple else "Nüfus Yoğunluğu (WorldPop)",
        0.0, 1.0, 0.15,
    )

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
            if not fac_json:
                facilities_gdf = gpd.GeoDataFrame({"name": [], "type": [], "geometry": []}, crs="EPSG:4326")
                fac_status_label = f"Gerçek OSM (0 adet — {facility_type} yok)"
                st.info(f"**Tesis Yoktur:** Seçilen çalışma alanı sınırları içinde OpenStreetMap kayıtlarına göre hiç **{facility_type}** bulunmamaktadır.")
            else:
                facilities_gdf = gpd.read_file(io.StringIO(fac_json))
                fac_status_label = f"Gerçek OSM ({len(facilities_gdf)} adet)"
        else:
            if st.button("OSM'yi Tekrar Dene"):
                _cached_osm_fetch_raw.clear()
                st.rerun()
            facilities_gdf = gpd.GeoDataFrame({"name": [], "type": [], "geometry": []}, crs="EPSG:4326")
            fac_status_label = "OSM Alınamadı (0 adet)"

boundary_wgs_json = boundary_gdf.to_crs(epsg=4326).to_json()

# Otomatik Sentinel-2 & Landsat çekimi (AI taraması için RGB gerektiğinde de çalışır)
sat_rasters: dict[str, bytes | None] = {"ndvi": None, "ndbi": None, "lst_norm": None, "rgb": None}
sat_meta: dict[str, str] = {}
if auto_satellite or (auto_ai_seg and ai_mask_tif is None):
    with status_box:
        with st.spinner("Sentinel-2 (NDVI/NDBI/RGB) ve Landsat (LST) uydu verileri çekiliyor..."):
            fetched_rasters, fetched_meta, sat_err = cached_satellite_fetch(boundary_wgs_json)
    status_box.empty()
    if sat_err is None and fetched_rasters is not None:
        sat_rasters = fetched_rasters
        sat_meta = fetched_meta or {}
    else:
        st.warning(f"Uydu verisi otomatik çekilemedi ({sat_err}). Simülasyon katmanları kullanılıyor.")

# Otomatik WorldPop nüfus çekimi
auto_pop_bytes = None
if auto_worldpop and pop_tif is None:
    with status_box:
        with st.spinner("WorldPop 100m nüfus verisi çekiliyor..."):
            fetched_pop, _, pop_err = cached_worldpop_fetch(boundary_wgs_json)
    status_box.empty()
    if pop_err is None and fetched_pop is not None:
        auto_pop_bytes = fetched_pop
    else:
        st.warning(f"WorldPop nüfus verisi alınamadı ({pop_err}). Simülasyon nüfus kullanılıyor.")

# Otomatik PyTorch U-Net AI Boş Alan Taraması
auto_ai_bytes = None
ai_model_used = None
if auto_ai_seg and ai_mask_tif is None:
    model_5band = Path("models/best_unet_5band.pth")
    model_3band = Path("models/best_unet_real.pth")
    if not model_3band.exists():
        model_3band = Path("models/best_unet.pth")

    if model_5band.exists() and sat_rasters.get("ms5") is not None:
        model_path = model_5band
        ai_input_bytes = sat_rasters["ms5"]
        model_label = f"PyTorch 5-Band Multispektral ({model_path.name})"
    elif model_3band.exists() and sat_rasters.get("rgb") is not None:
        model_path = model_3band
        ai_input_bytes = sat_rasters["rgb"]
        model_label = f"PyTorch U-Net ({model_path.name})"
    else:
        model_path = None
        ai_input_bytes = None
        model_label = None

    if ai_input_bytes is None:
        st.warning("AI taraması için Sentinel-2 görüntüsü veya eğitilmiş model bulunamadı; simülasyon kullanılıyor.")
    else:
        with status_box:
            with st.spinner("PyTorch 5-Band Multispektral AI uydu görüntüsünde uygun boş alanları tarıyor..."):
                pred_bytes, ai_err = cached_ai_inference(ai_input_bytes, str(model_path))
        status_box.empty()
        if ai_err is None and pred_bytes is not None:
            auto_ai_bytes = pred_bytes
            ai_model_used = model_label
        else:
            st.warning(f"AI segmentasyon çalıştırılamadı ({ai_err}). Simülasyon kullanılıyor.")

# Mevcut Park, Orman, Mezarlık ve Spor Sahalarını Mutlak Kısıt Olarak Dışla
if auto_ai_bytes is not None:
    with status_box:
        with st.spinner("Korunan park, orman ve su alanları (OSM) dışlanıyor..."):
            try:
                b_wkt = boundary_gdf.to_crs(epsg=4326).geometry.union_all().wkt
                protected_gdf = cached_protected_green(b_wkt)
                if not protected_gdf.empty:
                    from infer_seg import apply_exclusion_mask
                    auto_ai_bytes = apply_exclusion_mask(auto_ai_bytes, protected_gdf)
                    if ai_model_used:
                        ai_model_used += f" | {len(protected_gdf)} korunan yeşil/su alanı dışlandı"
            except Exception as ex:
                st.warning(f"Korunan alan dışlama hatası: {ex}")
slope_bytes = None
# Copernicus DEM (30m) Eğim Kısıtı
if auto_ai_bytes is not None:
    with status_box:
        with st.spinner(f"Copernicus DEM (30m) eğim analizi yapılıyor (>%{max_slope_pct} dışlanıyor)..."):
            b_wkt = boundary_gdf.to_crs(epsg=4326).geometry.union_all().wkt
            slope_bytes, slope_meta, slope_err = cached_slope_fetch(b_wkt)
            if slope_err is None and slope_bytes is not None:
                from infer_seg import apply_slope_mask
                auto_ai_bytes, steep_ratio = apply_slope_mask(auto_ai_bytes, slope_bytes, max_slope_pct)
                if ai_model_used:
                    ai_model_used += f" | Eğim >%{max_slope_pct} (%{steep_ratio:.1f} alan) dışlandı"
            elif slope_err:
                st.warning(f"DEM eğim verisi alınamadı: {slope_err}")
status_box.info("⏳ Analiz ızgarası, erişilebilirlik skorları ve harita hazırlanıyor...")

# Grid & Hibrit Özellik Çıkarımı
grid_utm = create_analysis_grid(boundary_gdf, cell_size_m=cell_size)
if len(grid_utm) == 0:
    st.error("Seçilen ızgara boyutu bu çalışma alanı için çok büyük. Sol panelden 'Harita Kare Boyutu' değerini küçültün.")
    st.stop()

facilities_utm = facilities_gdf.to_crs(grid_utm.crs) if len(facilities_gdf) > 0 else gpd.GeoDataFrame(geometry=[], crs=grid_utm.crs)

raster_map = {
    "ndvi": ndvi_tif.getvalue() if ndvi_tif else (sat_rasters.get("ndvi") if auto_satellite else None),
    "ndbi": ndbi_tif.getvalue() if ndbi_tif else (sat_rasters.get("ndbi") if auto_satellite else None),
    "lst_norm": lst_tif.getvalue() if lst_tif else (sat_rasters.get("lst_norm") if auto_satellite else None),
    "suitable_land_ratio": ai_mask_tif.getvalue() if ai_mask_tif else auto_ai_bytes,
}
grid_utm, source_status = attach_features_hybrid(grid_utm, facilities_utm, raster_bytes_map=raster_map)

pop_bytes_final = pop_tif.getvalue() if pop_tif else auto_pop_bytes
grid_utm, pop_status = attach_population_to_grid(grid_utm, pop_raster_bytes=pop_bytes_final)

scored_utm = compute_scores(grid_utm, weights)
scored_utm = apply_population_weight(scored_utm, weights, pop_weight)

ai_label = ai_model_used if ai_model_used else source_status["suitable_land_ratio"]
total_pop_str = f"{int(round(scored_utm['pop_count'].sum())):,}".replace(",", ".")
st.caption(
    f"**Aktif Veri Kaynakları:** Tesisler: `{fac_status_label}` | "
    f"NDVI: `{source_status['ndvi']}` | NDBI: `{source_status['ndbi']}` | "
    f"LST: `{source_status['lst_norm']}` | Nüfus: `{pop_status} (~{total_pop_str} kişi)` | "
    f"AI Uygun Alan: `{ai_label}`"
)
if sat_meta:
    s2_txt = sat_meta.get("sentinel2", "Bulunamadı")
    ls_txt = sat_meta.get("landsat", "Bulunamadı")
    st.caption(f"**Uydu Çekim Bilgisi:** Sentinel-2: `{s2_txt}` | Landsat-8/9: `{ls_txt}`")

min_suit_ratio = min_open_pct / 100.0
candidate_pool = scored_utm[scored_utm["suitable_land_ratio"] >= min_suit_ratio]
if len(candidate_pool) < top_k:
    st.info(
        f"%{min_open_pct} boş alan şartını sağlayan yeterli kare bulunamadı "
        f"({len(candidate_pool)} adet); en yüksek boş alan oranına sahip adaylar kullanıldı."
    )
    candidate_pool = scored_utm.sort_values("suitable_land_ratio", ascending=False).head(max(top_k * 5, 25))

top_biased = select_top_k_spaced(candidate_pool, "score_biased", k=top_k, min_spacing_m=min_spacing)
top_fair = select_top_k_spaced(candidate_pool, "score_fair", k=top_k, min_spacing_m=min_spacing)

if len(facilities_utm) > 0:
    impact_biased = evaluate_justice_impact(scored_utm, facilities_utm, top_biased)
    impact_fair = evaluate_justice_impact(scored_utm, facilities_utm, top_fair)
    pop_impact = compute_population_impact(scored_utm, impact_fair, impact_biased)

    c1, c2, c3, c4 = st.columns(4)
    if is_simple:
        walk_before = walking_minutes(impact_fair["mean_dist_before_m"])
        walk_after = walking_minutes(impact_fair["mean_dist_after_m"])
        if pop_impact:
            gained_fair_str = f"+{pop_impact['gained_fair']:,}".replace(",", ".")
            gained_biased_str = f"+{pop_impact['gained_biased']:,}".replace(",", ".")
            c1.metric("Başlangıçta 10 Dk Erişen Nüfus", f"%{pop_impact['pct_before']:.0f}")
            c2.metric(
                "Rant Odaklı Yaklaşım (10 Dk)",
                f"%{pop_impact['pct_after_biased']:.0f}",
                delta=f"{gained_biased_str} kişi",
            )
            c3.metric(
                "Adil Dağılım Yaklaşımı (10 Dk)",
                f"%{pop_impact['pct_after_fair']:.0f}",
                delta=f"{gained_fair_str} kişi",
            )
        else:
            c1.metric("Başlangıçta 10 Dk Yürüme Kapsaması", f"%{impact_fair['coverage_before_pct']:.0f}")
            c2.metric("Rant Odaklı Kapsama", f"%{impact_biased['coverage_after_pct']:.0f}")
            c3.metric("Adil Dağılım Kapsaması", f"%{impact_fair['coverage_after_pct']:.0f}")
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
        if pop_impact:
            gained_str = f"+{pop_impact['gained_fair']:,}".replace(",", ".")
            c4.metric(
                "Mod B Nüfus Kapsaması (<800m)",
                f"%{pop_impact['pct_after_fair']:.1f}",
                delta=f"{gained_str} kişi",
            )
        else:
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

from infer_seg import snap_cells_to_best_open_pixel
snapped_pts_wgs = snap_cells_to_best_open_pixel(selected_sites, raster_map.get("suitable_land_ratio"))
for rank, ((_, row), pt) in enumerate(zip(sites_wgs.iterrows(), snapped_pts_wgs), start=1):
    puan = row[score_field]
    seviye = priority_label(puan)
    dk = walking_minutes(row["dist_to_facility_m"])
    km_str = f"{row['dist_to_facility_m'] / 1000:.2f} km" if row["dist_to_facility_m"] >= 1000 else f"{row['dist_to_facility_m']:.0f} m"
    pop_cell = f"~{int(round(row['pop_count'])):,}".replace(",", ".")

    if is_simple:
        if is_fair_view:
            reason = describe_cell_reasons(row)
            body = (
                f"<b>{rank}. Öncelikli Nokta — {seviye} ({puan:.0f}/100)</b><br>"
                f"<b>Hücre Nüfusu:</b> {pop_cell} kişi<br>"
                f"<b>Ulaşım:</b> ~{dk} dk yürüme ({km_str})<br>"
                f"<b>Durum:</b> {reason}"
            )
        else:
            body = (
                f"<b>{rank}. Rant Odaklı Öneri ({puan:.0f}/100)</b><br>"
                f"<b>Hücre Nüfusu:</b> {pop_cell} kişi<br>"
                f"<b>Ulaşım:</b> Mevcut tesise ~{dk} dk ({km_str})<br>"
                f"<b>Neden:</b> Yüksek taşınmaz değeri ve mevcut yatırım yoğunluğu"
            )
    else:
        body = (
            f"<b>Öneri #{rank} | Skor: {puan:.1f}/100 ({seviye})</b><br>"
            f"Nüfus: {pop_cell} kişi | Uygun Alan: %{row['suitable_land_ratio']*100:.0f}<br>"
            f"NDVI: {row['ndvi']:.2f} | NDBI: {row['ndbi']:.2f} | LST: {row['lst_norm']:.2f}<br>"
            f"Mesafe: {row['dist_to_facility_m']:.0f} m (~{dk} dk)"
        )

    card_html = (
        "<div style='width:240px; max-width:240px; white-space:normal; "
        "word-wrap:break-word; font-size:12px; line-height:1.4;'>"
        f"{body}</div>"
    )
    short_tip = f"{rank}. Öncelikli Nokta ({puan:.0f}/100) — {pop_cell} kişi"

    folium.Marker(
        [pt.y, pt.x],
        tooltip=short_tip,
        popup=folium.Popup(card_html, max_width=270),
        icon=folium.Icon(color="red" if is_fair_view else "blue", icon="star"),
    ).add_to(m)
# Gerçek OSM Yaya Ağı + Tobler Eğim Duyarlı 10 Dk İzokron Katmanı
iso_summary = None
if show_isochrones and len(snapped_pts_wgs) > 0:
    with status_box:
        with st.spinner("OSM yaya ağı indiriliyor ve Tobler eğim düzeltmeli 10 dk izokronlar hesaplanıyor..."):
            b_wkt = boundary_gdf.to_crs(epsg=4326).geometry.union_all().wkt
            pts_wkt = tuple(pt.wkt for pt in snapped_pts_wgs)
            iso_gdf, iso_summary, iso_err = cached_isochrones(b_wkt, pts_wkt, 10.0, slope_bytes)

            if iso_err:
                st.warning(f"Yaya ağı izokronu hesaplanamadı: {iso_err}")
            elif not iso_gdf.empty:
                iso_layer = folium.FeatureGroup(name="Gerçek 10 Dk Yürüme İzokronu (OSM + Tobler)", show=True)
                folium.GeoJson(
                    iso_gdf.__geo_interface__,
                    style_function=lambda x: {
                        "fillColor": "#00E5FF",
                        "color": "#00B8D4",
                        "weight": 2,
                        "fillOpacity": 0.22,
                    },
                    tooltip=folium.GeoJsonTooltip(
                        fields=[
                            "point_rank",
                            "network_area_km2",
                            "euclidean_area_km2",
                            "network_efficiency_pct",
                            "mean_street_slope_pct",
                        ],
                        aliases=[
                            "Öneri Sırası:",
                            "Gerçek Yaya Erişim Alanı (km²):",
                            "Kuş Uçuşu Referans Alan (km²):",
                            "Ağ Erişim Verimliliği (%):",
                            "Ort. Sokak Eğimi (%):",
                        ],
                    ),
                ).add_to(iso_layer)
                
                iso_layer.add_to(m)
folium.LayerControl().add_to(m)

col_map, col_chart = st.columns([2, 1])
with col_map:
    if iso_summary:
        tobler_tag = "DEM + Tobler Eğim Düzeltmeli" if iso_summary.get("tobler_enabled") else "Düz Zemin OSM Ağı"
        st.caption(
            f"**Yaya Ağı Doğrulaması ({tobler_tag}):** "
            f"10 dk gerçek yaya erişim alanı ort. **{iso_summary['mean_network_area_km2']:.2f} km²** "
            f"(Kuş uçuşu referans: {iso_summary['euclidean_area_km2']:.2f} km² → "
            f"Ağ Verimliliği: **%{iso_summary['mean_efficiency_pct']:.1f}** | "
            f"Ort. sokak eğimi: **%{iso_summary['mean_street_slope_pct']:.1f}**)"
        )
    components.html(m.get_root().render(), height=540)

with col_chart:
    if impact_fair is not None:
        st.subheader("Yürüme Süresi Dağılımı" if is_simple else "Erişim Mesafesi Dağılımı")
        fig, ax = plt.subplots(figsize=(5, 4))
        if dark_mode:
            fig.patch.set_facecolor("#1E293B")
            ax.set_facecolor("#0F172A")
            ax.tick_params(colors="#CBD5E1")
            ax.xaxis.label.set_color("#E2E8F0")
            ax.yaxis.label.set_color("#E2E8F0")
            for spine in ax.spines.values():
                spine.set_color("#334155")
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

    export_cols = ["cell_id", "score_fair_100", "score_biased_100", "pop_count", "ndvi", "ndbi", "dist_to_facility_m", "geometry"]
    export_geojson = sites_wgs[export_cols].to_json()
    st.download_button(
        "Önerilen Noktaları GeoJSON İndir",
        data=export_geojson,
        file_name="onerilen_tesisler.geojson",
        mime="application/geo+json",
    )
    
    status_box.empty()
