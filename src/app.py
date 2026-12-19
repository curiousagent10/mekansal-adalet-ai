import io
import json
import numpy as np
import geopandas as gpd
import folium
import matplotlib.pyplot as plt
import streamlit as st
from streamlit_folium import st_folium

from grid import create_analysis_grid
from indices import generate_demo_area_and_features, attach_synthetic_satellite_features
from scoring import compute_scores, select_top_k_spaced, evaluate_justice_impact

st.set_page_config(page_title="Mekânsal Adalet Analiz Motoru", layout="wide")
st.title("Mekânsal Adalet & Sosyal Donatı Yer Seçimi Motoru")

with st.sidebar:
    st.header("1. Veri Kaynağı")
    mode = st.radio("Çalışma Modu", ["Demo Verisi (Hızlı Test)", "Kendi GeoJSON Verimi Yükle"])

    boundary_file = None
    facilities_file = None
    if mode == "Kendi GeoJSON Verimi Yükle":
        boundary_file = st.file_uploader("Çalışma Alanı Sınırı (.geojson)", type=["geojson", "json"])
        facilities_file = st.file_uploader("Mevcut Park/Hastane Noktaları (.geojson)", type=["geojson", "json"])

    st.header("2. Analiz Parametreleri")
    cell_size = st.slider("Izgara Hücre Boyutu (metre)", 150, 600, 250, step=50)
    top_k = st.slider("Önerilecek Yeni Tesis Sayısı (K)", 1, 10, 5)
    min_spacing = st.slider("Yeni Tesisler Arası Min. Mesafe (m)", 250, 1500, 600, step=50)

    st.header("3. Adalet Modeli Ağırlıkları")
    weights = {
        "ndvi_deficit": st.slider("Yeşil Alan Eksikliği (1 - NDVI)", 0.0, 1.0, 0.30),
        "ndbi": st.slider("Yapı Yoğunluğu (NDBI)", 0.0, 1.0, 0.25),
        "lst": st.slider("Yüzey Sıcaklığı / Isı Adası", 0.0, 1.0, 0.15),
        "distance": st.slider("Mevcut Tesise Uzaklık", 0.0, 1.0, 0.20),
        "suitability": st.slider("Uygun Boş Alan (AI Katmanı)", 0.0, 1.0, 0.10),
    }

# Veri yükleme
if mode == "Demo Verisi (Hızlı Test)":
    boundary_gdf, facilities_gdf = generate_demo_area_and_features()
else:
    if boundary_file is None or facilities_file is None:
        st.info("Devam etmek için sol panelden sınır ve mevcut tesis GeoJSON dosyalarını yükleyin.")
        st.stop()
    boundary_gdf = gpd.read_file(io.BytesIO(boundary_file.getvalue()))
    facilities_gdf = gpd.read_file(io.BytesIO(facilities_file.getvalue()))

# Grid & Skorlama
grid_utm = create_analysis_grid(boundary_gdf, cell_size_m=cell_size)
facilities_utm = facilities_gdf.to_crs(grid_utm.crs)
grid_utm = attach_synthetic_satellite_features(grid_utm, facilities_utm)
scored_utm = compute_scores(grid_utm, weights)

top_biased = select_top_k_spaced(scored_utm, "score_biased", k=top_k, min_spacing_m=min_spacing)
top_fair = select_top_k_spaced(scored_utm, "score_fair", k=top_k, min_spacing_m=min_spacing)

impact_biased = evaluate_justice_impact(scored_utm, facilities_utm, top_biased)
impact_fair = evaluate_justice_impact(scored_utm, facilities_utm, top_fair)

# Metrik karşılaştırması
c1, c2, c3, c4 = st.columns(4)
c1.metric("Başlangıç Gini", f"{impact_fair['gini_before']:.3f}")
c2.metric("Mod A (Yanlı) Gini", f"{impact_biased['gini_after']:.3f}",
          delta=f"{impact_biased['gini_after'] - impact_biased['gini_before']:+.3f}", delta_color="inverse")
c3.metric("Mod B (Adaletli) Gini", f"{impact_fair['gini_after']:.3f}",
          delta=f"{impact_fair['gini_after'] - impact_fair['gini_before']:+.3f}", delta_color="inverse")
c4.metric("Adaletli Ort. Mesafe", f"{impact_fair['mean_dist_after_m']:.0f} m",
          delta=f"{impact_fair['mean_dist_after_m'] - impact_fair['mean_dist_before_m']:+.0f} m", delta_color="inverse")

# Harita Görünümü Seçimi
view_col = st.radio("Haritada Gösterilecek Skor Katmanı", ["Mod B: Mekânsal Adalet Skoru", "Mod A: Yanlı (Statüko) Skoru"], horizontal=True)
score_field = "score_fair" if "Adalet" in view_col else "score_biased"
selected_sites = top_fair if "Adalet" in view_col else top_biased

scored_wgs = scored_utm.to_crs(epsg=4326)
fac_wgs = facilities_utm.to_crs(epsg=4326)
sites_wgs = selected_sites.to_crs(epsg=4326)

center = [scored_wgs.geometry.centroid.y.mean(), scored_wgs.geometry.centroid.x.mean()]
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
    fill_color="YlOrRd" if score_field == "score_fair" else "PuBu",
    fill_opacity=0.65,
    line_opacity=0.2,
    legend_name=view_col,
).add_to(m)

for _, row in fac_wgs.iterrows():
    pt = row.geometry.centroid
    folium.CircleMarker([pt.y, pt.x], radius=6, color="green", fill=True, tooltip="Mevcut Tesis").add_to(m)

for rank, (_, row) in enumerate(sites_wgs.iterrows(), start=1):
    pt = row.geometry.centroid
    folium.Marker(
        [pt.y, pt.x],
        tooltip=f"Öneri #{rank} | Skor: {row[score_field]:.2f}",
        icon=folium.Icon(color="red" if score_field == "score_fair" else "blue", icon="star"),
    ).add_to(m)

col_map, col_chart = st.columns([2, 1])
with col_map:
    folium.LayerControl().add_to(m)
    st_folium(m, width=None, height=540)

with col_chart:
    st.subheader("Erişim Mesafesi Dağılımı")
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.hist(impact_fair["dist_before"], bins=20, alpha=0.45, label="Başlangıç")
    ax.hist(impact_biased["dist_after"], bins=20, alpha=0.45, label="Mod A (Yanlı)")
    ax.hist(impact_fair["dist_after"], bins=20, alpha=0.55, label="Mod B (Adaletli)")
    ax.set_xlabel("En Yakın Tesise Mesafe (m)")
    ax.set_ylabel("Hücre Sayısı")
    ax.legend()
    st.pyplot(fig)

    # GeoJSON dışa aktarım
    export_geojson = sites_wgs[["cell_id", "score_fair", "score_biased", "ndvi", "ndbi", "dist_to_facility_m", "geometry"]].to_json()
    st.download_button("Önerilen Noktaları GeoJSON İndir", data=export_geojson, file_name="onerilen_tesisler.geojson", mime="application/geo+json")