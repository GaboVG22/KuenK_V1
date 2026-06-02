import io
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import folium
import matplotlib.pyplot as plt
from folium.plugins import Draw, Fullscreen, MeasureControl
from streamlit_folium import st_folium
from shapely.geometry import shape, LineString, Point, mapping

from src.hidro_kmz_core import (
    read_kmz_or_kml, parse_kml_features, classify_features, compute_basin_metrics,
    compute_contour_metrics, sample_line_profile, estimate_outlet_from_contours,
    detect_methods, profile_summary, HydrologyInputs, STANDARD_LAND_USES, project_geom,
    compute_hydrology, utm_epsg_from_lonlat
)
from src.hidro_report import generate_memoria_bytes

st.set_page_config(page_title="KMZ Hidrología de Cuencas", layout="wide", page_icon="🌧️")

st.title("Aplicación KMZ → Morfometría → Metodologías Hidrológicas")
st.caption("Versión 1.0 — lectura de cuenca/curvas/cauce, diagnóstico metodológico y memoria técnica profesional")

# -----------------------
# Sidebar inputs
# -----------------------
with st.sidebar:
    st.header("1. Entrada espacial")
    kmz_file = st.file_uploader("Archivo KMZ/KML de cuenca y curvas", type=["kmz", "kml"])
    channel_file = st.file_uploader("Cauce principal KMZ/KML opcional", type=["kmz", "kml"])
    use_demo = st.checkbox("Usar archivo demo Las Cardas si no subo KMZ", value=True)
    use_demo_hydrology = st.checkbox("Cargar datos hidrológicos demo para verificar funcionamiento", value=True)
    st.caption("Los datos demo permiten probar la app; no reemplazan datos oficiales de diseño.")

    st.header("2. Objetivo")
    objective = st.selectbox(
        "Objetivo del cálculo",
        [
            "Quebrada natural / descarga aluvial",
            "Atravieso / alcantarilla / baden",
            "Canal o conduccion",
            "Urbanizacion / aguas lluvias",
            "Embalse pequeno / regulacion",
            "Bocatoma",
            "Estudio comparativo preliminar",
        ],
        index=0,
    )
    project_name = st.text_input("Nombre del proyecto/cuenca", "Quebrada Las Cardas - demo" if use_demo else "Cuenca en análisis")

    st.header("3. Periodos de retorno")
    periods_default = st.multiselect("Seleccionar periodos", [2, 5, 10, 25, 50, 100], default=[10, 25, 50, 100])
    manual_T = st.text_input("Periodos manuales, separados por coma", "")

    st.header("4. Uso de suelo")
    land_use = st.selectbox("Uso de suelo estándar", list(STANDARD_LAND_USES.keys()))
    default_C = STANDARD_LAND_USES[land_use]["C"]
    default_CN = STANDARD_LAND_USES[land_use]["CN"]
    C = st.number_input("Coeficiente de escorrentía C", min_value=0.01, max_value=1.0, value=float(default_C), step=0.01)
    CN = st.number_input("Número de curva CN", min_value=30.0, max_value=99.0, value=float(default_CN), step=1.0)

    st.header("5. Lluvia de diseño")
    st.caption("Ingrese intensidades IDF o P24 por periodo. Deje vacío si no dispone del dato.")
    storm_duration_h = st.number_input("Duración tormenta para SCS/HUS (h)", min_value=0.25, max_value=72.0, value=24.0, step=0.25)

    st.header("6. Parámetros DGA/Verni-King")
    st.caption("Campos parametrizados. Use coeficientes oficiales/regionales o adoptados por especialista.")
    vk_k = st.text_input("Verni-King k", "")
    vk_m = st.text_input("Verni-King m", "")
    vk_n = st.text_input("Verni-King n", "")
    dga_qref = st.text_input("DGA-AC qref", "")
    dga_alpha = st.text_input("DGA-AC alpha", "")
    dga_kinst = st.text_input("DGA-AC Kinst", "")
    st.caption("Factores DGA-AC por periodo: ejemplo 10:1,25:1.3,50:1.55,100:1.8")
    dga_factors_text = st.text_input("DGA-AC F_T", "")

    has_fluvio = st.checkbox("Existe estación fluviométrica DGA representativa", value=False)



def create_basin_plot(basin_feature, contours, channel_geom, outlet_geom, epsg, out_path):
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=170)
    basin_m = project_geom(basin_feature.geometry, epsg)
    xb, yb = basin_m.exterior.xy
    ax.plot(xb, yb, linewidth=2, label="Cuenca")
    # Contours
    for c in contours[:800]:
        try:
            gm = project_geom(c.geometry, epsg)
            if gm.geom_type == "LineString":
                x, y = gm.xy
                ax.plot(x, y, linewidth=0.35, alpha=0.55)
            elif gm.geom_type == "MultiLineString":
                for g in gm.geoms:
                    x, y = g.xy
                    ax.plot(x, y, linewidth=0.35, alpha=0.55)
        except Exception:
            pass
    if channel_geom is not None:
        try:
            chm = project_geom(channel_geom, epsg)
            x, y = chm.xy
            ax.plot(x, y, linewidth=2.5, label="Cauce principal")
        except Exception:
            pass
    if outlet_geom is not None:
        try:
            pm = project_geom(outlet_geom, epsg)
            ax.scatter([pm.x], [pm.y], s=45, marker="o", label="Punto de descarga")
        except Exception:
            pass
    ax.set_title("Cuenca, curvas de nivel y elementos hidráulicos")
    ax.set_xlabel(f"UTM E (m) EPSG:{epsg}")
    ax.set_ylabel("UTM N (m)")
    ax.grid(True, alpha=0.25)
    ax.set_aspect("equal", adjustable="box")
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path

def parse_periods(defaults, manual_text):
    periods = set(float(x) for x in defaults)
    if manual_text.strip():
        for token in manual_text.replace(";", ",").split(","):
            token = token.strip()
            if token:
                try:
                    periods.add(float(token))
                except Exception:
                    pass
    return sorted(periods)


def parse_float_or_nan(x):
    try:
        if x is None or str(x).strip() == "":
            return np.nan
        return float(str(x).replace(",", "."))
    except Exception:
        return np.nan


def parse_factors(text):
    d = {}
    if not text.strip():
        return d
    for token in text.replace(";", ",").split(","):
        if ":" in token:
            k, v = token.split(":", 1)
            try:
                d[float(k.strip())] = float(v.strip().replace(",", "."))
            except Exception:
                pass
    return d

DEMO_KMZ_PATH = Path(__file__).parent / "data" / "Quebrada_Las_Cardas_2_1.kmz"
DEMO_INTENSITY = {10.0: 28.0, 25.0: 34.0, 50.0: 39.0, 100.0: 45.0}
DEMO_P24 = {10.0: 45.0, 25.0: 58.0, 50.0: 70.0, 100.0: 85.0}
DEMO_DGA_PARAMS = {"qref": 0.55, "alpha": 0.78, "kinst": 1.25, "factors": {10.0: 1.0, 25.0: 1.22, 50.0: 1.42, 100.0: 1.65}}
DEMO_VK_PARAMS = {"k": 0.018, "m": 1.15, "n": 0.82}

periods = parse_periods(periods_default, manual_T)

# Main body
if kmz_file is None:
    if use_demo and DEMO_KMZ_PATH.exists():
        st.info("No se subió KMZ. Se cargó automáticamente el archivo demo de Quebrada Las Cardas para verificar funcionamiento.")
        kmz_source = str(DEMO_KMZ_PATH)
        demo_active = True
    else:
        st.info("Suba un archivo KMZ/KML. Puede contener polígono de cuenca, curvas de nivel, cauce principal y punto de descarga.")
        st.markdown(
            """
            ### Flujo de trabajo
            1. Cargar KMZ/KML de cuenca y curvas de nivel.  
            2. Confirmar o dibujar eje del cauce principal.  
            3. Señalar punto de descarga o punto de control.  
            4. Seleccionar objetivo y periodos de retorno.  
            5. Ingresar uso de suelo, C, CN, IDF/P24 y parámetros regionales si existen.  
            6. Revisar métodos recomendados y resultados.  
            7. Descargar memoria técnica en Word.
            """
        )
        st.stop()
else:
    kmz_source = kmz_file
    demo_active = False

# Read and classify main KMZ
try:
    kml_text = read_kmz_or_kml(kmz_source)
    features = parse_kml_features(kml_text)
    classes = classify_features(features)
except Exception as e:
    st.error(f"No fue posible leer el KMZ/KML: {e}")
    st.stop()

basin_f = classes["basin"]
if basin_f is None:
    st.error("No se detectó polígono de cuenca en el archivo.")
    st.stop()

contours = classes["contours"]
channels = classes["channels"]
outlets = classes["outlets"]

# Separate channel file if uploaded
if channel_file is not None:
    try:
        ch_kml = read_kmz_or_kml(channel_file)
        ch_features = parse_kml_features(ch_kml)
        ch_classes = classify_features(ch_features)
        channels += ch_classes["channels"] + ch_classes["other_lines"]
        outlets += ch_classes["outlets"]
    except Exception as e:
        st.warning(f"No se pudo leer el archivo de cauce: {e}")

metrics = compute_basin_metrics(basin_f)
contour_metrics = compute_contour_metrics(contours)

# Map setup
center = [metrics.centroid_lat, metrics.centroid_lon]
m = folium.Map(location=center, zoom_start=13, tiles="OpenStreetMap")
Fullscreen().add_to(m)
MeasureControl(position='bottomleft').add_to(m)

# Basin
folium.GeoJson(mapping(basin_f.geometry), name="Cuenca", style_function=lambda x: {"fillColor":"#99ccff", "color":"blue", "weight":2, "fillOpacity":0.15}).add_to(m)
# Contours, limit to avoid overloading
for c in contours[:600]:
    z = np.nanmedian([v for v in c.z_values if abs(v)>0.001]) if c.z_values else np.nan
    folium.GeoJson(mapping(c.geometry), name=f"CN {z:.0f}" if np.isfinite(z) else "Curva", style_function=lambda x: {"color":"#6b6b6b", "weight":1, "fillOpacity":0}).add_to(m)
# Preloaded channels
for ch in channels:
    folium.GeoJson(mapping(ch.geometry), name="Cauce", style_function=lambda x: {"color":"#0077ff", "weight":4}).add_to(m)
# Outlets
for o in outlets:
    folium.Marker(location=[o.geometry.y, o.geometry.x], popup=o.name or "Punto de salida", icon=folium.Icon(color="red", icon="tint", prefix="fa")).add_to(m)

# Estimated outlet
estimated_outlet = estimate_outlet_from_contours(basin_f, contours)
if estimated_outlet is not None:
    folium.Marker(location=[estimated_outlet.y, estimated_outlet.x], popup="Salida probable por curva más baja", icon=folium.Icon(color="orange", icon="flag", prefix="fa")).add_to(m)

Draw(
    export=False,
    position="topleft",
    draw_options={
        "polyline": True,
        "polygon": False,
        "rectangle": False,
        "circle": False,
        "marker": True,
        "circlemarker": False,
    },
    edit_options={"edit": True},
).add_to(m)
folium.LayerControl().add_to(m)

st.subheader("Mapa de trabajo")
st.caption("Si el KMZ no trae cauce o punto de descarga, dibuje una polilínea para el cauce principal y un marcador para la descarga.")
map_data = st_folium(m, width=None, height=600, returned_objects=["all_drawings"])

# Drawn geometries
channel_geom = None
outlet_geom = None
if channels:
    # choose longest channel
    channel_geom = max([ch.geometry for ch in channels], key=lambda g: g.length)
if outlets:
    outlet_geom = outlets[0].geometry
elif estimated_outlet is not None:
    outlet_geom = estimated_outlet

if map_data and map_data.get("all_drawings"):
    for feat in map_data["all_drawings"]:
        try:
            geom = shape(feat["geometry"])
            if geom.geom_type == "LineString":
                channel_geom = geom
            elif geom.geom_type == "Point":
                outlet_geom = geom
        except Exception:
            pass

# Rainfall input table after periods determined
st.subheader("Datos de lluvia por periodo de retorno")
rain_rows = []
for T in periods:
    T_float = float(T)
    rain_rows.append({
        "T_anios": T,
        "Intensidad_IDF_mm_h": DEMO_INTENSITY.get(T_float, np.nan) if (demo_active and use_demo_hydrology) else np.nan,
        "P24_mm": DEMO_P24.get(T_float, np.nan) if (demo_active and use_demo_hydrology) else np.nan,
    })
rain_df = pd.DataFrame(rain_rows)
rain_edit = st.data_editor(rain_df, num_rows="dynamic", use_container_width=True, key="rain_table")
intensity_by_T = {float(r["T_anios"]): float(r["Intensidad_IDF_mm_h"]) for _, r in rain_edit.iterrows() if pd.notna(r["Intensidad_IDF_mm_h"])}
p24_by_T = {float(r["T_anios"]): float(r["P24_mm"]) for _, r in rain_edit.iterrows() if pd.notna(r["P24_mm"])}

# Profile
profile_df = pd.DataFrame()
if channel_geom is not None and contours:
    try:
        step = max(20.0, min(100.0, metrics.max_geom_length_km * 1000 / 150))
        profile_df = sample_line_profile(channel_geom, contours, metrics.epsg_utm, step_m=step)
    except Exception as e:
        st.warning(f"No fue posible generar perfil longitudinal: {e}")

prof_summary = profile_summary(metrics, contour_metrics, profile_df)

# Method detection
methods_df = detect_methods(
    metrics.area_km2,
    has_idf=len(intensity_by_T) > 0,
    has_p24=len(p24_by_T) > 0,
    has_contours=len(contours) > 0,
    has_channel=channel_geom is not None,
    has_fluvio=has_fluvio,
    region="Coquimbo",
    T_max=max(periods) if periods else 100,
)

# Hydrology inputs
vk_params = {"k": parse_float_or_nan(vk_k), "m": parse_float_or_nan(vk_m), "n": parse_float_or_nan(vk_n)}
dga_params = {"qref": parse_float_or_nan(dga_qref), "alpha": parse_float_or_nan(dga_alpha), "kinst": parse_float_or_nan(dga_kinst), "factors": parse_factors(dga_factors_text)}
if demo_active and use_demo_hydrology:
    if all(pd.isna(v) for v in vk_params.values()):
        vk_params = DEMO_VK_PARAMS.copy()
    if pd.isna(dga_params.get("qref")) and pd.isna(dga_params.get("alpha")) and pd.isna(dga_params.get("kinst")) and not dga_params.get("factors"):
        dga_params = DEMO_DGA_PARAMS.copy()
        st.warning("Modo demo: DGA-AC y Verni-King usan coeficientes demostrativos para verificar ejecución. Reemplazar por parámetros oficiales/regionales antes de diseño.")
hydro_inputs = HydrologyInputs(
    objective=objective,
    return_periods=periods,
    land_use=land_use,
    C=C,
    CN=CN,
    intensity_by_T=intensity_by_T,
    p24_by_T=p24_by_T,
    storm_duration_h=storm_duration_h,
    dga_ac_params=dga_params,
    verni_king_params=vk_params,
)
results_df, hydrographs = compute_hydrology(metrics, contour_metrics, profile_df, hydro_inputs)

# Layout outputs
col1, col2, col3 = st.columns(3)
col1.metric("Área cuenca", f"{metrics.area_km2:.3f} km²")
col1.metric("Perímetro", f"{metrics.perimeter_km:.3f} km")
col1.metric("Kc", f"{metrics.compactness_kc:.3f}")
col2.metric("Curvas detectadas", f"{contour_metrics.n_contours}")
col2.metric("Rango altimétrico", f"{contour_metrics.z_min}–{contour_metrics.z_max} m" if contour_metrics.z_min is not None else "—")
col2.metric("Equidistancia", f"{contour_metrics.equidistance_m} m" if contour_metrics.equidistance_m else "—")
col3.metric("Longitud hidráulica", f"{prof_summary['L_km']:.3f} km")
col3.metric("Pendiente media", f"{prof_summary['S_pct']:.2f} %" if pd.notna(prof_summary['S_pct']) else "—")
col3.metric("Tc Kirpich", f"{prof_summary['Tc_kirpich_min']:.1f} min" if pd.notna(prof_summary['Tc_kirpich_min']) else "—")

with st.expander("Parámetros morfométricos", expanded=True):
    st.dataframe(pd.DataFrame([metrics.__dict__]).T.rename(columns={0: "valor"}), use_container_width=True)

with st.expander("Curvas de nivel y perfil longitudinal", expanded=True):
    st.dataframe(pd.DataFrame([contour_metrics.__dict__]).T.rename(columns={0: "valor"}), use_container_width=True)
    if profile_df is not None and not profile_df.empty:
        st.line_chart(profile_df.set_index("dist_m")["cota_m"])
        st.dataframe(profile_df, use_container_width=True)
    else:
        st.info("No hay perfil longitudinal. Cargue o dibuje un cauce principal.")

with st.expander("Detector automático de metodologías", expanded=True):
    st.dataframe(methods_df, use_container_width=True)
    recommended = methods_df[methods_df["estado"].isin(["Verde", "Amarillo"])]
    if not recommended.empty:
        st.success("Metodologías recomendadas/condicionadas: " + ", ".join(recommended["metodo"].tolist()))

with st.expander("Resultados por metodología", expanded=True):
    st.dataframe(results_df, use_container_width=True)
    calc = results_df.dropna(subset=["Q_m3s"])
    if not calc.empty:
        pivot = calc.pivot_table(index="T_anios", columns="metodo", values="Q_m3s", aggfunc="first")
        st.line_chart(pivot)
    else:
        st.warning("Aún no hay caudales calculados. Ingrese intensidades IDF, P24 o parámetros regionales según corresponda.")

# Downloads
st.subheader("Memoria técnica")
notes = st.text_area("Notas del especialista para incorporar en la memoria", "")

if st.button("Generar memoria Word"):
    with st.spinner("Generando memoria técnica..."):
        with tempfile.TemporaryDirectory() as td:
            basin_img = os.path.join(td, "cuenca.png")
            create_basin_plot(basin_f, contours, channel_geom, outlet_geom, metrics.epsg_utm, basin_img)
            doc_bytes = generate_memoria_bytes(
                project_name=project_name,
                objective=objective,
                metrics=metrics.__dict__,
                contour_metrics=contour_metrics.__dict__,
                profile_summary=prof_summary,
                methods_df=methods_df,
                results_df=results_df,
                profile_df=profile_df,
                basin_image_path=basin_img,
                surface_image_path=None,
                notes=notes,
            )
        st.download_button(
            "Descargar memoria de cálculo .docx",
            data=doc_bytes,
            file_name=f"Memoria_Calculo_{project_name.replace(' ', '_')}.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )

# Raw export
st.download_button("Descargar resultados CSV", data=results_df.to_csv(index=False).encode("utf-8"), file_name="resultados_hidrologicos.csv", mime="text/csv")
