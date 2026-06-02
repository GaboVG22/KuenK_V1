"""
Nucleo GIS-hidrologico para aplicacion KMZ -> morfometria -> metodologias hidrologicas.
Disenado para operar con KMZ/KML que contengan poligono de cuenca, curvas de nivel 3D,
eje de cauce y punto de descarga, o con estos ultimos dibujados/cargados por separado.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple
import io
import math
import os
import re
import tempfile
import zipfile
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from shapely.geometry import Polygon, LineString, Point, shape, mapping
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform
from pyproj import CRS, Transformer


# -------------------------------
# Data classes
# -------------------------------
@dataclass
class Feature:
    ftype: str
    name: str
    description: str
    geometry: BaseGeometry
    z_values: List[float]
    properties: Dict[str, Any]

@dataclass
class BasinMetrics:
    area_km2: float
    area_ha: float
    perimeter_km: float
    centroid_lon: float
    centroid_lat: float
    epsg_utm: int
    max_geom_length_km: float
    bbox_length_km: float
    bbox_width_km: float
    mean_width_km: float
    compactness_kc: float
    form_factor: float
    elongation_ratio: float

@dataclass
class ContourMetrics:
    n_contours: int
    n_levels: int
    z_min: Optional[float]
    z_max: Optional[float]
    equidistance_m: Optional[float]
    n_vertices: int

@dataclass
class HydrologyInputs:
    objective: str
    return_periods: List[float]
    land_use: str
    C: float
    CN: float
    intensity_by_T: Dict[float, float]
    p24_by_T: Dict[float, float]
    storm_duration_h: float
    dga_ac_params: Dict[str, Any]
    verni_king_params: Dict[str, Any]


# -------------------------------
# KML/KMZ parsing
# -------------------------------

def read_kmz_or_kml(file_input: Any) -> str:
    """Return KML text from path, bytes, BytesIO, KMZ or KML."""
    if isinstance(file_input, (str, os.PathLike)):
        with open(file_input, "rb") as f:
            data = f.read()
        fname = str(file_input).lower()
    elif isinstance(file_input, bytes):
        data = file_input
        fname = "uploaded"
    else:
        data = file_input.read()
        fname = getattr(file_input, "name", "uploaded").lower()

    # KMZ signature: zip
    if zipfile.is_zipfile(io.BytesIO(data)) or fname.endswith(".kmz"):
        with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
            kml_names = [n for n in zf.namelist() if n.lower().endswith(".kml")]
            if not kml_names:
                raise ValueError("El KMZ no contiene archivo .kml interno.")
            # prefer doc.kml if present
            kml_name = "doc.kml" if "doc.kml" in kml_names else kml_names[0]
            return zf.read(kml_name).decode("utf-8", errors="replace")
    else:
        return data.decode("utf-8", errors="replace")


def _strip_ns(tag: str) -> str:
    return tag.split("}")[-1]


def _text_or_empty(node: Optional[ET.Element]) -> str:
    return "" if node is None or node.text is None else node.text.strip()


def _find_first(parent: ET.Element, tag: str) -> Optional[ET.Element]:
    for child in parent.iter():
        if _strip_ns(child.tag) == tag:
            return child
    return None


def _find_all(parent: ET.Element, tag: str) -> List[ET.Element]:
    return [child for child in parent.iter() if _strip_ns(child.tag) == tag]


def parse_coordinates(coord_text: str) -> Tuple[List[Tuple[float, float]], List[float]]:
    coords = []
    zs = []
    if not coord_text:
        return coords, zs
    for token in coord_text.replace("\n", " ").replace("\t", " ").split():
        parts = token.split(",")
        if len(parts) >= 2:
            try:
                lon = float(parts[0]); lat = float(parts[1])
                z = float(parts[2]) if len(parts) >= 3 and parts[2] != "" else 0.0
                coords.append((lon, lat)); zs.append(z)
            except ValueError:
                continue
    return coords, zs


def _extract_extended_data(pm: ET.Element) -> Dict[str, Any]:
    props = {}
    for data in _find_all(pm, "Data"):
        key = data.attrib.get("name", "")
        val_node = _find_first(data, "value")
        if key:
            props[key] = _text_or_empty(val_node)
    # SimpleData
    for data in _find_all(pm, "SimpleData"):
        key = data.attrib.get("name", "")
        if key:
            props[key] = _text_or_empty(data)
    return props


def elevation_from_text(name: str, description: str, props: Dict[str, Any]) -> Optional[float]:
    """Try to infer elevation from name/description/properties."""
    candidate_texts = [name or "", description or ""] + [str(v) for v in props.values()]
    # Prefer fields with common names
    for k, v in props.items():
        if re.search(r"cota|elev|z|altura|nivel", str(k), flags=re.I):
            m = re.search(r"-?\d+(?:[\.,]\d+)?", str(v))
            if m:
                return float(m.group(0).replace(",", "."))
    for txt in candidate_texts:
        # Examples: CN_500, Cota 520, Elev_1000, curva=560
        patterns = [
            r"(?:CN|COTA|ELEV|ALT|Z|NIVEL)[_\s:=\-]*(-?\d+(?:[\.,]\d+)?)",
            r"(-?\d+(?:[\.,]\d+)?)\s*(?:m|msnm|m\.s\.n\.m\.)",
        ]
        for pat in patterns:
            m = re.search(pat, txt, flags=re.I)
            if m:
                return float(m.group(1).replace(",", "."))
    return None


def parse_kml_features(kml_text: str) -> List[Feature]:
    root = ET.fromstring(kml_text.encode("utf-8"))
    placemarks = [el for el in root.iter() if _strip_ns(el.tag) == "Placemark"]
    features: List[Feature] = []

    for pm in placemarks:
        name = _text_or_empty(_find_first(pm, "name"))
        description = _text_or_empty(_find_first(pm, "description"))
        props = _extract_extended_data(pm)

        # Polygons
        for poly_el in _find_all(pm, "Polygon"):
            rings = _find_all(poly_el, "LinearRing")
            if not rings:
                continue
            outer_coords_el = _find_first(rings[0], "coordinates")
            coords, zs = parse_coordinates(_text_or_empty(outer_coords_el))
            if len(coords) >= 4:
                # remove duplicate closes not harmful
                try:
                    geom = Polygon(coords)
                    if geom.is_valid and not geom.is_empty:
                        features.append(Feature("polygon", name, description, geom, zs, props.copy()))
                except Exception:
                    pass

        # Linestrings
        for line_el in _find_all(pm, "LineString"):
            coords_el = _find_first(line_el, "coordinates")
            coords, zs = parse_coordinates(_text_or_empty(coords_el))
            if len(coords) >= 2:
                try:
                    geom = LineString(coords)
                    if geom.is_valid and not geom.is_empty:
                        elev = elevation_from_text(name, description, props)
                        if elev is not None and (not zs or max(abs(z) for z in zs) == 0):
                            zs = [elev] * len(coords)
                        features.append(Feature("line", name, description, geom, zs, props.copy()))
                except Exception:
                    pass

        # Points
        for pt_el in _find_all(pm, "Point"):
            coords_el = _find_first(pt_el, "coordinates")
            coords, zs = parse_coordinates(_text_or_empty(coords_el))
            if coords:
                geom = Point(coords[0])
                features.append(Feature("point", name, description, geom, zs, props.copy()))
    return features


def classify_features(features: List[Feature]) -> Dict[str, Any]:
    polygons = [f for f in features if f.ftype == "polygon"]
    lines = [f for f in features if f.ftype == "line"]
    points = [f for f in features if f.ftype == "point"]

    basin = max(polygons, key=lambda f: f.geometry.area) if polygons else None

    contour_lines = []
    channel_lines = []
    other_lines = []
    channel_patterns = r"cauce|eje|hidraul|thalweg|talweg|rio|río|quebrada|main|canal|estero"
    for f in lines:
        z_nonzero = [z for z in f.z_values if abs(z) > 0.001]
        is_contour_by_z = len(z_nonzero) >= 2 and np.nanstd(z_nonzero) < 0.5
        is_channel_by_name = bool(re.search(channel_patterns, f.name or "", re.I))
        if is_channel_by_name and not is_contour_by_z:
            channel_lines.append(f)
        elif is_contour_by_z:
            contour_lines.append(f)
        elif is_channel_by_name:
            channel_lines.append(f)
        else:
            other_lines.append(f)

    outlet_points = []
    outlet_pat = r"salida|descarga|control|outlet|punto.*control|exutorio"
    for f in points:
        if re.search(outlet_pat, f.name or "", re.I):
            outlet_points.append(f)

    return {
        "basin": basin,
        "polygons": polygons,
        "contours": contour_lines,
        "channels": channel_lines,
        "points": points,
        "outlets": outlet_points,
        "other_lines": other_lines,
    }


# -------------------------------
# GIS and metrics
# -------------------------------

def utm_epsg_from_lonlat(lon: float, lat: float) -> int:
    zone = int(math.floor((lon + 180) / 6) + 1)
    return (32700 if lat < 0 else 32600) + zone


def project_geom(geom: BaseGeometry, epsg: int) -> BaseGeometry:
    transformer = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    return transform(transformer.transform, geom)


def inverse_project_point(point: Point, epsg: int) -> Point:
    transformer = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
    return transform(transformer.transform, point)


def max_distance_between_hull_vertices(poly_m: Polygon) -> float:
    hull = poly_m.convex_hull
    coords = list(hull.exterior.coords)
    if len(coords) <= 1:
        return 0.0
    arr = np.array(coords)
    # O(n^2) acceptable for hull vertices in normal KMZ
    maxd2 = 0.0
    n = len(arr)
    for i in range(n):
        dx = arr[i+1:, 0] - arr[i, 0]
        dy = arr[i+1:, 1] - arr[i, 1]
        if len(dx):
            d2 = np.max(dx*dx + dy*dy)
            if d2 > maxd2:
                maxd2 = d2
    return float(math.sqrt(maxd2))


def compute_basin_metrics(basin_feature: Feature) -> BasinMetrics:
    basin = basin_feature.geometry
    centroid = basin.centroid
    epsg = utm_epsg_from_lonlat(centroid.x, centroid.y)
    basin_m = project_geom(basin, epsg)
    area_m2 = basin_m.area
    perimeter_m = basin_m.length
    max_len_m = max_distance_between_hull_vertices(basin_m)
    minx, miny, maxx, maxy = basin_m.bounds
    bbox_length_m = max(maxx - minx, maxy - miny)
    bbox_width_m = min(maxx - minx, maxy - miny)

    A = area_m2 / 1e6
    P = perimeter_m / 1000
    L = max_len_m / 1000 if max_len_m > 0 else np.nan
    mean_width = A / L if L and L > 0 else np.nan
    kc = P / (2 * math.sqrt(math.pi * A)) if A > 0 else np.nan
    ff = A / (L ** 2) if L and L > 0 else np.nan
    re = (2 * math.sqrt(A / math.pi) / L) if L and L > 0 else np.nan

    return BasinMetrics(
        area_km2=A,
        area_ha=area_m2 / 10000,
        perimeter_km=P,
        centroid_lon=centroid.x,
        centroid_lat=centroid.y,
        epsg_utm=epsg,
        max_geom_length_km=L,
        bbox_length_km=bbox_length_m / 1000,
        bbox_width_km=bbox_width_m / 1000,
        mean_width_km=mean_width,
        compactness_kc=kc,
        form_factor=ff,
        elongation_ratio=re,
    )


def contour_elevation(feature: Feature) -> Optional[float]:
    z_nonzero = [z for z in feature.z_values if abs(z) > 0.001]
    if z_nonzero and np.nanstd(z_nonzero) < 0.5:
        return float(np.nanmedian(z_nonzero))
    elev = elevation_from_text(feature.name, feature.description, feature.properties)
    return elev


def compute_contour_metrics(contours: List[Feature]) -> ContourMetrics:
    elevations = []
    n_vertices = 0
    for c in contours:
        z = contour_elevation(c)
        if z is not None:
            elevations.append(round(float(z), 3))
        n_vertices += len(c.geometry.coords)
    uniq = sorted(set(elevations))
    diffs = np.diff(uniq) if len(uniq) > 1 else []
    eq = float(pd.Series(diffs).mode().iloc[0]) if len(diffs) else None
    return ContourMetrics(
        n_contours=len(contours),
        n_levels=len(uniq),
        z_min=min(uniq) if uniq else None,
        z_max=max(uniq) if uniq else None,
        equidistance_m=eq,
        n_vertices=n_vertices,
    )


def contours_to_points(contours: List[Feature], epsg: int, within: Optional[Polygon] = None) -> Tuple[np.ndarray, np.ndarray]:
    xy = []
    z = []
    for c in contours:
        elev = contour_elevation(c)
        if elev is None:
            continue
        geom_m = project_geom(c.geometry, epsg)
        if within is not None:
            inter = geom_m.intersection(within)
            geoms = []
            if inter.is_empty:
                continue
            if inter.geom_type == "LineString":
                geoms = [inter]
            elif inter.geom_type == "MultiLineString":
                geoms = list(inter.geoms)
            else:
                geoms = [geom_m]
        else:
            geoms = [geom_m]
        for g in geoms:
            if hasattr(g, "coords"):
                for x, y in g.coords:
                    xy.append((x, y)); z.append(elev)
    return np.array(xy, dtype=float), np.array(z, dtype=float)


def idw_interpolate(points_xy: np.ndarray, values_z: np.ndarray, query_xy: np.ndarray, k: int = 8, power: float = 2.0) -> np.ndarray:
    if len(points_xy) == 0:
        return np.full(len(query_xy), np.nan)
    k = min(k, len(points_xy))
    tree = cKDTree(points_xy)
    dist, idx = tree.query(query_xy, k=k)
    if k == 1:
        return values_z[idx]
    dist = np.where(dist < 1e-6, 1e-6, dist)
    w = 1 / (dist ** power)
    vals = values_z[idx]
    return np.sum(w * vals, axis=1) / np.sum(w, axis=1)


def sample_line_profile(channel: LineString, contours: List[Feature], epsg: int, step_m: float = 50.0) -> pd.DataFrame:
    channel_m = project_geom(channel, epsg)
    length = channel_m.length
    if length == 0:
        return pd.DataFrame()
    xy_cont, z_cont = contours_to_points(contours, epsg)
    distances = np.arange(0, length + step_m, step_m)
    if distances[-1] > length:
        distances[-1] = length
    pts = [channel_m.interpolate(float(d)) for d in distances]
    qxy = np.array([(p.x, p.y) for p in pts])
    z = idw_interpolate(xy_cont, z_cont, qxy, k=10, power=2.0) if len(xy_cont) else np.full(len(qxy), np.nan)
    return pd.DataFrame({"dist_m": distances, "cota_m": z})


def estimate_outlet_from_contours(basin_feature: Feature, contours: List[Feature]) -> Optional[Point]:
    """Approximate outlet as point where lowest contour is closest/intersects basin boundary."""
    if not contours:
        return None
    elevations = [(contour_elevation(c), c) for c in contours]
    elevations = [(z, c) for z, c in elevations if z is not None]
    if not elevations:
        return None
    zmin = min(z for z, _ in elevations)
    low_contours = [c for z, c in elevations if abs(z - zmin) < 0.01]
    boundary = basin_feature.geometry.boundary
    candidates = []
    for c in low_contours:
        inter = c.geometry.intersection(boundary)
        if not inter.is_empty:
            if inter.geom_type == "Point": candidates.append(inter)
            elif inter.geom_type == "MultiPoint": candidates.extend(list(inter.geoms))
            elif inter.geom_type in ["LineString", "MultiLineString"]:
                # fallback to representative point
                candidates.append(inter.representative_point())
        else:
            # closest point by scanning vertices
            for lon, lat in c.geometry.coords:
                p = Point(lon, lat)
                candidates.append(p)
    if not candidates:
        return None
    # choose candidate nearest to basin boundary if not exact
    best = min(candidates, key=lambda p: p.distance(boundary))
    return best


# -------------------------------
# Method detection and hydrology
# -------------------------------

OBJECTIVES = [
    "Quebrada natural / descarga aluvial",
    "Atravieso / alcantarilla / baden",
    "Canal o conduccion",
    "Urbanizacion / aguas lluvias",
    "Embalse pequeno / regulacion",
    "Bocatoma",
    "Estudio comparativo preliminar",
]

STANDARD_LAND_USES = {
    "Matorral natural / suelo semiárido": {"C": 0.45, "CN": 74},
    "Ladera con roca y suelo delgado": {"C": 0.65, "CN": 82},
    "Zona agrícola / terrazas": {"C": 0.35, "CN": 70},
    "Urbano baja densidad": {"C": 0.65, "CN": 85},
    "Urbano impermeable": {"C": 0.85, "CN": 92},
    "Personalizado": {"C": 0.45, "CN": 75},
}


def time_of_concentration_kirpich(L_m: float, S: float) -> float:
    if L_m <= 0 or S <= 0:
        return np.nan
    return 0.0195 * (L_m ** 0.77) * (S ** -0.385)  # min


def time_of_concentration_giandotti(A_km2: float, L_km: float, H_m: float) -> float:
    if A_km2 <= 0 or L_km <= 0 or H_m <= 0:
        return np.nan
    return (4 * math.sqrt(A_km2) + 1.5 * L_km) / (0.8 * math.sqrt(H_m)) * 60  # h -> min approx


def detect_methods(A_km2: float, has_idf: bool, has_p24: bool, has_contours: bool, has_channel: bool, has_fluvio: bool, region: str = "Coquimbo", T_max: float = 100) -> pd.DataFrame:
    rows = []
    def add(m, estado, prioridad, motivo):
        rows.append({"metodo": m, "estado": estado, "prioridad": prioridad, "motivo": motivo})

    if A_km2 <= 20 and has_idf:
        add("Racional", "Verde", "Principal", "Area <= 20 km² e intensidad IDF disponible.")
    elif A_km2 <= 25:
        add("Racional", "Amarillo", "Contraste", "Area cercana al umbral de aplicabilidad; usar con cautela.")
    else:
        add("Racional", "Rojo", "No principal", "Area superior al rango recomendable para racional simple.")

    if A_km2 <= 30 and has_idf:
        add("Racional modificado", "Amarillo", "Complementario", "Permite hidrograma simplificado y volumen aproximado.")
    else:
        add("Racional modificado", "Gris", "Condicionado", "Requiere intensidad o lluvia de diseño temporalizada.")

    if has_contours and has_channel and (has_p24 or has_idf):
        add("HUS sintético", "Verde", "Principal", "Hay morfometría, cauce y lluvia suficiente para hidrograma.")
    elif A_km2 > 20:
        add("HUS sintético", "Amarillo", "Principal condicionado", "Recomendable para cuenca mediana; faltan cauce o lluvia.")
    else:
        add("HUS sintético", "Gris", "Complementario", "Aplicable si se requiere hidrograma.")

    if 20 <= A_km2 <= 10000 and T_max <= 100:
        add("DGA-AC parametrizado", "Verde", "Principal DGA", "Rango general compatible; requiere coeficientes/factores oficiales.")
    elif A_km2 < 20:
        add("DGA-AC parametrizado", "Amarillo", "Contraste", "Area menor al rango típico; usar solo como contraste si corresponde.")
    else:
        add("DGA-AC parametrizado", "Gris", "Condicionado", "Revisar area, region y periodo de retorno.")

    if 20 <= A_km2 <= 10000 and has_p24:
        add("Verni-King modificado parametrizado", "Verde", "Principal DGA", "Area compatible y P24 disponible; requiere coeficientes oficiales.")
    elif 20 <= A_km2 <= 10000:
        add("Verni-King modificado parametrizado", "Amarillo", "Condicionado", "Aplicable si se ingresa P24 y coeficientes regionales.")
    else:
        add("Verni-King modificado parametrizado", "Gris", "Condicionado", "Revisar rango o informacion pluviometrica.")

    if has_p24:
        add("SCS-CN", "Amarillo", "Complementario", "Util para volumen e hidrograma con CN y tormenta de diseño.")
    else:
        add("SCS-CN", "Gris", "Condicionado", "Requiere precipitacion de evento P24 o hietograma.")

    if has_fluvio:
        add("Analisis fluviometrico / transposicion", "Verde", "Principal si hay serie", "Existe estacion/serie representativa a validar.")
    else:
        add("Analisis fluviometrico / transposicion", "Gris", "Referencia", "Requiere estacion DGA representativa o cuenca vecina comparable.")

    return pd.DataFrame(rows)


def rational_q(C: float, I_mm_h: float, A_km2: float) -> float:
    return 0.278 * C * I_mm_h * A_km2


def scs_effective_precip(P_mm: float, CN: float) -> float:
    if CN <= 0 or CN >= 100:
        return np.nan
    S = 25400.0 / CN - 254.0
    Ia = 0.2 * S
    if P_mm <= Ia:
        return 0.0
    return (P_mm - Ia) ** 2 / (P_mm + 0.8 * S)


def scs_peak_q(A_km2: float, Pe_mm: float, Tc_h: float, storm_duration_h: float) -> float:
    # SCS unit hydrograph: Qp = 0.208 A Pe / Tp, with A km2, Pe mm, Tp hours, Q m3/s
    Tp = max(storm_duration_h / 2.0 + 0.6 * Tc_h, 0.01)
    return 0.208 * A_km2 * Pe_mm / Tp


def hydrograph_triangular(Qp: float, tp_h: float, tb_h: Optional[float] = None, n: int = 80) -> pd.DataFrame:
    if tb_h is None:
        tb_h = max(2.67 * tp_h, tp_h * 2.0)
    t = np.linspace(0, tb_h, n)
    q = np.where(t <= tp_h, Qp * t / max(tp_h, 1e-6), Qp * (1 - (t - tp_h) / max(tb_h - tp_h, 1e-6)))
    q = np.maximum(q, 0)
    return pd.DataFrame({"tiempo_h": t, "caudal_m3s": q})


def compute_hydrology(metrics: BasinMetrics, contour_metrics: ContourMetrics, profile_df: pd.DataFrame, inputs: HydrologyInputs) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    A = metrics.area_km2
    # Determine L and H from profile if available, else from geometry and contours
    if profile_df is not None and len(profile_df) >= 2 and profile_df["cota_m"].notna().any():
        L_m = float(profile_df["dist_m"].max())
        z0 = float(profile_df["cota_m"].iloc[0])
        z1 = float(profile_df["cota_m"].iloc[-1])
        H_m = abs(z0 - z1)
        z_high = max(z0, z1)
        z_low = min(z0, z1)
    else:
        L_m = metrics.max_geom_length_km * 1000
        H_m = (contour_metrics.z_max - contour_metrics.z_min) if contour_metrics.z_min is not None and contour_metrics.z_max is not None else np.nan
        z_high = contour_metrics.z_max or np.nan
        z_low = contour_metrics.z_min or np.nan
    S = H_m / L_m if L_m and L_m > 0 and H_m and H_m > 0 else np.nan
    Tc_min = time_of_concentration_kirpich(L_m, S) if not np.isnan(S) else np.nan
    Tc_h = Tc_min / 60.0 if not np.isnan(Tc_min) else 1.0

    rows = []
    hydros = {}
    for T in inputs.return_periods:
        I = inputs.intensity_by_T.get(float(T), np.nan)
        P24 = inputs.p24_by_T.get(float(T), np.nan)
        # Racional
        if not np.isnan(I):
            Qr = rational_q(inputs.C, I, A)
            rows.append({"T_anios": T, "metodo": "Racional", "Q_m3s": Qr, "estado": "Calculado", "observacion": "Q=0,278*C*I*A"})
            hydros[f"Racional modificado T{T}"] = hydrograph_triangular(Qr, Tc_h, max(3*Tc_h, inputs.storm_duration_h if inputs.storm_duration_h>0 else 3*Tc_h))
            rows.append({"T_anios": T, "metodo": "Racional modificado", "Q_m3s": Qr, "estado": "Calculado", "observacion": "Hidrograma triangular simplificado con Q racional"})
        else:
            rows.append({"T_anios": T, "metodo": "Racional", "Q_m3s": np.nan, "estado": "Pendiente", "observacion": "Falta intensidad IDF I(T,Tc)"})
            rows.append({"T_anios": T, "metodo": "Racional modificado", "Q_m3s": np.nan, "estado": "Pendiente", "observacion": "Falta intensidad IDF o lluvia temporalizada"})

        # SCS-CN and HUS simplificado
        if not np.isnan(P24):
            Pe = scs_effective_precip(P24, inputs.CN)
            Qscs = scs_peak_q(A, Pe, Tc_h, inputs.storm_duration_h)
            rows.append({"T_anios": T, "metodo": "SCS-CN", "Q_m3s": Qscs, "estado": "Calculado", "observacion": f"Pe={Pe:.2f} mm; Qp=0,208*A*Pe/Tp"})
            hydros[f"SCS-CN T{T}"] = hydrograph_triangular(Qscs, max(inputs.storm_duration_h/2+0.6*Tc_h, Tc_h), None)
            # HUS sintético, using Pe and synthetic triangular UH; identical peak factor but separate label
            Qhus = Qscs
            rows.append({"T_anios": T, "metodo": "HUS sintético", "Q_m3s": Qhus, "estado": "Calculado", "observacion": "HUS triangular sintético parametrizado desde Pe y Tc"})
            hydros[f"HUS T{T}"] = hydrograph_triangular(Qhus, max(inputs.storm_duration_h/2+0.6*Tc_h, Tc_h), None)
        else:
            rows.append({"T_anios": T, "metodo": "SCS-CN", "Q_m3s": np.nan, "estado": "Pendiente", "observacion": "Falta P24,T o hietograma"})
            rows.append({"T_anios": T, "metodo": "HUS sintético", "Q_m3s": np.nan, "estado": "Pendiente", "observacion": "Falta P24,T o hietograma"})

        # Verni-King parametrized: Q = k * P24^m * A^n
        vk = inputs.verni_king_params or {}
        k = vk.get("k", np.nan); m = vk.get("m", np.nan); n = vk.get("n", np.nan)
        if not np.isnan(P24) and all([pd.notna(k), pd.notna(m), pd.notna(n)]):
            Qvk = float(k) * (float(P24) ** float(m)) * (A ** float(n))
            rows.append({"T_anios": T, "metodo": "Verni-King modificado parametrizado", "Q_m3s": Qvk, "estado": "Calculado", "observacion": "Q=k*P24^m*A^n; coeficientes ingresados por usuario"})
        else:
            rows.append({"T_anios": T, "metodo": "Verni-King modificado parametrizado", "Q_m3s": np.nan, "estado": "Pendiente", "observacion": "Faltan P24,T o coeficientes k,m,n oficiales/regionales"})

        # DGA-AC parametrizado: Q = q_ref * A^alpha * F_T * K_inst
        dga = inputs.dga_ac_params or {}
        qref = dga.get("qref", np.nan); alpha = dga.get("alpha", np.nan); kinst = dga.get("kinst", np.nan)
        factors = dga.get("factors", {}) or {}
        ft = factors.get(float(T), factors.get(str(T), np.nan))
        if all([pd.notna(qref), pd.notna(alpha), pd.notna(kinst), pd.notna(ft)]):
            Qdga = float(qref) * (A ** float(alpha)) * float(ft) * float(kinst)
            rows.append({"T_anios": T, "metodo": "DGA-AC parametrizado", "Q_m3s": Qdga, "estado": "Calculado", "observacion": "Q=qref*A^alpha*F_T*Kinst; parámetros ingresados por usuario"})
        else:
            rows.append({"T_anios": T, "metodo": "DGA-AC parametrizado", "Q_m3s": np.nan, "estado": "Pendiente", "observacion": "Faltan qref, alpha, Kinst o factor de frecuencia F_T"})

    return pd.DataFrame(rows), hydros


def profile_summary(metrics: BasinMetrics, contour_metrics: ContourMetrics, profile_df: pd.DataFrame) -> Dict[str, Any]:
    if profile_df is not None and len(profile_df) >= 2 and profile_df["cota_m"].notna().any():
        L_m = float(profile_df["dist_m"].max())
        z_start = float(profile_df["cota_m"].iloc[0])
        z_end = float(profile_df["cota_m"].iloc[-1])
        H_m = abs(z_start - z_end)
    else:
        L_m = metrics.max_geom_length_km * 1000
        z_start = contour_metrics.z_max or np.nan
        z_end = contour_metrics.z_min or np.nan
        H_m = abs(z_start - z_end) if pd.notna(z_start) and pd.notna(z_end) else np.nan
    S = H_m / L_m if L_m > 0 and pd.notna(H_m) else np.nan
    return {
        "L_m": L_m,
        "L_km": L_m/1000,
        "z_start_m": z_start,
        "z_end_m": z_end,
        "H_m": H_m,
        "S_mm": S,
        "S_pct": S*100 if pd.notna(S) else np.nan,
        "Tc_kirpich_min": time_of_concentration_kirpich(L_m, S) if pd.notna(S) and S>0 else np.nan,
        "Tc_giandotti_min": time_of_concentration_giandotti(metrics.area_km2, L_m/1000, H_m) if pd.notna(H_m) and H_m>0 else np.nan,
    }


def to_dict_dataclass(obj: Any) -> Dict[str, Any]:
    if hasattr(obj, "__dataclass_fields__"):
        return asdict(obj)
    return dict(obj)
