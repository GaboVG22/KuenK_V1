from pathlib import Path
from src.hidro_kmz_core import read_kmz_or_kml, parse_kml_features, classify_features, compute_basin_metrics, compute_contour_metrics

kmz = Path("data/Quebrada_Las_Cardas_2_1.kmz")
assert kmz.exists(), "No se encontró el KMZ de demostración"
text = read_kmz_or_kml(str(kmz))
features = parse_kml_features(text)
classes = classify_features(features)
assert classes["basin"] is not None, "No se detectó polígono de cuenca"
metrics = compute_basin_metrics(classes["basin"])
contours = compute_contour_metrics(classes["contours"])
assert metrics.area_km2 > 0, "Área inválida"
assert contours.n_contours > 0, "No se detectaron curvas de nivel"
print("Smoke test OK")
print(f"Área demo: {metrics.area_km2:.2f} km2")
print(f"Curvas demo: {contours.n_contours}")
