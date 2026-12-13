# Vehicle features

| Input | Meaning | Preparation |
|---|---|---|
| `make` | Manufacturer | Use the standardized manufacturer name. |
| `model` | Vehicle model | Canonicalize confirmed aliases within each manufacturer before categorical encoding. |
| `model_year` | Year of manufacture | Use the year as an integer. |
| `fuel_type` | Fuel or powertrain category | Use the standardized category. |

The target is `asking_price_ils`, the advertised asking price in Israeli shekels.
Use `dataset_source`, `source_row`, `vehicle_group`, and `split` for provenance and evaluation.
The shared pipeline should apply the same feature rules during training and prediction.

| Manufacturer | Confirmed alias | Canonical label |
|---|---|---|
| Hyundai | `santafe` | `Santa Fe` |
| Toyota | `landcruiser` | `Land Cruiser` |

Keep other variants unchanged unless the team has verified they refer to the same model.
