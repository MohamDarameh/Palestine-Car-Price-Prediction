# Listing enrichment

The script adds two descriptive fields to the approved local split CSV. It preserves the original rows, columns, prices, and split assignments.

| Field | Derivation and source | Coverage on the 5,828 retained listings |
| --- | --- | ---: |
| `vehicle_age_at_listing` | Listing year minus `model_year`, using the source listing date and falling back to `published_month`. Missing dates and negative ages remain missing. | 3,384 (58.1%) |
| `fuel_group` | Standardized `fuel_type`: petrol and diesel are combustion, the three hybrid types are hybrid, and electric is electric. Unrecognized values remain missing. | 5,828 (100%) |

Use the fields for descriptive analysis. The shared model continues to use the four agreed inputs. Run the script locally with a new output path:

```powershell
python scripts/enrich_listings.py data/processed/palestine_cars_70_30.csv data/processed/enriched_private.csv
```

The command prints coverage without displaying individual listings. Keep the output in the approved private storage.
