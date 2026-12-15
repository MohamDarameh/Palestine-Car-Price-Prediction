# Listing enrichment

The script adds two descriptive fields to the approved local split CSV. It preserves the original rows, columns, prices, and split assignments.

| Field | Derivation and source | Coverage on the 5,828 retained listings |
| --- | --- | ---: |
| `vehicle_age_at_listing` | Listing year minus `model_year`, using the source listing date and falling back to `published_month`. Missing dates and negative ages remain missing. | 3,384 (58.1%) |
| `fuel_group` | Standardized `fuel_type`: petrol and diesel are combustion, the three hybrid types are hybrid, and electric is electric. Unrecognized values remain missing. | 5,828 (100%) |

A model-year 2019 car listed in 2025 is six years old at listing time. Age is blank when the source gives no usable date or month, or when the stated model year makes the calculated age negative. In this split, 2,444 listings had no usable age.

Use the fields for descriptive analysis. The shared model continues to use the four agreed inputs. Run the script locally with a new output path:

```powershell
python scripts/enrich_listings.py data/processed/palestine_cars_70_30.csv data/processed/enriched_private.csv
```

The command prints coverage without displaying individual listings. Keep the output in the approved private storage.

The tests cover the date fallback, missing dates, a negative age and an unknown fuel label. See [test_enrichment.py](../tests/test_enrichment.py).
