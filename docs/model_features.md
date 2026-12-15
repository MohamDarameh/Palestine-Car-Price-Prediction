# Vehicle features

The model uses four values a person can enter when asking for an estimate.

| Input | How we use it |
| --- | --- |
| `make` | Use the standard manufacturer name. |
| `model` | Use the standard model name for that manufacturer. |
| `model_year` | Use the year of manufacture as a number. |
| `fuel_type` | Use the agreed fuel category, such as petrol or hybrid. |

The target is `asking_price_ils`, the advertised asking price in Israeli shekels. Listing keys, vehicle groups and split labels are used to track and evaluate the data.

The shared pipeline applies the same name rules in training and prediction. These are the aliases in the pipeline.

| Make | Alias | Standard name |
| --- | --- | --- |
| Hyundai | `santafe` | Santa Fe |
| Hyundai | `h1` | H-1 |
| Toyota | `landcruiser` | Land Cruiser |
| MG | `mg3` | MG 3 |

## Example input

An estimate can start with `Hyundai`, `santafe`, `2020` and `petrol`. The pipeline maps `santafe` to `Santa Fe` for Hyundai, then encodes the categories and uses 2020 as the manufacturing year. The model returns an asking-price estimate in ILS.

The alias test checks all four current rules and confirms that they only apply to the named manufacturer. See [test_model_feature_aliases.py](../tests/test_model_feature_aliases.py).
