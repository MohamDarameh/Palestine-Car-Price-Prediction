from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


MODEL_ALIASES = {
    ("Hyundai", "santafe"): "Santa Fe",
    ("Hyundai", "h1"): "H-1",
    ("Toyota", "landcruiser"): "Land Cruiser",
    ("MG", "mg3"): "MG 3",
}


def normalize_model_names(cars):
    cars = cars.copy()
    for (make, alias), canonical in MODEL_ALIASES.items():
        cars.loc[cars["make"].eq(make) & cars["model"].eq(alias), "model"] = canonical
    return cars


def build_pipeline(estimator):
    categories = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    year = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    preprocess = ColumnTransformer([
        ("categories", categories, ["make", "model", "fuel_type"]),
        ("year", year, ["model_year"]),
    ])
    return Pipeline([
        ("normalize_names", FunctionTransformer(normalize_model_names, validate=False)),
        ("preprocess", preprocess),
        ("regressor", estimator),
    ])
