# Team workflow

| Role | Responsibilities | Handoff |
| --- | --- | --- |
| Student 1 | Data engineering, Linear Regression, Decision Tree | Validate the processed columns against the agreed schema in `config.yaml`. Supply the authorized processed data, version and split assignments to model owners. |
| Student 2 | Shared ML pipeline, Random Forest, SVR, evaluation and model comparison | Provide a consistent training and prediction interface, baseline, folds and scoring procedure. Consolidate results from all owners. |
| Student 3 | Data augmentation and validation, XGBoost, main Streamlit interface and results views | Compare augmented and real-only runs on real validation rows. Connect the app to the agreed fitted pipeline and results. |

Every student evaluates and saves their own fitted models, including preprocessing. Record the data version, split identifier, parameters, validation scores and package versions for each model. Compare models using the same methodology.

## Obtaining the data

1. Ask Student 1 for the approved source or private access location, dataset version and access conditions. Confirm permission for team access, synthetic derivatives, model sharing and any publication with the source owner or instructor.
2. Place the authorized original in `data/raw/` and keep the original intact. Put private reference files in `data/reference/`. Store access credentials separately from the repository.
3. Put cleaned data in `data/processed/`, split assignments in `data/splits/`, and training-only synthetic data in `data/synthetic/`. Use the four predictors listed in `config.yaml` for both training and the prediction form.
4. Keep restricted license documents and private artifacts off Git. Review notebook outputs, charts and reports for private listing details before sharing.

## Using a trained model

When sharing is authorized, the model owner provides a trusted artifact through the team's approved private location, together with its version, expected inputs and package versions. Place that artifact under `models/` at the relative path agreed with the app owner. A clone provides the source; running predictions also requires the fitted pipeline. Loading it for inference does not require the training dataset.

A private repository and pull requests reviewed by a teammate are recommended for collaboration.
