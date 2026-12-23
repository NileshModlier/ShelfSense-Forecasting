# MLflow Guide

**What ShelfSense logs to MLflow, where it goes, what an MLflow 3 setup on Databricks would add, and the logging gaps that block reproduction and deployment**

> **Evidence boundary.** Tracking was **reproduced** on 29 November 2026 with MLflow 3.18.0 and a local SQLite store, on the synthetic run and in the unit test. **MLflow has never written to a Databricks workspace or to Unity Catalog**. `pyproject.toml` asks for `mlflow>=2.12`, so the code doesn't depend on MLflow 3. MLflow 3 facts below were checked against Databricks documentation.

---

## 1. What a training run logs

`log_experiment` in [training.py](src/shelfsense/training.py) writes one parent run and one nested run per trained model.

```mermaid
flowchart TB
  E[Experiment<br/>shelfsense-forecasting] --> P[Run m3-results<br/>12 params, 40 metrics]
  P --> A1[results_matrix.csv]
  P --> A2[charts/wape_by_model.svg]
  P --> A3[registry.json]
  P --> N1[Nested run lightgbm_global<br/>1 param, 3 metrics]
  P --> N2[Nested run autoets_local<br/>1 param, 3 metrics]
  N1 --> M1[models/model.json]
  N2 --> M2[models/model.json]
```

| Item | Content | Reproduced count |
| --- | --- | ---: |
| Parameters | Embargo, horizon, fold count, mover thresholds, LightGBM feature list and tree count, AutoETS season, criterion and family, approver, champion | 12 |
| Metrics | Pooled WAPE, bias, MAE per model, plus pooled WAPE per department and mover class | 40 |
| Artifacts | The results matrix, the WAPE bar chart, the alias assignment | 3 |
| Nested run | `registry_name`, the model's pooled WAPE, bias, MAE, and `models/model.json` | 1 param, 3 metrics each |

`models/model.json` holds the model name, the feature column list, and either the number of LightGBM folds fit or the last fold's AutoETS selections. It isn't a model: there's no `MLmodel` file, no flavor, no fitted booster, and no signature. `search_logged_models` on the reproduced store returns **0** logged models.

Per-fold metrics aren't logged as metrics. They're only inside `results_matrix.csv`.

## 2. Where it goes

| Setting | Value | Set by |
| --- | --- | --- |
| Tracking URI | `sqlite:///<repo>/data/out/mlruns/mlflow.db` | `--tracking-uri`, default `data/out/mlruns` |
| Artifact root | `data/out/mlruns/artifacts` | Created with the experiment |
| Registry URI | `MLFLOW_REGISTRY_URI`, or the same SQLite store | Environment |
| Experiment | `shelfsense-forecasting` | Constant |

The code comment says the file store "is no longer accepted", which is why it uses SQLite. Everything under `data/out/` is gitignored, so runs never reach the repository, and `ml/experiments/` is empty.

## 3. What MLflow 3 changes

These are from Databricks documentation for MLflow 3:

| MLflow 3 behaviour | Effect on ShelfSense |
| --- | --- |
| A logged model is a first-class `LoggedModel` with its own ID, linked to runs, metrics, and parameters | Nothing uses it, because nothing calls `log_model` |
| `log_model(name=...)` replaces `artifact_path`, which is deprecated but still supported | Use `name` when adding model logging |
| Models can be loaded by `models:/<model_id>` | Lets the weekly batch pin the exact model it scored with |
| The default registry URI is `databricks-uc` | On Databricks, registration goes to Unity Catalog unless told otherwise. Locally the code sets the URI explicitly |
| `mlflow.evaluate` is deprecated in favour of `mlflow.models.evaluate` | Not used here |
| Deployment jobs run evaluation, approval, and deployment as a Lakeflow Job triggered by a new model version | A natural home for the closed champion gate ([MODEL_REGISTRY](MODEL_REGISTRY.md)) |

Running on MLflow 3.18.0 isn't the same as using MLflow 3. The tracking calls here work the same on MLflow 2.

## 4. Gaps

| Gap | Why it matters | Fix |
| --- | --- | --- |
| No model is logged | Nothing to load, serve, or register meaningfully ([F2](MODEL_REGISTRY.md#3-what-a-version-contains)) | `mlflow.lightgbm.log_model` for LightGBM. A `pyfunc` wrapper for AutoETS |
| No signature or input example | Unity Catalog requires a signature on new model versions | `infer_signature` on the 11-column feature frame and its predictions |
| No git SHA tag | The [governance doc](docs/model-governance.md) names the SHA as half of reproducibility | `mlflow.set_tag("git_sha", ...)`, or run from a Git folder |
| No data version | The other half. A run can't say which sales file it used | `mlflow.log_input` with a dataset digest, or the Delta table version |
| No library versions or seed record beyond `random_state=7` | LightGBM output changes across versions | Log `lightgbm.__version__` and the Python version as tags |
| Per-fold metrics only in a CSV | Can't chart fold stability in the MLflow UI | `log_metric(..., step=fold_id)` |
| No fitted AutoETS parameters | Only the last fold's selections, in JSON | Log a table of spec, α, β, γ, AIC per series |

## 5. Names and namespaces

**[F17](PROJECT_COMPLETION.md#5-findings) (Low).** Tables and models are named `retail.ml.*`: `retail.ml.sales_features`, `retail.ml.lightgbm_global`, and so on. In Unity Catalog that's catalog `retail`, schema `ml`. The bundle creates `{catalog}.shelfsense` with `catalog` defaulting to `main`, and nothing creates `retail` or `ml` ([data profile](docs/data-profile.md) says so). Registering to Unity Catalog today would fail on the missing schema before it reached any other check. Use one namespace, `${catalog}.shelfsense`, for tables and models, and make the training code read it from configuration.

## 6. Documentation drift

**[F21](PROJECT_COMPLETION.md#5-findings) (Low).**

| Claim | Reality |
| --- | --- |
| "Logged parameters, the results matrix, and a WAPE chart to MLflow, with Unity Catalog model names ready" ([resume bullets](docs/resume-bullets.md)) | The first half is true. The names aren't ready: there's no model to register, no signature, and no `retail.ml` schema |
| `ml/models/` is "reserved for signatures" ([ml README](ml/README.md)) | No signature is produced anywhere |
| "Fifty-seven tests" ([demo script](docs/demo-script.md)) | True only with `lightgbm` and `mlflow` installed. CI's install gives 55 passing, 1 failing, 1 skipped ([F9](RUNBOOK.md#6-ci-and-deploy)) |

## 7. A logging sketch for MLflow 3 on Databricks

Illustrative, not tested here:

```python
import mlflow
from mlflow.models import infer_signature

mlflow.set_tracking_uri("databricks")
mlflow.set_registry_uri("databricks-uc")
mlflow.set_experiment("/Shared/shelfsense-forecasting")

with mlflow.start_run(run_name="m3-results") as run:
    mlflow.set_tags({"git_sha": git_sha, "sales_long_version": str(delta_version)})
    X = features_pdf[list(LIGHTGBM_FEATURES)]
    model = fit_lightgbm(X, features_pdf["sales"])
    info = mlflow.lightgbm.log_model(
        model,
        name="lightgbm_global",
        signature=infer_signature(X, model.predict(X)),
        input_example=X.head(5),
    )
    version = mlflow.register_model(info.model_uri, "main.shelfsense.lightgbm_global")
```

The alias step is in [MODEL_REGISTRY](MODEL_REGISTRY.md#6-a-registry-that-would-work).

## 8. Related documents

[MODEL_REGISTRY](MODEL_REGISTRY.md) · [MODEL_COMPARISON](MODEL_COMPARISON.md) · Repository: [ML workspace](ml/README.md), [experiments](ml/experiments/README.md), [architecture](docs/architecture.md)
