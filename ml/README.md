# ML workspace

Training and scoring live in `src/shelfsense`. This tree is where a run can leave a report. Fitted binaries stay gitignored.

| Path | Contents |
| --- | --- |
| `experiments/` | Reserved for a backtest report copied out of MLflow |
| `models/` | Reserved for signatures. The registry names are `retail.ml.lightgbm_global` and `retail.ml.autoets_local` |

`python -m shelfsense.training` writes the results matrix and the WAPE chart through MLflow. Local tracking uses SQLite. Set `MLFLOW_REGISTRY_URI=databricks-uc` to publish the Unity Catalog names. The model card is [docs/ml-card.md](../docs/ml-card.md).
