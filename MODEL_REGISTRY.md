# Model Registry

**How ShelfSense registers models and sets aliases, the two separate champion decisions, what a registered version actually contains, the Unity Catalog rules it would meet, and a registry design that would work**

> **Evidence boundary.** Registration was **reproduced** on 29 November 2026 against a local SQLite MLflow registry (MLflow 3.18.0), twice, on the synthetic run. **Nothing has been registered in Unity Catalog.** Unity Catalog rules below are from Databricks documentation, not from a test. The manual champion gate is **specified** and tested, and it's closed by design.

---

## 1. What gets registered

After logging, `_register_aliases` in [training.py](src/shelfsense/training.py) does this for each trained model:

1. Create the registered model `retail.ml.lightgbm_global` or `retail.ml.autoets_local`, ignoring "already exists"
2. Create a version with `source = runs:/<parent run>/registry.json`
3. Set the alias: `champion` on the winner, `candidate` on the other, or `candidate` on both

| Good choice | Why |
| --- | --- |
| Aliases, not stages | Stages aren't supported for models in Unity Catalog. Aliases are the supported way to mark a version for use |
| Three-level names | Unity Catalog model names are `<catalog>.<schema>.<model>` |
| A champion rule in code | The alias is set by a tested rule, not by hand |

## 2. Two champion decisions

```mermaid
flowchart LR
  subgraph Exp[Experiment alias: M5 path]
    BT[3-fold backtest] --> SC{select_champion}
    SC --> AL[alias champion]
  end
  subgraph Gate[Manual gate: lakehouse path]
    CR[CandidateRequest] --> CB{candidate_blockers}
    CB --> CHB{champion_blockers}
    CHB --> FL[CHAMPION_APPOINTMENTS_OPEN<br/>= False]
  end
  AL -.->|no connection| CR
```

| | Experiment alias | Manual gate |
| --- | --- | --- |
| Code | `select_champion`, `assign_aliases` | `candidate_blockers`, `champion_blockers` in [governance.py](src/shelfsense/governance.py) |
| Applies to | LightGBM and AutoETS on M5 item-store series | National and product series on RetailPulse gold, at 7 and 28 days |
| Evidence required | Pooled WAPE below seasonal naive | Ready series, contracted horizon, `rolling_origin` protocol, git SHA, source table and version, backtest record, leakage attestation, no PII or denied sources, an approver |
| State | Set automatically on every training run | Closed. `CHAMPION_APPOINTMENTS_OPEN = False` and a test fails if a clean candidate gets through |

The repository is explicit that these are different decisions ([model governance](docs/model-governance.md)).

**[F11](PROJECT_COMPLETION.md#5-findings) (Medium).** They're not just different. They don't connect. The gate governs series that no code reads, and the models that exist are trained on a series the contract doesn't list. Training never builds a `CandidateRequest` or calls the gate. The champion slots in the governance doc (national 7, national 28, product 7, product 28) have no M5 slot. So the strongest control in the repository protects nothing that runs, and the thing that runs has only the weakest control (beat seasonal naive). Fix: add the M5 item-store series to the contract (or retire the M5 path), and make training produce a `CandidateRequest` with its git SHA, data version, and backtest record, so the same gate decides both.

## 3. What a version contains

**[F2](PROJECT_COMPLETION.md#5-findings) (High).** A registered version is a pointer to a JSON file.

| Check, reproduced locally | Result |
| --- | --- |
| Version source for both models | `runs:/<parent run id>/registry.json`, the same file for both |
| Contents of `registry.json` | The approver, champion, reason, and each model's registry name, version, and aliases |
| `mlflow.pyfunc.load_model("models:/retail.ml.lightgbm_global@champion")` | Fails: the source has no `MLmodel` file |
| Logged models in the experiment | 0 |

Unity Catalog's documented requirements, against what the code would send:

| Unity Catalog requirement | ShelfSense today |
| --- | --- |
| New model versions must have a model signature | No signature anywhere, so registration to `databricks-uc` would be refused |
| The name must be `<catalog>.<schema>.<model>` and the schema must exist | `retail.ml` doesn't exist and nothing creates it ([F17](MLFLOW_GUIDE.md#5-names-and-namespaces)) |
| The caller needs `CREATE MODEL` on the schema plus `USE SCHEMA` and `USE CATALOG` | No grants are defined |
| Aliases instead of stages | Already uses aliases |

So the docs' line "set `MLFLOW_REGISTRY_URI=databricks-uc` to publish those names in Unity Catalog" would fail at the first step. That wasn't tested against a workspace, and the claim rests on the documented signature requirement.

## 4. Version numbers that drift

**[F15](PROJECT_COMPLETION.md#5-findings) (Low).** `assign_aliases(champion, version=1)` hardcodes version 1, and `registry.json` records it. Running training twice on the synthetic data produced:

| Registered model | Versions | Alias now on | `registry.json` says |
| --- | --- | --- | --- |
| `retail.ml.lightgbm_global` | 1, 2 | `champion` → version 2 | version 1 |
| `retail.ml.autoets_local` | 1, 2 | `candidate` → version 2 | version 1 |

The audit file disagrees with the registry after the first rerun. Fix: write the version that `create_model_version` returns.

## 5. Lifecycle as specified

| State | Meaning |
| --- | --- |
| Draft | Default for any experiment |
| Candidate | `candidate_blockers` returned nothing |
| Champion | One approved forecast per ready series and horizon. Closed |
| Retired | A former champion, kept with its report. None exist |

This lifecycle is good governance on paper: one champion per series and horizon, evidence on the request, a named approver, and a deliberate code change to open the gate. It belongs on the M5 path too.

## 6. A registry that would work

Not built. A design that fixes F1, F2, F11, F15, and F17 together:

```mermaid
flowchart LR
  TR[Training job] -->|log_model + signature| LM[LoggedModel]
  LM -->|register| V[UC version<br/>main.shelfsense.lightgbm_global]
  V --> DJ[Deployment job<br/>gate checks + approver]
  DJ -->|set alias| CH["alias champion"]
  CH -->|load by alias| WK[Weekly batch]
  WK --> OUT[Decision tables<br/>with model version]
```

```python
import mlflow
from mlflow import MlflowClient

client = MlflowClient(registry_uri="databricks-uc")
name = "main.shelfsense.lightgbm_global"
mv = mlflow.register_model(info.model_uri, name)          # info from log_model
blockers = champion_blockers(request_for(mv, git_sha, data_version), approver)
if not blockers:
    client.set_registered_model_alias(name, "champion", mv.version)

# Weekly batch
model = mlflow.pyfunc.load_model(f"models:/{name}@champion")
```

The weekly batch should also write the model name and version onto every forecast row, so an order can be traced to the exact model that made it. Today the `model` column on `forecasts.csv` is a free-text label ([F1](MODEL_COMPARISON.md#6-from-champion-to-order)).

## 7. Related documents

[MLFLOW_GUIDE](MLFLOW_GUIDE.md) · [MODEL_COMPARISON](MODEL_COMPARISON.md) · [RUNBOOK](RUNBOOK.md) · Repository: [model governance](docs/model-governance.md), [models README](ml/models/README.md)
