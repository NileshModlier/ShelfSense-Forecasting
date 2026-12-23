# Model governance

`shelfsense.governance` is the manual gate for a lakehouse series. `CHAMPION_APPOINTMENTS_OPEN` is false, so a person cannot appoint a champion through this module.

Training can register `retail.ml.lightgbm_global` and `retail.ml.autoets_local` in a local MLflow store. Unity Catalog receives those names when `MLFLOW_REGISTRY_URI` is `databricks-uc`. That registration does not open the gate below.

## Two appointments

The experiment alias and the manual gate are different decisions.

`select_champion` in `shelfsense.training` gives the alias `champion` to LightGBM or AutoETS only when that model's pooled WAPE on the three M5 folds is strictly below seasonal naive. The other trained model receives `candidate`. If neither beats the naive, both stay `candidate` and the function returns no champion. Ties break on WAPE, then MAE, then absolute bias, then the model name.

`champion_blockers` still refuses every request while the flag is false. Opening the flag remains an explicit change, and the unit test that a clean candidate stays closed depends on the flag.

## States

| State | Meaning in this phase |
| --- | --- |
| Draft | The default. Every future experiment starts here |
| Candidate | `candidate_blockers` returned no reasons |
| Champion | One approved forecast for one series and one horizon. The transition is closed |
| Retired | A previous champion, kept with its report. None exist |

There is one champion slot per ready series and horizon: national 7, national 28, product 7, and product 28. The store series has no slot until its status is `ready`.

## Candidate gate

`CandidateRequest` carries the evidence. `candidate_blockers` returns a reason for each miss.

| Evidence | Rule |
| --- | --- |
| `series_id` | A known series whose status is `ready` |
| `horizon_days` | 7 or 28 |
| `protocol` | `rolling_origin` |
| `git_sha` | The ShelfSense revision that produced the run |
| `source_table` | Equal to that series' RetailPulse table |
| `source_version` | The RetailPulse table version or refresh id |
| `backtest_recorded` | The report in [backtesting.md](backtesting.md) exists for this run |
| `leakage_attested` | A person attested the feature list against [leakage-policy.md](leakage-policy.md) |
| `feature_columns` | No `customer_id`, `customer_unique_id`, `customer_zip_code_prefix`, and no denied table name |
| `feature_sources` | Every table passes `feature_source_denial` |

A clean request is eligible to be marked candidate. This repository does not store that mark, because there is no run.

## Champion gate

`champion_blockers` includes every candidate reason. It also requires an approver identity, and it always includes `champion appointments are closed during platform setup` while the flag is false.

Opening the flag is a later change with three conditions at once:

1. At least one candidate exists for that series and horizon.
2. An approver is recorded.
3. The candidate's WAPE is below the seasonal-naive reference on the shared origin list, with MAE and bias stored on the same report.

A champion for the 7-day national series does not fill the 28-day slot or the product slots. Appointing a champion does not delete the candidate report.

## What is stored with a version

When a version exists, the report and the request fields above are the audit record. Fitted binaries are gitignored under `ml/models/`. The git SHA points at the code; the source version points at the gold build. Those two identifiers are how a forecast is reproduced.

ShelfSense does not copy RetailPulse rows into this repository to satisfy the audit.

## Access

Forecast outputs are aggregates of units by day, or by product and day. They do not carry a person id or a ZIP prefix.

| Role | Later grant on an aggregate forecast | Now |
| --- | --- | --- |
| Retail Admin | Select | No table to grant |
| Analyst | Select | No table to grant |
| Regional Manager | Select on the national and product aggregates | No store cut, because that series is blocked |

Customer tables stay under RetailPulse governance. Genie spaces and gold dashboards keep reading gold. A ShelfSense table is not added to those surfaces in this phase.

The training identity, when a job exists, is the job owner on the same Free Edition workspace. Grants still name the three RetailPulse groups and nobody else. `account users` is not a grantee.

## Schema

`resources/shelfsense.schema.yml` creates `{catalog}.shelfsense` and no table. Properties record `phase: foundation`. A forecast table added later is a breaking change to this document and to the schema comment in the same review.

Destroying the `dev` or `prod` target drops the shared schema. RetailPulse `gold` is untouched by that destroy.

## Change control

| Change | Required with the code |
| --- | --- |
| New series or a new horizon | `src/shelfsense/contract.py`, this document, and the strategy |
| New feature source | `ALLOWED_FEATURE_SOURCES` and [leakage-policy.md](leakage-policy.md) |
| New score | `shelfsense.backtest` and [backtesting.md](backtesting.md) |
| Opening champion appointment | The flag, the three conditions above, and a candidate that already meets them |

A rename of `gold.daily_sales` or `gold.product_price_history` in RetailPulse is a breaking change here. The unit tests fail until `source_table` matches the new name.
