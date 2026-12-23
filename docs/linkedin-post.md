# LinkedIn post

Copy the text below the line. It describes what the repository contains. It does not claim a measured lift on the full M5 extract.

---

I built ShelfSense, a small forecasting system that ends in a store order rather than a model score.

The weekly batch forecasts the next 7 days for an item in a store. Safety stock is z × sigma × sqrt(lead time) at a 95% service level. The suggested order covers lead-time demand plus that buffer, minus what is already on hand, and it rounds up to whole units.

The part I cared about most was refusing an optimistic backtest.

Sales features stop 28 days before the day they predict. The week that gets compared with actuals is forecast from seven days earlier, so those actuals are not in the fit. Models are scored with WAPE, bias, and MAE on three held-out 28-day folds, including department and fast, medium, and slow movers. A model receives the experiment champion alias only when its pooled WAPE beats a seasonal naive. A separate manual gate stays closed.

Monitoring is the same realized week: weekly WAPE, drift against earlier weeks, and department accuracy.

LightGBM is the global model. AutoETS is the local model, additive only, because daily demand has zeros. The lakehouse side is a Databricks schema next to an existing retail gold layer, and the tests run without a warehouse.

If you review forecasting work, the question I would want asked is: what was the model forbidden to see, and what has to be true before it is allowed to beat the naive?

#DemandForecasting #RetailAnalytics #MLOps
