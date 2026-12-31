
## Verified findings (from one case: `re2ob_checkoutservice_cpu_1`)

- **Dataset licence**: MIT (`cardData['license'] = 'mit'` on Hugging Face `phamquiluan/RCAEval`).
- **RE2-OB case count**: 90 cases (5 faulted services: `checkoutservice`, `currencyservice`, `emailservice`, `productcatalogservice`, `recommendationservice` × 6 faults: `cpu`, `delay`, `disk`, `loss`, `mem`, `socket` × 3 repetitions).
- **Files per case**: `inject_time.txt`, `logs.parquet`, `metrics.parquet`, `traces.parquet`.
- **Metrics (`metrics.parquet`)**:
  - Shape `(1441, 73)`, 1.0s sampling interval (`1440` intervals, 24 minutes).
  - Injection timestamp `1705354566` sits at the exact midpoint (`720s` after start, `720s` before end).
  - 12 service prefixes: `adservice`, `cartservice`, `checkoutservice`, `currencyservice`, `emailservice`, `frontend`, `frontend-external`, `paymentservice`, `productcatalogservice`, `recommendationservice`, `redis`, `shippingservice`.
  - Services have different sets of metrics (e.g., only 4 have `diskio`), so missing-data flags could leak service identity.
- **Traces (`traces.parquet`)**:
  - Shape `(391997, 11)`, columns: `time`, `traceID`, `spanID`, `serviceName`, `methodName`, `operationName`, `parentSpanID`, `startTimeMillis`, `startTime`, `duration`, `statusCode`.
  - `parentSpanID` is present; joining `parentSpanID` to `spanID` resolves `368022 / 391997` spans (`93.8839%`).
  - Only 7 services appear in `serviceName`: `checkoutservice`, `currencyservice`, `emailservice`, `frontendservice`, `paymentservice`, `productcatalogservice`, `recommendationservice` (`frontendservice` maps to `frontend`).
  - `adservice`, `cartservice`, `shippingservice`, and `redis` have no spans of their own, though client-side `operationName` values show calls to `hipstershop.AdService/GetAds`, `hipstershop.CartService/{AddItem,EmptyCart,GetCart}`, and `hipstershop.ShippingService/{GetQuote,ShipOrder}` (`redis` has no matches).

### Baseline scaling rules (decided before seeing `n_sigma_typefloor` scores)

- `n_sigma_eps`: `scale = max(IQR, 1e-6)` (kept for comparison; suffers from blow-up when pre-injection `IQR == 0`).
- `n_sigma_unitfloor`: `scale = 1.0` when pre-injection `IQR == 0`, otherwise `IQR` (our own unit-floor variant, not official BARO).
- `baro_official`: official `robust_scorer` from `phamquiluan/baro` (pinned at commit `e35f4ec`, MIT License), with `frontend-external` dropped and each service ranked by its highest-ranked metric.
- `n_sigma_typefloor`: `scale = max(IQR, floor[metric_type])`, where `floor[metric_type]` is the median of nonzero pre-injection IQRs of that metric type across all cases (also evaluated at `x0.1` and `x10`). If a metric type has no nonzero pre-injection IQR in any case (e.g., `error`), it falls back to `1.0`.

## Frozen protocol (before downloading Sock Shop and Train Ticket)

- **Methods**:
  - `random` (5 seeds: `0..4`)
  - `n_sigma_eps`: `scale = max(IQR, 1e-6)`
  - `n_sigma_unitfloor`: `scale = 1.0` when pre-injection `IQR == 0`, otherwise `IQR`
  - `baro_official`: `baro.root_cause_analysis.robust_scorer` (`phamquiluan/baro @ e35f4ec`, MIT License), ranking each service by its highest-ranked metric (unranked services placed last)
  - `n_sigma_typefloor` (primary, `x1`), plus sensitivity runs at `x0.1` (`n_sigma_typefloor_x0.1`) and `x10` (`n_sigma_typefloor_x10`)
- **Type floor rule**: For each system, `floor[metric_type]` is the median of nonzero pre-injection IQRs of that metric type across all cases in that system. If a metric type has no nonzero pre-injection IQR in any case (e.g., `error`), use `1.0` as the fallback floor.
- **Metrics & uncertainty**: `AC@1`, `AC@3`, `Avg@5`, and `MRR`, overall and per fault type, with 95% bootstrap confidence intervals for `AC@1` computed by resampling the `(service, fault)` groups (`n_boot = 2000`, `seed = 42`).
