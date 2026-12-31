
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
