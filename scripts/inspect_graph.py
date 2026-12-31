"""Inspect call-graph edges from traces and list all RE2-OB cases."""

import json
import urllib.request
from pathlib import Path
import pandas as pd


def inspect_traces(traces_path: Path) -> None:
    df = pd.read_parquet(traces_path)
    total_spans = len(df)

    # Map spanID -> serviceName
    span_to_svc = df[["spanID", "serviceName"]].drop_duplicates("spanID")
    merged = df.merge(
        span_to_svc.rename(columns={"spanID": "parentSpanID", "serviceName": "parentService"}),
        on="parentSpanID",
        how="left",
    )

    has_parent = merged["parentService"].notna()
    n_found = int(has_parent.sum())
    print(f"Total spans: {total_spans}")
    print(f"Spans with parent found: {n_found} / {total_spans} ({n_found / total_spans:.4%})")

    edges = (
        merged.loc[has_parent, ["parentService", "serviceName"]]
        .value_counts()
        .reset_index(name="count")
        .sort_values(["count", "parentService", "serviceName"], ascending=[False, True, True])
    )
    print("\nCaller -> Callee edges (from parentSpanID -> spanID):")
    for _, row in edges.iterrows():
        print(f"  {row['parentService']} -> {row['serviceName']}: {row['count']}")

    # Check sending serviceName for spans calling AdService/, CartService/, or ShippingService/
    target_ops = ["AdService/", "CartService/", "ShippingService/"]
    print("\nSending serviceName counts for spans matching AdService/, CartService/, ShippingService/:")
    op_series = df["operationName"].fillna("").astype(str)
    for target in target_ops:
        matched = df[op_series.str.contains(target, regex=False)]
        counts = matched["serviceName"].value_counts().to_dict()
        print(f"  [{target}] total={len(matched)}, callers={counts}")


def list_re2ob_cases() -> list[str]:
    url = "https://huggingface.co/api/datasets/phamquiluan/RCAEval/tree/main"
    data = json.loads(urllib.request.urlopen(url).read())
    cases = sorted(x["path"] for x in data if x["path"].startswith("re2ob_"))
    print(f"\nOnline Boutique RE2 cases ({len(cases)}):")
    for c in cases:
        print(f"  {c}")
    return cases


if __name__ == "__main__":
    inspect_traces(Path("data/re2ob_checkoutservice_cpu_1/traces.parquet"))
    list_re2ob_cases()
