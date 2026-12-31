"""Download traces.parquet for all 90 RE2-OB cases."""

import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE_API = "https://huggingface.co/api/datasets/phamquiluan/RCAEval/tree/main"
BASE_RESOLVE = "https://huggingface.co/datasets/phamquiluan/RCAEval/resolve/main"


def download_trace(case: str, data_dir: Path) -> str:
    import pyarrow.parquet as pq

    case_dir = data_dir / case
    case_dir.mkdir(parents=True, exist_ok=True)
    dest = case_dir / "traces.parquet"
    need = not dest.exists()
    if not need:
        try:
            pq.read_metadata(dest)
        except Exception:
            need = True
    if need:
        url = f"{BASE_RESOLVE}/{case}/traces.parquet"
        urllib.request.urlretrieve(url, dest)
    return case


def main() -> None:
    data_dir = Path("data")
    tree = json.loads(urllib.request.urlopen(BASE_API).read())
    cases = sorted(x["path"] for x in tree if x["path"].startswith("re2ob_"))
    print(f"Found {len(cases)} RE2-OB cases.")

    done = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(download_trace, c, data_dir) for c in cases]
        for fut in as_completed(futures):
            fut.result()
            done += 1
            if done % 30 == 0 or done == len(cases):
                print(f"Downloaded traces {done}/{len(cases)}")


if __name__ == "__main__":
    main()
