"""Download metrics.parquet and inject_time.txt for RE2-SS and RE2-TT cases."""

import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE_API = "https://huggingface.co/api/datasets/phamquiluan/RCAEval/tree/main"
BASE_RESOLVE = "https://huggingface.co/datasets/phamquiluan/RCAEval/resolve/main"


def download_case(case: str, data_dir: Path) -> str:
    case_dir = data_dir / case
    case_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("inject_time.txt", "metrics.parquet"):
        dest = case_dir / fname
        if not dest.exists():
            url = f"{BASE_RESOLVE}/{case}/{fname}"
            urllib.request.urlretrieve(url, dest)
    return case


def main() -> None:
    data_dir = Path("data")
    tree = json.loads(urllib.request.urlopen(BASE_API).read())
    cases = sorted(
        x["path"] for x in tree if x["path"].startswith(("re2ss_", "re2tt_"))
    )
    print(f"Found {len(cases)} RE2-SS + RE2-TT cases.")

    done = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(download_case, c, data_dir) for c in cases]
        for fut in as_completed(futures):
            fut.result()
            done += 1
            if done % 30 == 0 or done == len(cases):
                print(f"Downloaded {done}/{len(cases)}")


if __name__ == "__main__":
    main()
