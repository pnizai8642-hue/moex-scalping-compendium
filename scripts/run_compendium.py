"""Run every config in configs/ and write results/SUMMARY.md."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from moex_scalping.runner import RunSpec, run_spec, write_summary  # noqa: E402


def main() -> int:
    paths = sorted((ROOT / "configs").glob("*.yaml"))
    if not paths:
        raise SystemExit("no configs found")
    payloads = []
    for path in paths:
        print(f"running {path.name} ...", flush=True)
        payloads.append(run_spec(RunSpec.from_yaml(path)))
    write_summary(payloads)
    print(f"wrote {ROOT / 'results' / 'SUMMARY.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
