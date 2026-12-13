"""Run one YAML spec and print the headline metrics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from moex_scalping.runner import RunSpec, run_spec


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--costs", default=None, help="base, conservative or stressed")
    args = parser.parse_args()
    spec = RunSpec.from_yaml(args.config)
    if args.costs:
        spec = RunSpec(**{**spec.__dict__, "costs": args.costs})
    payload = run_spec(spec)
    print(json.dumps(payload, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
