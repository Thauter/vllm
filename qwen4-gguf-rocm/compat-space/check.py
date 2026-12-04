"""Print an experimental environment preflight; no packages are modified."""
import json
from contracts.installed_to_compat import check

if __name__ == "__main__":
    result = check()
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(0 if result["baseline_match"] else 2)
