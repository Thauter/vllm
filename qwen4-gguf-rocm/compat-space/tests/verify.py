"""Version mismatch must not be reported as the tested baseline."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atoms.evaluate_versions import BASELINE, evaluate

matching = evaluate(BASELINE.copy())
assert matching["baseline_match"] and not matching["qwen4_inference_verified"]
assert not matching["qwen4_mtp_verified"]
changed = BASELINE.copy()
changed["vllm"] = "0.31.0"
assert not evaluate(changed)["baseline_match"]
assert evaluate(changed)["differences"]["vllm"]["actual"] == "0.31.0"
assert not evaluate({})["baseline_match"]
print("PASS: exact baseline, new version and missing packages")
