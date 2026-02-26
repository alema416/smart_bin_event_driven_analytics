import json
import numpy as np
from pathlib import Path

files = sorted(Path(".").glob("cascade_results_*.json"))

print("\n=== CASCADE SWEEP RESULTS ===\n")
print(f"{'T':>6}  {'Acc':>8}  {'Offload':>10}")

for fpath in files:

    T = float(fpath.stem.split("_")[-1])

    with open(fpath) as f:
        data = json.load(f)

    y_true = np.array([d["true"] for d in data])
    y_pred = np.array([d["pred"] for d in data])

    acc = (y_true == y_pred).mean()
    server_used = sum(d["used_model"] == "server" for d in data)
    offload = server_used / len(data)

    print(f"{T:>6.2f}  {acc:>8.4f}  {offload:>10.4f}")
