"""kaggle_status.py – Poll the status of your most recent Kaggle submission."""
import json, os, subprocess, sys

META = os.path.join(os.path.dirname(__file__), "..", "notebooks", "kernel-metadata.json")
with open(META) as f:
    meta = json.load(f)
kernel_id = meta["id"]

result = subprocess.run(
    ["kaggle", "kernels", "status", kernel_id],
    capture_output=True, text=True
)
print(result.stdout or result.stderr)
