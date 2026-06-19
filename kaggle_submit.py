"""
kaggle_submit.py – Push the generated notebook to Kaggle.
Edit notebooks/kernel-metadata.json with your Kaggle username first.
"""

import json, os, subprocess, sys

META = os.path.join(os.path.dirname(__file__), "..", "notebooks", "kernel-metadata.json")
NOTEBOOK = os.path.join(os.path.dirname(__file__), "..", "notebooks", "submission.ipynb")

# Create kernel-metadata.json if missing
if not os.path.exists(META):
    os.makedirs(os.path.dirname(META), exist_ok=True)
    default_meta = {
        "id": "REPLACE_WITH_YOUR_USERNAME/arc-agi3-agent",
        "title": "ARC-AGI-3 Orchestrator-Subagent",
        "code_file": "submission.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": False,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [],
        "competition_sources": ["arc-prize-2026-arc-agi-3"],
        "kernel_sources": [],
        "model_sources": [],
    }
    with open(META, "w") as f:
        json.dump(default_meta, f, indent=2)
    print(f"⚠️  Created {META}")
    print("   Edit it: replace REPLACE_WITH_YOUR_USERNAME with your Kaggle handle.")
    sys.exit(1)

with open(META) as f:
    meta = json.load(f)

if "REPLACE_WITH_YOUR_USERNAME" in meta.get("id", ""):
    print("❌ Edit notebooks/kernel-metadata.json and replace REPLACE_WITH_YOUR_USERNAME first.")
    sys.exit(1)

# Push via kaggle CLI
notebook_dir = os.path.dirname(NOTEBOOK)
result = subprocess.run(
    ["kaggle", "kernels", "push", "-p", notebook_dir],
    capture_output=True, text=True
)
print(result.stdout)
if result.returncode != 0:
    print("❌ Push failed:")
    print(result.stderr)
    sys.exit(1)

print("✅ Pushed! Run: python scripts/kaggle_status.py to monitor.")
