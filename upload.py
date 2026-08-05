from huggingface_hub import HfApi
import os

api = HfApi()

HF_USERNAME = "Onkarsawant"       # ← replace this
HF_REPO = "surface-defect-memory-banks"  # ← replace if you named it differently

CATEGORIES = [
    'bottle', 'cable', 'capsule', 'carpet', 'grid',
    'hazelnut', 'leather', 'metal_nut', 'pill', 'screw',
    'tile', 'toothbrush', 'transistor', 'wood', 'zipper'
]

for cat in CATEGORIES:
    local_path = f"outputs/{cat}/memory_bank.pt"
    if os.path.exists(local_path):
        print(f"Uploading {cat}...")
        api.upload_file(
            path_or_fileobj=local_path,
            path_in_repo=f"{cat}/memory_bank.pt",
            repo_id=f"{HF_USERNAME}/{HF_REPO}",
            repo_type="dataset"
        )
        print(f"✓ {cat} done")
    else:
        print(f"⚠ Skipping {cat} — memory_bank.pt not found")

print("\n✅ All uploads complete!")