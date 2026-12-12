from huggingface_hub import HfApi

REPO_ID = "AyushSingh360/Atheris-1.5B-GRPO-GGUF"
api = HfApi()

print(f"=== Repo Info: {REPO_ID} ===")
info = api.model_info(REPO_ID, files_metadata=True)
print(f"Created: {info.created_at}")
print(f"Last Modified: {info.last_modified}\n")

print("=== Files ===")
for f in info.siblings:
    size_mb = (f.size / (1024 * 1024)) if f.size else 0
    print(f"  {f.rfilename:<45} {size_mb:>8.1f} MB")

print("\n=== Commit History ===")
for c in api.list_repo_commits(REPO_ID):
    print(f"  [{c.created_at}] {c.commit_id[:8]} | {c.title}")
    if c.message:
        print(f"      {c.message.strip()}")

print("\n=== Other Repos by AyushSingh360 ===")
for m in api.list_models(author="AyushSingh360"):
    print(f"  {m.id} (last modified: {m.last_modified})")
