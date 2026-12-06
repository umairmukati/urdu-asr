#!/usr/bin/env python3
"""Upload the release to Hugging Face: the three model repositories.

  python scripts/publish_hf.py                 # dry run: lists what would be uploaded, sends nothing
  python scripts/publish_hf.py --go            # creates the repositories (public) and uploads
  python scripts/publish_hf.py --go --private  # the same, but private, to look at the pages first

Cards and the file list come from scripts/make_release.py (release/<repo>/README.md,
release/upload_plan.json). The token is read from HF_TOKEN in the environment or in .env.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from urdu_asr.cloud import load_env  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--account", default="umairmukati")
    ap.add_argument("--go", action="store_true", help="really create the repositories and upload")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--only", default=None, help="one repository name")
    args = ap.parse_args()
    plan = json.loads((ROOT / "release/upload_plan.json").read_text())
    total = 0
    for repo, files in plan.items():
        if args.only and args.only != repo:
            continue
        print(f"model  {args.account}/{repo}")
        for src, dst in [("release/" + repo + "/README.md", "README.md"), *files]:
            p = ROOT / src
            if not p.exists():
                sys.exit(f"missing: {src}")
            total += p.stat().st_size
            print(f"    {src}  ->  {dst}  ({p.stat().st_size / 1e6:.0f} MB)")
    print(f"total {total / 1e9:.1f} GB; visibility: {'private' if args.private else 'public'}")
    if not args.go:
        print("dry run: nothing sent. Add --go to upload.")
        return
    load_env(ROOT / ".env")
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ.get("HF_TOKEN") or sys.exit("HF_TOKEN is not set (environment or .env)"))
    for repo, files in plan.items():
        if args.only and args.only != repo:
            continue
        rid = f"{args.account}/{repo}"
        api.create_repo(rid, repo_type="model", private=args.private, exist_ok=True)
        for src, dst in [*files, ("release/" + repo + "/README.md", "README.md")]:   # the card last
            api.upload_file(path_or_fileobj=str(ROOT / src), path_in_repo=dst, repo_id=rid, repo_type="model")
            print(f"uploaded {rid}/{dst}", flush=True)


if __name__ == "__main__":
    main()
