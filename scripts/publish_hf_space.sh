#!/usr/bin/env bash
# Build the page with relative paths and publish it as a static Hugging Face Space.
#
#   uv run xlerobot-web-export && scripts/publish_hf_space.sh [namespace/space]
#
# Needs `hf auth login` (or HF_TOKEN). The Space's README is hf/README.md. Old hashed bundles under assets/ are
# deleted in the same commit, so they do not pile up.
set -euo pipefail
SPACE="${1:-${HF_SPACE:-princep/xlerobot-pingpong}}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
test -f "$ROOT/web/public/demo/physics.mjb.gzbin" || { echo "run 'uv run xlerobot-web-export' first" >&2; exit 1; }
cd "$ROOT/web"
PAGES_BASE=./ npm run build
cp "$ROOT/hf/README.md" dist/README.md
# The hf CLI (huggingface_hub 1.21) creates the repo without the SDK on `hf repos create --space-sdk static` and
# `hf upload`, and the Hub refuses that with 402 (as if asking for a paid Gradio Space); the Python API is fine.
uv run --no-project --with "huggingface_hub>=1.0" python - "$SPACE" "Deploy $(git -C "$ROOT" rev-parse --short HEAD)" <<'PY'
import sys
from huggingface_hub import create_repo, upload_folder
space, message = sys.argv[1], sys.argv[2]
create_repo(space, repo_type="space", space_sdk="static", exist_ok=True)
upload_folder(repo_id=space, repo_type="space", folder_path="dist", delete_patterns=["assets/*"], commit_message=message)
PY
echo "https://huggingface.co/spaces/$SPACE"
