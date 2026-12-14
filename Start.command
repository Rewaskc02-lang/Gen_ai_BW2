#!/bin/zsh
set -e
cd "$(dirname "$0")"
if [[ -x ../../work/env/bin/python ]]; then
  exec ../../work/env/bin/python -m uvicorn advisor:app --port 8765
fi
exec uv run --python 3.12 --with-requirements requirements.txt python -m uvicorn advisor:app --port 8765
