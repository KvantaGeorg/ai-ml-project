#!/bin/zsh
cd "${0:A:h}"
exec .venv/bin/python -m uvicorn server:app --host 127.0.0.1 --port 8502 --no-access-log
