#!/bin/sh
# Installs the app on the first run, then starts it and opens it in the browser.
cd "$(dirname "$0")" || exit 1

stop() {
  echo
  echo "$1"
  [ -t 0 ] && { printf "Press Return to close."; read -r _; }
  exit 1
}

if [ ! -x .venv/bin/python ]; then
  python=
  for candidate in python3 python3.14 python3.13 python3.12 python3.11; do
    if "$candidate" -c "import sys; sys.exit(sys.version_info < (3, 11))" 2>/dev/null; then python=$candidate; break; fi
  done
  [ -n "$python" ] || stop "Python 3.11 or later is needed. Install it from https://www.python.org/downloads/, then open this file again."
  echo "Setting up. This takes a few minutes the first time."
  "$python" -m venv .venv || stop "It could not be set up. The message above says why."
fi
.venv/bin/python -m pip install -qq --disable-pip-version-check -e . || stop "It could not be installed. The message above says why."
.venv/bin/python -m valuation_agent serve "$@" || stop "It did not start. The message above says why."
