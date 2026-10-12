# Shared environment for OSVE scripts. Source, don't execute.
export OSVE_ROOT="${OSVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export PYTHON="${PYTHON:-$(command -v python)}"
