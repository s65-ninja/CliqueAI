#!/usr/bin/env bash
# Start one miner process per hotkey of ONE coldkey, all sharing a claim folder
# so they solve each round once and return different max cliques.
#
# Usage:
#   ./start_miners_multi.sh <coldkey-name> <miner-ip> <first-port> <hotkey1> [hotkey2 ...] [-- extra miner args]
# Example:
#   ./start_miners_multi.sh mycold 1.2.3.4 8091 hk1 hk2 hk3 -- --logging.info
#
# Ports: hotkey i gets <first-port> + i. Open that port range in your firewall.
# Hotkeys on several machines: run this on each machine with CLIQUEAI_COORD_DIR
# pointing at the same shared mount.
set -e

if [ "$#" -lt 4 ]; then
    sed -n '2,13p' "$0"; exit 1
fi
COLDKEY="$1"; MINER_IP="$2"; FIRST_PORT="$3"; shift 3
HOTKEYS=()
while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do HOTKEYS+=("$1"); shift; done
[ "${1:-}" = "--" ] && shift
EXTRA_ARGS=("$@")

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$PROJECT_ROOT/.venvs/miner-multi"
VENV_PYTHON="$VENV_DIR/bin/python"
export CLIQUEAI_COORD_DIR="${CLIQUEAI_COORD_DIR:-/var/tmp/cliqueai-claims-$COLDKEY}"
mkdir -p "$CLIQUEAI_COORD_DIR"

cd "$PROJECT_ROOT"
if [ ! -x "$VENV_PYTHON" ]; then
    python3.12 -m venv "$VENV_DIR"
fi
"$VENV_PYTHON" -m pip install -r requirements.txt
"$VENV_PYTHON" -m pip install -e . --no-deps

i=0
for HOTKEY in "${HOTKEYS[@]}"; do
    NAME="miner-CliqueAI-$COLDKEY-$HOTKEY"
    pm2 delete "$NAME" >/dev/null 2>&1 || true
    pm2 start "$VENV_PYTHON" --name "$NAME" --cwd "$PROJECT_ROOT" --interpreter none -- \
        -m CliqueAI.miner --wallet.name "$COLDKEY" --wallet.hotkey "$HOTKEY" \
        --subtensor.network finney --netuid 83 \
        --axon.ip "$MINER_IP" --axon.port "$((FIRST_PORT + i))" "${EXTRA_ARGS[@]}"
    i=$((i + 1))
done
echo "Started ${#HOTKEYS[@]} miners; claim folder: $CLIQUEAI_COORD_DIR"
