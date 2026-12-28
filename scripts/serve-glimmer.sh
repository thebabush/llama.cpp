#!/bin/bash
# Run one Glimmer slot in the foreground. Ctrl-C frees the model and closes the port.
set -euo pipefail

server="${LLAMA_SERVER:-llama-server}"
models="${GLIMMER_MODELS:-$HOME/.local/share/llama/glimmer}"
model="$models/Muse-Glimmer-1.5-30B-INT4-Q4_K-DFlash2-Q8_0.gguf"
projector="$models/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"
port="${PORT:-8080}"
open_ui="${OPEN_UI:-1}"
for file in "$model" "$projector"; do
    [[ -r "$file" ]] || { echo "Missing Glimmer file: $file" >&2; exit 1; }
done
if ! [[ "$port" =~ ^[1-9][0-9]{0,4}$ ]] || (( port > 65535 )); then
    echo "Invalid PORT: $port" >&2
    exit 1
fi
if lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "Port $port is in use. Try PORT=8081 $0" >&2
    exit 1
fi

# exec keeps this PID for the server. Only the short-lived browser opener forks.
url="http://127.0.0.1:$port"
if [[ "$open_ui" == 1 ]] && command -v open >/dev/null && command -v curl >/dev/null; then
    pid=$$
    (
        for ((i=0; i<180; ++i)); do
            kill -0 "$pid" 2>/dev/null || exit 0
            if curl --noproxy '*' -fs --max-time 2 "$url/health" >/dev/null; then
                open "$url/" || echo "Open $url/ in a browser" >&2
                exit 0
            fi
            sleep 1
        done
    ) </dev/null &
fi

exec "$server" --host 127.0.0.1 --port "$port" --offline \
    -m "$model" --mmproj "$projector" --jinja \
    --spec-type draft-dflash2 --spec-draft-n-max 7 \
    --spec-draft-tree --spec-draft-tree-noise \
    -c "${CTX:-131072}" -ub 2048 -np 1 --cache-ram 2048 --ctx-checkpoints 8 \
    "$@"
