#!/usr/bin/env bash
# Compare each standalone page with its QVR-backed version on loopback.
set -euo pipefail
cd "$QVR_NEURAL_SOURCE/demos/$1"
export BROWSER_CHANNEL=chrome
export NODE_PATH="$RUNNER_TEMP/browser/node_modules"
npm install --prefix "$RUNNER_TEMP/browser" --ignore-scripts --no-audit --no-fund playwright@1.56.1
case "$1" in
    generation) port=8735; test=tests/tour.cjs ;;
    solver) port=8734; test=tour.cjs ;;
    *) exit 2 ;;
esac
url="http://127.0.0.1:$port/"
run_page() {
    "$@" >"$RUNNER_TEMP/server.log" 2>&1 &
    pid=$!
    trap 'kill "$pid" || true; tail -40 "$RUNNER_TEMP/server.log"' EXIT
    for attempt in {1..300}; do
        kill -0 "$pid"
        if curl --silent --fail --output /dev/null "$url"; then
            node "$test" "$url"
            kill "$pid"
            wait "$pid" || true
            trap - EXIT
            return
        fi
        sleep 2
    done
    return 1
}
run_page python -m http.server "$port" --bind 127.0.0.1
run_page python serve.py
