#!/usr/bin/env bash
# Start backend and frontend dev servers (Linux/macOS).
# Usage: ./dev-start.sh
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! command -v node >/dev/null 2>&1 || ! command -v npm >/dev/null 2>&1; then
  echo "Node.js and npm are required." >&2
  exit 1
fi

for dir in backend frontend; do
  if [ ! -d "$root/$dir/node_modules" ]; then
    echo "Installing dependencies in $dir..."
    (cd "$root/$dir" && npm ci)
  fi
done

pids=()
kill_tree() {
  local child
  for child in $(pgrep -P "$1" 2>/dev/null || true); do
    kill_tree "$child"
  done
  kill "$1" 2>/dev/null || true
}
cleanup() {
  trap - INT TERM EXIT
  for pid in "${pids[@]:-}"; do
    kill_tree "$pid"
  done
}
trap cleanup INT TERM EXIT

(cd "$root/backend" && npm start) &
pids+=("$!")
(cd "$root/frontend" && npm run start:https) &
pids+=("$!")

lan_ip="$(ip -4 -o addr show scope global 2>/dev/null | awk '{split($4, a, "/"); print a[1]; exit}' || true)"
if [ -z "$lan_ip" ] && command -v hostname >/dev/null 2>&1; then
  lan_ip="$(hostname -I 2>/dev/null | awk '{print $1}' || true)"
fi
echo ""
echo "Backend:  http://localhost:3000"
if [ -n "$lan_ip" ]; then
  echo "Frontend: https://${lan_ip}:3001  (open this on the PC and phone)"
fi
echo "Frontend: https://localhost:3001"
echo "Press Ctrl+C to stop both servers."
echo ""

wait -n "${pids[@]}"
