#!/usr/bin/env bash
set -o pipefail

sequence=$1
trajectory=$2
shift 2
log_dir=$(dirname -- "$trajectory")
mkdir -p -- "$log_dir" || exit 1
log_path="$log_dir/${sequence}_$(date +%Y%m%d_%H%M%S).log"
printf 'Saving process_bag output to %s\n' "$log_path"
stdbuf -oL -eL "$@" 2>&1 | tee -- "$log_path"
exit "${PIPESTATUS[0]}"
