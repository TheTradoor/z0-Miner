#!/bin/sh
# z0 miner: put your z0 address or pool worker ID after ADDRESS=, then run ./mine.sh
ADDRESS=

if [ -z "$ADDRESS" ]; then
    echo "Edit mine.sh and put your z0 address or pool worker ID after ADDRESS="
    exit 1
fi
cd "$(dirname "$0")" || exit 1
case "$ADDRESS" in
    z0w*.*) exec ./z0-miner --account "$ADDRESS" "$@" ;;
    z0w*) exec ./z0-miner --account "$ADDRESS.rig1" "$@" ;;
    *) exec ./z0-miner --address "$ADDRESS" "$@" ;;
esac
