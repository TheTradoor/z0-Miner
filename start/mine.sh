#!/bin/sh
# z0 miner: put your z0 address after ADDRESS=, then run ./mine.sh
ADDRESS=

if [ -z "$ADDRESS" ]; then
    echo "Edit mine.sh and put your z0 address after ADDRESS="
    exit 1
fi
cd "$(dirname "$0")" && exec ./z0-miner --address "$ADDRESS" "$@"
