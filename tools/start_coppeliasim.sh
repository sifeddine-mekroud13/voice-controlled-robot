#!/usr/bin/env bash
# Start CoppeliaSim (ZeroMQ remote API server starts automatically on port 23000).
# Set COPPELIASIM_ROOT if it is installed elsewhere. Add -h for headless.
ROOT="${COPPELIASIM_ROOT:-$HOME/Apps/CoppeliaSim_Edu_V4_10_0_rev0_Ubuntu24_04}"
exec "$ROOT/coppeliaSim.sh" "$@"
