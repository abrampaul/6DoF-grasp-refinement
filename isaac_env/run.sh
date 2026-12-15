#!/usr/bin/env bash
# Run a script with Isaac Lab's Python, shielded from ROS and user-level packages.
export PYTHONNOUSERSITE=1
unset PYTHONPATH VIRTUAL_ENV CONDA_PREFIX
exec "${ISAACLAB:-$HOME/IsaacLab}/isaaclab.sh" -p "$@"
