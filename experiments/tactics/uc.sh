#!/bin/sh
# usage: uc.sh <unity command args...>   (drives the open Editor of this project)
P="$(pwd -W 2>/dev/null || pwd)/UnityProject"
exec unity command --caller plugin --skill unity-cli --project-path "$P" "$@"
