#!/usr/bin/env sh
# Install DT-4V skill into ~/.dsh/skills/dt4v
set -eu
DSH_SKILLS="${DSH_HOME:-$HOME/.dsh}/skills/dt4v"
mkdir -p "$DSH_SKILLS"
cp "$(dirname "$0")/../dsh-skill/dt4v/SKILL.md" "$DSH_SKILLS/SKILL.md"
echo "[OK] Installed dt4v skill to $DSH_SKILLS/SKILL.md"
