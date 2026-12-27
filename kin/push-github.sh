#!/usr/bin/env bash
# push local kin repo -> github.com/Poehl60/Kin-langauge
# run in YOUR terminal so git can prompt for credentials
# (username = GitHub user, password = Personal Access Token)
set -e
cd "$(dirname "$0")"
git push -u origin master:main --force
echo "pushed. verify: https://github.com/Poehl60/Kin-langauge"
