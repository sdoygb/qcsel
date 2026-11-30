#!/usr/bin/env bash
# Usage: ./publish_github.sh <PAT> [owner]
# Creates the repository (if absent) and pushes the current branch.
set -euo pipefail
TOK="${1:?usage: publish_github.sh <PAT> [owner]}"
OWNER="${2:-sdoygb}"
REPO="qcsel"
API="https://api.github.com"

curl -sf -H "Authorization: token $TOK" "$API/repos/$OWNER/$REPO" >/dev/null 2>&1 || {
  curl -sf -X POST -H "Authorization: token $TOK" -H "Accept: application/vnd.github+json" \
    "$API/user/repos" \
    -d "{\"name\":\"$REPO\",\"description\":\"Determinant-space selected CI with PT2, residual, and exact variational-gain selection\",\"private\":false,\"has_wiki\":false}" >/dev/null
  echo "created $OWNER/$REPO"
}

git -c credential.helper= push "https://x-access-token:$TOK@github.com/$OWNER/$REPO.git" "HEAD:main"
git remote remove origin 2>/dev/null || true
git remote add origin "https://github.com/$OWNER/$REPO.git"
git branch -M main
echo "pushed -> https://github.com/$OWNER/$REPO"
