#!/usr/bin/env bash
# Publish this repository to GitHub with one command.
#
# Why this script exists
# ---------------------
# The WorkBuddy GitHub connector that was used to prepare this project is
# installed with READ-ONLY scope on the GitHub App. Every write endpoint
# returns HTTP 403 "Resource not accessible by integration":
#
#   POST /user/repos            -> 403   (create_repository)
#   POST /repos/{o}/{r}/forks   -> 403   (fork_repository)
#   POST /repos/{o}/{r}/git/trees -> 403 (push_files)
#   POST /repos/{o}/{r}/git/refs -> 403  (create_branch)
#
# Read endpoints work fine, which is why the repository could be inspected but
# not written. No git credentials, SSH keys or `gh` CLI exist on this machine,
# so the push must be done by a human being who is signed in to GitHub.
#
# Usage
# -----
#   1. On GitHub (signed in as Felix413-cpu), create an EMPTY public repository
#      named:  constrained-portfolio-construction
#      (do NOT tick "Add a README" — that creates a first commit on another
#      branch and the push below will be rejected as non-fast-forward).
#
#   2. In this directory, run:
#        ./publish_to_github.sh
#
# The script prints the resulting Repository URL and Commit URL.

set -euo pipefail

REPO_NAME="${REPO_NAME:-constrained-portfolio-construction}"
GITHUB_USER="${GITHUB_USER:-Felix413-cpu}"
REMOTE_URL="https://github.com/${GITHUB_USER}/${REPO_NAME}.git"

cd "$(dirname "$0")"

if ! command -v git >/dev/null 2>&1; then
  echo "error: git is not installed" >&2
  exit 1
fi

echo "== local state =="
git log --oneline -3
echo
git status --short
echo "(an empty status above means everything is committed)"
echo

if git remote get-url origin >/dev/null 2>&1; then
  echo "origin already set to: $(git remote get-url origin)"
else
  echo "== adding remote =="
  git remote add origin "$REMOTE_URL"
  echo "origin -> $REMOTE_URL"
fi
echo

echo "== pushing =="
echo "If GitHub asks for credentials, use a Personal Access Token with the"
echo "'repo' scope as the password (not your account password)."
echo
git push -u origin main

HEAD_SHA="$(git rev-parse HEAD)"
echo
echo "== published =="
echo "Repository URL : https://github.com/${GITHUB_USER}/${REPO_NAME}"
echo "Commit URL     : https://github.com/${GITHUB_USER}/${REPO_NAME}/commit/${HEAD_SHA}"
echo "Tree URL       : https://github.com/${GITHUB_USER}/${REPO_NAME}/tree/${HEAD_SHA}"
echo
echo "openJiuwen link referenced in README.md:"
echo "  https://github.com/openJiuwen-ai/jiuwenswarm"
