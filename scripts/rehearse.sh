#!/bin/sh
# Rehearse the graded command from a clean clone of a bundle.
#
#     git bundle create /tmp/jeetraj.bundle --all
#     scripts/rehearse.sh /tmp/jeetraj.bundle /tmp/notes.jsonl              # no key: the lexical path must answer every note
#     OPENAI_API_KEY=... scripts/rehearse.sh /tmp/jeetraj.bundle /tmp/notes.jsonl with-key
#     HTTPS_PROXY=http://host.docker.internal:8899 OPENAI_API_KEY=... scripts/rehearse.sh ... proxied
#
# What the grader does, nothing else: clone, build, `docker compose run coder
# /in/notes.jsonl /out/predictions.jsonl`, then score.py's contract check
# (every id answered, at most three codes, every code a category in the
# release).  Prints wall time.  Never prints the key.
set -eu

BUNDLE=$1
NOTES=$2
MODE=${3:-no-key}
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
HERE=$(cd "$(dirname "$0")/.." && pwd)

git clone -q "$BUNDLE" "$WORK/repo"
cd "$WORK/repo"
test ! -e .env || { echo "FAIL: .env is in the clone"; exit 1; }
echo "clone: $(git log --oneline | wc -l | tr -d ' ') commits, head $(git log --oneline | head -1 | cut -c1-60)"

START=$(date +%s)
docker compose build >"$WORK/build.log" 2>&1 || { tail -30 "$WORK/build.log"; exit 1; }
echo "build: $(( $(date +%s) - START ))s, image $(docker image ls sugen-icd11-coder --format '{{.Size}}')"

mkdir -p in out
cp "$NOTES" in/notes.jsonl
START=$(date +%s)
case "$MODE" in
  no-key)
    env -u OPENAI_API_KEY -u ANTHROPIC_API_KEY -u HTTPS_PROXY -u https_proxy docker compose run coder /in/notes.jsonl /out/predictions.jsonl >"$WORK/run.log" 2>&1 || { tail -30 "$WORK/run.log"; exit 1; }
    ;;
  *)
    docker compose run coder /in/notes.jsonl /out/predictions.jsonl >"$WORK/run.log" 2>&1 || { tail -30 "$WORK/run.log"; exit 1; }
    ;;
esac
echo "run: $(( $(date +%s) - START ))s"
sed -E 's/(sk-|key-)[A-Za-z0-9_-]+/\1***/g' "$WORK/run.log" | tail -4
docker compose rm -fsv coder > /dev/null 2>&1 || true

python3 - "$WORK/repo" <<'EOF'
import json, sys
repo = sys.argv[1]
mms = {r["code"].upper() for r in json.load(open(f"{repo}/public/data/mms-2026-01.json"))}
want = [json.loads(l)["id"] for l in open(f"{repo}/in/notes.jsonl", encoding="utf-8") if l.strip()]
seen, bad = {}, 0
for line in open(f"{repo}/out/predictions.jsonl", encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        seen.setdefault(r["id"], r.get("codes") or [])
missing = [i for i in want if i not in seen]
for pid, codes in seen.items():
    bad += len(codes) > 3 or not codes or any(str(c).split("&")[0].split("/")[0].upper() not in mms for c in codes)
print(f"contract: {len(want)} notes, {len(seen)} answered, {len(missing)} missing, {bad} lines with an invalid or empty code list -> {'OK' if not missing and not bad else 'FAIL'}")
EOF
