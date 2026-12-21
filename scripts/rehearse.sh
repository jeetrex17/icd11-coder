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
case "$NOTES" in
  /*) ;;
  *) NOTES="$PWD/$NOTES" ;;
esac
case "$MODE" in
  no-key|with-key|proxied) ;;
  *) echo "Unknown rehearsal mode" >&2; exit 2 ;;
esac
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
export COMPOSE_PROJECT_NAME="rehearsal-$$-$(basename "$WORK" | tr '[:upper:]' '[:lower:]' | tr -cd 'a-z0-9')"

cleanup_rehearsal_containers() {
    # Compose down may leave stopped one-off containers with their environment.
    docker container ls -aq --filter status=exited \
        --filter "label=com.docker.compose.project=$COMPOSE_PROJECT_NAME" \
        --filter "label=com.docker.compose.service=coder" |
        while read -r id; do
            docker container rm "$id" >/dev/null || echo "Could not remove $id" >&2
        done
    docker compose down >/dev/null 2>&1 || echo "Compose cleanup failed" >&2
}

git clone -q "$BUNDLE" "$WORK/repo"
cd "$WORK/repo"
test ! -e .env || { echo "FAIL: .env is in the clone"; exit 1; }
echo "clone: $(git log --oneline | wc -l | tr -d ' ') commits, head $(git log --oneline | head -1 | cut -c1-60)"

START=$(date +%s)
docker compose build >"$WORK/build.log" 2>&1 || { tail -30 "$WORK/build.log"; exit 1; }
echo "build: $(( $(date +%s) - START ))s, image $(docker image ls sugen-icd11-coder --format '{{.Size}}')"

mkdir -p in out
cp "$NOTES" in/notes.jsonl
trap 'cleanup_rehearsal_containers; rm -rf "$WORK"' EXIT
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

python3 - <<'EOF'
import json
from collections import Counter

def rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

with open("public/data/mms-2026-01.json", encoding="utf-8") as f:
    mms = {r["code"].upper() for r in json.load(f)}

def valid(codes):
    return isinstance(codes, list) and 1 <= len(codes) <= 3 and all(
        isinstance(c, str) and c.split("&")[0].split("/")[0].strip().upper() in mms for c in codes
    )

want = {r["id"] for r in rows("in/notes.jsonl")}
predictions = rows("out/predictions.jsonl")
seen = Counter(r["id"] for r in predictions)
missing = len(want - seen.keys())
unexpected = len(seen.keys() - want)
duplicates = len(predictions) - len(seen)
bad = sum(not valid(r.get("codes")) for r in predictions)
failed = bool(missing or unexpected or duplicates or bad or not want)
print(f"contract: {len(want)} notes, {len(seen)} answered, {missing} missing, {unexpected} unexpected, "
      f"{duplicates} duplicate ids, {bad} invalid code lists -> {'FAIL' if failed else 'OK'}")
raise SystemExit(int(failed))
EOF
