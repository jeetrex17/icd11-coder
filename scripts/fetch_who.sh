#!/bin/sh
# Fetch WHO's ICD-11 MMS 2026-01 release files into a directory and turn the
# print PDF into text.  Build-time data only: the results are committed under
# data/ by scripts/build_who_data.py and nothing here runs at grading time.
#
#   scripts/fetch_who.sh /tmp/who_dl
#
# pdftotext comes from poppler (brew install poppler).
set -eu
DEST="${1:?usage: fetch_who.sh DEST_DIR}"
BASE=https://icdcdn.who.int/static/releasefiles/2026-01
UA="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537_36 (KHTML, like Gecko) Chrome/126 Safari/537.36"

mkdir -p "$DEST/print" "$DEST/simple" "$DEST/mapping"
for f in print-ICD-11-MMS-en.zip SimpleTabulation-ICD-11-MMS-en.zip mapping.zip; do
    curl -fsSL -A "$UA" -o "$DEST/$f" "$BASE/$f"
done
unzip -q -o "$DEST/print-ICD-11-MMS-en.zip" -d "$DEST/print"
unzip -q -o "$DEST/SimpleTabulation-ICD-11-MMS-en.zip" -d "$DEST/simple"
unzip -q -o "$DEST/mapping.zip" -d "$DEST/mapping"
pdftotext -layout "$DEST/print/ICD-11-MMS-en.pdf" "$DEST/print/mms.txt"

shasum -a 256 "$DEST"/*.zip
echo "next: python3 scripts/build_who_data.py $DEST"
