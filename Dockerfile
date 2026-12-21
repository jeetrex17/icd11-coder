# Runtime is standard-library only, so this build needs nothing from PyPI
# (DECISIONS.md entry 1): the only network access is the base image pull.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app/src

WORKDIR /app
COPY src/ src/
COPY public/data/mms-2026-01.json public/data/mms-2026-01.json
COPY data/ data/

# Smoke test at build time, offline: load the release, build the index, code
# one note.  If data or code are broken, the build fails here and not at grading.
RUN python -c "\
from icdcoder import Coder, CodeIndex, LocalCoder, MMS\
; from icdcoder.aliases import load_aliases\
; from pathlib import Path\
; mms = MMS.load('public/data/mms-2026-01.json')\
; coder = Coder(mms, LocalCoder(mms, CodeIndex(mms, load_aliases(sorted(Path('data/aliases').glob('*.jsonl'))))))\
; codes = coder.decide('28M with fever and a sore throat. Dx: acute tonsillitis.').codes\
; assert len(mms) == 18375 and codes and all(c in mms for c in codes), codes\
; from icdcoder.embed import EmbedIndex\
; e = EmbedIndex('data/embed')\
; assert len(e.codes) > 20000 and all(c in mms for c in e.codes[:500]), len(e.codes)\
; print('build check ok:', codes)"

ENTRYPOINT ["python", "-m", "icdcoder"]
CMD ["/in/notes.jsonl", "/out/predictions.jsonl"]
