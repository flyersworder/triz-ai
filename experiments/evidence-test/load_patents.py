"""Load patents.json into patents.db, like `triz-ai ingest` but with parallel model calls.

Usage: uv run python load_patents.py [maximum]. Run it again to continue. patents.json holds the rows of
sources.sql with id, title, abstract, assignee and filing_date (YYYY-MM-DD).
"""

import collections
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import run

from triz_ai.engine.classifier import classify
from triz_ai.llm.client import LLMClient
from triz_ai.patents import ingest
from triz_ai.patents.store import Classification, Patent, PatentStore

s = PatentStore(db_path=run.HERE / "patents.db")
s.init_db()
c = LLMClient()
allp = [Patent(**p) for p in run.load("patents.json")]
done = {p.id for p in s.get_all_patents()} if hasattr(s, "get_all_patents") else set()
done -= {p.id for p in s.get_unclassified_patents()}
todo = [p for p in allp if p.id not in done][: int(sys.argv[1]) if len(sys.argv) > 1 else None]
print("todo", len(todo), "done", len(done), flush=True)


def work(p):
    text = ingest._embedding_text(p)
    emb = None
    r = None
    err = None
    for a in range(3):
        try:
            emb = emb or c.get_embedding(text)
            r = r or classify(text, llm_client=c)
            return p, emb, r, None
        except Exception as e:
            err = str(e)[:120]
            time.sleep(3 * (a + 1))
    return p, emb, r, err


t = time.time()
errs = collections.Counter()
n = ok = 0
with ThreadPoolExecutor(30) as ex:
    for f in as_completed([ex.submit(work, p) for p in todo]):
        p, emb, r, err = f.result()
        n += 1
        if emb:
            s.insert_patent(p, embedding=emb)
        if emb and r:
            ok += 1
            s.insert_classification(
                Classification(
                    patent_id=p.id,
                    principle_ids=r.principle_ids,
                    contradiction=r.contradiction,
                    confidence=r.confidence,
                )
            )
            i, w = r.contradiction.get("improving"), r.contradiction.get("worsening")
            if i and w:
                for k in r.principle_ids:
                    s.insert_matrix_observation(
                        improving=i,
                        worsening=w,
                        principle_id=k,
                        patent_id=p.id,
                        confidence=r.confidence,
                    )
        if err:
            errs[err] += 1
        if n % 200 == 0:
            print(n, f"{time.time() - t:.0f}s ok {ok}", dict(errs), flush=True)
print("DONE", n, "ok", ok, f"{time.time() - t:.0f}s", dict(errs))
s.close()
