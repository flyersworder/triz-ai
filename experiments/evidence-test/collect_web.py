"""Search the web for every question, find its contradiction, and remove results that show the source.

Needs the pages of the source patents: pages/US<number>A1.html, saved from the links in questions.json.
The battery round used the same steps; its pages were named differently.
"""

import html
import os
import re
import time

import httpx2
import run

from triz_ai.knowledge.contradictions import lookup
from triz_ai.knowledge.parameters import load_parameters
from triz_ai.knowledge.principles import load_principles
from triz_ai.llm.client import LLMClient

P = {p.id: p for p in load_parameters()}
R = {p.id: p for p in load_principles()}
qs = run.load("questions.json")
N = lambda s: re.sub(r"\W", "", (s or "").lower())


def web(q):
    error = "no results"
    for _ in range(3):
        try:
            r = httpx2.post(
                "https://openrouter.ai/api/v1/chat/completions",
                timeout=90,
                headers={"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"]},
                json={
                    "model": "deepseek/deepseek-v4.1-flash-1214",
                    "max_tokens": 16,
                    "messages": [{"role": "user", "content": q}],
                    "plugins": [{"id": "web", "engine": "parallel", "max_results": 10}],
                },
            ).json()
            x = [y["url_citation"] for y in r["choices"][0]["message"].get("annotations") or []]
            if x:
                return [
                    dict(title=y.get("title") or "", url=y["url"], abstract=y.get("content") or "")
                    for y in x
                ], (r.get("usage") or {}).get("cost", 0)
        except Exception as e:
            error = e
        time.sleep(3)
    raise RuntimeError(f"web search failed for '{q[:60]}': {error}")


def one(q):
    w, cost = web(q["question"])
    c = None
    error = None
    for _ in range(4):
        try:
            c = LLMClient().extract_contradiction(q["question"])
            ids = lookup(c.improving_param, c.worsening_param)
            ids = ids or lookup(c.worsening_param, c.improving_param)  # empty cell: use its mirror
            if ids and c.improving_param in P and c.worsening_param in P:
                break
        except Exception as e:
            ids, error = [], e
    if c is None:
        raise RuntimeError(f"no contradiction for question {q['n']}: {error}")
    return dict(
        n=q["n"],
        improving=c.improving_param,
        worsening=c.worsening_param,
        principles=ids,
        web=w,
        cost=cost,
        of=run.digest(q["question"]),
    )


# web-all.json has every result, web.json only those that do not show the source
jobs = {(q["n"], run.digest(q["question"])): q for q in qs}
out = run.fill("web-all.json", jobs, lambda o: (o["n"], o["of"]), one, 10)
print(
    "web results per question",
    [len(o["web"]) for o in out],
    "cost $%.3f" % sum(o["cost"] for o in out),
)
print("no principles:", [o["n"] for o in out if not o["principles"]])

W = lambda t: re.findall(r"[a-z0-9]+", (t or "").lower())


def sh(t):
    w = W(t)
    return {tuple(w[i : i + 7]) for i in range(len(w) - 6)}


def src(q):
    h = ((run.HERE / "pages") / (re.search(r"US\d+A1", q["url"]).group(0) + ".html")).read_text(
        errors="replace"
    )

    def g(k):
        m = re.search(rf'<section itemprop="{k}".*?</section>', h, re.S)
        return html.unescape(re.sub(r"<[^>]+>", " ", m.group(0))) if m else ""

    return sh(g("abstract") + " " + g("claims") + " " + g("description")[:60000])


removed = 0
for q, o in zip(qs, out):
    S = src(q)
    num = re.search(r"US(\d+)A1", q["url"]).group(1)
    keep = []
    assert len(S) > 500, (q["n"], len(S))
    for x in o["web"]:
        t = sh(x["abstract"])
        ov = len(t & S) / max(len(t), 1)
        title = len(q["title"]) > 25 and N(q["title"])[:50] in N(x["title"] + x["abstract"][:600])
        no = any(k in N(x["url"] + x["title"] + x["abstract"]) for k in (num, num[:4] + num[5:]))
        x["overlap"] = round(ov, 2)
        hit = ov > 0.12 or title or no
        if hit:
            removed += 1
        if hit or ov > 0.04:
            print(
                q["n"],
                "REMOVED" if hit else "kept?",
                "overlap %.2f" % ov,
                "title" if title else "",
                "number" if no else "",
                x["title"][:80].replace("\n", " "),
                x["url"][:70],
            )
        if not hit:
            keep.append(x)
    o["removed"] = len(o["web"]) - len(keep)
    o["web"] = keep
run.save("web.json", out)
print(
    "questions where the web found the source:",
    sum(o["removed"] > 0 for o in out),
    "removed",
    removed,
    "| left per question min",
    min(len(o["web"]) for o in out),
)
L = sorted(len(x["abstract"]) for o in out for x in o["web"][:4])
print(
    "text length of first four: min",
    L[0],
    "median",
    L[len(L) // 2],
    "share>=700: %.2f" % (sum(l >= 700 for l in L) / len(L)),
)
