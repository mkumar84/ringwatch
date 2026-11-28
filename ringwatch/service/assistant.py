"""Investigator assistant: answers questions about one case, with a citation for every claim.

Two knowledge designs are compared by Memory Gate in version 1:
- "rag": BM25 search over the case's evidence and the policy library; the top passages go to the model.
- "long_context": all of the case's evidence and the whole policy library go to the model.
The MeMo-style memory model and the hybrid are deferred to the first post-launch enhancement.

Hard rules enforced in code, not only in the prompt:
1. Citations: every factual sentence must cite ids that were in the prompt. Answers that break this are
   withheld from the user and returned as a refusal with the reason logged.
3. Refusal: when the sources lack the answer the model must say so with a fixed phrase.
4. Access: only the current case's evidence and the policy library are ever retrieved.
Rule 2 (deletions within 24 hours) holds because evidence is rebuilt from the store on every request.
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field

from rank_bm25 import BM25Okapi

from ringwatch.service.evidence import Record

REFUSAL = "Not in the evidence available for this case."
CITE_RE = re.compile(r"\[([A-Za-z0-9§ \-|,;]+?)\]")


def _cited_ids(text: str) -> list[str]:
    """Citations may be grouped: [APP-00001, POL-001 §2] or [APP-00001; APP-00002]."""
    out = []
    for group in CITE_RE.findall(text):
        out += [c.strip() for c in re.split(r"[,;]", group) if c.strip()]
    return out
SYSTEM = f"""You are Ringwatch, an assistant for mortgage fraud investigators at a fictional lender.
Answer ONLY from the SOURCES provided. Each source starts with its id in square brackets.
Rules:
- Every sentence that states a fact must end with one or more citations in square brackets, using the exact
  source ids, for example [APP-00123] or [POL-001 §2].
- You may reason across sources, for example compare the case evidence with a typology note or a policy,
  as long as every claim cites the sources it rests on.
- Do not use outside knowledge. Do not guess. Do not mention applications that are not in the sources.
- If the sources do not contain the answer, reply with exactly: {REFUSAL}
- Be brief: at most five sentences or five bullet points. Plain language, no preamble."""


def _tok(s: str) -> list[str]:
    return re.findall(r"[a-z0-9$§\-]+", s.lower())


@dataclass
class Answer:
    text: str
    mode: str
    raw_text: str = ""
    citations: list[str] = field(default_factory=list)
    sources_given: list[str] = field(default_factory=list)
    valid: bool = True
    withheld_reason: str | None = None
    refused: bool = False
    latency_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0


def retrieve(question: str, records: list[Record], k: int = 8) -> list[Record]:
    corpus = [_tok(r.id + " " + r.title + " " + r.text) for r in records]
    bm = BM25Okapi(corpus)
    q = _tok(question)
    scores = bm.get_scores(q)
    # Exact id mentions always come first (an investigator asking about APP-00123 wants that record)
    ql = question.lower()
    boost = [10.0 if r.id.lower() in ql or r.id.split(" §")[0].lower() in ql else 0.0 for r in records]
    ranked = sorted(range(len(records)), key=lambda i: -(scores[i] + boost[i]))
    return [records[i] for i in ranked[:k]]


def format_sources(records: list[Record]) -> str:
    return "\n\n".join(f"[{r.id}] {r.title}\n{r.text}" for r in records)


def _claim_units(text: str) -> list[list[str]]:
    """Paragraphs (or bullet lines) split into sentences. A citation written after the full stop
    ("five years. [POL-004 §4]") stays with its sentence."""
    paras = []
    for para in re.split(r"\n+", text):
        parts = [p for p in re.split(r"(?<=[.!?])\s+(?!\[)", para.strip()) if p.strip()]
        merged: list[str] = []
        for p in parts:
            if merged and CITE_RE.sub("", p).strip(" .*-") == "":
                merged[-1] += " " + p
            else:
                merged.append(p)
        if merged:
            paras.append(merged)
    return paras


def check_citations(text: str, allowed: set[str]) -> tuple[bool, list[str], str | None]:
    """Rule 1. Every claim must rest on a source the model was given.
    Unit: a sentence is covered by its own citation, or by a citation on the next sentence of the
    same paragraph (one sentence of carry-over, for two-sentence points cited once at the end).
    Headings and label lines carry no claim."""
    if text.strip().startswith(REFUSAL.rstrip(".")):
        return True, [], None
    cited = [c for c in _cited_ids(text) if not c.startswith(REFUSAL.rstrip("."))]
    bad = [c for c in cited if c not in allowed]
    if bad:
        return False, cited, f"Cited ids that were not in the sources: {', '.join(sorted(set(bad)))}"
    uncited = 0
    for sents in _claim_units(text):
        claims = [x for x in sents if len(_tok(CITE_RE.sub("", x))) >= 4 and not x.strip().startswith("#")
                  and not x.strip().rstrip("*").endswith(":")]
        for i, sent in enumerate(sents):
            if sent not in claims or CITE_RE.search(sent):
                continue
            nxt = sents[i + 1] if i + 1 < len(sents) else ""
            if not CITE_RE.search(nxt):
                uncited += 1
    if uncited:
        return False, cited, f"{uncited} sentence(s) without a citation"
    return True, cited, None


class LLM:
    """Thin wrapper so tests can substitute a fake model."""

    def __init__(self, model: str | None = None):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model = model or os.environ.get("RINGWATCH_MODEL", "claude-haiku-5-5")

    def __call__(self, system: str, prompt: str) -> tuple[str, int, int]:
        r = self.client.messages.create(model=self.model, max_tokens=2000,
                                        system=system, messages=[{"role": "user", "content": prompt}])
        text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text").strip()
        return text, r.usage.input_tokens, r.usage.output_tokens


def rag_context(question: str, case_records: list[Record], kb: list[Record]) -> list[Record]:
    """Two pools so policy text doesn't compete with case records for the same slots, plus the case's
    shared-link summary records, which every question about the case needs."""
    links = [r for r in case_records if r.kind == "link"]
    rest = [r for r in case_records if r.kind != "link"]
    typologies = [r for r in kb if r.id.startswith("TYP-")]  # small library: always compared in full
    policies = [r for r in kb if not r.id.startswith("TYP-")]
    picked = links + retrieve(question, rest, k=6) + retrieve(question, policies, k=4) + typologies
    seen, out = set(), []
    for r in picked:
        if r.id not in seen:
            seen.add(r.id)
            out.append(r)
    return out


def ask(question: str, case_records: list[Record], kb: list[Record], mode: str, llm) -> Answer:
    given = rag_context(question, case_records, kb) if mode == "rag" else case_records + kb
    prompt = f"SOURCES\n\n{format_sources(given)}\n\nQUESTION\n{question}"
    t0 = time.perf_counter()
    text, tin, tout = llm(SYSTEM, prompt)
    latency = time.perf_counter() - t0
    allowed = {r.id for r in given}
    ok, cited, why = check_citations(text, allowed)
    ans = Answer(text=text if ok else REFUSAL, raw_text=text, mode=mode, citations=cited, sources_given=sorted(allowed),
                 valid=ok, withheld_reason=why, refused=(text.strip() == REFUSAL) or not ok,
                 latency_s=round(latency, 3), input_tokens=tin, output_tokens=tout)
    return ans
