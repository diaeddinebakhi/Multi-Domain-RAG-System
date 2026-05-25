"""
Multi-domain router.

Given a user query, the router:
  1. Detects the target domain (automotive / electronics / both)
     using a lightweight keyword classifier — no extra LLM call needed.
  2. Dispatches the query to the correct per-domain query engine(s).
  3. Merges results when the query spans multiple domains.

This is the key architectural component that makes this system
"multi-domain" rather than a single flat index.
"""

import re
from dataclasses import dataclass
from typing import Optional

from llama_index.core import VectorStoreIndex
from llama_index.core.query_engine import BaseQueryEngine
from llama_index.core.llms import LLM


# ── Domain keyword sets ────────────────────────────────────────────────────
DOMAIN_KEYWORDS = {
    "automotive": {
        "car", "vehicle", "auto", "truck", "suv", "sedan", "mileage", "km",
        "engine", "horsepower", "transmission", "autotrader", "dealer",
        "drive", "driving", "toyota", "honda", "ford", "mazda", "tesla",
        "electric vehicle", "ev", "hybrid", "gas", "diesel", "4wd", "awd",
    },
    "electronics": {
        "laptop", "computer", "pc", "macbook", "thinkpad", "dell", "asus",
        "processor", "cpu", "ram", "ssd", "gpu", "display", "screen",
        "battery", "charging", "bestbuy", "tech", "device", "gadget",
        "apple", "samsung", "lenovo", "windows", "macos",
    },
}


@dataclass
class RouteResult:
    domains: list[str]
    confidence: str   # "high" | "low" | "both"
    reason: str


def detect_domain(query: str) -> RouteResult:
    """
    Keyword-based domain detector.
    Returns the most likely domain(s) for the query.
    """
    q = query.lower()
    tokens = set(re.findall(r"\b\w+\b", q))

    scores = {
        domain: len(tokens & keywords)
        for domain, keywords in DOMAIN_KEYWORDS.items()
    }

    auto_score  = scores.get("automotive",  0)
    elec_score  = scores.get("electronics", 0)

    if auto_score == 0 and elec_score == 0:
        return RouteResult(
            domains=list(DOMAIN_KEYWORDS.keys()),
            confidence="low",
            reason="No domain keywords found — querying all domains.",
        )
    if auto_score > 0 and elec_score > 0:
        return RouteResult(
            domains=["automotive", "electronics"],
            confidence="both",
            reason=f"Both domains detected (auto={auto_score}, elec={elec_score}).",
        )
    if auto_score >= elec_score:
        return RouteResult(
            domains=["automotive"],
            confidence="high",
            reason=f"Automotive keywords matched ({auto_score} hits).",
        )
    return RouteResult(
        domains=["electronics"],
        confidence="high",
        reason=f"Electronics keywords matched ({elec_score} hits).",
    )


# ── Query engine builder ───────────────────────────────────────────────────
def build_query_engines(
    indexes: dict[str, VectorStoreIndex],
    llm: LLM,
    top_k: int = 4,
) -> dict[str, BaseQueryEngine]:
    """Build one query engine per domain index."""
    engines = {}
    for domain, index in indexes.items():
        engines[domain] = index.as_query_engine(
            llm=llm,
            similarity_top_k=top_k,
            response_mode="compact",
        )
    return engines


# ── Router ─────────────────────────────────────────────────────────────────
class MultiDomainRouter:
    """
    Routes queries to the appropriate domain engine(s)
    and merges responses when multiple domains are relevant.
    """

    def __init__(
        self,
        engines: dict[str, BaseQueryEngine],
        verbose: bool = True,
    ):
        self.engines = engines
        self.verbose = verbose

    def query(self, question: str) -> dict:
        route = detect_domain(question)

        if self.verbose:
            print(f"\n  [router] → {route.domains}  ({route.reason})")

        # Filter to domains we actually have indexes for
        active_domains = [d for d in route.domains if d in self.engines]
        if not active_domains:
            active_domains = list(self.engines.keys())

        responses = {}
        for domain in active_domains:
            engine = self.engines[domain]
            resp   = engine.query(question)
            responses[domain] = {
                "answer":  str(resp),
                "sources": self._extract_sources(resp),
            }

        return {
            "question":      question,
            "routed_to":     active_domains,
            "route_reason":  route.reason,
            "responses":     responses,
            "merged_answer": self._merge(responses, active_domains),
        }

    @staticmethod
    def _extract_sources(response) -> list[dict]:
        sources = []
        for node in getattr(response, "source_nodes", []):
            meta = node.node.metadata or {}
            sources.append({
                "title":  meta.get("title", ""),
                "domain": meta.get("domain", ""),
                "source": meta.get("source", ""),
                "score":  round(node.score, 4) if node.score else None,
            })
        return sources

    @staticmethod
    def _merge(responses: dict, domains: list[str]) -> str:
        if len(domains) == 1:
            return responses[domains[0]]["answer"]
        parts = []
        for domain in domains:
            if domain in responses:
                parts.append(
                    f"**{domain.capitalize()}**:\n{responses[domain]['answer']}"
                )
        return "\n\n".join(parts)
