"""
Document builder — converts raw scraped JSON listings into
LlamaIndex Document objects with structured metadata.

Each listing becomes a natural-language passage so the LLM
can reason over it fluently, plus structured metadata fields
for filtered retrieval (domain, source, price range, etc.).
"""

import json
from pathlib import Path
from typing import Any

from llama_index.core import Document


# ── Text templates per domain ──────────────────────────────────────────────
def _automotive_to_text(item: dict) -> str:
    parts = [f"Vehicle: {item.get('title', 'Unknown')}"]
    if item.get("price"):
        parts.append(f"Price: {item['price']}")
    if item.get("mileage"):
        parts.append(f"Mileage: {item['mileage']}")
    if item.get("location"):
        parts.append(f"Location: {item['location']}")
    if item.get("specs"):
        parts.append(f"Specifications: {', '.join(item['specs'])}")
    if item.get("description"):
        parts.append(f"Details: {item['description']}")
    return "\n".join(parts)


def _electronics_to_text(item: dict) -> str:
    parts = [f"Product: {item.get('title', 'Unknown')}"]
    if item.get("price"):
        parts.append(f"Price: {item['price']}")
    if item.get("rating"):
        parts.append(f"Customer Rating: {item['rating']}")
    if item.get("category"):
        parts.append(f"Category: {item['category']}")
    if item.get("description"):
        parts.append(f"Details: {item['description']}")
    return "\n".join(parts)


DOMAIN_FORMATTERS = {
    "automotive": _automotive_to_text,
    "electronics": _electronics_to_text,
}


def _item_to_document(item: dict) -> Document:
    """Convert a single listing dict to a LlamaIndex Document."""
    domain    = item.get("domain", "unknown")
    formatter = DOMAIN_FORMATTERS.get(domain, lambda x: json.dumps(x))
    text      = formatter(item)

    metadata: dict[str, Any] = {
        "domain":  domain,
        "source":  item.get("source", "unknown"),
        "title":   item.get("title", ""),
        "price":   item.get("price", ""),
    }
    if domain == "automotive":
        metadata["mileage"]  = item.get("mileage", "")
        metadata["location"] = item.get("location", "")
    if domain == "electronics":
        metadata["rating"]   = item.get("rating", "")
        metadata["category"] = item.get("category", "")

    return Document(text=text, metadata=metadata)


def load_documents(data_dir: Path) -> dict[str, list[Document]]:
    """
    Load all domain listings from data_dir.
    Returns a dict: { domain_name: [Document, ...] }
    """
    domain_docs: dict[str, list[Document]] = {}

    for domain_dir in sorted(data_dir.iterdir()):
        if not domain_dir.is_dir():
            continue
        listings_path = domain_dir / "listings.json"
        if not listings_path.exists():
            print(f"  [warn] No listings.json in {domain_dir}, skipping.")
            continue

        with open(listings_path, encoding="utf-8") as f:
            items = json.load(f)

        docs = [_item_to_document(item) for item in items]
        domain_docs[domain_dir.name] = docs
        print(f"  Loaded {len(docs)} documents  [{domain_dir.name}]")

    return domain_docs
