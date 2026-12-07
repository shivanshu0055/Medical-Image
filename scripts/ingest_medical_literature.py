"""
MedBoard — scripts/ingest_medical_literature.py
Tier 1 Real Literature Ingestion Pipeline

Fetches open-access, peer-reviewed full-text JATS XML articles from NCBI PubMed
Central (PMC) via E-utilities, parses clinical sections cleanly, chunks them
at paragraph boundaries, classifies clinical categories, and outputs structured
JSON with verifiable PMCID / PMID / DOI / URL citations into:
    rag/knowledge_base/pmc_literature_kb.json

Usage:
    python scripts/ingest_medical_literature.py
"""

from __future__ import annotations

import json
import re
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


PMC_SOURCES: list[dict[str, str]] = [
    {
        "pmcid": "PMC7904519",
        "tumor_type": "glioma",
        "guideline_org": "EANO",
    },
    {
        "pmcid": "PMC5786563",
        "tumor_type": "glioma",
        "guideline_org": "PMC Review",
    },
    {
        "pmcid": "PMC10366012",
        "tumor_type": "pituitary",
        "guideline_org": "WHO CNS5 / Pituitary",
    },
    {
        "pmcid": "PMC11246317",
        "tumor_type": "meningioma",
        "guideline_org": "Systematic Review",
    },
    {
        "pmcid": "PMC9890055",
        "tumor_type": "meningioma",
        "guideline_org": "PMC Clinical Study",
    },
    {
        "pmcid": "PMC10272700",
        "tumor_type": "meningioma",
        "guideline_org": "PMC Clinical Study",
    },
    {
        "pmcid": "PMC12982668",
        "tumor_type": "general",
        "guideline_org": "BRISC (Sci Data)",
    },
]

SKIP_SECTION_PATTERNS = (
    "methods",
    "materials and methods",
    "statistical",
    "ethics",
    "ethical",
    "funding",
    "acknowledg",
    "author contribution",
    "conflict of interest",
    "competing interest",
    "data availability",
    "code availability",
    "supplementary",
    "abbreviations",
    "study selection",
    "search strategy",
    "quality assessment",
    "risk of bias",
    "eligibility",
    "patients and data collection",
    "scanning solutions",
    "image data collection",
    "file naming",
)

CLINICAL_VOCAB = [
    "glioma", "glioblastoma", "astrocytoma", "oligodendroglioma", "idh", "1p/19q",
    "meningioma", "dural", "dural tail", "extra-axial", "intra-axial", "brain invasion",
    "pituitary", "pitnet", "adenoma", "sellar", "suprasellar", "optic chiasm", "cavernous sinus",
    "mri", "t1", "t2", "flair", "dwi", "perfusion", "contrast", "gadolinium", "edema",
    "necrosis", "ring enhancement", "margin", "circumscribed", "infiltrative", "irregular",
    "multifocal", "mass effect", "midline shift", "who", "cns5", "grade", "differential",
    "metastasis", "craniopharyngioma", "schwannoma", "lymphoma", "abscess", "cyst",
    "surveillance", "resection", "biopsy", "radiotherapy", "radiosurgery", "endocrine",
    "visual field", "brisc", "2d", "axial", "coronal", "sagittal", "no tumor", "normal",
]


def _clean_text(raw: str) -> str:
    text = re.sub(r"\s+", " ", raw).strip()
    # Remove inline citation markers like [12], [1, 2], [12–15], (12)
    text = re.sub(r"\s*\[\s*\d+(?:\s*[,–-]\s*\d+)*\s*\]", "", text)
    text = re.sub(r"\s+([.,;:])", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _extract_paragraph_text(p_elem: ET.Element) -> str:
    """Extract clean text from a JATS <p> element, omitting <table-wrap> / <fig>."""
    parts: list[str] = []

    def _walk(node: ET.Element) -> None:
        tag = node.tag.split("}")[-1]
        if tag in ("table-wrap", "fig", "disp-formula", "sup"):
            # Skip superscript citation numbers and embedded tables/figures
            if node.tail:
                parts.append(node.tail)
            return
        if node.text:
            parts.append(node.text)
        for child in node:
            _walk(child)
        if node.tail:
            parts.append(node.tail)

    _walk(p_elem)
    return _clean_text("".join(parts))


def _infer_category(section_title: str, text: str, default_type: str) -> str:
    combined = f"{section_title} {text}".lower()
    if any(k in combined for k in ("limitation", "intended use", "caveat", "brisc", "planar")):
        return "clinical_caveat"
    if any(k in combined for k in ("differential", "mimic", "distinguish", "craniopharyngioma", "metastas", "hemangiopericytoma")):
        return "differential_diagnosis"
    if any(k in combined for k in ("recommend", "workup", "management", "treatment", "surveillance", "follow-up", "resection", "radiotherapy", "biopsy", "preoperative diagnostics")):
        return "clinical_workup"
    if any(k in combined for k in ("mri", "imaging", "t1", "t2", "flair", "dwi", "perfusion", "dural tail", "sellar", "chiasm", "edema", "necrosis", "border", "margin")):
        return "imaging_features"
    if any(k in combined for k in ("who", "classification", "patholog", "histolog", "idh", "1p/19q", "pitnet", "molecular", "grade")):
        return "pathology_classification"
    return "clinical_risk" if default_type != "general" else "clinical_caveat"


def _extract_keywords(text: str, section_title: str) -> list[str]:
    low = f"{section_title} {text}".lower()
    found = [kw for kw in CLINICAL_VOCAB if kw in low]
    return found[:12]


def _chunk_paragraphs(paragraphs: list[str], min_words: int = 90, max_words: int = 230) -> list[str]:
    chunks: list[str] = []
    buf: list[str] = []
    buf_words = 0

    for para in paragraphs:
        w = len(para.split())
        if w < 15:
            continue
        # Drop pure numeric/p-value heavy statistical boilerplate
        digit_ratio = sum(ch.isdigit() for ch in para) / max(len(para), 1)
        if digit_ratio > 0.14:
            continue

        if buf and buf_words + w > max_words:
            if buf_words >= min_words:
                chunks.append(" ".join(buf))
                buf = [para]
                buf_words = w
            else:
                buf.append(para)
                buf_words += w
                chunks.append(" ".join(buf))
                buf = []
                buf_words = 0
        else:
            buf.append(para)
            buf_words += w

    if buf and buf_words >= 45:
        chunks.append(" ".join(buf))
    return chunks


def fetch_and_parse_pmc(source_cfg: dict[str, str], max_chunks_per_paper: int = 24) -> list[dict[str, Any]]:
    pmcid = source_cfg["pmcid"]
    default_tumor_type = source_cfg["tumor_type"]
    guideline_org = source_cfg["guideline_org"]

    url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id={pmcid}&retmode=xml"
    req = urllib.request.Request(url, headers={"User-Agent": "MedBoard-Research/1.0"})
    raw_xml = urllib.request.urlopen(req, timeout=30).read()
    root = ET.fromstring(raw_xml)

    art_title_el = root.find(".//front//article-meta//title-group/article-title")
    article_title = _clean_text("".join(art_title_el.itertext())) if art_title_el is not None else pmcid

    journal_el = root.find(".//front//journal-meta//journal-title")
    journal = _clean_text("".join(journal_el.itertext())) if journal_el is not None else "PubMed Central"

    year_el = root.find(".//front//article-meta//pub-date/year")
    pub_year = year_el.text.strip() if year_el is not None and year_el.text else ""

    pmid_el = root.find(".//front//article-meta//article-id[@pub-id-type='pmid']")
    pmid = pmid_el.text.strip() if pmid_el is not None and pmid_el.text else ""

    doi_el = root.find(".//front//article-meta//article-id[@pub-id-type='doi']")
    doi = doi_el.text.strip() if doi_el is not None and doi_el.text else ""

    pmc_url = f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/"
    source_citation = f"{journal} ({pub_year}) · {pmcid}" + (f" · PMID:{pmid}" if pmid else "")

    entries: list[dict[str, Any]] = []
    chunk_counter = 0

    for sec in root.findall(".//body//sec"):
        sec_title_el = sec.find("title")
        sec_title = _clean_text("".join(sec_title_el.itertext())) if sec_title_el is not None else "Overview"
        sec_low = sec_title.lower()

        if any(skip in sec_low for skip in SKIP_SECTION_PATTERNS):
            # Keep BRISC dataset/imaging/limitation subsections even if under Methods
            if pmcid != "PMC12982668" or not any(
                keep in sec_low for keep in ("imaging", "composition", "planar", "limitation", "motivation")
            ):
                continue

        # Direct <p> children of this <sec> (avoids duplicating nested subsections)
        direct_paras = [
            _extract_paragraph_text(p)
            for p in sec.findall("p")
        ]
        chunks = _chunk_paragraphs(direct_paras)
        for chunk_text in chunks:
            chunk_counter += 1
            if chunk_counter > max_chunks_per_paper:
                break

            t_type = default_tumor_type
            if pmcid == "PMC12982668" and "no tumor" in chunk_text.lower():
                t_type = "no_tumor"

            category = _infer_category(sec_title, chunk_text, t_type)
            keywords = _extract_keywords(chunk_text, sec_title)
            entry_id = f"{pmcid.lower()}_{chunk_counter:02d}"

            entries.append(
                {
                    "id": entry_id,
                    "tumor_type": t_type,
                    "category": category,
                    "title": f"{sec_title} — {article_title[:75]}".rstrip(),
                    "source": source_citation,
                    "guideline_org": guideline_org,
                    "pmcid": pmcid,
                    "pmid": pmid,
                    "doi": doi,
                    "section": sec_title,
                    "url": pmc_url,
                    "keywords": keywords,
                    "text": chunk_text,
                }
            )
        if chunk_counter >= max_chunks_per_paper:
            break

    return entries


def main() -> None:
    all_entries: list[dict[str, Any]] = []
    for cfg in PMC_SOURCES:
        pmcid = cfg["pmcid"]
        print(f"[ingest] Fetching {pmcid} ({cfg['tumor_type']})...")
        try:
            items = fetch_and_parse_pmc(cfg)
            print(f"         -> Extracted {len(items)} structured chunks.")
            all_entries.extend(items)
        except Exception as e:
            print(f"         -> Failed {pmcid}: {e}")
        time.sleep(0.4)  # Respect NCBI E-utilities rate limits (<=3 req/s without key)

    out_path = PROJECT_ROOT / "rag" / "knowledge_base" / "pmc_literature_kb.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_entries, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ingest] Saved {len(all_entries)} total peer-reviewed chunks to '{out_path}'.")


if __name__ == "__main__":
    main()
