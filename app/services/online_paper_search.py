"""联网学术文献检索与 PDF 下载入库服务（arXiv + OpenAlex + Crossref 多源聚合）。"""

from __future__ import annotations

import ipaddress
import json
import os
import re
import socket
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any
from urllib.parse import quote, urlencode, urlparse
from urllib.request import Request, urlopen

from loguru import logger

_USER_AGENT = "ChatSR/1.0 (mailto:chatsr@local.invalid)"
_VALID_SOURCES = ("arxiv", "openalex", "crossref")
_SEARCH_CACHE: dict[tuple[str, tuple[str, ...], int, int | None], tuple[float, dict[str, Any]]] = {}
_SEARCH_CACHE_TTL_SEC = 180.0


class OnlinePaperSearchError(ValueError):
    """联网检索或 PDF 下载过程中的可展示业务错误。"""


def _clean_ws(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _normalize_title_key(title: str) -> str:
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", str(title or "").lower())


def _safe_filename(title: str, pdf_url: str) -> str:
    base = re.sub(r'[\\/:*?"<>|\r\n]+', " ", str(title or "")).strip()
    base = re.sub(r"\s+", "_", base)[:90].strip("_.")
    if not base:
        tail = Path_stem(pdf_url)
        base = re.sub(r"[^A-Za-z0-9._-]+", "_", tail)[:60].strip("_.") or "online_paper"
    if not base.lower().endswith(".pdf"):
        base += ".pdf"
    return base


def Path_stem(url: str) -> str:
    path = urlparse(url).path.rstrip("/")
    seg = path.rsplit("/", 1)[-1] if "/" in path else path
    if seg.lower().endswith(".pdf"):
        seg = seg[:-4]
    return seg


def _http_get_bytes(url: str, *, timeout: float, accept: str, max_bytes: int | None = None) -> bytes:
    req = Request(
        url,
        headers={
            "User-Agent": _USER_AGENT,
            "Accept": accept,
        },
        method="GET",
    )
    with urlopen(req, timeout=timeout) as resp:
        status = getattr(resp, "status", 200)
        if status >= 400:
            raise OnlinePaperSearchError(f"远端接口返回 HTTP {status}")
        if max_bytes is None:
            return resp.read()
        chunks: list[bytes] = []
        total = 0
        while True:
            buf = resp.read(65536)
            if not buf:
                break
            total += len(buf)
            if total > max_bytes:
                raise OnlinePaperSearchError(
                    f"下载文件超过大小限制（>{max_bytes // (1024 * 1024)} MB）"
                )
            chunks.append(buf)
        return b"".join(chunks)


def _validate_public_http_url(raw_url: str) -> str:
    url = str(raw_url or "").strip()
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise OnlinePaperSearchError("仅支持有效的 http:// 或 https:// 文献地址")
    if parsed.username or parsed.password:
        raise OnlinePaperSearchError("URL 不允许包含嵌入凭据")
    host = parsed.hostname.lower().strip(".")
    if host in {"localhost", "metadata", "metadata.google.internal", "instance-data"}:
        raise OnlinePaperSearchError("禁止访问本地或受限元数据地址")

    def _check_ip(ip_str: str) -> None:
        ip = ipaddress.ip_address(ip_str)
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ):
            raise OnlinePaperSearchError("禁止访问内网或保留 IP 地址")

    try:
        _check_ip(host)
    except ValueError:
        try:
            infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
            for info in infos:
                addr = info[4][0]
                _check_ip(addr)
        except OnlinePaperSearchError:
            raise
        except OSError:
            pass
    return url


def _reconstruct_openalex_abstract(inv_index: dict[str, list[int]] | None) -> str:
    if not isinstance(inv_index, dict) or not inv_index:
        return ""
    pos_words: list[tuple[int, str]] = []
    for word, positions in inv_index.items():
        if not isinstance(positions, list):
            continue
        for pos in positions:
            if isinstance(pos, int) and pos >= 0:
                pos_words.append((pos, str(word)))
    if not pos_words:
        return ""
    pos_words.sort(key=lambda pair: pair[0])
    return _clean_ws(" ".join(word for _, word in pos_words))


def _extract_query_tokens(query: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]{2,}", str(query or "").lower())
    seen: list[str] = []
    for tok in tokens:
        if tok not in seen:
            seen.append(tok)
    return seen


def _build_arxiv_search_query(query: str) -> str:
    parts = re.findall(r"[A-Za-z0-9_-]+|[\u4e00-\u9fff]+", str(query or ""))
    if not parts:
        return f"all:{_clean_ws(query)}"
    return " AND ".join(f"all:{tok}" for tok in parts[:6])


def _query_relevance_score(query: str, item: dict[str, Any]) -> float:
    q_clean = _clean_ws(query).lower()
    title = str(item.get("title") or "").lower()
    abstract = str(item.get("abstract") or "").lower()
    tokens = _extract_query_tokens(query)
    if not tokens:
        return 1.0 if (q_clean and (q_clean in title or q_clean in abstract)) else 0.0
    score = 0.0
    if q_clean and q_clean in title:
        score += 4.0
    elif q_clean and q_clean in abstract:
        score += 2.0
    for tok in tokens:
        if tok in title:
            score += 3.0
        elif tok in abstract:
            score += 1.0
    return score


def _search_arxiv(
    query: str, *, limit: int = 6, year_from: int | None = None, timeout: float = 8.0
) -> list[dict[str, Any]]:
    fetch_count = max(limit * 2, limit) if year_from else limit
    params = urlencode(
        {
            "search_query": _build_arxiv_search_query(query),
            "start": 0,
            "max_results": min(max(1, fetch_count), 25),
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
    )
    raw = _http_get_bytes(
        f"https://export.arxiv.org/api/query?{params}",
        timeout=timeout,
        accept="application/atom+xml, application/xml, text/xml",
    )
    root = ET.fromstring(raw)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    items: list[dict[str, Any]] = []
    for entry in root.findall("atom:entry", ns):
        title = _clean_ws(entry.findtext("atom:title", default="", namespaces=ns))
        if not title:
            continue
        published = _clean_ws(entry.findtext("atom:published", default="", namespaces=ns))
        year = int(published[:4]) if len(published) >= 4 and published[:4].isdigit() else None
        if year_from and year is not None and year < year_from:
            continue
        authors = [
            _clean_ws(a.findtext("atom:name", default="", namespaces=ns))
            for a in entry.findall("atom:author", ns)
        ]
        authors = [a for a in authors if a]
        abstract = _clean_ws(entry.findtext("atom:summary", default="", namespaces=ns))
        abs_url = _clean_ws(entry.findtext("atom:id", default="", namespaces=ns))
        arxiv_id = ""
        if "/abs/" in abs_url:
            arxiv_id = abs_url.rsplit("/abs/", 1)[-1].split("v", 1)[0]
        pdf_url = ""
        for link in entry.findall("atom:link", ns):
            if link.attrib.get("title") == "pdf" or link.attrib.get("type") == "application/pdf":
                pdf_url = str(link.attrib.get("href") or "").strip()
                break
        if not pdf_url and arxiv_id:
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
        if pdf_url.startswith("http://"):
            pdf_url = "https://" + pdf_url[len("http://") :]
        items.append(
            {
                "id": f"arxiv:{arxiv_id or title[:32]}",
                "title": title,
                "authors": ", ".join(authors[:8]) + (" et al." if len(authors) > 8 else ""),
                "year": year,
                "venue": "arXiv",
                "abstract": abstract,
                "doi": "",
                "arxiv_id": arxiv_id,
                "url": abs_url,
                "pdf_url": pdf_url,
                "citation_count": None,
                "source": "arxiv",
            }
        )
        if len(items) >= limit:
            break
    return items


def _search_openalex(
    query: str, *, limit: int = 6, year_from: int | None = None, timeout: float = 8.0
) -> list[dict[str, Any]]:
    query_params: dict[str, Any] = {
        "search": query,
        "per-page": min(max(1, limit), 20),
    }
    if year_from:
        query_params["filter"] = f"from_publication_date:{int(year_from)}-01-01"
    raw = _http_get_bytes(
        f"https://api.openalex.org/works?{urlencode(query_params)}",
        timeout=timeout,
        accept="application/json",
    )
    payload = json.loads(raw.decode("utf-8", errors="replace"))
    results = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(results, list):
        return []
    items: list[dict[str, Any]] = []
    for work in results:
        if not isinstance(work, dict):
            continue
        title = _clean_ws(work.get("display_name") or work.get("title") or "")
        if not title:
            continue
        year = work.get("publication_year")
        try:
            year_int = int(year) if year is not None else None
        except (TypeError, ValueError):
            year_int = None
        if year_from and year_int is not None and year_int < year_from:
            continue
        authorships = work.get("authorships") or []
        authors: list[str] = []
        for auth in authorships:
            if isinstance(auth, dict):
                name = _clean_ws(((auth.get("author") or {}).get("display_name")) or "")
                if name:
                    authors.append(name)
        primary_loc = work.get("primary_location") or {}
        src_obj = primary_loc.get("source") or {}
        venue = _clean_ws(src_obj.get("display_name") or "")
        raw_doi = str(work.get("doi") or "").strip()
        doi = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", raw_doi, flags=re.I).strip()
        oa = work.get("open_access") or {}
        pdf_url = str(primary_loc.get("pdf_url") or "").strip()
        if not pdf_url:
            oa_url = str(oa.get("oa_url") or "").strip()
            if oa_url.lower().endswith(".pdf") or "arxiv.org/pdf" in oa_url.lower():
                pdf_url = oa_url
        landing_url = str(
            primary_loc.get("landing_page_url") or raw_doi or work.get("id") or ""
        ).strip()
        abstract = _reconstruct_openalex_abstract(work.get("abstract_inverted_index"))
        cited_by = work.get("cited_by_count")
        items.append(
            {
                "id": str(work.get("id") or f"openalex:{doi or title[:32]}"),
                "title": title,
                "authors": ", ".join(authors[:8]) + (" et al." if len(authors) > 8 else ""),
                "year": year_int,
                "venue": venue or "OpenAlex",
                "abstract": abstract,
                "doi": doi,
                "arxiv_id": "",
                "url": landing_url,
                "pdf_url": pdf_url,
                "citation_count": int(cited_by) if isinstance(cited_by, int) else None,
                "source": "openalex",
            }
        )
    return items[:limit]


def _search_crossref(
    query: str, *, limit: int = 6, year_from: int | None = None, timeout: float = 8.0
) -> list[dict[str, Any]]:
    params: dict[str, Any] = {
        "query": query,
        "rows": min(max(1, limit), 20),
    }
    if year_from:
        params["filter"] = f"from-pub-date:{int(year_from)}-01-01"
    raw = _http_get_bytes(
        f"https://api.crossref.org/works?{urlencode(params)}",
        timeout=timeout,
        accept="application/json",
    )
    payload = json.loads(raw.decode("utf-8", errors="replace"))
    message = payload.get("message") if isinstance(payload, dict) else None
    results = message.get("items") if isinstance(message, dict) else None
    if not isinstance(results, list):
        return []
    items: list[dict[str, Any]] = []
    for row in results:
        if not isinstance(row, dict):
            continue
        titles = row.get("title") or []
        title = _clean_ws(titles[0] if isinstance(titles, list) and titles else "")
        if not title:
            continue
        year_int: int | None = None
        for key in ("published-print", "published-online", "issued", "created"):
            date_parts = ((row.get(key) or {}).get("date-parts")) or []
            if date_parts and isinstance(date_parts[0], list) and date_parts[0]:
                try:
                    year_int = int(date_parts[0][0])
                    break
                except (TypeError, ValueError):
                    pass
        if year_from and year_int is not None and year_int < year_from:
            continue
        authors_raw = row.get("author") or []
        authors: list[str] = []
        for auth in authors_raw:
            if isinstance(auth, dict):
                full = _clean_ws(f"{auth.get('given', '')} {auth.get('family', '')}")
                if full:
                    authors.append(full)
        venues = row.get("container-title") or []
        venue = _clean_ws(venues[0] if isinstance(venues, list) and venues else "")
        doi = str(row.get("DOI") or "").strip()
        raw_abs = _clean_ws(re.sub(r"<[^>]+>", " ", str(row.get("abstract") or "")))
        pdf_url = ""
        for link in row.get("link") or []:
            if isinstance(link, dict) and "pdf" in str(link.get("content-type") or "").lower():
                pdf_url = str(link.get("URL") or "").strip()
                break
        url = str(row.get("URL") or (f"https://doi.org/{quote(doi)}" if doi else "")).strip()
        cited = row.get("is-referenced-by-count")
        items.append(
            {
                "id": f"crossref:{doi or title[:32]}",
                "title": title,
                "authors": ", ".join(authors[:8]) + (" et al." if len(authors) > 8 else ""),
                "year": year_int,
                "venue": venue or "Crossref",
                "abstract": raw_abs,
                "doi": doi,
                "arxiv_id": "",
                "url": url,
                "pdf_url": pdf_url,
                "citation_count": int(cited) if isinstance(cited, int) else None,
                "source": "crossref",
            }
        )
    return items[:limit]


_SOURCE_RUNNERS = {
    "arxiv": _search_arxiv,
    "openalex": _search_openalex,
    "crossref": _search_crossref,
}


def _dedup_and_rank_papers(
    query: str, items: list[dict[str, Any]], limit: int
) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    by_doi: dict[str, int] = {}
    by_arxiv: dict[str, int] = {}
    by_title: dict[str, int] = {}

    for item in items:
        doi = str(item.get("doi") or "").strip().lower()
        arxiv_id = str(item.get("arxiv_id") or "").strip().lower()
        tkey = _normalize_title_key(item.get("title") or "")
        existing_idx: int | None = None
        if doi and doi in by_doi:
            existing_idx = by_doi[doi]
        elif arxiv_id and arxiv_id in by_arxiv:
            existing_idx = by_arxiv[arxiv_id]
        elif tkey and tkey in by_title:
            existing_idx = by_title[tkey]

        if existing_idx is None:
            idx = len(merged)
            merged.append(dict(item))
            if doi:
                by_doi[doi] = idx
            if arxiv_id:
                by_arxiv[arxiv_id] = idx
            if tkey:
                by_title[tkey] = idx
        else:
            cur = merged[existing_idx]
            if not cur.get("pdf_url") and item.get("pdf_url"):
                cur["pdf_url"] = item["pdf_url"]
            if len(str(item.get("abstract") or "")) > len(str(cur.get("abstract") or "")):
                cur["abstract"] = item["abstract"]
            if not cur.get("doi") and doi:
                cur["doi"] = item["doi"]
                by_doi[doi] = existing_idx
            if not cur.get("arxiv_id") and arxiv_id:
                cur["arxiv_id"] = item["arxiv_id"]
                by_arxiv[arxiv_id] = existing_idx
            cur_cite = cur.get("citation_count")
            new_cite = item.get("citation_count")
            if isinstance(new_cite, int) and (not isinstance(cur_cite, int) or new_cite > cur_cite):
                cur["citation_count"] = new_cite
            if cur.get("venue") in {"", "arXiv", "OpenAlex", "Crossref"} and item.get("venue"):
                cur["venue"] = item["venue"]

    scored = [(row, _query_relevance_score(query, row)) for row in merged]
    if any(rel > 0 for _, rel in scored):
        scored = [(row, rel) for row, rel in scored if rel > 0]
    scored.sort(
        key=lambda pair: (
            round(pair[1], 2),
            1 if pair[0].get("pdf_url") else 0,
            1 if pair[0].get("abstract") else 0,
            int(pair[0].get("citation_count") or 0),
        ),
        reverse=True,
    )
    return [row for row, _ in scored[:limit]]


def search_online_papers(
    query: str,
    *,
    sources: tuple[str, ...] | list[str] = _VALID_SOURCES,
    limit: int = 8,
    year_from: int | None = None,
    timeout: float = 8.0,
    use_cache: bool = True,
) -> dict[str, Any]:
    """并发检索 arXiv / OpenAlex / Crossref 学术文献并去重返回。"""
    cleaned_query = _clean_ws(query)
    if not cleaned_query:
        raise OnlinePaperSearchError("检索关键词不能为空")

    active_sources: list[str] = []
    for s in sources:
        norm = str(s or "").strip().lower()
        if norm in _SOURCE_RUNNERS and norm not in active_sources:
            active_sources.append(norm)
    if not active_sources:
        active_sources = list(_VALID_SOURCES)

    clamped_limit = max(1, min(20, int(limit or 8)))
    cache_key = (cleaned_query.lower(), tuple(sorted(active_sources)), clamped_limit, year_from)
    now = time.monotonic()
    if use_cache and not os.environ.get("PYTEST_CURRENT_TEST"):
        cached = _SEARCH_CACHE.get(cache_key)
        if cached is not None and (now - cached[0]) < _SEARCH_CACHE_TTL_SEC:
            return dict(cached[1])

    per_source_limit = max(3, min(12, clamped_limit))
    collected: list[dict[str, Any]] = []
    succeeded_sources: list[str] = []

    with ThreadPoolExecutor(max_workers=len(active_sources)) as pool:
        futures = {
            pool.submit(
                _SOURCE_RUNNERS[src],
                cleaned_query,
                limit=per_source_limit,
                year_from=year_from,
                timeout=timeout,
            ): src
            for src in active_sources
        }
        for fut in as_completed(futures):
            src = futures[fut]
            try:
                rows = fut.result()
                if isinstance(rows, list):
                    collected.extend(rows)
                succeeded_sources.append(src)
            except Exception as exc:
                logger.warning(f"联网文献检索源 {src} 失败（已跳过）：{exc}")

    items = _dedup_and_rank_papers(cleaned_query, collected, clamped_limit)
    payload = {
        "query": cleaned_query,
        "total": len(items),
        "sources_used": succeeded_sources,
        "items": items,
    }
    if use_cache and items and not os.environ.get("PYTEST_CURRENT_TEST"):
        _SEARCH_CACHE[cache_key] = (now, payload)
    return payload


def download_online_paper_pdf(
    pdf_url: str,
    *,
    title: str = "",
    max_bytes: int = 50 * 1024 * 1024,
    timeout: float = 30.0,
) -> tuple[bytes, str]:
    """安全下载公网 PDF 字节流并校验 %PDF 文件头。"""
    safe_url = _validate_public_http_url(pdf_url)
    try:
        raw = _http_get_bytes(
            safe_url,
            timeout=timeout,
            accept="application/pdf, application/octet-stream",
            max_bytes=max_bytes,
        )
    except OnlinePaperSearchError:
        raise
    except Exception as exc:
        raise OnlinePaperSearchError(f"下载 PDF 失败：{exc}") from exc

    if not raw or not raw.lstrip()[:10].startswith(b"%PDF"):
        raise OnlinePaperSearchError("目标链接返回的不是有效的 PDF 文件")
    return raw, _safe_filename(title, safe_url)
