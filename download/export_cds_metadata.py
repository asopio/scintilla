#!/usr/bin/env python3
"""Export structured METADATA for every record of a CDS collection to JSON.

Companion to ``export_cds_pdfs.py`` (which fetches the PDFs).  This script
fetches the same records' *metadata* -- the full MARC record plus the
**Discussion (comments)** tab -- and writes one JSON object per record.

Each output record looks like::

    {
      "recid": "2978037",
      "report_number": "ATL-COM-PHYS-2026-994",
      "title": "...",
      "authors": [{"name": "...", "email": "...", "affiliation": "...",
                   "ids": {"inspire": "...", "cds": "..."}}],
      "abstract": "...",
      "year": "2026", "date": "24 Dec 2026",
      "subjects": [...], "keywords": [...], "categories": [...],
      "files": [{"name": "...", "url": "...", "size": "..."}],
      "url": "https://cds.cern.ch/record/2978037",
      "discussion": {
         "count": 2,
         "url": "https://cds.cern.ch/record/2977803/comments",
         "comments": [
            {"comid": "356216", "author": "Riccardo Longo",
             "email": "riccardo.longo@cern.ch", "date": "25 Dec 2026, 00:25",
             "text": "Dear Pavel, ..."}
         ]
      }
    }

The Discussion tab is fetched per record from ``/record/<recid>/comments``
(Invenio "webcomments").  A record with no discussion costs one cheap request
and yields ``"count": 0, "comments": []``.  Use ``--noComments`` to skip the
tab entirely (metadata only -- much faster for very large collections).

Restricted (CERN SSO-gated) collections work exactly like the PDF exporter:
pass ``--cookie`` / ``--cookieFile`` (see ``cds_login_helper.py``).  An
expired session mid-run is reported and the script exits 5; re-run with a
fresh cookie and ``--resume`` (the default) continues where it stopped.

Examples
--------
  # small authenticated sample, JSON Lines (default) + Discussion tab
  pixi run python download/export_cds_metadata.py "ATLAS Communications Physics" \
      --cookieFile cds_cookies.txt --maxRecords 20 --out acp_metadata.jsonl

  # single JSON array instead of JSONL
  ... --out acp_metadata.json --format json

  # whole collection, metadata only (no per-record Discussion fetch)
  ... --noComments --out acp_metadata.jsonl

  # FULL sweep with the Discussion tab, parallelised (default 4 workers).
  # ~25k records x ~0.4s/record ~ 2-3h at --workers 6; if the SSO cookie
  # expires first the run exits 5 -- re-export the cookie and re-run with
  # --resume (the default) to continue exactly where it stopped.
  ... --workers 6 --out acp_metadata.jsonl

  # Mirror a year-organised PDF layout: one JSONL per year directory
  # (<DIR>/<year>/metadata.jsonl).  The year comes from the ATL-COM-PHYS
  # report number, matching how the PDFs were filed by year.
  ... --partitionByYear /global/homes/a/asopio/atlas/datasets/cds/acp \
      --workers 6
"""

import argparse
import html as html_mod
import json
import os
import re
import sys
import time
import urllib.parse
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Reuse the downloader's battle-tested HTTP / auth / search machinery.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_cds_pdfs as cds  # noqa: E402
from export_cds_pdfs import (  # noqa: E402
    DEFAULT_BASE_URL,
    DEFAULT_USER_AGENT,
    AuthError,
    BotChallengeError,
    CDSError,
    DateFilterIgnoredError,
    NetworkError,
    _localname,
    _looks_like_filename,
    _tag_base,
    build_date_params,
    check_auth,
    http_get,
    install_session_cookies,
    resolve_search_params,
    set_proxy,
)

# CDS webcomments page size (the "nb=" parameter); records with more comments
# than this are paginated via /record/<id>/comments/display.
COMMENT_PAGE_SIZE = 100


# ---------------------------------------------------------------------------
# MARC -> structured dict
# ---------------------------------------------------------------------------

def _subfields(el):
    """Collect a datafield's subfields as {code: [values]}."""
    subs = {}
    for sf in el:
        if _localname(sf.tag) == "subfield":
            code = (sf.get("code") or "").strip()
            value = (sf.text or "").strip()
            if value:
                subs.setdefault(code, []).append(value)
    return subs


def _first(subs, code):
    vals = subs.get(code)
    return vals[0] if vals else ""


def _author_ids(subs):
    """Parse 100/700 $0 authority strings: 'AUTHOR|(INSPIRE)INSPIRE-x' etc."""
    ids = {}
    for value in subs.get("0", []):
        m = re.match(r"AUTHOR\|\((\w+)\)(.+)", value.strip())
        if m:
            ids[m.group(1).lower()] = m.group(2).strip()
    return ids


def parse_marc_full(rec_el):
    """Parse one MARC <record> element into a rich, flat-ish dict.

    Tolerates both the search-XML flavour (``<record>`` with controlfield
    tag="001") and the OAI flavour.  Field mapping (MARC tag -> key):
      001 recid, 005 modified, 037 report_number, 088 alt_report_number,
      041 language, 100/700 authors, 245 title, 260 year, 269 publication,
      300 extent, 520 abstract, 650 subjects, 653 keywords, 690 categories,
      693 experiment, 710 unit, 856 files, 859 contacts, 963 access,
      980 collection codes (or files, in the search-XML file-list flavour).
    Multi-valued string tags (037, 088) accumulate across repeated fields
    ("; "-joined), matching the PDF exporter's manifest; 041 codes are
    deduplicated.
    """
    recid = (rec_el.get("recid") or "").strip()
    modified = ""
    title = ""
    report_parts = []
    alt_report_parts = []
    language = []
    abstract_parts = []
    extent = ""
    year = ""
    place = publisher = pubdate = ""
    subjects = []
    keywords = []
    categories = []
    accelerator = experiment = ""
    unit = ""
    contacts = []
    access = ""
    collection_codes = []
    files = []
    authors = []

    for el in rec_el.iter():
        lname = _localname(el.tag)
        if lname == "controlfield":
            tag = (el.get("tag") or el.get("name") or "").strip()
            text = (el.text or "").strip()
            if tag in ("001", "recid") and not recid:
                recid = text
            elif tag == "005":
                modified = text
        elif lname == "datafield":
            tag = _tag_base(el.get("tag") or el.get("name") or "")
            subs = _subfields(el)
            a = _first(subs, "a")

            if tag == "037":
                # Accumulate across ALL 037 fields: records often carry several
                # report numbers (arXiv, institution, ATL-COM-PHYS-...), and the
                # year-partitioning key lives in the ATL-COM-PHYS one.  Keeping
                # only the last field would mis-bucket such records.
                report_parts.extend(v for v in subs.get("a", []) if v)
            elif tag == "088":
                alt_report_parts.extend(v for v in subs.get("9", []) if v)
            elif tag == "041":
                for v in subs.get("a", []):
                    if v and v not in language:
                        language.append(v)
            elif tag == "245":
                parts = [a] + subs.get("b", [])
                title = title or " ".join(p for p in parts if p).strip()
            elif tag == "260":
                year = year or _first(subs, "c")
            elif tag == "269":
                place = place or _first(subs, "a")
                publisher = publisher or _first(subs, "b")
                pubdate = pubdate or _first(subs, "c")
            elif tag == "300":
                extent = extent or a
            elif tag == "520":
                if a:
                    abstract_parts.append(a)
            elif tag in ("100", "700"):
                if a or subs.get("m") or subs.get("u"):
                    authors.append({
                        "name": a,
                        "email": _first(subs, "m"),
                        "affiliation": _first(subs, "u"),
                        "ids": _author_ids(subs),
                        "role": "main" if tag == "100" else "author",
                    })
            elif tag == "650":
                subjects.append({"term": a, "source": _first(subs, "2")})
            elif tag == "653":
                keywords.append({"term": a, "source": _first(subs, "9")})
            elif tag == "690":
                if a:
                    categories.append(a)
            elif tag == "693":
                accelerator = accelerator or _first(subs, "a")
                experiment = experiment or _first(subs, "e")
            elif tag == "710":
                unit = unit or _first(subs, "5")
            elif tag == "856":
                if subs.get("x"):  # derived file (icon/thumbnail): skip
                    continue
                url = _first(subs, "u")
                if url:
                    name = urllib.parse.unquote(
                        urllib.parse.urlsplit(url).path.rsplit("/", 1)[-1]
                    )
                    files.append({
                        "name": name,
                        "url": url,
                        "size": _first(subs, "s"),
                        "desc": _first(subs, "y"),
                    })
            elif tag == "859":
                for value in subs.get("f", []):
                    if value:
                        contacts.append(value)
            elif tag == "963":
                access = access or a
            elif tag == "980":
                # 980 is a file list in some flavours and a collection/type
                # code in others; require file-like evidence for the former.
                is_file = bool(subs.get("c") or subs.get("e") or subs.get("u"))
                if not is_file and subs.get("a"):
                    is_file = _looks_like_filename(subs["a"][0])
                if is_file:
                    if subs.get("a"):
                        files.append({
                            "name": subs["a"][0],
                            "url": "",
                            "size": _first(subs, "u"),
                            "desc": _first(subs, "c"),
                        })
                else:
                    for value in subs.get("a", []):
                        if value:
                            collection_codes.append(value)

    return {
        "recid": recid,
        "modified": modified,
        "report_number": "; ".join(report_parts),
        "alt_report_number": "; ".join(alt_report_parts),
        "title": title,
        "language": language,
        "authors": authors,
        "abstract": " ".join(abstract_parts).strip(),
        "extent": extent,
        "year": year,
        "publication": {"place": place, "publisher": publisher, "date": pubdate},
        "subjects": subjects,
        "keywords": keywords,
        "categories": categories,
        "experiment": {"accelerator": accelerator, "experiment": experiment},
        "unit": unit,
        "contacts": contacts,
        "access": access,
        "collections": collection_codes,
        "files": files,
    }


# ---------------------------------------------------------------------------
# Discussion (webcomments) extraction
# ---------------------------------------------------------------------------

def _clean_comment_text(frag):
    """HTML fragment -> readable plain text (paragraph breaks preserved)."""
    txt = re.sub(r"<br\s*/?>", "\n", frag, flags=re.I)
    txt = re.sub(r"</p>", "\n\n", txt, flags=re.I)
    txt = re.sub(r"<[^>]+>", "", txt)
    txt = html_mod.unescape(txt)
    txt = txt.replace("\xa0", " ").replace("\u200b", "")
    txt = re.sub(r"[ \t]+\n", "\n", txt)
    txt = re.sub(r"\n{3,}", "\n\n", txt)
    return txt.strip()


def extract_comments(html_text):
    """Parse every webcomment block out of a /record/<id>/comments page."""
    comments = []
    parts = re.split(r'(?=<div class="webcomment_comment_box">)', html_text)
    for part in parts[1:]:
        comid_m = re.search(r'id="C(\d+)"', part)
        email_m = re.search(r'class="maillink">([^<]+)</a>', part)
        msgto_m = re.search(r'msg_to=([^&"]+)', part)
        date_m = re.search(r'webcomment_comment_date">([^<]+)<', part)
        body_m = re.search(
            r'webcomment_comment_body">(.*?)'
            r'(?:<div class="webcomment_comment_options"|$)',
            part,
            re.S,
        )
        # The display name is only recoverable from msg_to when CDS put a
        # name there; for internal replies it is a numeric user id, so the
        # e-mail address is the reliable author key.
        name = None
        if msgto_m:
            raw = html_mod.unescape(msgto_m.group(1)).strip()
            if raw and not raw.isdigit():
                name = raw
        comments.append({
            "comid": comid_m.group(1) if comid_m else None,
            "author": name,
            "email": html_mod.unescape(email_m.group(1)).strip() if email_m else None,
            "date": html_mod.unescape(date_m.group(1)).strip() if date_m else None,
            "text": _clean_comment_text(body_m.group(1)) if body_m else "",
        })
    return comments


def _discussion_count(html_text):
    m = re.search(r"Discussion\s*\((\d+)\)", html_text)
    return int(m.group(1)) if m else None


def fetch_discussion(base, recid, user_agent, timeout, delay=0.0):
    """Fetch a record's Discussion tab; return {count, url, comments}."""
    url = f"{base}/record/{recid}/comments?ln=en"
    _status, _ctype, body = http_get(url, timeout=timeout, user_agent=user_agent)
    html_text = body.decode("utf-8", "replace")
    total = _discussion_count(html_text)
    comments = extract_comments(html_text)

    # Paginate only when the tab reports more comments than one page holds.
    page = 1
    while total is not None and len(comments) < total:
        page += 1
        purl = (f"{base}/record/{recid}/comments/display"
                f"?ln=en&nb={COMMENT_PAGE_SIZE}&p={page}")
        _s, _c, body = http_get(purl, timeout=timeout, user_agent=user_agent)
        more = extract_comments(body.decode("utf-8", "replace"))
        if not more:
            break
        comments.extend(more)
        if len(more) < COMMENT_PAGE_SIZE:
            break
    if delay:
        time.sleep(delay)
    return {
        "count": total if total is not None else len(comments),
        "url": f"{base}/record/{recid}/comments",
        "comments": comments,
    }


# ---------------------------------------------------------------------------
# Search pagination (yields raw <record> elements)
# ---------------------------------------------------------------------------

def iter_raw_records(base, params, page_size, user_agent, timeout,
                     max_records=0):
    """Yield raw MARC <record> elements, paging through /search (of=xm)."""
    offset = 0
    page_no = 0
    prev_first = None
    seen = 0
    first_len = 0
    while True:
        page_params = dict(params)
        page_params["of"] = "xm"
        page_params["rg"] = str(page_size)
        page_params["jrec"] = str(1 + offset)
        url = f"{base}/search?{urllib.parse.urlencode(page_params)}"
        status, _ctype, body = http_get(url, timeout=timeout, user_agent=user_agent)
        cds.check_not_bot_challenge(url, body)
        if status != 200:
            raise CDSError(f"Search request failed with HTTP {status}.\n  URL: {url}")
        try:
            root = ET.fromstring(body)
        except ET.ParseError as error:
            raise CDSError(f"Could not parse search XML at offset {offset}: {error}")
        records = [el for el in root.iter() if _localname(el.tag) == "record"]
        page_no += 1
        if not records:
            return
        first_id = parse_marc_full(records[0])["recid"]
        if prev_first is not None and offset > 0 and first_id == prev_first:
            raise CDSError("The server returned the same page twice (jrec ignored).")
        prev_first = first_id
        print(f"  search page {page_no}: +{len(records)} records "
              f"(total {offset + len(records)})", flush=True)
        for el in records:
            yield el
            seen += 1
            if max_records and seen >= max_records:
                return
        offset += len(records)
        if first_len == 0:
            first_len = len(records)
        m = re.search(r"Search-Engine-Total-Number-Of-Results:\s*([\d,]+)",
                      body[:4000].decode("utf-8", "replace"))
        total = int(m.group(1).replace(",", "")) if m else None
        if total is not None and offset >= total:
            return
        if page_no > 1 and len(records) < first_len and (total is None or offset < total):
            return


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------

def _load_existing_recids(path):
    """recids already present in an output file (for --resume)."""
    recids = set()
    if not path.exists():
        return recids
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return recids
    for m in re.finditer(r'"recid"\s*:\s*"(\d+)"', text):
        recids.add(m.group(1))
    return recids


def _load_json_array(path):
    """Load a previously written JSON-array output file (for --resume)."""
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return []
    return data if isinstance(data, list) else []


# ---------------------------------------------------------------------------
# Year partitioning (--partitionByYear)
# ---------------------------------------------------------------------------

# The year-organised PDF layout (acp/<year>/) is keyed by the year embedded
# in the ATL note report number -- validated against the on-disk layout
# (19,523/19,523 records, 0 disagreements, 2026-12-28): ATL-COM-PHYS-YYYY-NNN
# from 2000 on, two-digit ATL-COM-PHYS-YY-NNN before that (98 -> 1998).
_NOTE_YEAR_RE = re.compile(r"\bATL-COM-PHYS-(\d{2}|\d{4})-\d+")
_ATL_YEAR_RE = re.compile(r"\bATL(?:AS)?-[A-Z]+(?:-[A-Z]+)?-(\d{2}|\d{4})-\d+")


def _expand_note_year(digits):
    """'99' -> '1999', '2007' -> '2007' (two-digit years pivot at 70)."""
    if len(digits) == 4:
        return digits
    n = int(digits)
    return str(1900 + n) if n >= 70 else str(2000 + n)


def year_from_meta(meta):
    """Year bucket for --partitionByYear.

    Priority: ATL-COM-PHYS note-number year, then any ATL report-number year
    (e.g. ATLAS-COM-CONF-...), then the 260$c publication year.  Records with
    none of these land in the "unknown" bucket.
    """
    for pattern in (_NOTE_YEAR_RE, _ATL_YEAR_RE):
        for text in (meta.get("report_number") or "",
                     meta.get("alt_report_number") or ""):
            match = pattern.search(text)
            if match:
                return _expand_note_year(match.group(1))
    year = (meta.get("year") or "").strip()
    return year if re.fullmatch(r"\d{4}", year) else "unknown"


def _load_partitioned_recids(root):
    """recids already present across <root>/<year>/metadata.jsonl (--resume)."""
    recids = set()
    if root.is_dir():
        for path in sorted(root.glob("*/metadata.jsonl")):
            recids |= _load_existing_recids(path)
    return recids


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("category", help="CDS collection name, e.g. 'ATLAS Communications Physics'")
    parser.add_argument("--out", default="", help="Output file (.jsonl or .json)")
    parser.add_argument("--partitionByYear", default="",
                        help="Write <DIR>/<year>/metadata.jsonl, mirroring a year-organised "
                             "PDF layout (e.g. .../cds/acp/<year>/*.pdf).  The year is taken "
                             "from the ATL-COM-PHYS report number (validated against the "
                             "on-disk layout); falls back to any ATL report year, then the "
                             "260$c publication year, else an 'unknown' bucket.  JSONL only, "
                             "and mutually exclusive with --out.")
    parser.add_argument("--format", choices=["auto", "jsonl", "json"], default="auto",
                        help="Output format (default auto: .json -> json array, else jsonl)")
    parser.add_argument("--query", default="", help="Extra CDS search query within the collection")
    parser.add_argument("--dateRange", default="", help="Creation-date filter 'YYYY-MM-DD--YYYY-MM-DD'")
    parser.add_argument("--maxRecords", type=int, default=0, help="Stop after N records (0 = all)")
    parser.add_argument("--pageSize", type=int, default=200, help="Search records per page (default 200)")
    parser.add_argument("--noComments", action="store_true",
                        help="Skip the per-record Discussion fetch (metadata only, much faster)")
    parser.add_argument("--workers", type=int, default=4,
                        help="Parallel Discussion-fetch threads (default 4; 1 = sequential). "
                             "Each worker keeps its own polite --delay gap, so total request "
                             "rate scales with --workers; CDS comment pages set no cookies, so "
                             "the shared session opener is safe here.")
    parser.add_argument("--delay", type=float, default=0.3, help="Seconds between fetches PER WORKER (default 0.3)")
    parser.add_argument("--timeout", type=float, default=180, help="HTTP timeout seconds (default 180)")
    parser.add_argument("--retries", type=int, default=3, help="Attempts per Discussion fetch (default 3)")
    parser.add_argument("--noResume", action="store_true",
                        help="Start over instead of resuming/skipping recids already in --out")
    parser.add_argument("--baseURL", default=DEFAULT_BASE_URL, help="CDS base URL")
    parser.add_argument("--proxy", default="", help="Proxy (http://host:port or socks5://...)")
    parser.add_argument("--cookie", default=os.environ.get("CDS_COOKIE", ""),
                        help="CDS session cookie for restricted collections (env CDS_COOKIE)")
    parser.add_argument("--cookieFile", default=os.environ.get("CDS_COOKIE_FILE", ""),
                        help="Cookie file (Netscape cookies.txt or 'INVENIOSESSION=...') (env CDS_COOKIE_FILE)")
    parser.add_argument("--checkAuth", action="store_true",
                        help="Verify the SSO login state (needs --cookie/--cookieFile) and exit")
    parser.add_argument("--userAgent", default=DEFAULT_USER_AGENT, help="User-Agent header")
    args = parser.parse_args(argv)

    if bool(args.out) == bool(args.partitionByYear):
        parser.error("specify exactly one of --out or --partitionByYear")
    if args.partitionByYear and args.format == "json":
        parser.error("--partitionByYear writes JSON Lines; --format json is not supported")

    try:
        set_proxy(args.proxy)
    except CDSError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    base = args.baseURL.rstrip("/")
    ua, timeout = args.userAgent, args.timeout

    try:
        install_session_cookies(base, args.cookie, args.cookieFile)
    except CDSError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    if args.checkAuth:
        return check_auth(base, ua, timeout)

    try:
        sys.stdout.reconfigure(line_buffering=True)
    except AttributeError:
        pass

    partition_root = Path(args.partitionByYear) if args.partitionByYear else None
    if partition_root is not None:
        fmt = "jsonl"
        out_path = partition_root / "metadata.jsonl"  # display label only
    else:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fmt = args.format
        if fmt == "auto":
            fmt = "json" if out_path.suffix == ".json" else "jsonl"

    try:
        date_params = build_date_params(args.dateRange)
    except CDSError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    extra_query = args.query.strip()

    print(f"category: {args.category!r}")
    if partition_root is not None:
        print(f"  partitionByYear={partition_root}/<year>/metadata.jsonl  "
              f"comments={'off' if args.noComments else 'on'}")
    else:
        print(f"  out={out_path}  format={fmt}  comments={'off' if args.noComments else 'on'}")
    if args.maxRecords:
        print(f"  maxRecords={args.maxRecords}")

    # 1) Resolve the collection filter (validated against the server total).
    try:
        search_params, match_count = resolve_search_params(
            base, args.category, extra_query, date_params, ua, timeout
        )
    except DateFilterIgnoredError as error:
        print(f"error: {error}", file=sys.stderr)
        return 4
    except AuthError as error:
        print(f"error: {error}", file=sys.stderr)
        return 5
    except CDSError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(f"  resolved: {match_count:,} records match")

    # 2) Resume support: skip recids already written.  --noResume truncates.
    skip = set()
    if partition_root is not None:
        if not args.noResume:
            skip = _load_partitioned_recids(partition_root)
        where = str(partition_root)
    elif fmt == "json" and not args.noResume:
        # Buffer any previously written array so it is not lost on rewrite.
        json_pre = _load_json_array(out_path)
        skip = {str(r.get("recid")) for r in json_pre if isinstance(r, dict) and r.get("recid")}
        where = out_path.name
    elif not args.noResume:
        skip = _load_existing_recids(out_path)
        where = out_path.name
    if skip:
        print(f"  resuming: {len(skip)} recids already present under {where}, will skip them")

    # 3) Iterate and write.  Search/MARC parsing stays on the main thread; the
    #    per-record Discussion fetches run in a small thread pool (--workers).
    #    Records are processed one search page at a time, so memory stays
    #    bounded and the output order follows the search order.  CDS comment
    #    pages set no cookies and the session opener is read-only here, so the
    #    shared urllib opener is safe to use from all workers.
    stats = {"written": 0, "skipped": 0, "failed": 0}
    session_expired = False

    # jsonl: stream/append (truncate on --noResume).  json: buffer, write at end.
    # partition mode: one appended JSONL per year bucket, opened on first use.
    fh = None
    json_buffer = []
    year_handles = {}
    per_year = {}

    def _year_file(year):
        handle = year_handles.get(year)
        if handle is None:
            ydir = partition_root / year
            ydir.mkdir(parents=True, exist_ok=True)
            handle = open(ydir / "metadata.jsonl",
                          "w" if args.noResume else "a", encoding="utf-8")
            year_handles[year] = handle
        return handle

    if partition_root is not None:
        pass  # per-year files are opened lazily by _emit/_year_file
    elif fmt == "jsonl":
        fh = open(out_path, "w" if args.noResume else "a", encoding="utf-8")
    elif fmt == "json" and not args.noResume:
        json_buffer = _load_json_array(out_path)

    def _emit(record):
        if partition_root is not None:
            year = year_from_meta(record)
            handle = _year_file(year)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            per_year[year] = per_year.get(year, 0) + 1
        elif fmt == "jsonl":
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()
        else:
            json_buffer.append(record)
        stats["written"] += 1

    def _fetch_one(meta):
        """Fetch one record's Discussion tab (with retries). -> (meta, failed)."""
        recid = meta["recid"]
        if args.noComments:
            meta["discussion"] = None
            return meta, False
        for attempt in range(1, args.retries + 1):
            try:
                meta["discussion"] = fetch_discussion(
                    base, recid, ua, timeout, delay=args.delay
                )
                return meta, False
            except AuthError:
                raise  # session gone: abort the whole run (exit 5)
            except (BotChallengeError, NetworkError, CDSError) as error:
                if attempt == args.retries:
                    print(f"  recid={recid}: discussion fetch failed: "
                          f"{str(error).splitlines()[0][:100]}", file=sys.stderr)
                    meta["discussion"] = None
                    return meta, True
                time.sleep(1.5 * attempt)
        return meta, True

    def _heartbeat(meta):
        if stats["written"] % 25 == 0:
            disc = meta.get("discussion") or {}
            print(f"  ... {stats['written']} records written "
                  f"(last: {meta['recid']}, discussion={disc.get('count')})", flush=True)

    def _process_batch(metas):
        todo = []
        for meta in metas:
            recid = meta["recid"]
            if not recid:
                stats["failed"] += 1
            elif recid in skip:
                stats["skipped"] += 1
            else:
                todo.append(meta)
        if not todo:
            return
        if args.noComments or args.workers <= 1:
            for meta in todo:
                m, is_fail = _fetch_one(meta)
                _emit(m)
                stats["failed"] += int(is_fail)
                _heartbeat(m)
        else:
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                for m, is_fail in ex.map(_fetch_one, todo):
                    _emit(m)
                    stats["failed"] += int(is_fail)
                    _heartbeat(m)

    try:
        batch = []
        for rec_el in iter_raw_records(base, search_params, args.pageSize, ua, timeout,
                                       max_records=args.maxRecords):
            meta = parse_marc_full(rec_el)
            if meta["recid"]:
                meta["url"] = f"{base}/record/{meta['recid']}"
            batch.append(meta)
            if len(batch) >= args.pageSize:
                _process_batch(batch)
                batch = []
        if batch:
            _process_batch(batch)
    except AuthError as error:
        print(f"\nCERN SSO session expired or invalid: {error}", file=sys.stderr)
        print("Re-export the cookie (cds_login_helper.py) and re-run with --resume "
              "to continue.", file=sys.stderr)
        session_expired = True
    except KeyboardInterrupt:
        print("\nInterrupted; writing what was collected.", file=sys.stderr)
    except CDSError as error:
        print(f"\nerror: {error}", file=sys.stderr)
        if fh:
            fh.close()
        for handle in year_handles.values():
            handle.close()
        if fmt == "json":
            out_path.write_text(json.dumps(json_buffer, ensure_ascii=False, indent=2),
                                encoding="utf-8")
        return 5 if session_expired else 2

    if fh:
        fh.close()
    for handle in year_handles.values():
        handle.close()
    if fmt == "json":
        out_path.write_text(json.dumps(json_buffer, ensure_ascii=False, indent=2),
                            encoding="utf-8")

    if partition_root is not None:
        print(f"\nDone: {stats['written']} records written across {len(per_year)} year "
              f"dirs, {stats['skipped']} skipped (already present), {stats['failed']} "
              f"failed -> {partition_root}/<year>/metadata.jsonl")
        breakdown = ", ".join(f"{y}:{n}" for y, n in sorted(per_year.items()))
        print(f"  per year: {breakdown}")
    else:
        print(f"\nDone: {stats['written']} records written, {stats['skipped']} skipped "
              f"(already present), {stats['failed']} failed -> {out_path}")
    if session_expired:
        return 5
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(130)
