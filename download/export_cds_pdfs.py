#!/usr/bin/env python3
"""Download the latest PDF of every record in a CERN Document Server (CDS) category.

CDS (https://cds.cern.ch) is an Invenio-based server.  A "category" is a CDS
collection, e.g. "CERN Published Articles".  Records are enumerated via:

  search  (default, fast)
      GET /search?cc=<collection>&p=<query>&of=xm&rg=<page>&jrec=<offset+1>
      The Invenio "XML MARC" search output (of=xm; query syntax:
      https://cds.cern.ch/help/search-guide).  rg is the requested page
      size, but the server caps it (200 in production); the script pages
      through the smaller size automatically, jrec = 1-based index of the
      first record of the page.
      Each <record> contains the full bibliographic record including the
      856 file links, so one request per page (default 1000 records) plans
      the whole download.
      The collection filter is verified with a cheap record-count probe
      (trying cc=<name>, cc=<internal-name> and p=collection:"<name>").
      --dateRange is passed as the advanced-search d1y/d1m/d1d + d2y/d2m/d2d
      parameters, which filter on the record's CREATION date.

  oai     (slower; only for OAI set names such as 'Documents in full text'
           or 'cerncds:FULLTEXT' -- CDS collections are NOT OAI sets)
      GET /oai2d?verb=ListRecords&metadataPrefix=marcxml&set=<set>
      OAI-PMH (~50-500 records per response, resumption tokens).  File links
      appear in the MARC 856 field there.

For every record only the LATEST PDF version is kept:
  * PDF files are taken from the record's 856 file links (in the search XML
    the 980 field carries the document TYPE, not files),
  * derived files (icons/thumbnails, subfield x) are skipped,
  * files described as "Fulltext" (legacy/OAI) or "publication" (search XML,
    CDS marks the current fulltext version) are preferred,
  * among the candidates the highest _vN.pdf version suffix wins
    (a file without a _vN suffix counts as version 1).

PDFs are stored as <outputDir>/<recid>.pdf (or the original file name with
--keepNames) and a manifest CSV is written next to them.

Examples:
  export_cds_pdfs.py "CERN Published Articles" --outputDir cds_pdfs
  export_cds_pdfs.py "CERN Published Articles" --outputDir cds_pdfs \
      --query 'year:2020-2026'
  export_cds_pdfs.py "CERN Published Articles" --outputDir cds_pdfs \
      --dateRange 2020-01-01--2021-12-31
  export_cds_pdfs.py "CERN Published Articles" --outputDir cds_pdfs --dryRun
  export_cds_pdfs.py --listCategories

Large categories (100k+ records) take a long time by nature: the search API
streams ~1000 records per page and every download is a separate request.
Progress is printed to stdout (one line per page; use --debug for
per-request logging with status, size and timing); use --dryRun to plan
first, and narrow the scope with --query / --dateRange.  Re-runs are
resumable and skip PDFs that are already on disk.

Note: cds.cern.ch sits behind an anti-bot (Anubis) layer that challenges
scripted traffic from many networks -- including some CERN-internal ones.
When the script gets a challenge page it solves the proof-of-work itself
(the same computation a browser performs) and retries with the session
cookie, so no extra setup is needed.  Difficulty 4-5 takes well under a
second; under heavy site load the difficulty rises and solving may take
longer (or fail, in which case the script exits 3 -- retry later).

Running from off-site (route the traffic through a CERN machine):
  The anti-bot layer keys on the source IP, so tunneling the traffic through
  any host on CERN's network makes CDS see internal traffic.  Three options,
  easiest first:

    a) static ssh port forward (no extra code):
         ssh -N -L 1443:cds.cern.ch:443 login@cbox
         export_cds_pdfs.py "CERN Published Articles" --outputDir cds_pdfs \
             --baseURL https://cds.cern.ch:1443
       Keep the REAL hostname in --baseURL (TLS/SNI/certificates are checked
       against it); only the port is the local forward.

    b) local CONNECT proxy (stdlib only, see download/ssh_connect_proxy.py):
         python3 download/ssh_connect_proxy.py --spec "login@cbox"
         export_cds_pdfs.py "CERN Published Articles" --outputDir cds_pdfs \
             --proxy http://127.0.0.1:8888

    c) classic dynamic (SOCKS5) tunnel (needs `pip install pysocks`):
         ssh -N -D 1080 login@cbox
         export_cds_pdfs.py "CERN Published Articles" --outputDir cds_pdfs \
             --proxy socks5h://127.0.0.1:1080

  In all cases the tunnel carries raw TCP, so TLS stays end-to-end between
  your machine and CDS and certificates verify normally.

Restricted / ATLAS-internal collections (CERN SSO login required):
  Some collections (the ATLAS "Communications / Internal / Reports" family,
  e.g. "ATLAS Communications Physics") are gated behind CERN single-sign-on.
  A logged-out request to them is answered with the Keycloak "Sign in" page
  (or, for some, a silently-empty result).  CDS is legacy Invenio: there is
  no REST/API-token layer -- the credential is the session cookie the SSO
  login issues, INVENIOSESSION (HttpOnly, on the cds.cern.ch host).  Replay
  that cookie and the normal search/record/file endpoints work unchanged:

    1. Log in to https://cds.cern.ch in a browser (or export the cookie with
       download/cds_login_helper.py, which drives a browser and saves it).
    2. Pass the cookie to this script:
          --cookie 'INVENIOSESSION=<value>'
          --cookieFile <cookies.txt>          (Netscape format or one line)
       (equivalently via the CDS_COOKIE / CDS_COOKIE_FILE environment).
    3. Verify the session at any time:
          export_cds_pdfs.py --checkAuth --cookie 'INVENIOSESSION=<value>'

  CERN SSO sessions expire after a few hours, so re-export the cookie when a
  run starts failing with exit code 5.  No browser is needed at download
  time -- once the cookie is present the script uses plain HTTP.

Exit codes: 0 = success, 1 = network/general failure (e.g. dead tunnel),
2 = category name not found or bad usage, 3 = anti-bot (Anubis) challenge,
4 = --dateRange not covered by the CDS creation-date index (the index does
not reach before 1990-01-01 and the server silently drops such ranges,
returning the whole collection); for older data use --query 'year:YYYY'
(publication year) instead. 5 = CERN SSO login required (restricted
collection requested without a valid session cookie, or the supplied
cookie expired mid-run).
"""

from __future__ import annotations

import argparse
import calendar
import csv
import difflib
import hashlib
import http.client
import http.cookiejar
import json
import os
import re
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

DEFAULT_BASE_URL = "https://cds.cern.ch"
DEFAULT_USER_AGENT = "cds-pdf-export/1.0 (python-urllib; Invenio search + OAI-PMH client)"

# MARC tags (matched after stripping Invenio's trailing underscores, so both
# "980__" and "980" work).
FILE_TAG = "980"
FILELINK_TAG = "856"
TITLE_TAG = "245"
REPORT_TAG = "037"


class CDSError(Exception):
    """Fatal, user-facing error."""


class BotChallengeError(CDSError):
    """The server answered with an anti-bot (Anubis) challenge page."""


class NetworkError(CDSError):
    """Could not reach the server at all (unreachable, timeout, dead tunnel)."""


class DateFilterIgnoredError(CDSError):
    """The CDS server silently dropped the --dateRange constraint.

    Running anyway would pour the unfiltered collection into the output
    directory, so the run is refused (exit code 4).
    """


class AuthError(CDSError):
    """A CERN-SSO-gated (restricted) resource was requested without a valid
    CDS session: the server answered with the Keycloak 'Sign in' page.

    Distinguished from the anti-bot (Anubis) challenge, which the script
    solves itself -- an SSO login page needs a human's credentials, so the
    run is refused (exit code 5) with instructions to supply a session
    cookie (--cookie / --cookieFile).
    """


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------


_proxy_opener = None  # set by set_proxy(); None = default urllib behaviour


def set_proxy(url):
    """Route all HTTP requests through *url* ("" = no explicit proxy).

    Supported schemes:
      http://host:port    plain HTTP proxy (CONNECT for https targets)
      socks5://host:port  SOCKS5, local DNS resolution
      socks5h://host:port SOCKS5, remote DNS (recommended for ssh -D)
    SOCKS needs the third-party PySocks package (pip install pysocks).
    Without an explicit proxy, the standard http_proxy/https_proxy
    environment variables still apply (urllib defaults).
    """
    global _proxy_opener
    url = (url or "").strip()
    if not url:
        _proxy_opener = None
        return
    scheme = urllib.parse.urlsplit(url).scheme.lower()
    if scheme in ("http", "https"):
        # (urllib still consults the environment no_proxy list for the
        # target host; cds.cern.ch is almost never in there.)
        _proxy_opener = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(_cookie_jar),
            urllib.request.ProxyHandler({"http": url, "https": url}),
        )
    elif scheme in ("socks5", "socks5h"):
        try:
            import socket
            import socks
        except ImportError as error:
            raise CDSError(
                "SOCKS proxy support requires the PySocks package.\n"
                "  pip install pysocks\n"
                "(or use an HTTP CONNECT proxy instead, e.g. via\n"
                "  download/ssh_connect_proxy.py)"
            ) from error
        parts = urllib.parse.urlsplit(url)
        socks.set_default_proxy(
            socks.PROXY_TYPE_SOCKS5, parts.hostname, parts.port or 1080, rdns=(scheme == "socks5h")
        )
        socket.socket = socks.socksocket
        socket.socksocket = socks.socksocket
        _proxy_opener = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(_cookie_jar)
        )
    else:
        raise CDSError(f"Unsupported proxy scheme {scheme!r} (use http://, socks5:// or socks5h://)")


_cookie_jar = http.cookiejar.CookieJar()  # keeps the Anubis session cookie
_opener = None  # lazily built when no explicit --proxy


def _get_opener():
    global _opener
    if _opener is None:
        _opener = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(_cookie_jar)
        )
    return _opener


# The CDS front occasionally drops a connection mid-response (observed on
# the Anubis redirect follow-up: RemoteDisconnected).  Retry these
# connection-level flakes.  A *refused* connection is not one: a dead ssh
# tunnel port answers exactly like that, and retrying only delays the
# diagnosis.
_RETRY_DELAYS = (1.5, 3.0)


def _is_transient(error):
    """True for connection-level flakes worth a retry."""
    if isinstance(error, urllib.error.URLError):
        error = getattr(error, "reason", None) or error
        if error is None:
            return False
    return isinstance(
        error,
        (
            http.client.RemoteDisconnected,
            ConnectionResetError,
            ConnectionAbortedError,
            BrokenPipeError,
            socket.timeout,
            TimeoutError,
        ),
    )


def _http_get_raw(url, timeout, user_agent):
    request = urllib.request.Request(url, headers={"User-Agent": user_agent, "Accept": "*/*"})
    open_fn = _proxy_opener.open if _proxy_opener is not None else _get_opener().open
    attempts = len(_RETRY_DELAYS) + 1
    for attempt in range(attempts):
        try:
            with open_fn(request, timeout=timeout) as response:
                return response.status, response.headers.get("Content-Type", ""), response.read()
        except urllib.error.HTTPError as error:
            try:
                body = error.read()
            except OSError:
                body = b""
            ctype = error.headers.get("Content-Type", "") if error.headers else ""
            return error.code, ctype, body
        except OSError as error:
            if attempt + 1 < attempts and _is_transient(error):
                time.sleep(_RETRY_DELAYS[attempt])
                continue
            raise


def _anubis_challenge_from(body):
    """Parse the Anubis challenge JSON from a bot-check page.

    Returns the challenge dict (id / randomData / difficulty / ...) or None
    if *body* is not a solvable challenge page.
    """
    head = body[:4000].decode("utf-8", "replace").lower()
    # title marker: the real page HTML-encodes the apostrophe (you&#39;re),
    # so match the part before it
    if "anubis_challenge" not in head and "making sure you" not in head:
        return None
    text = body[:60000].decode("utf-8", "replace")
    match = re.search(
        r'<script id="anubis_challenge" type="application/json">(.*?)</script>', text, re.S
    )
    if not match:
        return None
    try:
        doc = json.loads(match.group(1).strip())
    except json.JSONDecodeError:
        return None
    if not isinstance(doc, dict):
        return None
    challenge = doc.get("challenge") or {}
    if not isinstance(challenge, dict):
        return None
    if challenge.get("spent") or not challenge.get("id") or not challenge.get("randomData"):
        return None
    return challenge


def _anubis_pow(random_data, difficulty):
    """Solve Anubis's 'fast' proof-of-work.

    Find a nonce n such that sha256(random_data + str(n)) starts with
    `difficulty` hex zeros (the exact computation the browser's worker does).
    Returns (nonce, hex_digest).
    """
    difficulty = max(1, int(difficulty))
    prefix = "0" * difficulty
    # generous ceiling: ~1s at difficulty 4, a couple of minutes at 6
    limit = 20 * 16 ** min(difficulty, 6)
    nonce = 0
    while nonce < limit:
        digest = hashlib.sha256(f"{random_data}{nonce}".encode("utf-8")).hexdigest()
        if digest.startswith(prefix):
            return nonce, digest
        nonce += 1
    raise BotChallengeError(
        f"Anubis proof-of-work not solved within {limit:,} attempts "
        f"(difficulty {difficulty}); the site is probably under heavy load."
    )


def anubis_pass_challenge(url, challenge, timeout, user_agent):
    """Solve the PoW and submit it; return the final (status, ctype, body).

    The Anubis endpoint answers the submission with a 302 back to *url*;
    urllib follows the redirect, so the returned body is *url*'s response
    fetched with the freshly-set session cookie.
    """
    parts = urllib.parse.urlsplit(url)
    redir = parts.path + ("?" + parts.query if parts.query else "")
    started = time.monotonic()
    nonce, digest = _anubis_pow(challenge["randomData"], challenge["difficulty"])
    elapsed_ms = max(1, int((time.monotonic() - started) * 1000))
    qs = urllib.parse.urlencode(
        {
            "id": challenge["id"],
            "response": digest,
            "nonce": str(nonce),
            "redir": redir,
            "elapsedTime": str(elapsed_ms),
        }
    )
    # CDS's Anubis base prefix is "" (see the anubis_base_prefix page tag)
    pass_url = (
        f"{parts.scheme}://{parts.netloc}"
        f"/.within.website/x/cmd/anubis/api/pass-challenge?{qs}"
    )
    return _http_get_raw(pass_url, timeout, user_agent)


def http_get(url, timeout=180, user_agent=DEFAULT_USER_AGENT):
    """GET *url*; return (status, content_type, body_bytes).

    If the server answers with an Anubis anti-bot challenge page, the
    proof-of-work is solved and the request retried with the session
    cookie (exactly what a browser does), up to 3 times.
    """
    for _attempt in range(3):
        status, ctype, body = _http_get_raw(url, timeout, user_agent)
        challenge = _anubis_challenge_from(body)
        if challenge is None:
            if looks_like_login_page(ctype, body):
                raise AuthError(_auth_error_message(url, bool(_auth_cookie_names)))
            return status, ctype, body
        print(
            f"  (anubis) anti-bot challenge on {url}: solving proof-of-work "
            f"(difficulty {challenge['difficulty']})...",
            flush=True,
        )
        status, ctype, body = anubis_pass_challenge(url, challenge, timeout, user_agent)
    raise BotChallengeError(
        f"Could not get past the Anubis anti-bot challenge at {url} after "
        "3 attempts."
    )


def check_not_bot_challenge(url, body):
    """Backstop: a challenge page slipped past http_get's auto-solve."""
    head = body[:4000].decode("utf-8", "replace").lower()
    if "making sure you" in head or "anubis_challenge" in head:
        raise BotChallengeError(
            "CDS answered with an anti-bot (Anubis) challenge page instead of data.\n"
            f"  URL: {url}\n"
            "The script could not solve the proof-of-work automatically.\n"
            "Retry later (the challenge difficulty rises under load), or\n"
            "run from a network the site does not challenge."
        )


# ---------------------------------------------------------------------------
# Authentication (CERN SSO) for restricted collections, e.g. the ATLAS
# "Communications / Internal / Reports" collections.
#
# CDS (legacy Invenio) gates those collections behind CERN single-sign-on
# (Keycloak at auth.cern.ch, client_id=cds-legacy-prod).  A logged-in
# browser is issued a session cookie -- INVENIOSESSION=<32-hex>, HttpOnly,
# on the cds.cern.ch host -- and *that cookie alone* is what authorizes
# subsequent requests to the search API, record pages and file downloads.
# There is no REST/API-token layer on this Invenio version.
#
# The script therefore supports replaying a session cookie: obtain it once
# by logging in (a normal browser, or download/cds_login_helper.py which
# drives a browser and saves the cookie), then pass it via --cookie /
# --cookieFile.  The actual bulk download stays plain urllib -- no browser
# is needed at download time.
# ---------------------------------------------------------------------------

# Names of the session cookies the user explicitly asked to send.  Non-empty
# means "authenticated access was requested", which turns a Keycloak login
# page into an error (expired/invalid cookie) instead of a normal response.
_auth_cookie_names: list = []


def looks_like_login_page(ctype, body):
    """True when *body* is the CERN Keycloak 'Sign in' page.

    Public pages merely *link* to a sign-in form; only genuinely restricted
    content is answered with the login page itself, which carries these
    markers (the Keycloak form id, the login-page CSS class, and the
    auth.cern.ch /login-actions/authenticate form action).
    """
    if "html" not in (ctype or "").lower():
        return False
    head = body[:20000].decode("utf-8", "replace").lower()
    return (
        "kc-form-login" in head
        or "login-pf" in head
        or "login-actions/authenticate" in head
    )


def _auth_error_message(url, had_cookie):
    if had_cookie:
        return (
            f"CDS answered with the CERN SSO login page for {url} even though a\n"
            "session cookie was supplied: the cookie is probably invalid or has\n"
            "expired (CERN SSO sessions last only a few hours).\n"
            "  Log in to https://cds.cern.ch again, export a fresh cookie\n"
            "  (download/cds_login_helper.py or your browser's cookie store) and\n"
            "  re-run with --cookie / --cookieFile."
        )
    return (
        f"CDS answered with the CERN SSO login page for {url}: this collection\n"
        "is restricted to authenticated CERN users.\n"
        "  Log in to https://cds.cern.ch, then pass your session cookie, e.g.\n"
        "    --cookie 'INVENIOSESSION=<value>'\n"
        "  or export it first with download/cds_login_helper.py and use\n"
        "    --cookieFile <cookies.txt>"
    )


def _base_host(base):
    return urllib.parse.urlsplit(base).hostname or ""


def _make_cookie(host, name, value, path="/", secure=True):
    return http.cookiejar.Cookie(
        version=0,
        name=name,
        value=value,
        port=None,
        port_specified=False,
        domain=host,
        domain_specified=True,
        domain_initial_dot=False,
        path=path,
        path_specified=True,
        secure=bool(secure),
        expires=None,
        discard=False,
        comment=None,
        comment_url=None,
        rest={},
        rfc2109=False,
    )


def parse_cookie_spec(spec):
    """Parse a --cookie value into a list of (name, value) pairs.

    Accepts a single ``name=value`` pair, a full ``Cookie:`` header value
    (``a=b; c=d``) or a JSON object (``{"a":"b"}``).
    """
    spec = (spec or "").strip()
    if not spec:
        return []
    if spec.startswith("{"):
        doc = json.loads(spec)
        if not isinstance(doc, dict):
            raise CDSError("--cookie JSON value must be an object {name: value}")
        return [(str(k).strip(), str(v).strip()) for k, v in doc.items() if str(k).strip()]
    pairs = []
    for part in spec.split(";"):
        part = part.strip()
        if not part or "=" not in part:
            if part:
                raise CDSError(
                    f"Unparseable cookie fragment {part!r}: expected 'name=value' "
                    "pairs separated by ';'"
                )
            continue
        name, value = (side.strip() for side in part.split("=", 1))
        if name:
            pairs.append((name, value))
    if not pairs:
        raise CDSError("--cookie value did not contain any 'name=value' pair")
    return pairs


def parse_netscape_cookie_file(path):
    """Read cookie(s) from *path*; return a list of (name, value, domain).

    Supports two layouts:
      * Netscape / 'cookies.txt' format (tab-separated, as exported by
        browsers or cds_login_helper.py):
        domain  flag  path  secure  expiry  name  value
      * a single plain line, e.g. ``INVENIOSESSION=<value>``.
    """
    text = Path(path).read_text(encoding="utf-8")
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "\t" in line:
            fields = line.split("\t")
            if len(fields) >= 7:
                domain, _flag, _cpath, _secure, _expiry, name, value = fields[:7]
                out.append((name.strip(), value.strip(), domain.strip()))
            continue
        for name, value in parse_cookie_spec(line):
            out.append((name, value, ""))
    if not out:
        raise CDSError(f"No usable cookies found in {path!r}")
    return out


def install_cookies(base, specs):
    """Add session cookies for *base*'s host into the shared _cookie_jar.

    *specs* is a list of (name, value) or (name, value, domain).  Only
    cookies whose domain matches the target host (or a parent domain such as
    .cern.ch) are installed; they are then scoped to the target host so an
    ssh-tunnel --baseURL ...:1443 still presents them correctly.  The
    Secure attribute follows the base URL's scheme (real CDS is https).
    """
    host = _base_host(base)
    if not host:
        return
    secure = urllib.parse.urlsplit(base).scheme.lower() == "https"
    for spec in specs:
        if len(spec) == 3:
            name, value, domain = spec
        else:
            name, value, domain = spec[0], spec[1], ""
        d = (domain or "").lstrip(".")
        if d and not (host == d or host.endswith("." + d)):
            continue
        _cookie_jar.set_cookie(_make_cookie(host, name, value, secure=secure))
        if name not in _auth_cookie_names:
            _auth_cookie_names.append(name)


def install_session_cookies(base, cookie_spec="", cookie_file=""):
    """Load cookies from --cookie / --cookieFile into the jar (or a no-op)."""
    specs = []
    if cookie_file:
        try:
            specs.extend(parse_netscape_cookie_file(cookie_file))
        except CDSError:
            raise
        except OSError as error:
            raise CDSError(f"Could not read --cookieFile {cookie_file!r}: {error}")
    if cookie_spec:
        try:
            specs.extend(parse_cookie_spec(cookie_spec))
        except json.JSONDecodeError as error:
            raise CDSError(f"Invalid --cookie JSON value: {error}")
    if not specs:
        return
    install_cookies(base, specs)
    print(f"  auth: session cookie(s) loaded: {', '.join(_auth_cookie_names)}")


def check_auth(base, user_agent, timeout):
    """Probe the CDS login state; return a process exit code.

    Fetches the public homepage and inspects the toolbar: an anonymous (or
    invalid-session) request shows a 'Sign in' link (/youraccount/login); an
    authenticated session shows the user's account / logout instead.  The
    homepage is public, so this never trips the restricted-content login
    redirect and works as a clean login-state probe.
    """
    url = f"{base}/"
    print(f"Checking CDS login state via {url}")
    try:
        status, _ctype, body = http_get(url, timeout=timeout, user_agent=user_agent)
    except OSError as error:
        print(f"Network error while probing CDS: {error}\n"
              "  Check --baseURL / --proxy (a stale ssh tunnel fails like this).", file=sys.stderr)
        return 1
    check_not_bot_challenge(url, body)
    t = body.decode("utf-8", "replace")
    who = ", ".join(_auth_cookie_names) if _auth_cookie_names else "(no cookie supplied)"
    if "/youraccount/login" in t:
        print(f"NOT authenticated: the toolbar still shows 'Sign in' "
              f"(session cookie(s): {who}).")
        if _auth_cookie_names:
            print("  The supplied cookie is probably invalid or expired (CERN SSO\n"
                  "  sessions last only a few hours). Log in to\n"
                  "  https://cds.cern.ch again and export a fresh cookie.")
        else:
            print("  Log in to https://cds.cern.ch, then pass your session cookie\n"
                  "  (--cookie 'INVENIOSESSION=...' or --cookieFile). Use\n"
                  "  download/cds_login_helper.py to export the cookie.")
        return 5
    print(f"Authenticated: the toolbar shows no 'Sign in' link "
          f"(session cookie(s): {who}).")
    print(f"  {url} -> HTTP {status}")
    return 0


# ---------------------------------------------------------------------------
# MARC record parsing (Invenio "XML MARC", both search and OAI flavours)
# ---------------------------------------------------------------------------


def _localname(tag):
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def _tag_base(tag):
    return (tag or "").strip().rstrip("_")


def _looks_like_filename(name):
    # A file list entry has an extension and no URL scheme; document types
    # ("ARTICLE", "SPC", ...) do not.
    return bool(re.search(r"\.[A-Za-z0-9]{1,6}$", name)) and "://" not in name


def parse_marc_record(rec_el):
    """Parse one Invenio/CDS MARC <record> element into a plain dict.

    Tolerates both the search-XML flavour (``<record recid="N">``, attribute
    ``name`` on datafields, Invenio tags like ``980__``) and the OAI flavour
    (``marc:`` namespace, attribute ``tag``, clean tags like ``856``,
    ``980``), and both subfield-based datafields and plain-text (index-style)
    datafields.

    File lists come from 980 (search XML: a=filename, c=description,
    e=format, u=size) or from 856 (OAI: u=absolute URL, x=subformat for
    derived files such as icons, s=size).
    """
    recid = (rec_el.get("recid") or "").strip()
    files = []
    title = ""
    report_numbers = []
    index_title = ""
    index_report = ""

    for el in rec_el.iter():
        lname = _localname(el.tag)
        if lname == "controlfield":
            name = (el.get("name") or el.get("tag") or "").strip()
            text = (el.text or "").strip()
            if name in ("001", "recid") and not recid:
                recid = text
            elif name == "title_t":
                index_title = index_title or text
            elif name == "reportnumber_r":
                index_report = index_report or text
        elif lname == "datafield":
            tag = _tag_base(el.get("tag") or el.get("name") or "")
            subs = {}
            for sf in el:
                if _localname(sf.tag) == "subfield":
                    code = (sf.get("code") or "").strip()
                    value = (sf.text or "").strip()
                    if value:
                        subs.setdefault(code, []).append(value)
            plain = (el.text or "").strip() if not subs else ""
            if tag == "title_t" and plain:
                index_title = index_title or plain
            elif tag == "reportnumber_r" and plain:
                index_report = index_report or plain
            if tag == FILE_TAG:
                # In OAI marcxml, 980 holds the document type ("ARTICLE"), not
                # a file list; require file-like evidence before treating it
                # as one.
                is_file = bool(subs.get("c") or subs.get("e") or subs.get("u"))
                if not is_file and subs.get("a"):
                    is_file = _looks_like_filename(subs["a"][0])
                if is_file:
                    if subs.get("a"):
                        files.append(
                            {
                                "name": subs["a"][0],
                                "desc": subs.get("c", [""])[0] if subs.get("c") else "",
                                "fmt": subs.get("e", [""])[0] if subs.get("e") else "",
                                "size": subs.get("u", [""])[0] if subs.get("u") else "",
                                "url": "",
                            }
                        )
                    elif plain and _looks_like_filename(plain):
                        files.append({"name": plain, "desc": "", "fmt": "", "size": "", "url": ""})
            elif tag == FILELINK_TAG and subs.get("u"):
                # 856: skip derived files (thumbnails etc.) via subfield x.
                if subs.get("x"):
                    continue
                url = subs["u"][0]
                parsed_url = urllib.parse.urlsplit(url)
                name = urllib.parse.unquote(parsed_url.path.rsplit("/", 1)[-1])
                if not name:
                    continue
                files.append(
                    {
                        "name": name,
                        # subfield y is the description ("publication",
                        # "Fulltext", "poster", ...); subfield x marks icons
                        "desc": subs.get("y", [""])[0] if subs.get("y") else "",
                        "fmt": "",
                        "size": subs.get("s", [""])[0] if subs.get("s") else "",
                        "url": url,
                    }
                )
            elif tag == TITLE_TAG and subs.get("a"):
                title = title or subs["a"][0]
            elif tag == REPORT_TAG:
                report_numbers.extend(subs.get("a", []))

    return {
        "recid": recid,
        "title": title or index_title,
        "report_number": "; ".join(report_numbers) or index_report,
        "files": files,
    }


def parse_records_xml(body, context=""):
    """Parse an XML document containing one or more CDS <record> elements."""
    try:
        root = ET.fromstring(body)
    except ET.ParseError as error:
        snippet = body[:200].decode("utf-8", "replace")
        raise CDSError(
            f"Expected XML but got something else ({context or 'response'}).\n"
            f"  Parse error: {error}\n  Content starts with: {snippet!r}"
        ) from error

    records = []
    seen = set()
    for el in root.iter():
        if _localname(el.tag) != "record":
            continue
        parsed = parse_marc_record(el)
        if parsed["recid"] and parsed["recid"] not in seen:
            seen.add(parsed["recid"])
            records.append(parsed)
    return records


def extract_resumption_token(root):
    for el in root.iter():
        if _localname(el.tag) == "resumptionToken":
            return (el.text or "").strip() or None
    return None


# ---------------------------------------------------------------------------
# Method 1: Invenio search API  (GET /search?...&of=xm&rg=...&jrec=...)
# ---------------------------------------------------------------------------


def _strip_tags(text):
    return re.sub(r"<[^>]+>", " ", text)


def _http_get_network(url, timeout, user_agent, what):
    """http_get() with network-level failures turned into a clear CDSError.

    A stale/dead ssh tunnel black-holes requests exactly like this: the
    connect succeeds locally but nothing ever arrives.
    """
    try:
        return http_get(url, timeout=timeout, user_agent=user_agent)
    except OSError as error:
        raise NetworkError(
            f"Network error {what}: {error}\n"
            "  Check --baseURL and the network path. If you are tunneling via\n"
            "  'ssh -L ...', the tunnel may be stale or dead and is\n"
            "  black-holing requests like this one; re-establish the ssh\n"
            "  session (and retry with a smaller --timeout to fail faster)."
        ) from error


def build_date_params(spec):
    """Turn a --dateRange value into CDS advanced-search date parameters.

    The CDS query language has no date-range syntax (there is no `date`
    index; only `year:` at year granularity), but the advanced search form
    sends d1y/d1m/d1d (from) and d2y/d2m/d2d (to) as separate parameters,
    which filter on the record's *creation* date (the form's date-type
    select defaults to creation; the script never sends it explicitly).

    '2020-01-01--2021-12-31' -> d1 = 2020-01-01, d2 = 2021-12-31
    '2020-06-15'             -> d1 = d2 = 2020-06-15  (exact day)
    A coarse single endpoint spans the whole period it names:
    '2021-06' -> all of June 2021, '2020' -> all of 2020.
    Year/month endpoints work in ranges too: '2020--2021' means
    2020-01-01 .. 2021-12-31, '2021-06' as an end means .. 2021-06-30.
    Returns {} when *spec* is empty.
    """
    spec = (spec or "").strip()
    if not spec:
        return {}

    def parse_token(token):
        match = re.match(r"^(\d{4})(?:-(\d{1,2})(?:-(\d{1,2}))?)?$", token)
        if not match:
            return None
        return (
            int(match.group(1)),
            int(match.group(2)) if match.group(2) else None,
            int(match.group(3)) if match.group(3) else None,
        )

    def check(year, month, day):
        if not (1 <= month <= 12 and 1 <= day <= calendar.monthrange(year, month)[1]):
            raise CDSError(
                f"Invalid --dateRange {spec!r}: {year}-{month:02d}-{day:02d} is "
                "not a valid date."
            )

    if "--" in spec:
        start, end = (part.strip() for part in spec.split("--", 1))
        parsed_start = parse_token(start)
        parsed_end = parse_token(end)
        if parsed_start is None or parsed_end is None:
            raise CDSError(
                f"Invalid --dateRange {spec!r}: expected YYYY-MM-DD--YYYY-MM-DD "
                "(YYYY or YYYY-MM endpoints also work)."
            )
        sy, sm, sd = parsed_start
        sm = sm or 1
        sd = sd or 1
        ey, em, ed = parsed_end
        em = em or 12
        ed = ed or calendar.monthrange(ey, em)[1]
    else:
        parsed = parse_token(spec)
        if parsed is None:
            raise CDSError(
                f"Invalid --dateRange {spec!r}: expected YYYY-MM-DD--YYYY-MM-DD "
                "or a single YYYY-MM-DD date."
            )
        sy, sm, sd = parsed
        if sd is not None:  # exact day
            ey, em, ed = sy, sm, sd
        elif sm is not None:  # whole month
            ey, em, ed = sy, sm, calendar.monthrange(sy, sm)[1]
        else:  # whole year
            ey, em, ed = sy, 12, 31
        if sm is None:
            sm = 1
        if sd is None:
            sd = 1
    check(sy, sm, sd)
    check(ey, em, ed)
    return {
        "d1y": str(sy), "d1m": f"{sm:02d}", "d1d": f"{sd:02d}",
        "d2y": str(ey), "d2m": f"{em:02d}", "d2d": f"{ed:02d}",
    }


def debug_request(debug, url, fetch):
    """Run fetch() with per-request logging on stdout when --debug is set.

    fetch is a zero-arg callable returning (status, content_type, body).
    """
    if debug:
        print(f"  GET {url}")
        started = time.monotonic()
    result = fetch()
    if debug:
        status, _ctype, body = result
        print(f"    -> {status}, {len(body):,} bytes, {time.monotonic() - started:.1f}s")
    return result


def search_count(base, params, user_agent, timeout, debug=False):
    """Return the number of records a search would match.

    Probes the XML MARC flavour ('of=xm') and reads the server's own
    'Total-Number-Of-Results' comment.  The HTML results page is NOT used:
    it 500s intermittently under load, and its 'N records found' text is
    template output, not the index count.
    """
    probe_params = dict(params)
    probe_params["of"] = "xm"
    probe_params.setdefault("rg", "10")  # page size; 'sz' is ignored by CDS
    url = f"{base}/search?{urllib.parse.urlencode(probe_params)}"
    status, _, body = debug_request(
        debug, url, lambda: _http_get_network(url, timeout, user_agent, "count probe")
    )
    check_not_bot_challenge(url, body)
    if status != 200:
        raise CDSError(f"Count probe failed with HTTP {status} for {url}")
    match = re.search(
        r"Search-Engine-Total-Number-Of-Results:\s*([\d,]+)",
        body[:4000].decode("utf-8", "replace"),
    )
    if not match:
        raise CDSError(
            "Could not read the record count from the search response "
            "(the page format may have changed)."
        )
    return int(match.group(1).replace(",", ""))


def _date_filter_ignored(
    base, params, extra_query, date_params, baseline, user_agent, timeout, debug
):
    """Control probe: did the server silently drop the date constraint?

    The CDS creation-date index does not cover the whole history: a range
    that ends before 1990-01-01 is dropped and the FULL collection is
    returned instead.  A working filter can never return the whole
    collection for a single day, so the first day of the requested range is
    probed as a control: if it also yields the unfiltered collection total,
    the constraint is being ignored.
    """
    sub = dict(params)
    if extra_query:
        sub["p"] = f'{sub["p"]} {extra_query}' if sub.get("p") else extra_query
    sub["d1y"] = date_params["d1y"]
    sub["d1m"] = date_params["d1m"]
    sub["d1d"] = date_params["d1d"]
    sub["d2y"] = date_params["d1y"]
    sub["d2m"] = date_params["d1m"]
    sub["d2d"] = date_params["d1d"]
    if debug:
        print(f"  date-range control probe (first day only): {sorted(sub.items())}")
    try:
        count = search_count(base, sub, user_agent, timeout, debug)
    except CDSError as error:
        print(
            f"note: the date-range control probe failed ({str(error).splitlines()[0]}); "
            "continuing with the requested range.",
            file=sys.stderr,
        )
        return False
    return count >= baseline


def resolve_search_params(
    base, category, extra_query, date_params, user_agent, timeout, debug=False
):
    """Find a working search-parameterisation for the category.

    Returns (params_dict, match_count).  Tries, in order:
      cc=<category>, cc=<internal-name>, p=collection:"<category>",
      p=collection:"<internal-name>".
    A parameterisation is accepted when 0 < count and count is below the
    server-wide total (count == server total means the COLLECTION filter
    was silently ignored).  When --dateRange is given, a count equal to the
    collection's own UNFILTERED total is disambiguated with a one-day
    control probe (_date_filter_ignored): the CDS creation-date index does
    not cover the whole history, so ranges that end before 1990-01-01 are
    dropped by the server, which then returns the full collection --
    detected and refused with DateFilterIgnoredError (exit 4).
    *date_params* (d1y/d1m/d1d + d2y/d2m/d2d) ride along with every probe
    and are returned inside the accepted params.
    """
    internal = re.sub(r"\s+", "-", category.strip())
    cc_values = list(dict.fromkeys([category.strip(), internal]))
    candidates = []
    for cc_value in cc_values:
        candidates.append({"cc": cc_value})
    for name in cc_values:
        candidates.append({"p": f'collection:"{name}"'})

    total_all = None
    collection_totals = {}
    zero_count = None
    errors = []
    network_only = True
    for params in candidates:
        probe = dict(params)
        if extra_query:
            probe["p"] = f'{probe["p"]} {extra_query}' if probe.get("p") else extra_query
        probe.update(date_params)
        try:
            count = search_count(base, probe, user_agent, timeout, debug)
            network_only = False
        except AuthError:
            raise  # a missing/expired SSO session: no probe can succeed
        except BotChallengeError:
            raise  # network-level problem: all probes will be challenged alike
        except NetworkError as error:
            errors.append(f"params {params}: {str(error).splitlines()[0]}")
            continue
        except CDSError as error:
            errors.append(f"params {params}: {str(error).splitlines()[0]}")
            network_only = False
            continue
        if total_all is None:
            try:
                total_all = search_count(base, {}, user_agent, timeout, debug)
            except CDSError as error:
                raise CDSError(f"Could not determine the server total record count: {error}")
        if count == total_all:
            errors.append(f"params {params}: ignored (count == server total {total_all:,})")
            continue
        candidate_key = tuple(sorted(params.items()))
        if candidate_key not in collection_totals:
            try:
                collection_totals[candidate_key] = search_count(
                    base, dict(params), user_agent, timeout, debug
                )
            except AuthError:
                raise
            except CDSError as error:
                collection_totals[candidate_key] = None
                errors.append(f"baseline {params}: {str(error).splitlines()[0]}")
        baseline = collection_totals[candidate_key]
        if count > 0:
            if (
                baseline
                and count == baseline
                and date_params
                and _date_filter_ignored(
                    base, params, extra_query, date_params, baseline, user_agent, timeout, debug
                )
            ):
                if date_params["d1y"] == date_params["d2y"]:
                    year_hint = f"year:{date_params['d1y']}"
                else:
                    year_hint = f"year:{date_params['d1y']}-{date_params['d2y']}"
                raise DateFilterIgnoredError(
                    f"The CDS search API silently IGNORED --dateRange "
                    f"{date_params['d1y']}-{date_params['d1m']}-{date_params['d1d']} .. "
                    f"{date_params['d2y']}-{date_params['d2m']}-{date_params['d2d']} "
                    f"(every count probe returned the full collection: "
                    f"{baseline:,} records). "
                    "CDS's creation-date index does not cover the whole "
                    "history: ranges that end before 1990-01-01 are dropped "
                    "by the server. For older data, filter by PUBLICATION "
                    f"year instead: --query '{year_hint}'"
                )
            if debug:
                print(f"  collection filter accepted: {params} -> {count} records")
            return probe, count
        if zero_count is None:
            zero_count = (probe, errors)
    if zero_count is not None:
        probe, _ = zero_count
        if debug:
            print(f"  no non-empty match; last probe {probe} returned 0 records")
        return probe, 0
    if network_only and errors:
        raise NetworkError(
            f"Could not reach CDS at {base}: every count probe failed with a "
            "network error.\n"
            f"  Details: {errors[0]}\n"
            "  If you are tunneling via 'ssh -L ...', the tunnel is likely "
            "stale or dead --\n  re-establish the ssh session and retry "
            "(a smaller --timeout makes this fail faster)."
        )
    raise CDSError(
        "None of the collection filters matched any records of the server. "
        "The category name may be wrong.\n  Details: "
        + (" | ".join(errors) if errors else "no count probe succeeded")
        + "\n  Use --listCategories to see the available collection names."
    )


def iter_search_records(
    base,
    params,
    page_size,
    user_agent,
    timeout,
    max_records=0,
    debug=False,
):
    """Yield record dicts, paging through /search.

    Real CDS pagination: ``of=xm`` (XML MARC), ``rg`` = records per page,
    ``jrec`` = 1-based index of the first record of the page.  (``sz`` and
    ``sc`` are silently ignored by the server.)
    """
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
        status, _, body = debug_request(
            debug,
            url,
            lambda: _http_get_network(url, timeout, user_agent, f"search page {page_no + 1}"),
        )
        check_not_bot_challenge(url, body)
        if status != 200:
            raise CDSError(
                f"Search request failed with HTTP {status}.\n  URL: {url}\n"
                f"  Body starts with: {body[:200]!r}"
            )
        records = parse_records_xml(body, context=f"search page at offset {offset}")
        page_no += 1
        if not records:
            return
        if prev_first is not None and offset > 0 and records[0]["recid"] == prev_first:
            raise CDSError(
                "The server returned the same page twice (the 'jrec' pagination\n"
                "parameter appears to be ignored)."
            )
        prev_first = records[0]["recid"]
        print(f"  search page {page_no}: +{len(records)} records (total {offset + len(records)})")
        for record in records:
            yield record
            seen += 1
            if max_records and seen >= max_records:
                return
        offset += len(records)
        if first_len == 0:
            first_len = len(records)
        # the response header comment carries the total: no trailing empty
        # page needed once we have seen them all.  A short FIRST page is
        # NOT the end -- the server silently caps 'rg' (200 records in
        # production, even when 1000 are requested) -- so keep paging
        # until a page shrinks relative to the first one or the total is
        # reached; the 'same page twice' guard above stops a server that
        # ignores jrec.
        total_match = re.search(
            r"Search-Engine-Total-Number-Of-Results:\s*([\d,]+)",
            body[:4000].decode("utf-8", "replace"),
        )
        if total_match and offset >= int(total_match.group(1).replace(",", "")):
            return
        if (
            page_no > 1
            and len(records) < first_len
            and (total_match is None or offset < int(total_match.group(1).replace(",", "")))
        ):
            return


def fetch_search_page_html(base, user_agent, timeout, debug=False):
    """Best-effort fetch of the search UI page (used to list collections)."""
    url = f"{base}/search"
    status, _, body = debug_request(
        debug, url, lambda: _http_get_network(url, timeout, user_agent, "search UI page")
    )
    check_not_bot_challenge(url, body)
    if status != 200:
        raise CDSError(f"Could not fetch the search page (HTTP {status}).")
    return body.decode("utf-8", "replace")


def list_collections_from_ui(html_text):
    """Extract the 'Search collections' dropdown values from the search page.

    The search page has several <select> boxes (collections, sort, display,
    output format); only the one containing the 'any public collection'
    placeholder is the collection list.
    """
    for block in re.findall(r"<select[^>]*>.*?</select>", html_text, re.S | re.I):
        if "any public collection" not in block:
            continue
        options = re.findall(r'<option[^>]+value="([^"]+)"[^>]*>([^<]+)</option>', block)
        collections = []
        for value, label in options:
            label = label.strip().strip("*").strip()
            value = urllib.parse.unquote(value).strip()
            if label and label != "any public collection":
                collections.append(value or label)
        return collections
    return []


# ---------------------------------------------------------------------------
# Method 2: OAI-PMH  (GET /oai2d?verb=ListRecords&metadataPrefix=marcxml)
# ---------------------------------------------------------------------------


def oai_request(base, params, user_agent, timeout, debug=False, retries=3):
    last_status = None
    for attempt in range(retries):
        url = f"{base}/oai2d?{urllib.parse.urlencode(params)}"
        try:
            status, _, body = debug_request(
                debug, url, lambda: http_get(url, timeout=timeout, user_agent=user_agent)
            )
        except OSError as error:  # URLError, socket timeout, connection reset...
            last_status = f"network error: {error}"
            if attempt < retries - 1:
                time.sleep(2 ** (attempt + 1))
                continue
            raise NetworkError(
                f"Could not reach the OAI endpoint at {url} after {retries} "
                f"attempt(s):\n  {error}\n"
                "  If you are tunneling via 'ssh -L ...', the tunnel is likely "
                "stale or dead."
            ) from error
        check_not_bot_challenge(url, body)
        if status == 200:
            break
        last_status = status
        if 500 <= status <= 599 and attempt < retries - 1:
            time.sleep(2 ** (attempt + 1))
            continue
        raise CDSError(f"OAI request failed with HTTP {status}.\n  URL: {url}")
    else:
        raise CDSError(
            f"OAI request failed after {retries} attempts (last status: {last_status}).\n"
            f"  URL: {url}"
        )
    try:
        root = ET.fromstring(body)
    except ET.ParseError as error:
        raise CDSError(
            f"OAI endpoint did not return XML (parse error: {error}).\n"
            f"  Content starts with: {body[:200]!r}"
        ) from error
    for el in root.iter():
        if _localname(el.tag) == "error":
            text = " ".join(t.strip() for t in el.itertext() if t.strip())
            raise CDSError(f"OAI error {el.get('code', '?')}: {text}")
    return root


def list_oai_sets(base, user_agent, timeout, debug=False):
    """Return all OAI sets of the repository."""
    root = oai_request(base, {"verb": "ListSets"}, user_agent, timeout, debug)
    sets = []
    for el in root.iter():
        if _localname(el.tag) != "set":
            continue
        item = {"setSpec": "", "setName": "", "setDescription": ""}
        for child in el:
            lname = _localname(child.tag)
            if lname == "setSpec":
                item["setSpec"] = (child.text or "").strip()
            elif lname == "setName":
                item["setName"] = (child.text or "").strip()
            elif lname == "setDescription":
                item["setDescription"] = " ".join(
                    t.strip() for t in child.itertext() if t.strip()
                )
        if item["setSpec"] or item["setName"]:
            sets.append(item)
    return sets


def find_set(sets, category):
    """Match *category* against OAI sets (setSpec or setName, case-insensitive).

    Returns (set_dict_or_None, [suggestion_names]).
    """
    wanted = category.strip().lower()
    for set_info in sets:
        if set_info["setName"].lower() == wanted or set_info["setSpec"].lower() == wanted:
            return set_info, []
    candidates = [s["setName"] for s in sets if s["setName"]] + [
        s["setSpec"] for s in sets if s["setSpec"]
    ]
    suggestions = difflib.get_close_matches(category.strip(), candidates, n=5, cutoff=0.6)
    return None, suggestions


def _records_from_oai_root(root):
    records = []
    seen = set()
    for el in root.iter():
        if _localname(el.tag) != "record":
            continue
        parsed = parse_marc_record(el)
        if parsed["recid"] and parsed["recid"] not in seen:
            seen.add(parsed["recid"])
            records.append(parsed)
    return records


def iter_oai_records(base, set_spec, user_agent, timeout, max_records=0, debug=False):
    """Yield record dicts from OAI ListRecords(marcxml), following resumption tokens."""
    params = {"verb": "ListRecords", "metadataPrefix": "marcxml", "set": set_spec}
    token = None
    seen = 0
    page_no = 0
    while True:
        page_params = dict(params)
        if token:
            page_params = {"verb": "ListRecords", "resumptionToken": token}
        root = oai_request(base, page_params, user_agent, timeout, debug)
        page_records = _records_from_oai_root(root)
        page_no += 1
        print(f"  oai page {page_no}: +{len(page_records)} records (total {seen + len(page_records)})")
        for record in page_records:
            yield record
            seen += 1
            if max_records and seen >= max_records:
                return
        token = extract_resumption_token(root)
        if not token:
            return


# ---------------------------------------------------------------------------
# "Latest PDF version" selection
# ---------------------------------------------------------------------------


def is_pdf_file(file_info):
    fmt = (file_info.get("fmt") or "").lower()
    name = (file_info.get("name") or "").lower()
    url = (file_info.get("url") or "").lower()
    if "pdf" in fmt:
        return True
    if name.endswith(".pdf") or url.split("?")[0].endswith(".pdf"):
        return True
    # CDS stores some fulltext PDFs without a file extension (the name ends
    # in e.g. "Elsevier_B.V. Open access article"); in that case the
    # fulltext description is the only PDF evidence (the %PDF- check on
    # download remains the final arbiter).  A name with a plausible
    # non-PDF extension ("1.ps", "fig.png", "x.xml") is still rejected.
    _stem, dot, ext = name.rpartition(".")
    if dot and re.fullmatch(r"[a-z0-9]{1,10}", ext):
        return False
    desc = (file_info.get("desc") or "").strip().lower()
    return desc.startswith(("fulltext", "publication"))


def file_version(name):
    """Version number of a CDS fulltext file.

    CDS versions: <...>_v2.pdf -> 2.  arXiv-style snapshots:
    2606.01423v2.pdf -> 2.  A name without a vN suffix counts as 1.
    """
    match = re.search(r"v(\d+)\.pdf$", name or "", re.IGNORECASE)
    return int(match.group(1)) if match else 1


def _is_marked_fulltext(file_info):
    desc = (file_info.get("desc") or "").strip().lower()
    # 'Fulltext', 'Fulltext from Publisher', 'publication', ...
    return desc.startswith(("fulltext", "publication"))


def _host_recid(file_info):
    """The record a 856 URL's file is hosted on ("" when not on CDS)."""
    match = re.search(r"/record/(\d+)/", file_info.get("url") or "")
    return match.group(1) if match else ""


def pick_latest_pdf(files, recid=None):
    """Return the file dict representing the latest PDF version (or None).

    CDS marks the current fulltext version: 'Fulltext' in the legacy/OAI
    flavours, 'publication' in the search XML MARC (of=xm).  The pick is
    lexicographic on (fulltext marker, _vN version, hosted on this record):
    a marked file always beats an unmarked one; among equals the highest
    _vN wins; a last tie goes to the file stored on *this* record, because
    CDS sometimes links fulltexts that physically live on a related record
    (e.g. the arXiv snapshot record), where the local copy is more likely
    to be the current one.
    """
    pdfs = [f for f in files if f.get("name") and is_pdf_file(f)]
    if not pdfs:
        return None
    best_score, best = None, None
    for candidate in pdfs:
        score = (
            1 if _is_marked_fulltext(candidate) else 0,
            file_version(candidate["name"]),
            1 if (recid and _host_recid(candidate) == recid) else 0,
        )
        if best_score is None or score > best_score:
            best_score, best = score, candidate
    return best


# ---------------------------------------------------------------------------
# Downloads
# ---------------------------------------------------------------------------


def is_pdf_blob(data):
    return data.lstrip()[:5] == b"%PDF-"


def is_pdf_on_disk(path):
    try:
        with path.open("rb") as handle:
            return is_pdf_blob(handle.read(1024))
    except OSError:
        return False


def write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def normalize_url(base, url):
    """Rewrite an absolute file URL (e.g. OAI 856 links) to follow *base*.

    If the URL's host equals the base host, the base's explicit port is
    inherited -- this is what makes `--baseURL https://cds.cern.ch:1443`
    (a local ssh -L forward) work for OAI links, which point at port 443
    and would otherwise bypass the tunnel.
    """
    base_parsed = urllib.parse.urlsplit(base)
    parsed = urllib.parse.urlsplit(url)
    if not parsed.hostname:
        return url
    if parsed.hostname == base_parsed.hostname and base_parsed.port:
        netloc = f"{parsed.hostname}:{base_parsed.port}"
        return urllib.parse.urlunsplit(
            (base_parsed.scheme or parsed.scheme, netloc, parsed.path, parsed.query, "")
        )
    if "cds.cern.ch" in parsed.netloc:
        return urllib.parse.urlunsplit(
            (base_parsed.scheme or parsed.scheme, parsed.netloc, parsed.path, parsed.query, "")
        )
    return url


def quote_url_path(url):
    """Percent-encode the path of *url* (idempotent for already-encoded %XX).

    The CDS search XML (of=xm) hands out absolute 856 file URLs whose
    names contain *raw spaces* (".../files/Elsevier open access article.pdf");
    urllib refuses to send such a URL at all, so the path must be quoted.
    """
    parts = urllib.parse.urlsplit(url)
    if not parts.path:
        return url
    return urllib.parse.urlunsplit(
        (
            parts.scheme,
            parts.netloc,
            # safe includes '%': already-encoded URLs must pass through
            # unchanged (idempotent), raw spaces become %20
            urllib.parse.quote(parts.path, safe="/%"),
            parts.query,
            "",
        )
    )


def download_file(
    base,
    recid,
    filename,
    absolute_url,
    destination,
    user_agent,
    timeout,
    retries=3,
    debug=False,
):
    """Download one fulltext file; return the URL that worked.

    URL candidates, tried in order (per attempt):
      1. *absolute_url* -- the 856 link straight from the record (normalized
         to the base URL's scheme, path percent-encoded for raw spaces);
      2. the current CDS URL scheme /record/N/files/name;
      3. the legacy scheme /record/N/file/name.
    If *absolute_url* is just one of the recid paths (a name-only file
    list entry) it is not duplicated.
    """
    quoted = urllib.parse.quote(filename)
    recid_urls = [
        f"{base}/record/{recid}/files/{quoted}",
        f"{base}/record/{recid}/file/{quoted}",
    ]
    urls = []
    if absolute_url:
        candidate = quote_url_path(normalize_url(base, absolute_url))
        if candidate not in recid_urls:
            urls.append(candidate)
    urls.extend(recid_urls)
    last_error = None
    for attempt in range(retries):
        for url in urls:
            try:
                status, _, body = debug_request(
                    debug, url, lambda: http_get(url, timeout=timeout, user_agent=user_agent)
                )
            except urllib.error.URLError as error:
                last_error = str(error)
                break  # network problem: back off and retry
            check_not_bot_challenge(url, body)
            if status == 200:
                if not is_pdf_blob(body):
                    head = body[:200].decode("utf-8", "replace")
                    raise CDSError(
                        f"Downloaded content for {url} is not a PDF "
                        f"(starts with: {head!r}). The record may have no\n"
                        f"public fulltext or the file was removed."
                    )
                write_atomic(destination, body)
                return url
            if status == 404:
                last_error = f"HTTP 404 for {url}"
                continue  # try the legacy URL scheme
            if 500 <= status <= 599:
                last_error = f"HTTP {status} for {url}"
                break  # back off and retry
            raise CDSError(f"HTTP {status} while downloading {url} (body: {body[:200]!r})")
        if attempt < retries - 1:
            time.sleep(2 ** (attempt + 1))
    raise CDSError(
        f"Failed to download record {recid} file {filename!r} after {retries} "
        f"attempts: {last_error}"
    )


# ---------------------------------------------------------------------------
# Main workflow
# ---------------------------------------------------------------------------


def sanitize_name(name):
    stem, dot, ext = name.rpartition(".")
    if not dot:
        stem, ext = name, ""
    stem = re.sub(r"[^A-Za-z0-9]+", "_", stem).strip("_") or "file"
    ext = re.sub(r"[^A-Za-z0-9]+", "", ext)
    return f"{stem}.{ext}" if ext else stem


def record_url(base, record, chosen):
    """Absolute URL of the chosen file (856 URL if available, path-encoded)."""
    if chosen.get("url"):
        return quote_url_path(normalize_url(base, chosen["url"]))
    return (
        f"{base}/record/{record['recid']}/files/" + urllib.parse.quote(chosen["name"])
    )


def plan_downloads(records, args):
    """Build one plan row per record (latest PDF chosen, local name assigned)."""
    rows = []
    used_names = set()
    for record in records:
        recid = record["recid"]
        chosen = pick_latest_pdf(record["files"], recid)
        row = {
            "recid": recid,
            "title": record.get("title", ""),
            "report_number": record.get("report_number", ""),
            "file": chosen["name"] if chosen else "",
            "version": file_version(chosen["name"]) if chosen else "",
            "url": record_url(args.baseURL.rstrip("/"), record, chosen) if chosen else "",
            "local_file": "",
            "status": "no_pdf" if chosen is None else "planned",
        }
        if chosen is not None:
            if args.keepNames:
                dest = sanitize_name(chosen["name"])
                if not dest.lower().endswith(".pdf"):
                    dest += ".pdf"
                if dest in used_names:
                    dest = f"{recid}_{dest}"
            else:
                dest = f"{recid}.pdf"
            used_names.add(dest)
            row["local_file"] = dest
        rows.append(row)
    return rows


def write_manifest(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "recid",
        "title",
        "report_number",
        "file",
        "version",
        "url",
        "local_file",
        "status",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def enumerate_records(args, search_params, oai_set):
    """Enumerate all matching records; return (records, method_used)."""
    base = args.baseURL.rstrip("/")
    ua, timeout = args.userAgent, args.timeout
    errors = []

    if args.method in ("auto", "search") and search_params is not None:
        try:
            records = list(
                iter_search_records(
                    base,
                    search_params,
                    args.sz,
                    ua,
                    timeout,
                    args.maxRecords,
                    args.debug,
                )
            )
            return records, "search"
        except AuthError:
            raise  # a missing/expired SSO session: the OAI fallback cannot help
        except BotChallengeError:
            if args.method == "search":
                raise
            errors.append("[search] anti-bot challenge; skipping")
        except CDSError as error:
            if args.method == "search":
                raise
            errors.append(f"[search] {str(error).splitlines()[0]}")

    if args.method in ("auto", "oai"):
        if oai_set is None:
            raise CDSError("No OAI set matches the given category name.\n" + "\n".join(errors))
        try:
            records = list(
                iter_oai_records(base, oai_set["setSpec"], ua, timeout, args.maxRecords, args.debug)
            )
            return records, "oai"
        except AuthError:
            raise
        except CDSError as error:
            errors.append(f"[oai] {str(error).splitlines()[0]}")

    raise CDSError("All enumeration methods failed:\n" + "\n".join(errors))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "category",
        nargs="?",
        help=(
            "CDS collection/category name, e.g. 'CERN Published Articles' "
            "(or an OAI set name like 'Documents in full text'; "
            "see --listCategories)"
        ),
    )
    parser.add_argument(
        "--outputDir",
        default="",
        help="Directory where the PDFs are written (required unless --listCategories)",
    )
    parser.add_argument(
        "--query",
        default="",
        help=(
            "Optional extra CDS search query applied inside the category, "
            "e.g. 'year:2020-2026' or \"title:'deep learning'\" "
            "(syntax: https://cds.cern.ch/help/search-guide)"
        ),
    )
    parser.add_argument(
        "--dateRange",
        default="",
        help=(
            "Filter by the record's CREATION date (when the record was added "
            "to CDS, not its publication date): 'YYYY-MM-DD--YYYY-MM-DD' for a "
            "range (e.g. 2020-01-01--2021-12-31) or a single 'YYYY-MM-DD' "
            "exact date. Year/month endpoints work too (2020--2021, 2020-06). "
            "For a publication-YEAR filter use --query 'year:2020-2026' "
            "instead. Combined with --query if both are given. "
            "CAUTION: the CDS creation-date index does not reach before "
            "1990-01-01; a range that ends before that is refused (exit 4) "
            "instead of silently returning the whole collection -- use "
            "--query 'year:YYYY' for older data."
        ),
    )
    parser.add_argument(
        "--method",
        choices=["auto", "search", "oai"],
        default="auto",
        help="Enumeration method (default: auto = search, fall back to OAI set)",
    )
    parser.add_argument(
        "--listCategories",
        action="store_true",
        help="List CDS collections (search UI) and OAI sets, then exit",
    )
    parser.add_argument("--dryRun", action="store_true", help="Plan only; do not download")
    parser.add_argument(
        "--maxRecords", type=int, default=0, help="Stop after N records (0 = no limit; for testing)"
    )
    parser.add_argument("--sz", type=int, default=1000, help="Requested records per search page, sent as 'rg' (default 1000; the server caps it, currently at 200 -- pagination follows automatically)")
    parser.add_argument(
        "--delay", type=float, default=0.5, help="Seconds to sleep between downloads (default 0.5)"
    )
    parser.add_argument("--retries", type=int, default=3, help="Download attempts per file (default 3)")
    parser.add_argument("--timeout", type=float, default=180, help="HTTP timeout in seconds (default 180)")
    parser.add_argument("--overwrite", action="store_true", help="Redownload PDFs that already exist")
    parser.add_argument(
        "--keepNames", action="store_true", help="Keep the original file names instead of <recid>.pdf"
    )
    parser.add_argument(
        "--manifest", default="", help="Manifest CSV path (default: <outputDir>/manifest.csv)"
    )
    parser.add_argument("--baseURL", default=DEFAULT_BASE_URL, help="CDS base URL")
    parser.add_argument(
        "--proxy",
        default="",
        help=(
            "Route all requests through a proxy: http://host:port "
            "(CONNECT, e.g. download/ssh_connect_proxy.py), or "
            "socks5://host:port / socks5h://host:port (needs PySocks). "
            "Without --proxy, the standard http_proxy/https_proxy "
            "environment variables apply."
        ),
    )
    parser.add_argument(
        "--cookie",
        default=os.environ.get("CDS_COOKIE", ""),
        help=(
            "CDS session cookie for restricted (CERN SSO-gated) collections, "
            "e.g. 'INVENIOSESSION=<value>'. Accepts a single name=value pair, "
            "a full Cookie header ('a=b; c=d') or a JSON object. "
            "(env: CDS_COOKIE)"
        ),
    )
    parser.add_argument(
        "--cookieFile",
        default=os.environ.get("CDS_COOKIE_FILE", ""),
        help=(
            "File with the CDS session cookie(s): a Netscape 'cookies.txt' "
            "(as exported by a browser or cds_login_helper.py) or a single "
            "'INVENIOSESSION=<value>' line. (env: CDS_COOKIE_FILE)"
        ),
    )
    parser.add_argument(
        "--checkAuth",
        action="store_true",
        help="Verify the CDS SSO login state (needs --cookie/--cookieFile) and exit; no downloading.",
    )
    parser.add_argument("--userAgent", default=DEFAULT_USER_AGENT, help="User-Agent header")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Log every request to stdout: 'GET <url>' plus '-> <status>, "
        "<bytes>, <seconds>' (useful to watch tunnel traffic flow)",
    )
    args = parser.parse_args(argv)

    try:
        set_proxy(args.proxy)
    except CDSError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    base = args.baseURL.rstrip("/")
    ua, timeout = args.userAgent, args.timeout

    # Restricted (CERN SSO-gated) collections, e.g. the ATLAS "Communications"
    # collections, require a session cookie (INVENIOSESSION).  Load it now so
    # every request (search, OAI, record pages, file downloads) carries it.
    try:
        install_session_cookies(base, args.cookie, args.cookieFile)
    except CDSError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    if args.checkAuth:
        return check_auth(base, ua, timeout)

    if args.listCategories:
        exit_code = 0
        ui_collections = []
        try:
            ui_collections = list_collections_from_ui(
                fetch_search_page_html(base, ua, timeout, args.debug)
            )
            print(f"CDS collections (search UI, {len(ui_collections)}):")
            for name in sorted(set(ui_collections)):
                print(f"  {name}")
        except BotChallengeError as error:
            print(f"note: {str(error).splitlines()[0]} (skipping collection list)\n", file=sys.stderr)
            exit_code = 3
        except CDSError as error:
            print(f"note: {str(error).splitlines()[0]} (skipping collection list)\n", file=sys.stderr)
        try:
            sets = list_oai_sets(base, ua, timeout, args.debug)
            print(f"\nOAI sets (usable with --method oai, {len(sets)}):")
            for set_info in sorted(sets, key=lambda s: s["setName"].lower()):
                print(f"  {set_info['setName']}   (setSpec: {set_info['setSpec']})")
        except CDSError as error:
            print(f"note: {error}", file=sys.stderr)
            exit_code = 3
        return exit_code

    if not args.category:
        parser.error("CATEGORY is required (or use --listCategories)")
    if not args.outputDir:
        parser.error("--outputDir is required")

    # line-buffered stdout: progress must stay visible even when piped/
    # redirected (e.g. nohup script.py ... > run.log)
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except AttributeError:
        pass

    output_dir = Path(args.outputDir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(args.manifest) if args.manifest else output_dir / "manifest.csv"

    # 1) Resolve the category: the search collection filter first (the usual
    #    case), an OAI set as fallback.
    try:
        date_params = build_date_params(args.dateRange)
    except CDSError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    extra_query = args.query.strip()

    print(f"category:   {args.category!r}")
    print(f"  method={args.method}  baseURL={base}  dryRun={args.dryRun}")
    if extra_query:
        print(f"  query={extra_query}")
    if date_params:
        print(
            f"  dateFilter=record created {date_params['d1y']}-{date_params['d1m']}-"
            f"{date_params['d1d']} .. {date_params['d2y']}-{date_params['d2m']}-"
            f"{date_params['d2d']}"
        )
    print(f"  outputDir={output_dir}  proxy={args.proxy or '(none)'}")
    if args.maxRecords:
        print(f"  maxRecords={args.maxRecords}")

    search_params = None
    oai_set = None
    search_resolution_error = None

    def _exit_code(error):
        if isinstance(error, AuthError):
            return 5
        if isinstance(error, BotChallengeError):
            return 3
        if isinstance(error, DateFilterIgnoredError):
            return 4
        if isinstance(error, NetworkError):
            return 1
        return 2

    if args.method in ("auto", "search"):
        print(f"Resolving {args.category!r} via search API (count probes)...")
        try:
            search_params, _count = resolve_search_params(
                base, args.category, extra_query, date_params, ua, timeout, args.debug
            )
        except DateFilterIgnoredError as error:
            # fatal for every method: the OAI fallback has no date filter
            # and would pour the unfiltered collection into this outputDir
            print(f"error: {error}", file=sys.stderr)
            return 4
        except AuthError as error:
            # a missing/expired SSO session is fatal for every method
            print(f"error: {error}", file=sys.stderr)
            return 5
        except CDSError as error:  # covers Bot/Network subclasses
            if args.method == "search":
                print(f"error: {error}", file=sys.stderr)
                return _exit_code(error)
            search_resolution_error = error

    if search_params is None and args.method in ("auto", "oai"):
        if isinstance(search_resolution_error, NetworkError):
            # same base URL: the OAI endpoint would be unreachable too
            print(f"error: {search_resolution_error}", file=sys.stderr)
            return 1
        try:
            sets = list_oai_sets(base, ua, timeout, args.debug)
            oai_set, suggestions = find_set(sets, args.category)
        except CDSError as error:
            if search_resolution_error is not None:
                print(f"error: {search_resolution_error}", file=sys.stderr)
                return _exit_code(search_resolution_error)
            print(f"error: {error}", file=sys.stderr)
            return _exit_code(error)
        if args.method == "oai" and oai_set is None:
            print(f"error: no OAI set matches {args.category!r}.", file=sys.stderr)
            if suggestions:
                print("  Did you mean:", file=sys.stderr)
                for name in suggestions:
                    print(f"    {name}", file=sys.stderr)
            return 2
        if oai_set is not None and search_resolution_error is not None:
            print(
                "note: the search API was unavailable for this category; using\n"
                "      the OAI set instead. (From CERN's network the search\n"
                "      method usually works and is much faster.)",
                file=sys.stderr,
            )

    if search_params is None and oai_set is not None and date_params:
        print(
            "note: OAI-PMH has no search filter, so --dateRange will NOT be\n"
            "      applied if records are enumerated via OAI. From CERN's\n"
            "      network the search method (which honours the filter)\n"
            "      usually works; use --method search to force it.",
            file=sys.stderr,
        )

    if search_params is None and oai_set is None:
        if search_resolution_error is not None:
            print(f"error: {search_resolution_error}", file=sys.stderr)
            return _exit_code(search_resolution_error)
        print(
            f"error: {args.category!r} matched neither a CDS collection nor "
            "an OAI set.",
            file=sys.stderr,
        )
        print("  Run --listCategories to see the available names.", file=sys.stderr)
        return 2

    label = (
        f"collection {args.category!r}"
        if search_params is not None
        else f"OAI set {oai_set['setSpec']!r}"
    )

    # 2) Enumerate records.
    try:
        records, method_used = enumerate_records(args, search_params, oai_set)
    except BotChallengeError as error:
        print(f"error: {error}", file=sys.stderr)
        return 3
    except CDSError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"Found {len(records)} record(s) in {label} (method: {method_used})")

    # Safety net: if the records carry no file lists at all, the XML probably
    # did not include the file fields; nothing to download would happen.
    if records and not any(r["files"] for r in records):
        print(
            "Warning: none of the enumerated records contains file links.\n"
            "  If most records actually have PDFs, the search XML may not\n"
            "  include the file list in this CDS version; try --method oai.",
            file=sys.stderr,
        )

    # 3) Plan the downloads.
    rows = plan_downloads(records, args)
    planned = [r for r in rows if r["status"] == "planned"]
    no_pdf = len(rows) - len(planned)
    print(
        f"{len(planned)} record(s) have a PDF to download, {no_pdf} have no PDF fulltext."
    )
    write_manifest(rows, manifest_path)
    print(f"Manifest (plan) written to {manifest_path}")

    if args.dryRun:
        if args.debug:
            for row in planned:
                print(
                    f"  would download recid={row['recid']} v{row['version']} "
                    f"{row['file']} -> {output_dir / row['local_file']}"
                )
        print(f"dry run: {len(planned)} file(s) would be downloaded")
        return 0

    # 4) Download (resumable: existing valid PDFs are skipped).
    existing = (
        {}
        if args.overwrite
        else {
            path.name: is_pdf_on_disk(path)
            for path in output_dir.iterdir()
            if path.is_file() and not path.name.endswith(".part")
        }
    )
    n_ok = n_exist = n_fail = 0
    failures = []
    session_expired = False
    step = max(1, len(planned) // 20)
    for index, row in enumerate(planned):
        destination = output_dir / row["local_file"]
        if not args.overwrite and existing.get(destination.name):
            row["status"] = "exists"
            n_exist += 1
            continue
        if args.delay:
            time.sleep(args.delay)
        try:
            absolute_url = row["url"]
            download_file(
                base,
                row["recid"],
                row["file"],
                absolute_url,
                destination,
                ua,
                timeout,
                args.retries,
                args.debug,
            )
            row["status"] = "ok"
            n_ok += 1
        except AuthError as error:
            session_expired = True
            row["status"] = "error: CERN SSO session expired"
            n_fail += 1
            failures.append(f"recid={row['recid']}: CERN SSO session expired")
            print(f"\nerror: {error}", file=sys.stderr)
            print(
                "The CERN SSO session expired mid-run. Re-authenticate\n"
                "  (a fresh --cookie / --cookieFile), then re-run the same\n"
                "  command: files already downloaded are kept and the rest\n"
                "  resume where this run stopped.",
                file=sys.stderr,
            )
            break
        except BotChallengeError as error:
            row["status"] = "error: bot challenge"
            n_fail += 1
            failures.append(f"recid={row['recid']}: bot challenge")
            print(f"\nerror: {error}", file=sys.stderr)
            break
        except CDSError as error:
            row["status"] = f"error: {str(error).splitlines()[0]}"
            n_fail += 1
            failures.append(f"recid={row['recid']}: {error}")
            print(f"warning: could not download recid={row['recid']}: {error}", file=sys.stderr)
        if args.debug or (index + 1) % step == 0 or index + 1 == len(planned):
            print(
                f"  progress: {index + 1}/{len(planned)} planned "
                f"(ok={n_ok}, exists={n_exist}, failed={n_fail})"
            )

    write_manifest(rows, manifest_path)
    print(
        f"Done: downloaded={n_ok}, already-present={n_exist}, "
        f"failed={n_fail}, no-pdf={no_pdf} (manifest: {manifest_path})"
    )
    if failures:
        failure_file = manifest_path.with_name("manifest_failures.txt")
        failure_file.write_text("\n".join(failures) + "\n", encoding="utf-8")
        print(f"Failure details written to {failure_file}", file=sys.stderr)
        return 5 if session_expired else 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(130)
