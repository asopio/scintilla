#!/usr/bin/env python3
"""One-shot helper: log in to CDS in a real browser and save the session cookie.

Restricted CDS collections (the ATLAS "Communications / Internal / Reports"
family) sit behind CERN single-sign-on.  The download script
(export_cds_pdfs.py) does NOT need a browser to run -- it just replays the
session cookie (INVENIOSESSION) that the SSO login issues.  This helper is
the optional, human-assisted way to OBTAIN that cookie:

  1. It opens ONE real Chromium window pointed at the CDS sign-in portal
     (https://cds.cern.ch/youraccount/login).  That single tab is yours:
     the helper never navigates or touches it.
  2. CDS hands the browser its Keycloak "Sign in to CERN" page.
  3. You log in normally (username/password + any 2FA) in the window.
  4. Out of band -- with NO extra tab -- a background probe fetches an
     SSO-gated CDS URL through the browser context's cookie jar every
     few seconds (anonymous -> login page, logged in -> real MARC XML).
     The moment a probe gets XML, the session cookies are saved and the
     window closes by itself.

  Because the probe needs no tab of its own, accidentally closing the
  login window cannot break the recognition: probes keep running for a
  short grace period after the close (a window closed right after a
  successful login still saves), and a login tab stuck on auth.cern.ch
  cannot deadlock the wait -- the probe's own redirect chains complete
  the OIDC callback anyway.

  Note: Invenio issues the INVENIOSESSION cookie to EVERY visitor, including
  anonymous ones -- so "the cookie appeared" is NOT proof of a login.  That is
  why step 4 actively probes a restricted URL instead of just reading the
  cookie or the login window's DOM.

Run it on a machine WITH a display (a laptop), then copy the cookie file to
the headless download host and use --cookieFile:

    # on your laptop
    python3 download/cds_login_helper.py --out cds_cookies.txt
    # -> complete the SSO login in the browser window that appears

    # on the download host
    python3 download/export_cds_pdfs.py "ATLAS Communications Physics" \
        --outputDir atlas_pdfs --cookieFile cds_cookies.txt

No browser window available (login node, agent shell, plain ssh)?  Use
--manual mode -- no Playwright, no X display needed:

    pixi run python download/cds_login_helper.py --manual --out cds_cookies.txt

  1. Log in to https://cds.cern.ch in your OWN browser (SSO + 2FA).
  2. DevTools (F12) -> Application -> Cookies -> https://cds.cern.ch ->
     copy the VALUE of INVENIOSESSION (or copy a whole 'Cookie:' request
     header from the Network tab -- the helper untangles it).
  3. Paste it at the prompt.  The helper verifies it against live CDS with
     the same probe as the downloader's --checkAuth, then saves the file.
     (Non-interactively:  --manual --cookieValue 'INVENIOSESSION=<value>'.)

Why a browser only here (and not for the download)?
  * CDS is legacy Invenio: there is no REST/API-token layer, so the SSO
    session cookie is the only credential, and the bulk download is plain
    HTTP (fast, resumable, no browser needed).
  * The CERN SSO login itself (username/password + 2FA) is done by a human
    in a visible browser window; --headless is only useful if your account
    has no second factor.

Requirements (install once):
  In this repo playwright is a [pypi-dependency] in pixi.toml, so:
      pixi install
      pixi run playwright install chromium   # fetch the browser, once
  (Outside pixi:  pip install playwright && playwright install chromium)
"""

from __future__ import annotations

import argparse
import os
import sys
import re
import time
import urllib.parse
from pathlib import Path

# The CDS sign-in portal: for an anonymous visitor it redirects straight to
# the Keycloak "Sign in to CERN" page, and after the SSO flow completes the
# browser is returned to the referer with a real authenticated session.
# (A restricted collection page also triggers the SSO redirect, but only
# after passing the anti-bot challenge -- the login portal is more direct.)
DEFAULT_TARGET = "https://cds.cern.ch/youraccount/login?ln=en&referer=https%3A//cds.cern.ch/"
SESSION_COOKIE = "INVENIOSESSION"
# A URL that is SSO-GATED for anonymous visitors: an anonymous fetch is
# answered with the Keycloak login page, while an authenticated session gets
# real MARC XML back.  Probing it is the definitive test of whether the
# browser's cookies carry a live CDS session -- i.e. exactly the property the
# downloader needs.  (Do not use a public search here: that would return XML
# to anonymous visitors too, so it could not distinguish the two states.)
DEFAULT_VERIFY_URL = (
    "https://cds.cern.ch/search?cc=ATLAS+Communications+Physics&of=xm&rg=1"
)
# Markers of the Keycloak "Sign in to CERN" form (same as the main script's
# looks_like_login_page). If the verify probe still sees one of these, the
# session is NOT authenticated.
KEYCLOAK_MARKERS = ("kc-form-login", "login-pf", "login-actions/authenticate")
ANUBIS_MARKERS = ("anubis", "making sure you")


def _is_anubis_cookie(name):
    """True for CDS's Anubis anti-bot cookies (not part of the CDS session).

    Saving these would copy a stale, IP/session-bound anti-bot state into the
    cookie file and confuse the downloader's own Anubis auto-solve, so we skip
    them: the two 'techaro.lol-anubis-*' cookies plus Anubis's 32-hex session
    cookie.
    """
    if name.lower().startswith("techaro.lol-anubis"):
        return True
    return re.fullmatch(r"[0-9a-f]{32}", name) is not None


def _install_hint():
    return (
        "Playwright (Python) is not importable in this environment.\n"
        "  In this repo it is a [pypi-dependency] in pixi.toml, so run:\n"
        "      pixi install\n"
        "      pixi run playwright install chromium   # once, fetches the browser\n"
        "  Outside pixi:  pip install playwright && playwright install chromium\n"
        "NOTE: the conda-forge `playwright` package is the Node.js CLI and has\n"
        "  no Python module -- it must come from PyPI ([pypi-dependencies])."
    )


def _no_display_hint():
    """Guidance for headed mode on a machine without an X display."""
    return (
        "Cannot open a visible browser window: this machine has no X display\n"
        "($DISPLAY and $WAYLAND_DISPLAY are unset -- e.g. plain ssh to a login\n"
        "node, or an agent/CI shell).  Options:\n"
        "\n"
        "  1. --manual mode (no browser at all): log in to\n"
        "     https://cds.cern.ch in your own browser, copy the INVENIOSESSION\n"
        "     cookie value (DevTools -> Application -> Cookies), paste it in:\n"
        "         pixi run python download/cds_login_helper.py --manual\n"
        "\n"
        "  2. Run from a terminal with X11 forwarding (ssh -X or ssh -Y) so the\n"
        "     browser window appears on your local machine, then run this\n"
        "     script from there.\n"
        "\n"
        "  3. Run under a virtual display you can see into (Xvfb + x11vnc and\n"
        "     a VNC client), if you have all three installed."
    )


def _classify_response(body, ctype, final_url, status, host):
    """Classify one verification probe's answer -> (state, detail).

      state:  'authenticated' | 'login_page' | 'anubis'
      detail: human-readable diagnostics (status, content-type, final URL)

    The test is POSITIVE and reads the RAW network body -- exactly the bytes
    the server sent, i.e. what the urllib-based downloader will see.  The
    verify URL is an `of=xm` search, so a genuine session is answered with
    MARC XML: an XML declaration followed by <collection>/<record>.  Every
    anonymous outcome -- the Keycloak form, Invenio's CDS-hosted sign-in
    interstitial, the Anubis anti-bot page, an error page -- is HTML, so it
    can never be mistaken for a login.

    Order matters: the XML structure is checked BEFORE the Anubis markers,
    because a real MARC record could itself contain the word 'anubis'
    (ANUBIS is a CERN experiment name) and must not read as a bot challenge.
    """
    detail = (f"status={status or '?'}, "
              f"ctype={(ctype or '').split(';')[0].strip() or '?'}, "
              f"url={(final_url or '')[:90]}")
    head = body.lstrip("\ufeff \t\r\n")[:200].lower()
    is_xml_doc = head.startswith("<?xml") or "xml" in (ctype or "").lower()
    if "<collection" in body or ("<record" in body and is_xml_doc):
        return "authenticated", detail
    if any(m in body.lower() for m in ANUBIS_MARKERS):
        return "anubis", detail + " (anti-bot challenge; retrying)"
    if final_url and urllib.parse.urlsplit(final_url).hostname != host:
        return "login_page", detail + " (bounced to SSO login flow)"
    if any(m in body for m in KEYCLOAK_MARKERS):
        return "login_page", detail + " (Keycloak sign-in form)"
    return "login_page", detail + " (HTML answer on CDS host = sign-in interstitial)"


def _probe_session(context, verify_url, host):
    """Run one verification probe WITHOUT touching any tab.

    Uses context.request -- Playwright's API request context, which shares
    the browser context's cookie jar but is completely tab-less.  Returns
    (state, detail) with state 'authenticated' | 'login_page' | 'anubis' |
    'error' | 'closed'.

    A pleasant side effect: if the Keycloak session exists but the CDS OIDC
    callback never ran (login tab stuck on auth.cern.ch), this probe's own
    redirect chain completes the callback -- the authenticated
    INVENIOSESSION lands in the shared jar and the next probe reads plain
    MARC XML.
    """
    try:
        response = context.request.get(verify_url, timeout=30000)
    except Exception as error:
        message = str(error).splitlines()[0][:120]
        if "closed" in message.lower():
            return "closed", message
        return "error", message
    try:
        status = str(response.status)
    except Exception:
        status = ""
    try:
        ctype = response.headers.get("content-type", "")
    except Exception:
        ctype = ""
    try:
        body = response.text()
    except Exception:
        body = ""
    try:
        final_url = response.url
    except Exception:
        final_url = ""
    return _classify_response(body, ctype, final_url, status, host)


CLOSE_GRACE = 10.0  # seconds to keep probing after the login window is closed


def _short_url(page):
    """The page's URL without its query, for heartbeats (never raises)."""
    try:
        url = page.url or ""
    except Exception:
        return "(unavailable)"
    return (url.split("?")[0][:70] or "(blank)")


def wait_for_login(context, page, host, verify_url, timeout,
                   grace=5.0, probe_interval=5.0, close_grace=CLOSE_GRACE):
    """Wait until the browser context carries an authenticated CDS session.

    Returns (verified: bool, last_detail: str).

    SINGLE-TAB design: the user's one and only tab belongs to the human
    (the SSO login); verification runs out-of-band via context.request,
    which shares the context's cookie jar but needs no tab.  Consequences:
      * nothing extra appears on screen -- friendly over X11 forwarding;
      * the helper never navigates or disturbs the login tab;
      * closing the login tab cannot break recognition: probes keep
        running (faster) for close_grace seconds after the close, so a
        window closed right after a successful login still saves;
      * a login tab stuck on auth.cern.ch cannot deadlock the wait --
        the probes' own redirect chains complete the OIDC callback.
    While the user is mid-flow, anonymous probes just see the login page
    (each mints a mod_auth_openidc_state_* nonce -- harmless, filtered
    out at save time).
    """
    start = time.time()
    deadline = start + timeout
    last_detail = "starting"
    last_print = 0.0
    last_probe = 0.0
    closed_at = None
    while time.time() < deadline:
        now = time.time()
        try:
            tab_gone = page.is_closed()
        except Exception:
            tab_gone = True
        if tab_gone:
            if closed_at is None:
                closed_at = now
                print(f"\nThe login window was closed; giving the session "
                      f"{close_grace:.0f}s to verify anyway ...")
            elif now - closed_at > close_grace:
                return False, (f"login window was closed before the session "
                               f"verified (last probe: {last_detail})")
        # Probe on a fixed cadence -- regardless of where (or whether) the
        # tab is; that is what makes the whole thing tab-crash-proof.
        interval = 2.0 if tab_gone else probe_interval
        if now - start >= grace and now - last_probe >= interval:
            last_probe = now
            state, last_detail = _probe_session(context, verify_url, host)
            if state == "authenticated":
                return True, last_detail
            if state == "closed" and closed_at is None:
                closed_at = now  # browser/context itself went away
        if now - last_print >= 15.0:
            where = "closed" if closed_at is not None else _short_url(page)
            print(f"  ... waiting (login tab: {where}; "
                  f"last probe: {last_detail})")
            last_print = now
        time.sleep(1.0)
    return False, f"timed out after {timeout}s (last probe: {last_detail})"


def save_cookies(context, host, out_path):
    """Write the CDS session cookies in Netscape 'cookies.txt' format.

    Only the genuine CDS session cookies are saved (INVENIOSESSION and its
    stub).  Two kinds are deliberately excluded:
      * Anubis anti-bot cookies -- bound to this browser session/IP, they
        would only confuse the downloader's own Anubis auto-solve.
      * mod_auth_openidc_state_* -- per-flow OIDCS state nonces, minted on
        every anonymous probe of the verify URL; not part of the session.
    export_cds_pdfs.py's --cookieFile understands this layout (it also
    accepts a plain 'INVENIOSESSION=<value>' line).

    Returns (count, session_value) where session_value is the INVENIOSESSION
    value (or "" if not found).
    """
    lines = [
        "# Netscape HTTP Cookie File (saved by cds_login_helper.py)",
        "# domain\\tinclude_subdomains\\tpath\\tsecure\\texpiration\\tname\\tvalue",
    ]
    count = 0
    session_value = ""
    for cookie in context.cookies():
        name = cookie.get("name", "")
        domain = cookie.get("domain") or host
        if host not in domain:
            continue
        if _is_anubis_cookie(name):
            continue
        if name.startswith("mod_auth_openidc_state_"):
            continue
        if name == SESSION_COOKIE:
            session_value = cookie.get("value", "")
        secure = "TRUE" if cookie.get("secure") else "FALSE"
        flag = "TRUE" if domain.startswith(".") else "FALSE"
        expires = int(cookie.get("expires") or 0)
        lines.append(
            f"{domain}\t{flag}\t{cookie.get('path', '/')}\t{secure}\t{expires}\t"
            f"{name}\t{cookie.get('value', '')}"
        )
        count += 1
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return count, session_value


def _extract_session_pairs(text):
    """Normalise pasted cookie input into a list of (name, value) pairs.

    Accepts every shape a user may copy out of a browser:
      * a bare INVENIOSESSION value (32 hex chars in practice);
      * a single 'INVENIOSESSION=<value>' pair;
      * a whole 'Cookie:' request header ('Cookie: INVENIOSESSION=...; ...').
    Anubis anti-bot cookies and mod_auth_openidc_state_* nonces are dropped
    (the same filter the headed flow's save_cookies applies).  Returns []
    when nothing usable was found or no INVENIOSESSION is present.
    """
    text = (text or "").strip()
    if not text:
        return []
    if "=" not in text:
        # Bare value: a real INVENIOSESSION is 32 hex chars; anything else
        # is almost certainly a mis-paste.  (The 'NAME=value' form accepts
        # any value, so a future format change still works via that route.)
        if re.fullmatch(r"[0-9a-fA-F]{32}", text):
            return [(SESSION_COOKIE, text)]
        return []
    # Tolerate a copied 'Cookie: ' header prefix.
    text = re.sub(r"(?i)^\s*cookie\s*:\s*", "", text)
    pairs = []
    for part in text.split(";"):
        part = part.strip()
        if not part or "=" not in part:
            continue
        name, value = (side.strip() for side in part.split("=", 1))
        if not name or not value:
            continue
        if _is_anubis_cookie(name) or name.startswith("mod_auth_openidc_state_"):
            continue
        pairs.append((name, value))
    if not any(name == SESSION_COOKIE for name, _ in pairs):
        return []
    return pairs


def _write_netscape(out_path, pairs, host, secure=True):
    """Write (name, value) pairs for *host* in Netscape cookie-file format."""
    lines = [
        "# Netscape HTTP Cookie File (saved by cds_login_helper.py --manual)",
        "# domain\\tinclude_subdomains\\tpath\\tsecure\\texpiration\\tname\\tvalue",
    ]
    flag_secure = "TRUE" if secure else "FALSE"
    for name, value in pairs:
        lines.append(f"{host}\tFALSE\t/\t{flag_secure}\t-1\t{name}\t{value}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


MANUAL_INSTRUCTIONS = """\
--manual mode: no browser window needed.

  1. In YOUR OWN browser, log in at https://cds.cern.ch (CERN SSO + 2FA).
  2. Open DevTools (F12) -> Application tab -> Cookies -> https://cds.cern.ch
     (Chrome/Edge; in Firefox: Storage -> Cookies).
  3. Find the cookie named INVENIOSESSION and copy its VALUE.
     (Alternatively: Network tab -> any cds.cern.ch request -> copy the whole
      'Cookie:' request header; the helper untangles it.)"""


def manual_login(out_path, cookie_value=None, base="https://cds.cern.ch", timeout=60):
    """Verify a pasted session cookie against live CDS and save it.

    The no-browser alternative to the headed flow, for machines with no X
    display (login nodes, agent shells) or anyone who would rather not open
    an automated browser: you log in in your own browser, copy the
    INVENIOSESSION value, and this function checks it against CDS with the
    SAME probe the downloader's --checkAuth uses, then writes the Netscape
    cookie file.  Returns a process exit code: 0 saved, 5 invalid/expired,
    1 network error, 2 bad input.
    """
    try:
        import export_cds_pdfs as cds
    except ImportError:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        try:
            import export_cds_pdfs as cds
        except ImportError as error:
            print(f"Cannot import export_cds_pdfs.py from {__file__}: {error}",
                  file=sys.stderr)
            return 2
    print(MANUAL_INSTRUCTIONS)
    if cookie_value is None:
        try:
            cookie_value = input("\nPaste the INVENIOSESSION value (or the whole "
                                 "Cookie: header) and press Enter:\n> ")
        except EOFError:
            print("No input available (non-interactive shell). Pass it explicitly:\n"
                  "  --manual --cookieValue 'INVENIOSESSION=<value>'", file=sys.stderr)
            return 2
    pairs = _extract_session_pairs(cookie_value)
    if not pairs:
        print("Could not find an INVENIOSESSION cookie in what was pasted.\n"
              "Copy the VALUE of the cookie named INVENIOSESSION (DevTools ->\n"
              "Application -> Cookies -> https://cds.cern.ch), or pass it with\n"
              "--cookieValue 'INVENIOSESSION=<value>'.", file=sys.stderr)
        return 2
    host = urllib.parse.urlsplit(base).hostname or "cds.cern.ch"
    secure = base.lower().startswith("https")
    spec = "; ".join(f"{name}={value}" for name, value in pairs)
    print(f"\nVerifying against {base} with cookie(s): "
          f"{', '.join(name for name, _ in pairs)} ...")
    try:
        cds.install_session_cookies(base, cookie_spec=spec)
        code = cds.check_auth(base, cds.DEFAULT_USER_AGENT, timeout)
    except cds.CDSError as error:
        print(str(error), file=sys.stderr)
        return 2
    except OSError as error:
        print(f"Network error while verifying: {error}", file=sys.stderr)
        return 1
    if code != 0:
        if code == 5:
            print("The pasted cookie did NOT verify -- it is invalid or expired\n"
                  "(CERN SSO sessions last only a few hours). Log in again and\n"
                  "re-run.", file=sys.stderr)
        return code if code in (1, 5) else 1
    _write_netscape(out_path, pairs, host, secure=secure)
    session_value = dict(pairs).get(SESSION_COOKIE, "")
    masked = (session_value[:8] + "..." + session_value[-4:]
              if len(session_value) > 12 else "(none)")
    print(f"\nCookie verified. Saved {len(pairs)} cookie(s) -> {out_path}")
    print(f"  {SESSION_COOKIE}={masked}")
    print("\nNow run the downloader with that file, e.g.:")
    print(f'  python3 download/export_cds_pdfs.py "ATLAS Communications Physics" '
          f"--outputDir atlas_pdfs --cookieFile {out_path}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--url",
        default=DEFAULT_TARGET,
        help="The CDS page to open to trigger the SSO login. Default is the "
        "CDS sign-in portal (recommended); a restricted collection page "
        "also works. "
        # escape '%': argparse %-formats the help string
        f"Default: {DEFAULT_TARGET.replace('%', '%%')}",
    )
    parser.add_argument(
        "--verifyUrl",
        default=DEFAULT_VERIFY_URL,
        help="An SSO-gated CDS URL used to verify the login (polled "
        "out-of-band through the browser context's cookie jar -- no extra "
        "tab is opened; anonymous -> login page, logged in -> real data). "
        "Keep it on a collection your account can read. "
        f"Default: {DEFAULT_VERIFY_URL.replace('%', '%%')}",
    )
    parser.add_argument(
        "--out",
        default="cds_cookies.txt",
        help="File to save the cookies to (Netscape format). Default: cds_cookies.txt",
    )
    parser.add_argument(
        "--host",
        default="cds.cern.ch",
        help="CDS hostname to harvest cookies for. Default: cds.cern.ch",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="Seconds to wait for the login to complete. Default: 600",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without a visible window. WARNING: you cannot complete the "
        "interactive CERN SSO / 2FA steps headless, so this is only useful "
        "if your account has no second factor.",
    )
    parser.add_argument(
        "--manual",
        action="store_true",
        help="No-browser mode: log in to CDS in your own browser, copy the "
        "INVENIOSESSION cookie value (DevTools -> Application -> Cookies -> "
        "https://cds.cern.ch), and paste it here.  The helper verifies it "
        "against live CDS (same probe as --checkAuth) and saves the cookie "
        "file.  Use this on machines with no X display (login nodes, agent "
        "shells).  No Playwright/browser needed.",
    )
    parser.add_argument(
        "--cookieValue",
        default=None,
        help="With --manual: the cookie to verify (non-interactive). Accepts "
        "a bare INVENIOSESSION value, 'INVENIOSESSION=<value>', or a whole "
        "'Cookie:' request header.",
    )
    args = parser.parse_args(argv)

    if args.manual:
        return manual_login(Path(args.out), cookie_value=args.cookieValue)

    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print(_install_hint(), file=sys.stderr)
        return 2

    if (not args.headless
            and not os.environ.get("DISPLAY")
            and not os.environ.get("WAYLAND_DISPLAY")):
        print(_no_display_hint(), file=sys.stderr)
        return 1

    out_path = Path(args.out)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=args.headless)
        try:
            context = browser.new_context()
            page = context.new_page()
            page.goto(args.url, wait_until="domcontentloaded")
            print("Opened the login window at:")
            print(f"    {args.url}")
            print("Complete the CERN SSO login there (username/password + any")
            print("2FA).  This single tab is yours -- the helper never touches")
            print("it.  A background check verifies the session every few")
            print("seconds (out-of-band, no extra tab); once verified it saves")
            print("the cookies and closes this window by itself.  Accidentally")
            print("closing the window is survived: it keeps checking briefly.")
            print(f"Waiting up to {args.timeout}s ...")
            verified, last_detail = wait_for_login(
                context, page, args.host, args.verifyUrl, args.timeout
            )
            if not verified:
                print(
                    f"\nNo cookie file written: the session was not verified.\n"
                    f"({last_detail})\n"
                    "If the login did complete, re-run and watch the 'last\n"
                    "probe' lines -- they show exactly what CDS answers with.\n"
                    "An anonymous session is not enough: CDS issues\n"
                    "INVENIOSESSION to every visitor.",
                    file=sys.stderr,
                )
                return 1
            count, session_value = save_cookies(context, args.host, out_path)
            masked = session_value[:8] + "..." + session_value[-4:] if len(session_value) > 12 else "(none)"
            print(f"\nLogin verified (probe: {last_detail})")
            print(f"Saved {count} CDS cookie(s) for {args.host} -> {out_path}")
            print(f"  {SESSION_COOKIE}={masked}")
            print("\nNow run the downloader with that file, e.g.:")
            print(
                f'  python3 download/export_cds_pdfs.py "ATLAS Communications Physics" '
                f"--outputDir atlas_pdfs --cookieFile {out_path}"
            )
            print("  (verify it any time with:  "
                  f"export_cds_pdfs.py --checkAuth --cookieFile {out_path})")
            return 0
        finally:
            browser.close()


if __name__ == "__main__":
    sys.exit(main())
