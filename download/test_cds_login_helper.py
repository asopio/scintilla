#!/usr/bin/env python3
"""Offline tests for download/cds_login_helper.py (no network, no browser).

Run:  pixi run python -m unittest download.test_cds_login_helper  (or directly:
      pixi run python download/test_cds_login_helper.py)
"""
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import cds_login_helper as helper  # noqa: E402
import export_cds_pdfs as cds  # noqa: E402


class TestExtractSessionPairs(unittest.TestCase):
    def test_bare_value(self):
        val = "ba05" + "f1" * 14
        self.assertEqual(
            helper._extract_session_pairs(val), [("INVENIOSESSION", val)]
        )

    def test_name_value_pair(self):
        self.assertEqual(
            helper._extract_session_pairs("INVENIOSESSION=abc123"),
            [("INVENIOSESSION", "abc123")],
        )

    def test_cookie_header_prefix(self):
        text = ("Cookie: INVENIOSESSION=abc; INVENIOSESSIONstub=NO; "
                "_pk_id.756.b1ed=f4ac")
        self.assertEqual(
            helper._extract_session_pairs(text),
            [("INVENIOSESSION", "abc"), ("INVENIOSESSIONstub", "NO"),
             ("_pk_id.756.b1ed", "f4ac")],
        )

    def test_filters_anubis_and_oidc_state(self):
        text = ("INVENIOSESSION=abc; techaro.lol-anubis-x=Q; "
                "mod_auth_openidc_state_z=eyJ; foo=bar")
        self.assertEqual(
            helper._extract_session_pairs(text),
            [("INVENIOSESSION", "abc"), ("foo", "bar")],
        )

    def test_missing_session_rejected(self):
        self.assertEqual(helper._extract_session_pairs("INVENIOSESSIONstub=NO"), [])
        self.assertEqual(helper._extract_session_pairs("not=a valid=header"), [])

    def test_garbage_and_empty(self):
        self.assertEqual(helper._extract_session_pairs(""), [])
        self.assertEqual(helper._extract_session_pairs("just some prose"), [])


class TestIsAnubisCookie(unittest.TestCase):
    def test_techaro_challenge_cookie(self):
        self.assertTrue(helper._is_anubis_cookie("techaro.lol-anubis-challenge"))

    def test_32_hex_cookie(self):
        self.assertTrue(
            helper._is_anubis_cookie("0123456789abcdef0123456789abcdef")
        )

    def test_session_cookie_is_kept(self):
        self.assertFalse(helper._is_anubis_cookie("INVENIOSESSION"))


class TestWriteNetscape(unittest.TestCase):
    def test_round_trip_through_downloader_parser(self):
        pairs = [("INVENIOSESSION", "abc123"), ("INVENIOSESSIONstub", "NO")]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cookies.txt"
            helper._write_netscape(out, pairs, "cds.cern.ch", secure=True)
            parsed = cds.parse_netscape_cookie_file(str(out))
        self.assertEqual(
            sorted(parsed),
            sorted([
                ("INVENIOSESSION", "abc123", "cds.cern.ch"),
                ("INVENIOSESSIONstub", "NO", "cds.cern.ch"),
            ]),
        )


class TestManualLoginOffline(unittest.TestCase):
    """manual_login() rejects bad input before any network access."""

    def _run(self, cookie_value):
        with tempfile.TemporaryDirectory() as tmp:
            buf = io.StringIO()
            with redirect_stdout(buf):
                return helper.manual_login(Path(tmp) / "c.txt",
                                           cookie_value=cookie_value)

    def test_unparseable_input_returns_2(self):
        self.assertEqual(self._run("garbage"), 2)

    def test_empty_input_returns_2(self):
        self.assertEqual(self._run(""), 2)

    def test_no_session_cookie_returns_2(self):
        self.assertEqual(self._run("INVENIOSESSIONstub=NO"), 2)


class TestNoDisplayHint(unittest.TestCase):
    def test_mentions_manual_mode(self):
        hint = helper._no_display_hint()
        self.assertIn("--manual", hint)
        self.assertIn("ssh -X", hint)


if __name__ == "__main__":
    unittest.main(verbosity=2)
