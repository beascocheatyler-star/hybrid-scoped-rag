"""Browser check (optional, like test_e2e_playwright.py): unticking every
source shows 'No sources selected', disables Send, and asking sends nothing."""

from __future__ import annotations

from pathlib import Path

import pytest

playwright = pytest.importorskip("playwright.sync_api")

from tests.test_e2e_playwright import _browser, server  # noqa: E402,F401  (fixture)

EX = Path(__file__).resolve().parent.parent / "examples"


def test_empty_selection_blocks_asking(server):  # noqa: F811
    with playwright.sync_playwright() as p:
        browser = _browser(p)
        page = browser.new_page(viewport={"width": 1280, "height": 860})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        posts = []
        page.on("request", lambda r: posts.append(r.url) if r.method == "POST" and "/messages" in r.url else None)
        page.goto(server + "/")
        page.wait_for_selector("#nb-grid li")
        page.once("dialog", lambda d: d.accept("Empty selection"))
        page.click("#nb-create")
        page.wait_for_selector("#nb-title:has-text('Empty selection')")
        page.click("#src-add")
        page.set_input_files("#add-files", str(EX / "course_ta" / "cs1428_syllabus.md"))
        page.click("#add-submit")
        page.wait_for_selector(".src-row.status-ready", timeout=20000)

        assert "1 source selected" in page.inner_text("#scope-line")
        page.uncheck(".src-row input[type=checkbox]")
        assert "No sources selected" in page.inner_text("#scope-line")
        assert page.is_disabled("#send")

        page.fill("#input", "What is the late work penalty?")
        page.press("#input", "Enter")
        page.wait_for_timeout(500)
        assert posts == [], posts
        assert page.locator(".msg.assistant").count() == 0

        page.check(".src-row input[type=checkbox]")
        assert "No sources selected" not in page.inner_text("#scope-line")
        assert not page.is_disabled("#send")
        assert not errors, errors
        browser.close()
