"""Capture authorized, unauthenticated public reference screenshots for the 3 supported banks.

Strict rules:
- Zero credential entry, zero form submission, zero login attempts.
- Never bypasses CAPTCHAs, bot challenges, or access controls.
- Records actual HTTP status, final URL, title, and failure reasons honestly.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeoutError
from engines.observation import launch_headless_chromium

REF_ROOT = BASE_DIR / "references" / "real_banks"

TARGETS: List[Dict[str, str]] = [
    {"bank_id": "sbi", "kind": "homepage", "url": "https://sbi.bank.in/"},
    {"bank_id": "sbi", "kind": "login", "url": "https://onlinesbi.sbi.bank.in/"},
    {"bank_id": "hdfc", "kind": "homepage", "url": "https://www.hdfc.bank.in/"},
    {"bank_id": "hdfc", "kind": "login", "url": "https://now.hdfc.bank.in/"},
    {"bank_id": "icici", "kind": "homepage", "url": "https://www.icici.bank.in/"},
    {"bank_id": "icici", "kind": "login", "url": "https://retailnetbanking.icici.bank.in/"},
]

CHALLENGE_MARKERS = (
    "access denied",
    "attention required",
    "checking your browser",
    "captcha",
    "verify you are human",
    "cloudflare",
    "request blocked",
    "forbidden",
    "akamai",
    "just a moment",
)


def capture_one(context: Any, item: Dict[str, str]) -> Dict[str, Any]:
    out_dir = REF_ROOT / item["bank_id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{item['kind']}.png"
    page = context.new_page()
    page.set_default_timeout(20000)
    record: Dict[str, Any] = {
        "bank_id": item["bank_id"],
        "kind": item["kind"],
        "requested_url": item["url"],
        "captured": False,
        "file": None,
        "http_status": None,
        "final_url": None,
        "title": None,
        "reason": "",
    }
    try:
        resp = page.goto(item["url"], wait_until="domcontentloaded", timeout=20000)
        if resp is not None:
            record["http_status"] = resp.status
        try:
            page.wait_for_load_state("networkidle", timeout=7000)
        except PlaywrightTimeoutError:
            pass
        page.wait_for_timeout(1200)
        record["final_url"] = page.url
        title = (page.title() or "").strip()
        record["title"] = title
        body_snippet = (page.inner_text("body") or "")[:1200].lower()
        combined = f"{title.lower()} {body_snippet}"

        if record["http_status"] is not None and record["http_status"] >= 400:
            record["reason"] = f"HTTP {record['http_status']} returned by server; access restriction not bypassed."
            return record

        if any(m in combined for m in CHALLENGE_MARKERS):
            record["reason"] = "Bot/access-control challenge or CAPTCHA detected; stopped without bypassing."
            return record

        png = page.screenshot(full_page=False, type="png")
        out_file.write_bytes(png)
        record["captured"] = True
        record["file"] = f"references/real_banks/{item['bank_id']}/{item['kind']}.png"
        record["bytes"] = len(png)
        record["reason"] = "Captured successfully"
    except Exception as exc:
        record["reason"] = str(exc).splitlines()[0]
    finally:
        page.close()
    return record


def main() -> None:
    results: List[Dict[str, Any]] = []
    with sync_playwright() as pw:
        browser = launch_headless_chromium(pw)
        ctx = browser.new_context(
            viewport={"width": 1280, "height": 800},
            accept_downloads=False,
            ignore_https_errors=False,
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
            ),
        )
        for item in TARGETS:
            res = capture_one(ctx, item)
            results.append(res)
            print(
                f"[{res['bank_id']}/{res['kind']}] captured={res['captured']} "
                f"status={res['http_status']} final={res['final_url']} "
                f"title={res['title']!r} reason={res['reason']}"
            )
        ctx.close()
        browser.close()

    report_path = REF_ROOT / "capture_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
