"""Evaluate BankLens dynamically across the 7 labelled offline demo scenarios.

Reports actual measured similarity scores, component breakdowns, classifications,
and recovery decisions directly from the real detection pipeline.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from demo.server import find_closed_local_port, serve_demo_pages
from engines.config import (
    BANKS_DB_PATH,
    BankLensConfig,
    CaptureConfig,
    DEMO_DIR,
    DetectionThresholds,
    ScoringWeights,
)
from engines.pipeline import run_investigation


def main() -> None:
    scenarios = json.loads((DEMO_DIR / "scenarios.json").read_text(encoding="utf-8"))["scenarios"]
    cfg = BankLensConfig(
        weights=ScoringWeights(),
        thresholds=DetectionThresholds(),
        capture=CaptureConfig(timeout_ms=8000, wait_after_load_ms=150, allow_local_demo_server=True),
        registry_path=BANKS_DB_PATH,
    )

    passed = 0
    print("BankLens Offline Labelled Demo Evaluation (Dynamic Execution)")
    print("-" * 108)
    header = (
        f"{'#':<3} {'Scenario':<26} {'Overall':>8} {'Logo':>7} {'Layout':>7} "
        f"{'SSIM':>7} {'Colour':>7} {'Bank ID':<14} {'Classification':<30} {'OK'}"
    )
    print(header)
    print("-" * 108)

    with serve_demo_pages(DEMO_DIR / "pages") as (host, port):
        for sc in scenarios:
            if sc.get("page_file"):
                url = f"http://{host}:{port}/{sc['page_file']}"
                result = run_investigation(
                    url=url,
                    config=cfg,
                    environment_filter="demo_sandbox",
                    override_hostname=sc.get("simulated_hostname"),
                    is_demo_mode=True,
                )
            else:
                closed_port = find_closed_local_port()
                url = sc["simulated_url"].replace("__CLOSED_PORT__", str(closed_port))
                result = run_investigation(
                    url=url,
                    config=cfg,
                    environment_filter="demo_sandbox",
                    is_demo_mode=True,
                )

            def _fmt(val):
                return f"{val * 100:5.1f}%" if val is not None else "  N/A "

            comp_map = {c["key"]: c["score"] for c in result.evidence.component_scores}
            ok = (
                result.contradiction.classification == sc["expected_classification"]
                and result.recovery.recovery_recommended is sc["expected_recovery"]
                and (sc["expected_bank_id"] is None or result.evidence.identified_bank_id == sc["expected_bank_id"])
            )
            if ok:
                passed += 1

            print(
                f"{sc['number']:<3} {sc['short_label'][:25]:<26} "
                f"{_fmt(result.evidence.overall_similarity_score):>8} "
                f"{_fmt(comp_map.get('logo')):>7} "
                f"{_fmt(comp_map.get('layout')):>7} "
                f"{_fmt(comp_map.get('structural')):>7} "
                f"{_fmt(comp_map.get('colour')):>7} "
                f"{str(result.evidence.identified_bank_id or 'none'):<14} "
                f"{result.contradiction.classification:<30} {'PASS' if ok else 'FAIL'}"
            )

    print("-" * 108)
    print(f"Result: {passed}/{len(scenarios)} labelled offline demo scenarios matched expected outcome.")
    print(
        "Note: This reflects ONLY the 7 synthetic offline demo fixtures above and must NOT be "
        "generalized as real-world phishing detection accuracy."
    )


if __name__ == "__main__":
    main()
