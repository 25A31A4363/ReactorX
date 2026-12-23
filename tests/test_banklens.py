"""Automated test and regression suite for BankLens (Team Reactor X)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

BASE_DIR_TEST = Path(__file__).resolve().parent.parent
if str(BASE_DIR_TEST) not in sys.path:
    sys.path.insert(0, str(BASE_DIR_TEST))

import cv2
import numpy as np
import pytest

from demo.server import find_closed_local_port, serve_demo_pages
from engines.config import (
    BANKS_DB_PATH,
    BankLensConfig,
    CaptureConfig,
    DEMO_DIR,
    DetectionThresholds,
    ScoringWeights,
    add_bank_to_registry,
    has_usable_references,
    load_bank_registry,
    resolve_asset_path,
)
from engines.contradiction import (
    CLASSIFICATION_IMPERSONATION,
    CLASSIFICATION_INCONCLUSIVE,
    CLASSIFICATION_OFFICIAL,
    CLASSIFICATION_UNABLE_TO_CAPTURE,
    CLASSIFICATION_UNRECOGNIZED,
    CLASSIFICATION_UNSUPPORTED_BANK,
    detect_contradiction,
    evaluate_domain_match,
)
from engines.observation import (
    ObservationResult,
    extract_visual_features,
    load_image_bgr,
    observe_from_screenshot,
    observe_from_uploaded_bytes,
    validate_url,
)
from engines.pipeline import run_investigation, run_sbi_impersonation_demo
from engines.recognition import recognize_bank
from engines.recovery import recover_verified_destination


def _real_banks():
    return load_bank_registry(BANKS_DB_PATH, environment="verified_registry")


def _demo_banks():
    return load_bank_registry(BANKS_DB_PATH, environment="demo_sandbox")


def _load_ref_image(bank_id: str, env: str = "demo_sandbox", idx: int = 0) -> np.ndarray:
    banks = {b["bank_id"]: b for b in load_bank_registry(BANKS_DB_PATH, environment=env)}
    rel = banks[bank_id]["reference_screenshots"][idx]
    path = resolve_asset_path(rel)
    assert path is not None and path.is_file(), f"Missing reference asset: {rel}"
    img = load_image_bgr(path)
    assert img is not None
    return img


# ---------------------------------------------------------------------------
# 1. Exact 3-Bank Real Registry Verification
# ---------------------------------------------------------------------------
def test_registry_has_exact_three_real_banks_with_verified_assets():
    real = _real_banks()
    ids = {b["bank_id"] for b in real}
    assert ids == {"sbi", "hdfc", "icici"}

    by_id = {b["bank_id"]: b for b in real}
    assert by_id["sbi"]["official_website_url"] == "https://sbi.bank.in/"
    assert by_id["sbi"]["official_login_url"] == "https://onlinesbi.sbi.bank.in/"
    assert by_id["hdfc"]["official_website_url"] == "https://www.hdfc.bank.in/"
    assert by_id["hdfc"]["official_login_url"] == "https://now.hdfc.bank.in/"
    assert by_id["icici"]["official_website_url"] == "https://www.icici.bank.in/"
    assert by_id["icici"]["official_login_url"] == "https://retailnetbanking.icici.bank.in/"

    for b in real:
        assert has_usable_references(b), f"Expected usable real reference screenshot for {b['bank_id']}"
        logo_p = resolve_asset_path(b["reference_logo"])
        assert logo_p is not None and logo_p.is_file(), f"Missing logo for {b['bank_id']}"


# ---------------------------------------------------------------------------
# 2. Strict Domain & URL Validation (no substring bypasses)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "host,domains,expected",
    [
        ("sbi.bank.in", ["sbi.bank.in"], True),
        ("onlinesbi.sbi.bank.in", ["sbi.bank.in"], True),
        ("SBI.BANK.IN.", ["sbi.bank.in"], True),
        ("evil-sbi.bank.in", ["sbi.bank.in"], False),
        ("sbi.bank.in.phish.test", ["sbi.bank.in"], False),
        ("onlinesbi.sbi.bank.in.fake.example", ["sbi.bank.in"], False),
        ("sbibank.in", ["sbi.bank.in"], False),
        ("retailnetbanking.icici.bank.in", ["icici.bank.in"], True),
        ("now.hdfc.bank.in", ["hdfc.bank.in"], True),
        ("", ["sbi.bank.in"], False),
    ],
)
def test_strict_domain_validation(host, domains, expected):
    assert evaluate_domain_match(host, domains) is expected


@pytest.mark.parametrize(
    "bad_url,expected_code",
    [
        ("", "EMPTY_URL"),
        ("javascript:alert(1)", "DISALLOWED_SCHEME"),
        ("file:///etc/passwd", "DISALLOWED_SCHEME"),
        ("http://user:pass@sbi.bank.in/login", "EMBEDDED_CREDENTIALS"),
        ("http://169.254.169.254/latest/meta-data/", "BLOCKED_INTERNAL_IP"),
        ("http://10.0.0.1/admin", "BLOCKED_INTERNAL_IP"),
        ("http://192.168.1.5/", "BLOCKED_INTERNAL_IP"),
        ("https://unauthorized.example.com/", "OUT_OF_SCOPE"),
    ],
)
def test_url_safety_blocks_invalid_and_internal_targets(bad_url, expected_code):
    res = validate_url(
        bad_url,
        allow_external_hosts=False,
        allow_local_demo_server=True,
        authorized_domains=["sbi.bank.in"],
    )
    assert not res.valid
    assert res.error_code == expected_code


# ---------------------------------------------------------------------------
# 3. Regression: Genuine Official Domain Recognized Even Without Visual Match/Capture
# ---------------------------------------------------------------------------
def test_genuine_sbi_homepage_recognized_even_when_capture_fails():
    real = _real_banks()
    failed_obs = ObservationResult(
        success=False,
        requested_url="https://sbi.bank.in/",
        requested_hostname="sbi.bank.in",
        final_url="https://sbi.bank.in/",
        final_hostname="sbi.bank.in",
        error_code="TIMEOUT",
        error_message="Simulated network timeout",
    )
    res = run_investigation(
        url="https://sbi.bank.in/",
        environment_filter="verified_registry",
        pre_captured_observation=failed_obs,
        bank_entries=real,
    )
    assert res.contradiction.classification == CLASSIFICATION_OFFICIAL
    assert res.contradiction.domain_recognized is True
    assert res.contradiction.page_type == "Institutional homepage"
    assert "Unavailable" in res.contradiction.visual_status
    assert res.evidence.identified_bank_name == "State Bank of India"
    assert res.contradiction.is_safe_guarantee is False
    assert not res.recovery.recovery_recommended


def test_genuine_bank_homepage_with_changed_layout_stays_official():
    real = _real_banks()
    redesigned_blank = np.full((800, 1280, 3), 240, dtype=np.uint8)
    obs = observe_from_screenshot(redesigned_blank, "https://www.hdfc.bank.in/")
    res = run_investigation(
        url="https://www.hdfc.bank.in/",
        environment_filter="verified_registry",
        pre_captured_observation=obs,
        bank_entries=real,
    )
    assert res.contradiction.classification == CLASSIFICATION_OFFICIAL
    assert res.contradiction.page_type == "Institutional homepage"
    assert res.evidence.identified_bank_name == "HDFC Bank"


def test_unrecognized_domain_capture_failure_returns_unable_to_capture():
    real = _real_banks()
    failed_obs = ObservationResult(
        success=False,
        requested_url="https://unreachable-site.example/",
        requested_hostname="unreachable-site.example",
        error_code="WEBSITE_UNAVAILABLE",
        error_message="Connection refused",
    )
    res = run_investigation(
        url="https://unreachable-site.example/",
        environment_filter="verified_registry",
        pre_captured_observation=failed_obs,
        bank_entries=real,
    )
    assert res.contradiction.classification == CLASSIFICATION_UNABLE_TO_CAPTURE
    assert res.evidence.identified_bank_name == "Inconclusive"
    assert not res.recovery.recovery_recommended


def test_unsupported_bank_domain_returns_unsupported_bank():
    real = _real_banks()
    dummy = np.full((800, 1280, 3), 240, dtype=np.uint8)
    obs = observe_from_screenshot(dummy, "https://www.axis.bank.in/")
    res = run_investigation(
        url="https://www.axis.bank.in/",
        environment_filter="verified_registry",
        pre_captured_observation=obs,
        bank_entries=real,
    )
    assert res.contradiction.classification == CLASSIFICATION_UNSUPPORTED_BANK
    assert res.evidence.identified_bank_name == "Axis Bank"
    assert "outside the BankLens reference database" in res.evidence.conclusion
    assert not res.recovery.recovery_recommended


def test_unrelated_site_returns_unrecognized_website():
    real = _real_banks()
    unrelated = np.full((800, 1280, 3), 240, dtype=np.uint8)
    cv2.rectangle(unrelated, (0, 0), (1280, 90), (40, 80, 50), -1)
    obs = observe_from_screenshot(unrelated, "https://github.com/")
    res = run_investigation(
        url="https://github.com/",
        environment_filter="verified_registry",
        pre_captured_observation=obs,
        bank_entries=real,
    )
    assert res.contradiction.classification == CLASSIFICATION_UNRECOGNIZED
    assert res.evidence.identified_bank_name == "Not Recognized"
    assert res.contradiction.visual_status == "Insufficient"
    assert not res.recovery.recovery_recommended


# ---------------------------------------------------------------------------
# 4. Controlled SBI Visual Impersonation Demo (?demo=sbi-impersonation)
# ---------------------------------------------------------------------------
def test_sbi_controlled_impersonation_demo_runs_real_pipeline():
    res = run_sbi_impersonation_demo()
    print(
        f"[SBI Demo] sim={res.evidence.overall_similarity_score * 100:.1f}% "
        f"bank={res.evidence.identified_bank_name} "
        f"class={res.contradiction.classification} "
        f"domain={res.contradiction.domain_status} "
        f"recovery={res.recovery.official_website_url}"
    )
    assert res.contradiction.classification == CLASSIFICATION_IMPERSONATION
    assert res.contradiction.domain_status == "Domain mismatch"
    assert res.evaluated_hostname == "sbi-training.example"
    assert res.evidence.identified_bank_id == "sbi"
    assert res.evidence.identified_bank_name == "State Bank of India"
    assert res.evidence.overall_similarity_score is not None and res.evidence.overall_similarity_score >= 0.70
    assert res.evidence.side_by_side_png is not None
    assert res.evidence.diff_heatmap_png is not None
    assert res.evidence.orb_matches_png is not None
    assert res.recovery.recovery_recommended
    assert res.recovery.official_website_url == "https://sbi.bank.in/"


def test_impersonation_detected_even_when_url_has_no_bank_name():
    """Fictional impersonation URL containing zero bank keywords must still be detected visually."""
    real = _real_banks()
    probe = _load_ref_image("sbi", env="verified_registry", idx=1)
    obs = observe_from_screenshot(probe, "https://secure-account-check.example/verify")
    res = run_investigation(
        url="https://secure-account-check.example/verify",
        environment_filter="verified_registry",
        pre_captured_observation=obs,
        bank_entries=real,
    )
    assert res.contradiction.classification == CLASSIFICATION_IMPERSONATION
    assert res.evidence.identified_bank_id == "sbi"
    assert res.contradiction.domain_status == "Domain mismatch"
    assert res.recovery.recovery_recommended
    assert res.recovery.official_website_url == "https://sbi.bank.in/"


# ---------------------------------------------------------------------------
# 5. Real Bank Visual Matching & Invalid Uploaded Image Handling
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bank_id", ["sbi", "hdfc", "icici"])
def test_real_bank_reference_matches_itself_high(bank_id):
    real = _real_banks()
    img = _load_ref_image(bank_id, env="verified_registry", idx=0)
    rec = recognize_bank(extract_visual_features(img), real)
    assert rec.best_match is not None
    assert rec.best_match.bank_id == bank_id
    assert rec.best_match.overall_score is not None and rec.best_match.overall_score >= 0.85


@pytest.mark.parametrize(
    "raw_bytes,expected_code",
    [
        (b"", "INVALID_IMAGE"),
        (b"not an image file contents", "INVALID_IMAGE"),
        (cv2.imencode(".png", np.zeros((30, 30, 3), dtype=np.uint8))[1].tobytes(), "INVALID_IMAGE_DIMENSIONS"),
    ],
)
def test_invalid_uploaded_image_handled_gracefully(raw_bytes, expected_code):
    obs = observe_from_uploaded_bytes(raw_bytes, "https://test.example/")
    assert not obs.success
    assert obs.error_code == expected_code


def test_missing_reference_data_handled_gracefully():
    empty_refs = [
        {
            "bank_id": "no-assets",
            "bank_name": "No Assets Bank",
            "environment": "verified_registry",
            "verified_domains": ["noassets.example"],
            "official_website_url": "https://noassets.example/",
            "reference_screenshots": [],
            "verification_source": "test",
            "last_verified_date": "2026-12-23",
        }
    ]
    dummy = np.full((800, 1280, 3), 120, dtype=np.uint8)
    rec = recognize_bank(extract_visual_features(dummy), empty_refs)
    assert not rec.sufficient_evidence
    assert rec.best_match is None
    assert len(rec.skipped_banks) == 1


def test_redirect_and_form_action_tampering_flagged_even_on_official_domain():
    real = _real_banks()
    obs = observe_from_screenshot(
        _load_ref_image("sbi", env="verified_registry", idx=1),
        "https://onlinesbi.sbi.bank.in/",
        dom_metadata={"form_actions": ["https://evil-collector.invalid.example/steal"]},
    )
    obs.redirect_chain = ["https://evil-redirector.invalid.example/", "https://onlinesbi.sbi.bank.in/"]
    rec = recognize_bank(obs.features, real)
    ct = detect_contradiction(obs, rec, all_bank_entries=real)
    assert ct.classification == CLASSIFICATION_IMPERSONATION
    assert ct.redirect_contradictions
    assert ct.form_action_contradictions


def test_extensible_registry_add_bank(tmp_path):
    temp_db = tmp_path / "banks.json"
    entry = add_bank_to_registry(
        {
            "bank_id": "test-bank",
            "bank_name": "Test Extensible Bank",
            "environment": "verified_registry",
            "verified_domains": ["TestBank.IN."],
            "official_website_url": "https://testbank.in",
            "verification_source": "Unit test",
            "last_verified_date": "2026-12-23",
        },
        registry_path=temp_db,
    )
    assert entry["verified_domains"] == ["testbank.in"]
    assert len(load_bank_registry(temp_db)) == 1
    with pytest.raises(ValueError):
        add_bank_to_registry(entry, registry_path=temp_db)


def test_configurable_weights_change_dynamic_score():
    banks = _demo_banks()
    apex_img = _load_ref_image("demo-apex")
    hsv = cv2.cvtColor(apex_img, cv2.COLOR_BGR2HSV)
    hsv[:, :, 0] = (hsv[:, :, 0].astype(np.int16) + 75) % 180
    recoloured = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    feats = extract_visual_features(recoloured)

    r_col = recognize_bank(feats, banks, weights=ScoringWeights(logo=0.1, layout=0.1, structural=0.1, colour=0.7))
    r_lay = recognize_bank(feats, banks, weights=ScoringWeights(logo=0.1, layout=0.6, structural=0.25, colour=0.05))
    assert r_lay.best_match.overall_score > r_col.best_match.overall_score


def test_recovery_omits_unverified_login_url_and_blocks_uncertain():
    demo = _demo_banks()
    obs_sol = observe_from_screenshot(_load_ref_image("demo-solstice"), "https://solstice-alert.example/")
    rec_sol = recognize_bank(obs_sol.features, demo)
    ct_sol = detect_contradiction(obs_sol, rec_sol, all_bank_entries=demo)
    recovery_sol = recover_verified_destination(rec_sol, ct_sol, demo)
    assert recovery_sol.recovery_recommended
    assert recovery_sol.official_login_url is None

    blank = np.full((800, 1280, 3), 230, dtype=np.uint8)
    obs_blank = observe_from_screenshot(blank, "https://unknown-site.example/")
    rec_blank = recognize_bank(obs_blank.features, demo)
    ct_blank = detect_contradiction(obs_blank, rec_blank, all_bank_entries=demo)
    assert ct_blank.classification == CLASSIFICATION_UNRECOGNIZED
    assert not recover_verified_destination(rec_blank, ct_blank, demo).recovery_recommended


# ---------------------------------------------------------------------------
# 6. All 7 Legacy Offline Synthetic Demo Scenarios Still Pass
# ---------------------------------------------------------------------------
def test_all_seven_synthetic_demo_scenarios():
    scenarios = json.loads((DEMO_DIR / "scenarios.json").read_text(encoding="utf-8"))["scenarios"]
    cfg = BankLensConfig(
        weights=ScoringWeights(),
        thresholds=DetectionThresholds(),
        capture=CaptureConfig(timeout_ms=8000, wait_after_load_ms=150, allow_local_demo_server=True),
        registry_path=BANKS_DB_PATH,
    )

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

            assert result.contradiction.classification == sc["expected_classification"], (
                f"Scenario {sc['number']} mismatch: got {result.contradiction.classification}, "
                f"expected {sc['expected_classification']}"
            )
            assert result.recovery.recovery_recommended is sc["expected_recovery"]
