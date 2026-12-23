"""BankLens end-to-end investigation pipeline orchestrator.

Executes the 5 core intelligence engines in sequence and emits real-time progress
callbacks reflecting actual stage execution (never artificial delays).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

from engines.config import (
    BankLensConfig,
    DEFAULT_CONFIG,
    load_bank_registry,
)
from engines.contradiction import ContradictionResult, detect_contradiction
from engines.evidence import EvidenceReport, generate_evidence_report
from engines.observation import ObservationResult, capture_webpage, observe_from_screenshot
from engines.recognition import RecognitionResult, recognize_bank
from engines.recovery import RecoveryRecommendation, recover_verified_destination

StageCallback = Callable[[int, str, str, float], None]


STAGES: List[str] = [
    "Capturing webpage",
    "Extracting visual features",
    "Comparing trusted bank references",
    "Verifying domain identity",
    "Generating investigation results",
]


@dataclass
class InvestigationResult:
    """Aggregate result returned by a single BankLens investigation run."""

    target_url: str
    evaluated_hostname: str
    is_demo_mode: bool
    observation: ObservationResult
    recognition: RecognitionResult
    contradiction: ContradictionResult
    evidence: EvidenceReport
    recovery: RecoveryRecommendation
    stage_timings_ms: Dict[str, float] = field(default_factory=dict)
    total_duration_ms: float = 0.0
    registry_scope: str = "all"


def _emit(cb: Optional[StageCallback], idx: int, status: str, detail: str, elapsed_ms: float = 0.0) -> None:
    if cb is not None:
        cb(idx, status, detail, elapsed_ms)


def run_investigation(
    url: str,
    config: BankLensConfig = DEFAULT_CONFIG,
    environment_filter: Optional[str] = None,
    override_hostname: Optional[str] = None,
    is_demo_mode: bool = False,
    pre_captured_observation: Optional[ObservationResult] = None,
    bank_entries: Optional[Sequence[Dict[str, Any]]] = None,
    progress_callback: Optional[StageCallback] = None,
) -> InvestigationResult:
    """Run the complete BankLens investigation pipeline on a target URL."""
    total_start = time.perf_counter()
    timings: Dict[str, float] = {}

    registry_banks = (
        list(bank_entries)
        if bank_entries is not None
        else load_bank_registry(config.registry_path, environment=environment_filter)
    )
    authorized_domains: List[str] = []
    for b in registry_banks:
        authorized_domains.extend(b.get("verified_domains", []))

    # Stage 0 — Capturing webpage
    t0 = time.perf_counter()
    _emit(progress_callback, 0, "running", f"Validating URL and capturing {url}")
    if pre_captured_observation is not None:
        observation = pre_captured_observation
    else:
        observation = capture_webpage(
            raw_url=url,
            config=config.capture,
            authorized_domains=authorized_domains,
            resolve_dns=not is_demo_mode,
        )
    timings[STAGES[0]] = round((time.perf_counter() - t0) * 1000, 1)
    if observation.success:
        _emit(progress_callback, 0, "done", f"Captured {observation.final_url}", timings[STAGES[0]])
    else:
        _emit(progress_callback, 0, "failed", f"{observation.error_code}: {observation.error_message}", timings[STAGES[0]])

    # Stage 1 — Extracting visual features
    t1 = time.perf_counter()
    _emit(progress_callback, 1, "running", "Computing palette, edges, layout mask, and ORB keypoints")
    if observation.success and observation.features is not None:
        feat = observation.features
        detail_1 = (
            f"{len(feat.orb_keypoints)} ORB keypoints, {len(feat.dominant_palette)} palette colours, "
            f"{len(feat.form_bboxes)} detected container(s)"
        )
        status_1 = "done"
    else:
        detail_1 = "Skipped feature extraction because capture did not succeed."
        status_1 = "skipped"
    timings[STAGES[1]] = round((time.perf_counter() - t1) * 1000, 1)
    _emit(progress_callback, 1, status_1, detail_1, timings[STAGES[1]])

    # Stage 2 — Comparing trusted bank references (Engine 02)
    t2 = time.perf_counter()
    _emit(progress_callback, 2, "running", f"Comparing against {len(registry_banks)} registry entry/entries")
    recognition = recognize_bank(
        probe_features=observation.features if observation.success else None,
        bank_entries=registry_banks,
        weights=config.weights,
        thresholds=config.thresholds,
    )
    timings[STAGES[2]] = round((time.perf_counter() - t2) * 1000, 1)
    if recognition.best_match and recognition.best_match.overall_score is not None:
        b = recognition.best_match
        match_note = (
            f"Compared {len(recognition.rankings)} bank(s); top match {b.bank_name} "
            f"({b.overall_score * 100:.1f}%, {recognition.similarity_level})"
        )
        status_2 = "done"
    else:
        match_note = (
            f"Compared {len(recognition.rankings)} bank(s); {len(recognition.skipped_banks)} skipped (missing assets)"
        )
        status_2 = "skipped"
    _emit(progress_callback, 2, status_2, match_note, timings[STAGES[2]])

    # Stage 3 — Verifying domain identity (Engine 03)
    t3 = time.perf_counter()
    _emit(progress_callback, 3, "running", "Validating hostname, redirects, and form action domains")
    contradiction = detect_contradiction(
        observation=observation,
        recognition=recognition,
        all_bank_entries=registry_banks,
        override_hostname=override_hostname,
    )
    timings[STAGES[3]] = round((time.perf_counter() - t3) * 1000, 1)
    _emit(progress_callback, 3, "done", f"Classification: {contradiction.classification}", timings[STAGES[3]])

    # Stage 4 — Generating investigation results (Engines 04 & 05)
    t4 = time.perf_counter()
    _emit(progress_callback, 4, "running", "Generating forensic evidence and checking verified registry")
    evidence = generate_evidence_report(
        observation=observation,
        recognition=recognition,
        contradiction=contradiction,
    )
    recovery = recover_verified_destination(
        recognition=recognition,
        contradiction=contradiction,
        trusted_banks=registry_banks,
    )
    timings[STAGES[4]] = round((time.perf_counter() - t4) * 1000, 1)
    rec_detail = (
        f"Report ready; verified official destination available ({recovery.official_website_url})"
        if recovery.recovery_recommended
        else "Report ready; no official destination recommended."
    )
    _emit(progress_callback, 4, "done", rec_detail, timings[STAGES[4]])

    total_ms = round((time.perf_counter() - total_start) * 1000, 1)
    return InvestigationResult(
        target_url=url,
        evaluated_hostname=contradiction.final_hostname,
        is_demo_mode=is_demo_mode,
        observation=observation,
        recognition=recognition,
        contradiction=contradiction,
        evidence=evidence,
        recovery=recovery,
        stage_timings_ms=timings,
        total_duration_ms=total_ms,
        registry_scope=environment_filter or "all",
    )


def run_offline_screenshot_investigation(
    screenshot_bgr: Any,
    source_url: str,
    dom_metadata: Optional[Dict[str, Any]] = None,
    config: BankLensConfig = DEFAULT_CONFIG,
    environment_filter: Optional[str] = "verified_registry",
    override_hostname: Optional[str] = None,
    progress_callback: Optional[StageCallback] = None,
) -> InvestigationResult:
    """Convenience wrapper running the exact same pipeline on an in-memory screenshot."""
    obs = observe_from_screenshot(screenshot_bgr, source_url=source_url, dom_metadata=dom_metadata)
    return run_investigation(
        url=source_url,
        config=config,
        environment_filter=environment_filter,
        override_hostname=override_hostname,
        is_demo_mode=True,
        pre_captured_observation=obs,
        progress_callback=progress_callback,
    )


def run_sbi_impersonation_demo(
    config: BankLensConfig = DEFAULT_CONFIG,
    progress_callback: Optional[StageCallback] = None,
) -> InvestigationResult:
    """Run the controlled offline SBI visual impersonation demo (?demo=sbi-impersonation).

    Uses an inert, clearly watermarked reference image (`demo/sbi_training/sbi_synthetic_probe.png`)
    paired with the reserved simulated hostname `https://sbi-training.example/`.
    Runs through the real CV, domain-contradiction, evidence, and recovery pipeline.
    """
    from engines.config import DEMO_DIR
    from engines.observation import load_image_bgr

    probe_path = DEMO_DIR / "sbi_training" / "sbi_synthetic_probe.png"
    probe_url = "https://sbi-training.example/"
    img = load_image_bgr(probe_path)
    if img is None:
        obs = observe_from_screenshot(img, source_url=probe_url)
    else:
        obs = observe_from_screenshot(img, source_url=probe_url)
        obs.capture_mode = "controlled_demo_offline"
        obs.warnings.append(
            "Controlled demonstration fixture: inert local image with simulated hostname "
            "https://sbi-training.example/ (no real website accessed, zero credentials)."
        )

    return run_investigation(
        url=probe_url,
        config=config,
        environment_filter="verified_registry",
        override_hostname="sbi-training.example",
        is_demo_mode=True,
        pre_captured_observation=obs,
        progress_callback=progress_callback,
    )
