"""Engine 04 — Visual Evidence Engine.

Generates authentic forensic image artifacts directly from actual OpenCV / scikit-image
analysis results:
- Side-by-side reference vs. investigated screenshot comparison
- SSIM visual difference heatmap overlaid on the investigated page
- ORB matching feature points visualization

Explicitly distinguishes visual similarity scores from fraud probabilities and measured
detection accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from engines.contradiction import ContradictionResult
from engines.observation import ObservationResult
from engines.recognition import RecognitionResult


def _encode_png(image_bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", image_bgr)
    if not ok:
        raise RuntimeError("Failed to encode evidence image as PNG.")
    return buf.tobytes()


def _render_banner(width: int, height: int, left_text: str, right_text: str, bg_color=(71, 39, 15)) -> np.ndarray:
    banner = np.full((height, width, 3), bg_color, dtype=np.uint8)
    cv2.putText(
        banner,
        left_text,
        (16, int(height * 0.65)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (248, 250, 252),
        1,
        cv2.LINE_AA,
    )
    if right_text:
        size, _ = cv2.getTextSize(right_text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        cv2.putText(
            banner,
            right_text,
            (max(16, width - size[0] - 16), int(height * 0.65)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (226, 232, 240),
            1,
            cv2.LINE_AA,
        )
    return banner


def build_side_by_side_png(
    ref_bgr: np.ndarray,
    probe_bgr: np.ndarray,
    bank_name: str,
    overall_score: Optional[float],
    logo_match_bbox: Optional[tuple] = None,
    panel_width: int = 640,
    panel_height: int = 400,
) -> bytes:
    """Create annotated side-by-side comparison PNG (trusted reference vs. investigated)."""
    ref_panel = cv2.resize(ref_bgr, (panel_width, panel_height), interpolation=cv2.INTER_AREA)
    probe_panel = cv2.resize(probe_bgr, (panel_width, panel_height), interpolation=cv2.INTER_AREA)

    # Highlight matched logo region on probe panel only when a strong match actually occurred
    if logo_match_bbox is not None and (overall_score is None or overall_score >= 0.52):
        sx = panel_width / probe_bgr.shape[1]
        sy = panel_height / probe_bgr.shape[0]
        x, y, bw, bh = logo_match_bbox
        p1 = (int(round(x * sx)), int(round(y * sy)))
        p2 = (int(round((x + bw) * sx)), int(round((y + bh) * sy)))
        cv2.rectangle(probe_panel, p1, p2, (0, 140, 255), 2)
        tag = "Logo Match"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        tx = max(4, min(panel_width - tw - 10, p1[0]))
        ty_top = p2[1] + 4 if p1[1] < th + 10 else p1[1] - th - 8
        ty_top = max(2, min(panel_height - th - 8, ty_top))
        cv2.rectangle(probe_panel, (tx - 3, ty_top), (tx + tw + 5, ty_top + th + 6), (15, 39, 71), -1)
        cv2.putText(
            probe_panel,
            tag,
            (tx + 1, ty_top + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    score_label = f"Similarity: {overall_score * 100:.1f}%" if overall_score is not None else "Similarity: N/A"
    ref_hdr = _render_banner(panel_width, 36, f"REFERENCE: {bank_name[:34]}", "Trusted Baseline", (65, 42, 20))
    probe_hdr = _render_banner(panel_width, 36, "INVESTIGATED WEBPAGE", score_label, (52, 41, 30))

    divider = np.full((panel_height + 36, 4, 3), (203, 213, 225), dtype=np.uint8)
    left = np.vstack([ref_hdr, ref_panel])
    right = np.vstack([probe_hdr, probe_panel])
    canvas = np.hstack([left, divider, right])
    return _encode_png(canvas)


def build_diff_heatmap_png(
    probe_bgr: np.ndarray,
    ssim_diff_map: np.ndarray,
    out_width: int = 960,
    out_height: int = 600,
) -> bytes:
    """Render an actual SSIM difference heatmap blended onto the investigated screenshot."""
    diff_u8 = np.clip(ssim_diff_map * 255.0, 0, 255).astype(np.uint8)
    diff_resized = cv2.resize(diff_u8, (out_width, out_height), interpolation=cv2.INTER_LINEAR)
    probe_resized = cv2.resize(probe_bgr, (out_width, out_height), interpolation=cv2.INTER_AREA)

    colored_map = cv2.applyColorMap(diff_resized, cv2.COLORMAP_INFERNO)
    overlay = cv2.addWeighted(probe_resized, 0.48, colored_map, 0.52, 0)

    # Bottom colour legend bar (Low diff -> High diff)
    legend_h = 38
    legend = np.full((legend_h, out_width, 3), (15, 18, 24), dtype=np.uint8)
    grad_w = 240
    grad = np.linspace(0, 255, grad_w, dtype=np.uint8).reshape(1, -1)
    grad_bar = cv2.applyColorMap(np.repeat(grad, 14, axis=0), cv2.COLORMAP_INFERNO)
    gx = out_width - grad_w - 86
    legend[12:26, gx : gx + grad_w] = grad_bar

    cv2.putText(
        legend,
        "SSIM Difference Heatmap (Dark = Visually Similar, Bright = Divergent)",
        (16, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (230, 236, 242),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(legend, "0.0", (gx - 30, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 200, 210), 1, cv2.LINE_AA)
    cv2.putText(legend, "1.0", (gx + grad_w + 8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 200, 210), 1, cv2.LINE_AA)

    canvas = np.vstack([overlay, legend])
    return _encode_png(canvas)


def build_orb_matches_png(
    ref_img_bgr: np.ndarray,
    probe_img_bgr: np.ndarray,
    ref_kp: List[cv2.KeyPoint],
    probe_kp: List[cv2.KeyPoint],
    matches: List[cv2.DMatch],
    total_good_count: int,
) -> bytes:
    """Render actual ORB matching feature points connecting trusted reference and probe."""
    if not matches or not ref_kp or not probe_kp:
        # Clean annotated notice preserving both images side-by-side
        h = 360
        r_scale = h / max(1, ref_img_bgr.shape[0])
        p_scale = h / max(1, probe_img_bgr.shape[0])
        rw = max(120, min(520, int(ref_img_bgr.shape[1] * r_scale)))
        pw = max(120, min(520, int(probe_img_bgr.shape[1] * p_scale)))
        left = cv2.resize(ref_img_bgr, (rw, h))
        right = cv2.resize(probe_img_bgr, (pw, h))
        body = np.hstack([left, np.full((h, 6, 3), (45, 52, 64), dtype=np.uint8), right])
        hdr = _render_banner(
            body.shape[1],
            38,
            f"ORB Feature Matching: {total_good_count} good matches (insufficient for lines)",
            "Reference | Investigated",
        )
        return _encode_png(np.vstack([hdr, body]))

    drawn = cv2.drawMatches(
        ref_img_bgr,
        ref_kp,
        probe_img_bgr,
        probe_kp,
        matches[:35],
        None,
        matchColor=(216, 78, 29),
        singlePointColor=(148, 163, 184),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    max_w = 1280
    if drawn.shape[1] > max_w:
        scale = max_w / drawn.shape[1]
        drawn = cv2.resize(drawn, (max_w, int(drawn.shape[0] * scale)), interpolation=cv2.INTER_AREA)

    hdr = _render_banner(
        drawn.shape[1],
        38,
        f"ORB Keypoint Matches (showing {min(35, len(matches))} of {total_good_count} Lowe-ratio matches)",
        "Reference -> Investigated",
    )
    return _encode_png(np.vstack([hdr, drawn]))


@dataclass
class EvidenceReport:
    """Complete explainable forensic report generated by Engine 04."""

    identified_bank_id: Optional[str]
    identified_bank_name: str
    overall_similarity_score: Optional[float]
    similarity_level: str
    component_scores: List[Dict[str, Any]]
    domain_verification_result: str
    classification: str
    severity: str
    page_type: str = "Unknown"
    visual_verification_status: str = "Unavailable"
    side_by_side_png: Optional[bytes] = None
    diff_heatmap_png: Optional[bytes] = None
    orb_matches_png: Optional[bytes] = None
    supporting_evidence: List[str] = field(default_factory=list)
    missing_or_inconclusive: List[str] = field(default_factory=list)
    dominant_palette: List[Dict[str, Any]] = field(default_factory=list)
    branding_summary: Dict[str, Any] = field(default_factory=dict)
    conclusion: str = ""
    score_disclaimer: str = (
        "Visual similarity scores measure image, logo, layout, and colour resemblance "
        "against trusted reference assets (0–100%). They are NOT fraud probabilities "
        "and NOT claimed detection accuracy figures."
    )


def generate_evidence_report(
    observation: ObservationResult,
    recognition: RecognitionResult,
    contradiction: ContradictionResult,
) -> EvidenceReport:
    """Assemble Engine 04 explainable forensic report and visual evidence artifacts."""
    # Domain-verified banks retain their real identity & exact bank comparison reference
    best = recognition.best_match
    if contradiction.domain_recognized and contradiction.recognized_bank_id_from_domain:
        bank_id = contradiction.recognized_bank_id_from_domain
        bank_name = contradiction.recognized_bank_from_domain or "Not Recognized"
        # Ensure Side-by-Side comparison always compares against this exact bank's reference!
        exact_match = next(
            (r for r in recognition.rankings if r.bank_id == bank_id),
            None,
        )
        if exact_match is not None:
            best = exact_match
    elif contradiction.classification == "Unsupported Bank":
        bank_id = None
        bank_name = contradiction.recognized_bank_from_domain or "Unsupported Bank"
    elif contradiction.classification == "Unrecognized Website":
        bank_id = None
        bank_name = "Not Recognized"
    elif best and (recognition.identity_confident or recognition.similarity_level == "high"):
        bank_id = best.bank_id
        bank_name = best.bank_name
    else:
        bank_id = None
        bank_name = "Inconclusive"

    components_list: List[Dict[str, Any]] = []
    if best:
        for key in ("logo", "layout", "structural", "colour"):
            comp = best.components[key]
            components_list.append(
                {
                    "key": key,
                    "name": comp.name,
                    "score": comp.score,
                    "configured_weight": round(comp.weight, 4),
                    "effective_weight": round(comp.effective_weight, 4),
                    "available": comp.available,
                    "method": comp.method,
                    "detail": comp.detail,
                }
            )

    side_by_side_png: Optional[bytes] = None
    diff_heatmap_png: Optional[bytes] = None
    orb_matches_png: Optional[bytes] = None

    if observation.success and observation.screenshot_bgr is not None and best is not None:
        if best.best_reference_bgr is not None:
            side_by_side_png = build_side_by_side_png(
                ref_bgr=best.best_reference_bgr,
                probe_bgr=observation.screenshot_bgr,
                bank_name=best.bank_name,
                overall_score=best.overall_score,
                logo_match_bbox=best.logo_match_bbox,
            )
        if best.ssim_diff_map is not None:
            diff_heatmap_png = build_diff_heatmap_png(
                probe_bgr=observation.screenshot_bgr,
                ssim_diff_map=best.ssim_diff_map,
            )
        if best.orb_ref_image_bgr is not None and best.orb_probe_image_bgr is not None:
            orb_matches_png = build_orb_matches_png(
                ref_img_bgr=best.orb_ref_image_bgr,
                probe_img_bgr=best.orb_probe_image_bgr,
                ref_kp=best.orb_ref_keypoints,
                probe_kp=best.orb_probe_keypoints,
                matches=best.orb_match_pairs,
                total_good_count=best.orb_good_matches_count,
            )

    # Human-readable conclusion
    score_pct = f"{best.overall_score * 100:.1f}%" if best and best.overall_score is not None else "N/A"
    if contradiction.classification == "Suspected visual impersonation":
        conclusion = (
            f"SUSPECTED VISUAL IMPERSONATION: '{contradiction.final_hostname}' shows {score_pct} "
            f"visual similarity to {best.bank_name if best else 'a trusted bank'}, but its domain "
            "or destination does not match the trusted registry. Do not enter credentials on this page."
        )
    elif contradiction.classification == "Official domain recognized":
        conclusion = (
            f"OFFICIAL DOMAIN RECOGNIZED: '{contradiction.final_hostname}' matches the verified "
            f"official domain of {bank_name} ({contradiction.page_type}). "
            f"Visual verification: {contradiction.visual_status}. "
            "Note: Domain recognition alone does not guarantee complete website safety."
        )
    elif contradiction.classification == "Unsupported Bank":
        conclusion = (
            "Unsupported Bank — This bank is currently outside the BankLens reference database. "
            f"('{contradiction.final_hostname}' was identified as {bank_name}.)"
        )
    elif contradiction.classification == "Unrecognized Website":
        conclusion = (
            "No significant visual resemblance to the supported banking references was detected."
        )
    elif contradiction.classification == "Possible partial impersonation":
        conclusion = (
            f"POSSIBLE PARTIAL IMPERSONATION: '{contradiction.final_hostname}' shows partial visual "
            f"evidence ({score_pct}) without sufficient confidence to confirm a specific bank. "
            "Do not enter banking credentials until verified independently."
        )
    elif contradiction.classification == "Unable to Investigate":
        conclusion = (
            f"UNABLE TO INVESTIGATE: BankLens could not capture '{contradiction.requested_hostname}' "
            f"({observation.error_code}). Visual analysis was not completed."
        )
    else:
        conclusion = (
            f"INCONCLUSIVE: Insufficient evidence ({score_pct}) to associate "
            f"'{contradiction.final_hostname}' with any supported banking identity."
        )

    supporting = list(contradiction.findings)
    if best and best.overall_score is not None:
        supporting.append(
            f"Matched ORB keypoints (Lowe-ratio filtered): {best.orb_good_matches_count}."
        )
        if recognition.margin_over_runner_up is not None:
            supporting.append(
                f"Similarity margin over second-best bank match: +{recognition.margin_over_runner_up * 100:.1f} percentage points."
            )

    missing = list(contradiction.missing_or_inconclusive)
    if observation.warnings:
        missing.extend(observation.warnings)

    return EvidenceReport(
        identified_bank_id=bank_id,
        identified_bank_name=bank_name,
        overall_similarity_score=best.overall_score if best else None,
        similarity_level=recognition.similarity_level,
        component_scores=components_list,
        domain_verification_result=contradiction.domain_status,
        page_type=contradiction.page_type,
        visual_verification_status=contradiction.visual_status,
        classification=contradiction.classification,
        severity=contradiction.severity,
        side_by_side_png=side_by_side_png,
        diff_heatmap_png=diff_heatmap_png,
        orb_matches_png=orb_matches_png,
        supporting_evidence=supporting,
        missing_or_inconclusive=missing,
        dominant_palette=observation.features.dominant_palette if observation.features else [],
        branding_summary=observation.features.branding_elements if observation.features else {},
        conclusion=conclusion,
    )
