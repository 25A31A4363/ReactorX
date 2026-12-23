"""Engine 02 — Visual Recognition Engine.

Compares an observed webpage against trusted bank references using real computer vision:
- Logo similarity (ORB feature matching + multi-scale template matching) — default 40%
- Login layout similarity (edge/form structural mask SSIM + box overlap) — default 25%
- Structural similarity (grayscale SSIM via scikit-image) — default 20%
- Colour similarity (HSV 2D histogram correlation + Bhattacharyya) — default 15%

Never fabricates scores. Missing reference data or missing features are reported explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from engines.config import (
    BASE_DIR,
    DEFAULT_CONFIG,
    DetectionThresholds,
    ScoringWeights,
    resolve_asset_path,
)
from engines.observation import (
    VisualFeatures,
    extract_visual_features,
    load_image_bgr,
)


@dataclass
class ComponentScore:
    """Individual similarity component score with provenance."""

    name: str
    score: Optional[float]  # 0.0 to 1.0, or None when unavailable
    weight: float
    effective_weight: float = 0.0
    available: bool = True
    method: str = ""
    detail: str = ""


@dataclass
class BankComparison:
    """Similarity result comparing the observed page against one trusted bank."""

    bank_id: str
    bank_name: str
    environment: str
    overall_score: Optional[float]
    components: Dict[str, ComponentScore]
    best_reference_path: Optional[str] = None
    best_reference_bgr: Optional[np.ndarray] = None
    reference_logo_bgr: Optional[np.ndarray] = None
    ssim_diff_map: Optional[np.ndarray] = None
    orb_good_matches_count: int = 0
    orb_match_pairs: List[cv2.DMatch] = field(default_factory=list)
    orb_ref_keypoints: List[cv2.KeyPoint] = field(default_factory=list)
    orb_probe_keypoints: List[cv2.KeyPoint] = field(default_factory=list)
    orb_ref_image_bgr: Optional[np.ndarray] = None
    orb_probe_image_bgr: Optional[np.ndarray] = None
    logo_match_bbox: Optional[Tuple[int, int, int, int]] = None
    missing_components: List[str] = field(default_factory=list)
    available_weight_coverage: float = 0.0
    sufficient_evidence: bool = False
    bank_entry: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RecognitionResult:
    """Full output of Engine 02 across all candidate banks."""

    sufficient_evidence: bool
    similarity_level: str  # "high" | "partial" | "low" | "inconclusive"
    best_match: Optional[BankComparison]
    rankings: List[BankComparison]
    skipped_banks: List[Dict[str, str]]
    margin_over_runner_up: Optional[float]
    identity_confident: bool
    weights_used: Dict[str, float]
    thresholds_used: Dict[str, float]
    notes: List[str] = field(default_factory=list)


def _compute_ssim(
    ref_gray: np.ndarray,
    probe_gray: np.ndarray,
    eval_size: Tuple[int, int] = (640, 400),
) -> Tuple[float, np.ndarray]:
    """Compute structural similarity index (SSIM) and full difference map."""
    r = cv2.resize(ref_gray, eval_size, interpolation=cv2.INTER_AREA)
    p = cv2.resize(probe_gray, eval_size, interpolation=cv2.INTER_AREA)
    score, ssim_map = structural_similarity(r, p, full=True, data_range=255)
    # Clamp negative SSIM values to 0 for normalized [0, 1] similarity scoring
    norm_score = float(np.clip(score, 0.0, 1.0))
    diff_map = np.clip(1.0 - ssim_map, 0.0, 1.0).astype(np.float32)
    return norm_score, diff_map


def _compute_colour_similarity(
    ref_hist: np.ndarray, probe_hist: np.ndarray
) -> Tuple[float, str]:
    """Compare HSV histograms using correlation + Bhattacharyya similarity."""
    if ref_hist is None or probe_hist is None:
        return 0.0, "Missing HSV histogram."
    corr = float(cv2.compareHist(ref_hist, probe_hist, cv2.HISTCMP_CORREL))
    corr_norm = float(np.clip((corr + 1.0) / 2.0, 0.0, 1.0))
    bhat = float(cv2.compareHist(ref_hist, probe_hist, cv2.HISTCMP_BHATTACHARYYA))
    bhat_sim = float(np.clip(1.0 - bhat, 0.0, 1.0))
    blended = 0.55 * corr_norm + 0.45 * bhat_sim
    return float(np.clip(blended, 0.0, 1.0)), (
        f"HSV correlation={corr:.3f}, Bhattacharyya similarity={bhat_sim:.3f}"
    )


def _compute_orb_matches(
    ref_img_bgr: np.ndarray,
    probe_img_bgr: np.ndarray,
    nfeatures: int = 800,
    ratio_thresh: float = 0.78,
    edge_threshold: int = 15,
    patch_size: int = 19,
) -> Tuple[List[cv2.DMatch], List[cv2.KeyPoint], List[cv2.KeyPoint]]:
    """Compute Lowe-ratio-filtered ORB matches between two images."""
    ref_gray = cv2.cvtColor(ref_img_bgr, cv2.COLOR_BGR2GRAY)
    probe_gray = cv2.cvtColor(probe_img_bgr, cv2.COLOR_BGR2GRAY)

    # Ensure patch/edge parameters never exceed tiny logo dimensions
    min_dim = min(ref_gray.shape[0], ref_gray.shape[1], probe_gray.shape[0], probe_gray.shape[1])
    safe_patch = max(7, min(patch_size, (min_dim // 3) | 1))
    safe_edge = max(5, min(edge_threshold, safe_patch))

    orb = cv2.ORB_create(
        nfeatures=nfeatures,
        scaleFactor=1.2,
        nlevels=8,
        edgeThreshold=safe_edge,
        patchSize=safe_patch,
        fastThreshold=12,
    )
    kp1, des1 = orb.detectAndCompute(ref_gray, None)
    kp2, des2 = orb.detectAndCompute(probe_gray, None)

    if des1 is None or des2 is None or len(kp1) < 2 or len(kp2) < 2:
        return [], list(kp1 or []), list(kp2 or [])

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    knn = matcher.knnMatch(des1, des2, k=2)
    good: List[cv2.DMatch] = []
    for pair in knn:
        if len(pair) == 2:
            m, n = pair
            if m.distance < ratio_thresh * n.distance:
                good.append(m)
    good.sort(key=lambda m: m.distance)
    return good, list(kp1), list(kp2)


def _multiscale_template_match(
    logo_bgr: np.ndarray,
    search_bgr: np.ndarray,
    scales: Sequence[float] = (0.45, 0.55, 0.62, 0.69, 0.75, 0.82, 0.90, 1.0, 1.15, 1.30),
) -> Tuple[float, Optional[Tuple[int, int, int, int]]]:
    """Search for the reference logo across multiple scales inside the probe image."""
    logo_gray = cv2.cvtColor(logo_bgr, cv2.COLOR_BGR2GRAY)
    search_gray = cv2.cvtColor(search_bgr, cv2.COLOR_BGR2GRAY)
    sh, sw = search_gray.shape[:2]

    best_score = -1.0
    best_box: Optional[Tuple[int, int, int, int]] = None

    for scale in scales:
        tw = int(round(logo_gray.shape[1] * scale))
        th = int(round(logo_gray.shape[0] * scale))
        if tw < 24 or th < 16 or tw >= sw or th >= sh:
            continue
        resized = cv2.resize(
            logo_gray, (tw, th), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        )
        # Skip flat templates to avoid division-by-zero artifacts
        if float(np.std(resized)) < 3.0:
            continue
        res = cv2.matchTemplate(search_gray, resized, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if np.isfinite(max_val) and max_val > best_score:
            best_score = float(max_val)
            best_box = (int(max_loc[0]), int(max_loc[1]), tw, th)

    return float(np.clip(best_score, 0.0, 1.0)), best_box


def _compute_logo_similarity(
    ref_logo_bgr: Optional[np.ndarray],
    probe_features: VisualFeatures,
    orb_target: int,
) -> Tuple[
    Optional[float],
    str,
    Optional[Tuple[int, int, int, int]],
    List[cv2.DMatch],
    List[cv2.KeyPoint],
    List[cv2.KeyPoint],
    Optional[np.ndarray],
]:
    """Match a trusted reference logo against the investigated page."""
    if ref_logo_bgr is None or ref_logo_bgr.size == 0:
        return None, "Reference logo image unavailable.", None, [], [], [], None

    # Search upper half of page (logos may shift horizontally/vertically in phishing clones)
    search_h = int(probe_features.height * 0.55)
    search_region = probe_features.image_bgr[:search_h, :]

    tmpl_score, best_box = _multiscale_template_match(ref_logo_bgr, search_region)

    # Compute colour similarity & normalized-scale ORB matches on the localized candidate patch
    colour_bonus = 0.0
    matched_patch_for_orb: Optional[np.ndarray] = None
    good_matches: List[cv2.DMatch] = []
    kp1: List[cv2.KeyPoint] = []
    kp2: List[cv2.KeyPoint] = []

    if best_box is not None and tmpl_score >= 0.35:
        x, y, bw, bh = best_box
        patch = search_region[y : y + bh, x : x + bw]
        if patch.size > 0:
            patch_resized = cv2.resize(
                patch,
                (ref_logo_bgr.shape[1], ref_logo_bgr.shape[0]),
                interpolation=cv2.INTER_CUBIC,
            )
            matched_patch_for_orb = patch_resized
            good_matches, kp1, kp2 = _compute_orb_matches(
                ref_logo_bgr,
                patch_resized,
                nfeatures=400,
                ratio_thresh=0.80,
                edge_threshold=10,
                patch_size=15,
            )

            ref_hsv = cv2.calcHist(
                [cv2.cvtColor(ref_logo_bgr, cv2.COLOR_BGR2HSV)],
                [0, 1],
                None,
                [18, 16],
                [0, 180, 0, 256],
            )
            pat_hsv = cv2.calcHist(
                [cv2.cvtColor(patch_resized, cv2.COLOR_BGR2HSV)],
                [0, 1],
                None,
                [18, 16],
                [0, 180, 0, 256],
            )
            cv2.normalize(ref_hsv, ref_hsv, 0, 1, cv2.NORM_MINMAX)
            cv2.normalize(pat_hsv, pat_hsv, 0, 1, cv2.NORM_MINMAX)
            c_corr = float(cv2.compareHist(ref_hsv, pat_hsv, cv2.HISTCMP_CORREL))
            colour_bonus = float(np.clip(c_corr, 0.0, 1.0))

    # Fallback: search whole upper region with ORB when template match is weak
    if len(good_matches) < 5:
        fb_matches, fb_kp1, fb_kp2 = _compute_orb_matches(
            ref_logo_bgr, search_region, nfeatures=500, ratio_thresh=0.78, edge_threshold=10, patch_size=15
        )
        if len(fb_matches) > len(good_matches):
            good_matches, kp1, kp2 = fb_matches, fb_kp1, fb_kp2
            matched_patch_for_orb = search_region

    # Scale ORB score relative to available keypoints on the reference logo
    orb_denom = max(1, min(orb_target, max(10, int(len(kp1) * 0.6))))
    orb_score = float(np.clip(len(good_matches) / orb_denom, 0.0, 1.0))

    # Combine template matching, ORB keypoint matching, and matched-patch colour
    if len(kp1) >= 8:
        logo_score = 0.50 * tmpl_score + 0.30 * orb_score + 0.20 * colour_bonus
    else:
        logo_score = 0.72 * tmpl_score + 0.28 * colour_bonus

    logo_score = float(np.clip(logo_score, 0.0, 1.0))
    detail = (
        f"Template={tmpl_score:.3f}, ORB matches={len(good_matches)}/{len(kp1)} "
        f"(score={orb_score:.3f}), patch colour={colour_bonus:.3f}"
    )
    return logo_score, detail, best_box, good_matches, kp1, kp2, matched_patch_for_orb


def _compute_layout_similarity(
    ref_features: VisualFeatures, probe_features: VisualFeatures
) -> Tuple[float, str]:
    """Compare structural login layout via layout-mask SSIM + coarse edge density grid."""
    eval_size = (320, 200)
    r_mask = cv2.resize(ref_features.layout_mask, eval_size, interpolation=cv2.INTER_AREA)
    p_mask = cv2.resize(probe_features.layout_mask, eval_size, interpolation=cv2.INTER_AREA)

    mask_ssim = float(
        np.clip(structural_similarity(r_mask, p_mask, data_range=1.0), 0.0, 1.0)
    )

    # 8x5 spatial edge density histogram (robust to small font/text changes)
    def _grid_vector(edge_map: np.ndarray) -> np.ndarray:
        grid = cv2.resize(edge_map.astype(np.float32) / 255.0, (16, 10), interpolation=cv2.INTER_AREA)
        vec = grid.flatten()
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 1e-6 else vec

    rv = _grid_vector(ref_features.edge_map)
    pv = _grid_vector(probe_features.edge_map)
    cos_sim = float(np.clip(np.dot(rv, pv), 0.0, 1.0))

    # Best form bounding-box IoU when both have detected forms
    iou_score: Optional[float] = None
    if ref_features.form_bboxes and probe_features.form_bboxes:
        best_iou = 0.0
        for rx, ry, rw, rh in ref_features.form_bboxes:
            for px, py, pw, ph in probe_features.form_bboxes:
                ix1 = max(rx, px)
                iy1 = max(ry, py)
                ix2 = min(rx + rw, px + pw)
                iy2 = min(ry + rh, py + ph)
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                union = rw * rh + pw * ph - inter
                if union > 0:
                    best_iou = max(best_iou, inter / union)
        iou_score = float(best_iou)

    if iou_score is not None:
        combined = 0.45 * mask_ssim + 0.30 * cos_sim + 0.25 * iou_score
        detail = f"Layout SSIM={mask_ssim:.3f}, edge grid cosine={cos_sim:.3f}, form IoU={iou_score:.3f}"
    else:
        combined = 0.60 * mask_ssim + 0.40 * cos_sim
        detail = f"Layout SSIM={mask_ssim:.3f}, edge grid cosine={cos_sim:.3f} (no form box overlap available)"

    return float(np.clip(combined, 0.0, 1.0)), detail


def _compare_single_reference(
    probe_features: VisualFeatures,
    ref_bgr: np.ndarray,
    ref_logo_bgr: Optional[np.ndarray],
    bank_entry: Dict[str, Any],
    ref_path_str: str,
    weights: ScoringWeights,
    thresholds: DetectionThresholds,
) -> BankComparison:
    """Compute all component scores comparing the probe page to a single reference screenshot."""
    norm_weights = weights.normalized()
    ref_features = extract_visual_features(
        ref_bgr,
        logo_region_hint=bank_entry.get("logo_region_hint"),
    )
    missing: List[str] = []

    # 1. Logo similarity (40%)
    logo_score, logo_detail, logo_box, logo_matches, logo_kp1, logo_kp2, matched_patch = _compute_logo_similarity(
        ref_logo_bgr if ref_logo_bgr is not None else ref_features.logo_crop_bgr,
        probe_features,
        orb_target=thresholds.good_match_orb_target,
    )
    if logo_score is None:
        missing.append("logo")

    # 2. Login layout similarity (25%) — compare symmetric CV-only features so DOM presence doesn't skew scores
    probe_cv_only = extract_visual_features(probe_features.image_bgr)
    layout_score, layout_detail = _compute_layout_similarity(ref_features, probe_cv_only)

    # 3. Structural similarity — SSIM (20%)
    ssim_score, ssim_diff_map = _compute_ssim(ref_features.image_gray, probe_features.image_gray)
    ssim_detail = f"Grayscale SSIM={ssim_score:.3f} (640x400 canonical grid)"

    # 4. Colour similarity (15%)
    colour_score, colour_detail = _compute_colour_similarity(
        ref_features.hsv_histogram, probe_features.hsv_histogram
    )

    # Full-page ORB matches for visual evidence (fallback if logo matches are scarce)
    page_matches, page_kp1, page_kp2 = _compute_orb_matches(
        ref_features.image_bgr, probe_features.image_bgr, nfeatures=700, ratio_thresh=0.76
    )

    if len(logo_matches) >= 6 and matched_patch is not None:
        ev_matches, ev_kp1, ev_kp2 = logo_matches, logo_kp1, logo_kp2
        ev_ref_img = ref_logo_bgr if ref_logo_bgr is not None else ref_features.logo_crop_bgr
        ev_probe_img = matched_patch
    else:
        ev_matches, ev_kp1, ev_kp2 = page_matches, page_kp1, page_kp2
        ev_ref_img = ref_features.image_bgr
        ev_probe_img = probe_features.image_bgr

    raw_components: Dict[str, ComponentScore] = {
        "logo": ComponentScore(
            name="Logo Similarity",
            score=logo_score,
            weight=norm_weights["logo"],
            available=logo_score is not None,
            method="Multi-scale template matching + ORB + patch HSV",
            detail=logo_detail,
        ),
        "layout": ComponentScore(
            name="Login Layout Similarity",
            score=layout_score,
            weight=norm_weights["layout"],
            available=True,
            method="Layout mask SSIM + edge density cosine + form IoU",
            detail=layout_detail,
        ),
        "structural": ComponentScore(
            name="Structural Similarity (SSIM)",
            score=ssim_score,
            weight=norm_weights["structural"],
            available=True,
            method="scikit-image structural_similarity",
            detail=ssim_detail,
        ),
        "colour": ComponentScore(
            name="Colour Similarity",
            score=colour_score,
            weight=norm_weights["colour"],
            available=True,
            method="HSV 2D histogram correlation + Bhattacharyya",
            detail=colour_detail,
        ),
    }

    available_weight = sum(c.weight for c in raw_components.values() if c.available and c.score is not None)
    sufficient = available_weight >= thresholds.min_component_coverage

    if sufficient and available_weight > 0:
        overall = 0.0
        for comp in raw_components.values():
            if comp.available and comp.score is not None:
                comp.effective_weight = comp.weight / available_weight
                overall += comp.score * comp.effective_weight
        overall = float(np.clip(overall, 0.0, 1.0))
    else:
        overall = None

    return BankComparison(
        bank_id=str(bank_entry["bank_id"]),
        bank_name=str(bank_entry["bank_name"]),
        environment=str(bank_entry.get("environment", "unknown")),
        overall_score=overall,
        components=raw_components,
        best_reference_path=ref_path_str,
        best_reference_bgr=ref_features.image_bgr,
        reference_logo_bgr=ref_logo_bgr,
        ssim_diff_map=ssim_diff_map,
        orb_good_matches_count=len(ev_matches),
        orb_match_pairs=ev_matches[:40],
        orb_ref_keypoints=ev_kp1,
        orb_probe_keypoints=ev_kp2,
        orb_ref_image_bgr=ev_ref_img,
        orb_probe_image_bgr=ev_probe_img,
        logo_match_bbox=logo_box,
        missing_components=missing,
        available_weight_coverage=round(available_weight, 4),
        sufficient_evidence=sufficient,
        bank_entry=bank_entry,
    )


def recognize_bank(
    probe_features: Optional[VisualFeatures],
    bank_entries: Sequence[Dict[str, Any]],
    weights: ScoringWeights = DEFAULT_CONFIG.weights,
    thresholds: DetectionThresholds = DEFAULT_CONFIG.thresholds,
    base_dir: Path = BASE_DIR,
) -> RecognitionResult:
    """Compare probe features against all trusted banks with available reference assets."""
    norm_w = weights.normalized()
    thresh_dict = {
        "high_similarity": thresholds.high_similarity,
        "partial_similarity": thresholds.partial_similarity,
        "min_bank_margin": thresholds.min_bank_margin,
        "min_component_coverage": thresholds.min_component_coverage,
    }

    if probe_features is None:
        return RecognitionResult(
            sufficient_evidence=False,
            similarity_level="inconclusive",
            best_match=None,
            rankings=[],
            skipped_banks=[],
            margin_over_runner_up=None,
            identity_confident=False,
            weights_used=norm_w,
            thresholds_used=thresh_dict,
            notes=["No visual features were available from the Observation Engine."],
        )

    rankings: List[BankComparison] = []
    skipped: List[Dict[str, str]] = []
    notes: List[str] = []

    for bank in bank_entries:
        rel_shots = bank.get("reference_screenshots", [])
        usable_paths: List[Path] = []
        for rel in rel_shots:
            p = resolve_asset_path(rel, base_dir=base_dir)
            if p and p.is_file():
                usable_paths.append(p)

        if not usable_paths:
            skipped.append(
                {
                    "bank_id": str(bank.get("bank_id", "unknown")),
                    "bank_name": str(bank.get("bank_name", "Unknown")),
                    "reason": "No local reference screenshots available in registry.",
                }
            )
            continue

        logo_path = resolve_asset_path(bank.get("reference_logo"), base_dir=base_dir)
        ref_logo_bgr = load_image_bgr(logo_path) if logo_path else None

        best_for_bank: Optional[BankComparison] = None
        for shot_path in usable_paths:
            ref_bgr = load_image_bgr(shot_path)
            if ref_bgr is None:
                continue
            comp = _compare_single_reference(
                probe_features=probe_features,
                ref_bgr=ref_bgr,
                ref_logo_bgr=ref_logo_bgr,
                bank_entry=bank,
                ref_path_str=str(shot_path),
                weights=weights,
                thresholds=thresholds,
            )
            if best_for_bank is None or (comp.overall_score or -1.0) > (best_for_bank.overall_score or -1.0):
                best_for_bank = comp

        if best_for_bank is not None:
            rankings.append(best_for_bank)
        else:
            skipped.append(
                {
                    "bank_id": str(bank.get("bank_id", "unknown")),
                    "bank_name": str(bank.get("bank_name", "Unknown")),
                    "reason": "Reference screenshot files could not be decoded.",
                }
            )

    if skipped:
        notes.append(
            f"{len(skipped)} registered bank(s) skipped due to missing reference screenshots."
        )

    if not rankings:
        notes.append("No usable trusted bank reference screenshots were available for comparison.")
        return RecognitionResult(
            sufficient_evidence=False,
            similarity_level="inconclusive",
            best_match=None,
            rankings=[],
            skipped_banks=skipped,
            margin_over_runner_up=None,
            identity_confident=False,
            weights_used=norm_w,
            thresholds_used=thresh_dict,
            notes=notes,
        )

    rankings.sort(key=lambda r: r.overall_score if r.overall_score is not None else -1.0, reverse=True)
    best = rankings[0]
    margin: Optional[float] = None
    if len(rankings) >= 2 and best.overall_score is not None and rankings[1].overall_score is not None:
        margin = round(best.overall_score - rankings[1].overall_score, 4)

    if not best.sufficient_evidence or best.overall_score is None:
        return RecognitionResult(
            sufficient_evidence=False,
            similarity_level="inconclusive",
            best_match=best,
            rankings=rankings,
            skipped_banks=skipped,
            margin_over_runner_up=margin,
            identity_confident=False,
            weights_used=norm_w,
            thresholds_used=thresh_dict,
            notes=notes + ["Insufficient visual feature coverage to compute a reliable overall score."],
        )

    score = best.overall_score
    logo_val = best.components["logo"].score

    if score >= thresholds.high_similarity:
        similarity_level = "high"
    elif score >= thresholds.partial_similarity:
        similarity_level = "partial"
    else:
        similarity_level = "low"

    # Identity confidence check: avoid claiming a bank on ambiguous/near-tied matches
    has_clear_margin = margin is None or margin >= thresholds.min_bank_margin
    strong_logo_signal = logo_val is not None and logo_val >= thresholds.high_logo_similarity

    if similarity_level == "high" and has_clear_margin:
        identity_confident = True
    elif similarity_level == "partial" and has_clear_margin and strong_logo_signal:
        identity_confident = True
        notes.append("Partial overall similarity with strong logo match and clear margin.")
    else:
        identity_confident = False
        if similarity_level in {"high", "partial"} and not has_clear_margin:
            notes.append(
                f"Top two bank matches are within {margin:.3f} (below margin threshold {thresholds.min_bank_margin:.2f}); bank identity is uncertain."
            )

    if best.missing_components:
        notes.append("Missing comparison components: " + ", ".join(best.missing_components))

    return RecognitionResult(
        sufficient_evidence=True,
        similarity_level=similarity_level,
        best_match=best,
        rankings=rankings,
        skipped_banks=skipped,
        margin_over_runner_up=margin,
        identity_confident=identity_confident,
        weights_used=norm_w,
        thresholds_used=thresh_dict,
        notes=notes,
    )
