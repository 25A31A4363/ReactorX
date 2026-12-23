"""Engine 01 — Observation Engine.

Responsible for:
1. Strict URL validation, SSRF mitigation, and authorized-scope enforcement.
2. Automated, isolated headless browser capture via Playwright (no cookies, no credentials,
   no form submission).
3. Redirect chain capture and publicly observable DOM metadata extraction.
4. Consistent screenshot preprocessing and visual feature extraction (dominant palette,
   ORB keypoints/descriptors, structural edges, layout mask, logo candidate region).
"""

from __future__ import annotations

import ipaddress
import socket
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urljoin, urlsplit

import cv2
import numpy as np

from engines.config import CaptureConfig, DEFAULT_CONFIG

ALLOWED_SCHEMES = {"http", "https"}
LOCAL_DEMO_HOSTS = {"localhost", "127.0.0.1", "::1"}
BLOCKED_METADATA_IPS = {
    ipaddress.ip_address("169.254.169.254"),
    ipaddress.ip_address("100.100.100.200"),
}


@dataclass
class URLValidationResult:
    """Structured result of URL safety and scope validation."""

    valid: bool
    normalized_url: str = ""
    scheme: str = ""
    hostname: str = ""
    port: Optional[int] = None
    is_local_demo: bool = False
    error_code: Optional[str] = None
    reason: str = ""


@dataclass
class VisualFeatures:
    """Extracted visual representation of a webpage screenshot."""

    image_bgr: np.ndarray
    image_gray: np.ndarray
    width: int
    height: int
    dominant_palette: List[Dict[str, Any]]
    hsv_histogram: np.ndarray
    edge_map: np.ndarray
    layout_mask: np.ndarray
    orb_keypoints: List[cv2.KeyPoint]
    orb_descriptors: Optional[np.ndarray]
    logo_crop_bgr: Optional[np.ndarray]
    logo_bbox: Optional[Tuple[int, int, int, int]]
    form_bboxes: List[Tuple[int, int, int, int]]
    button_info: List[Dict[str, Any]]
    branding_elements: Dict[str, Any]
    missing_features: List[str] = field(default_factory=list)


@dataclass
class ObservationResult:
    """Full output of Engine 01."""

    success: bool
    requested_url: str
    final_url: str = ""
    requested_hostname: str = ""
    final_hostname: str = ""
    redirect_chain: List[str] = field(default_factory=list)
    http_status: Optional[int] = None
    capture_mode: str = "playwright"
    screenshot_bgr: Optional[np.ndarray] = None
    dom_metadata: Dict[str, Any] = field(default_factory=dict)
    features: Optional[VisualFeatures] = None
    form_action_urls: List[str] = field(default_factory=list)
    error_code: Optional[str] = None
    error_message: str = ""
    warnings: List[str] = field(default_factory=list)


def normalize_hostname(raw_host: Optional[str]) -> str:
    """Normalize a hostname safely (IDNA ASCII, lowercase, strip trailing dot & brackets)."""
    if not raw_host:
        return ""
    host = raw_host.strip().strip("[]").rstrip(".").lower()
    if not host:
        return ""
    try:
        host = host.encode("idna").decode("ascii").lower()
    except UnicodeError:
        return ""
    return host


def is_hostname_in_domains(hostname: str, domains: Sequence[str]) -> bool:
    """Strict label-boundary domain match (never naive substring matching)."""
    norm_host = normalize_hostname(hostname)
    if not norm_host:
        return False
    for domain in domains:
        norm_domain = normalize_hostname(domain)
        if not norm_domain:
            continue
        if norm_host == norm_domain or norm_host.endswith("." + norm_domain):
            return True
    return False


def _is_sensitive_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if ip_obj in BLOCKED_METADATA_IPS:
        return True
    return (
        ip_obj.is_private
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def validate_url(
    raw_url: str,
    allow_external_hosts: bool = False,
    allow_local_demo_server: bool = True,
    authorized_domains: Optional[Sequence[str]] = None,
    resolve_dns: bool = False,
) -> URLValidationResult:
    """Validate URL syntax, scheme, SSRF boundaries, and authorized testing scope."""
    if not isinstance(raw_url, str) or not raw_url.strip():
        return URLValidationResult(
            valid=False,
            error_code="EMPTY_URL",
            reason="No URL was provided.",
        )

    candidate = raw_url.strip()
    if any(ch in candidate for ch in ("\r", "\n", "\x00")):
        return URLValidationResult(
            valid=False,
            error_code="INVALID_URL",
            reason="URL contains forbidden control characters.",
        )

    try:
        parts = urlsplit(candidate)
    except ValueError as exc:
        return URLValidationResult(
            valid=False,
            error_code="INVALID_URL",
            reason=f"Malformed URL: {exc}",
        )

    scheme = (parts.scheme or "").lower()
    if scheme not in ALLOWED_SCHEMES:
        return URLValidationResult(
            valid=False,
            error_code="DISALLOWED_SCHEME",
            reason=f"Only http/https URLs are permitted (got '{scheme or 'none'}').",
        )

    if parts.username or parts.password:
        return URLValidationResult(
            valid=False,
            error_code="EMBEDDED_CREDENTIALS",
            reason="URLs containing embedded credentials are blocked for security.",
        )

    try:
        port = parts.port
    except ValueError:
        return URLValidationResult(
            valid=False,
            error_code="INVALID_PORT",
            reason="URL specifies an invalid port number.",
        )

    hostname = normalize_hostname(parts.hostname)
    if not hostname:
        return URLValidationResult(
            valid=False,
            error_code="MISSING_HOSTNAME",
            reason="URL does not contain a valid hostname.",
        )

    # Check literal IP addresses for SSRF / internal network destinations
    is_local_demo = hostname in LOCAL_DEMO_HOSTS
    try:
        ip_obj = ipaddress.ip_address(hostname)
    except ValueError:
        ip_obj = None

    if ip_obj is not None:
        if ip_obj.is_loopback:
            if not allow_local_demo_server:
                return URLValidationResult(
                    valid=False,
                    hostname=hostname,
                    error_code="BLOCKED_INTERNAL_IP",
                    reason="Loopback destinations are disabled in this mode.",
                )
            is_local_demo = True
        elif _is_sensitive_ip(ip_obj):
            return URLValidationResult(
                valid=False,
                hostname=hostname,
                error_code="BLOCKED_INTERNAL_IP",
                reason=f"Access to internal or reserved IP address ({hostname}) is blocked.",
            )
    elif is_local_demo and not allow_local_demo_server:
        return URLValidationResult(
            valid=False,
            hostname=hostname,
            error_code="BLOCKED_LOCALHOST",
            reason="Localhost destinations are disabled in this mode.",
        )

    # Optional DNS resolution check to catch hostnames resolving to internal IPs
    if resolve_dns and not is_local_demo and ip_obj is None:
        try:
            infos = socket.getaddrinfo(hostname, port or (443 if scheme == "https" else 80))
            for info in infos:
                resolved_ip = ipaddress.ip_address(info[4][0])
                if resolved_ip.is_loopback or _is_sensitive_ip(resolved_ip):
                    return URLValidationResult(
                        valid=False,
                        hostname=hostname,
                        error_code="BLOCKED_DNS_INTERNAL",
                        reason=f"Hostname '{hostname}' resolves to a restricted internal address ({resolved_ip}).",
                    )
        except socket.gaierror:
            # Let downstream capture handle unreachable hosts gracefully
            pass

    # Authorized scope check
    if not is_local_demo and not allow_external_hosts:
        if authorized_domains and is_hostname_in_domains(hostname, authorized_domains):
            pass
        else:
            return URLValidationResult(
                valid=False,
                hostname=hostname,
                error_code="OUT_OF_SCOPE",
                reason=(
                    f"Host '{hostname}' is outside the authorized testing scope. "
                    "Use an authorized registry domain, local demo mode, or explicitly enable "
                    "authorized external capture."
                ),
            )

    # Reconstruct clean normalized URL without fragments
    netloc = f"[{hostname}]" if ":" in hostname else hostname
    if port is not None:
        netloc = f"{netloc}:{port}"
    path = parts.path or "/"
    normalized_url = f"{scheme}://{netloc}{path}"
    if parts.query:
        normalized_url = f"{normalized_url}?{parts.query}"

    return URLValidationResult(
        valid=True,
        normalized_url=normalized_url,
        scheme=scheme,
        hostname=hostname,
        port=port,
        is_local_demo=is_local_demo,
        reason="URL passed syntax, SSRF, and scope checks.",
    )


def load_image_bgr(path: Path) -> Optional[np.ndarray]:
    """Load an image from disk safely as BGR uint8 array."""
    if not path or not Path(path).is_file():
        return None
    raw = np.fromfile(str(path), dtype=np.uint8)
    if raw.size == 0:
        return None
    return cv2.imdecode(raw, cv2.IMREAD_COLOR)


def standardize_image(
    image_bgr: np.ndarray,
    target_width: int = DEFAULT_CONFIG.capture.viewport_width,
    target_height: int = DEFAULT_CONFIG.capture.viewport_height,
) -> np.ndarray:
    """Resize an image cleanly to BankLens canonical dimensions."""
    if image_bgr.shape[1] == target_width and image_bgr.shape[0] == target_height:
        return image_bgr.copy()
    interp = cv2.INTER_AREA if image_bgr.shape[1] >= target_width else cv2.INTER_CUBIC
    return cv2.resize(image_bgr, (target_width, target_height), interpolation=interp)


def compute_dominant_palette(image_bgr: np.ndarray, k: int = 5) -> List[Dict[str, Any]]:
    """Extract dominant colours using OpenCV k-means clustering on a downsampled copy."""
    small = cv2.resize(image_bgr, (160, 100), interpolation=cv2.INTER_AREA)
    pixels = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).reshape(-1, 3).astype(np.float32)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0)
    k = max(1, min(k, len(pixels)))
    _, labels, centers = cv2.kmeans(
        pixels, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS
    )
    counts = np.bincount(labels.flatten(), minlength=k).astype(np.float64)
    total = counts.sum() or 1.0

    palette: List[Dict[str, Any]] = []
    for idx in np.argsort(-counts):
        r, g, b = [int(round(np.clip(c, 0, 255))) for c in centers[idx]]
        palette.append(
            {
                "hex": f"#{r:02X}{g:02X}{b:02X}",
                "rgb": [r, g, b],
                "share": round(float(counts[idx] / total), 4),
            }
        )
    return palette


def compute_hsv_histogram(image_bgr: np.ndarray) -> np.ndarray:
    """Compute a normalized 2D Hue-Saturation histogram for brand colour matching."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    # Weight down near-white/grey background pixels mildly via saturation threshold mask
    sat_mask = cv2.inRange(hsv, np.array([0, 25, 25]), np.array([180, 255, 255]))
    if int(cv2.countNonZero(sat_mask)) < 0.02 * image_bgr.shape[0] * image_bgr.shape[1]:
        sat_mask = None
    hist = cv2.calcHist([hsv], [0, 1], sat_mask, [30, 32], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=0.0, beta=1.0, norm_type=cv2.NORM_MINMAX)
    return hist


def _detect_form_bboxes_cv(gray: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """Fallback computer-vision heuristic to detect card/form containers when DOM is unavailable."""
    h, w = gray.shape[:2]
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 40, 120)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes: List[Tuple[int, int, int, int]] = []
    min_area = 0.04 * w * h
    max_area = 0.65 * w * h
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = bw * bh
        if min_area <= area <= max_area and bw >= 160 and bh >= 120:
            boxes.append((int(x), int(y), int(bw), int(bh)))
    boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
    return boxes[:4]


def _clamp_bbox(
    bbox: Sequence[float], width: int, height: int
) -> Optional[Tuple[int, int, int, int]]:
    x, y, bw, bh = bbox
    x1 = max(0, min(width - 1, int(round(x))))
    y1 = max(0, min(height - 1, int(round(y))))
    x2 = max(x1 + 1, min(width, int(round(x + bw))))
    y2 = max(y1 + 1, min(height, int(round(y + bh))))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return (x1, y1, x2 - x1, y2 - y1)


def _extract_layout_mask(
    gray: np.ndarray,
    edge_map: np.ndarray,
    form_bboxes: List[Tuple[int, int, int, int]],
    button_info: List[Dict[str, Any]],
) -> np.ndarray:
    """Build a canonical binary-weighted layout mask encoding page structure & form geometry."""
    h, w = gray.shape[:2]
    mask = np.zeros((h, w), dtype=np.float32)

    # Edge structure (blurred slightly so tiny pixel shifts don't destroy layout match)
    blurred_edges = cv2.GaussianBlur(edge_map.astype(np.float32) / 255.0, (15, 15), 0)
    mask += 0.45 * np.clip(blurred_edges * 3.0, 0.0, 1.0)

    # Form boxes
    for x, y, bw, bh in form_bboxes:
        cv2.rectangle(mask, (x, y), (x + bw, y + bh), 0.75, thickness=-1)
        cv2.rectangle(mask, (x, y), (x + bw, y + bh), 1.0, thickness=6)

    # Buttons
    for btn in button_info:
        bbox = btn.get("bbox")
        if bbox:
            clamped = _clamp_bbox(bbox, w, h)
            if clamped:
                bx, by, bbw, bbh = clamped
                cv2.rectangle(mask, (bx, by), (bx + bbw, by + bbh), 1.0, thickness=-1)

    return np.clip(mask, 0.0, 1.0)


def extract_visual_features(
    image_bgr: np.ndarray,
    dom_metadata: Optional[Dict[str, Any]] = None,
    logo_region_hint: Optional[Sequence[float]] = None,
    target_size: Tuple[int, int] = (
        DEFAULT_CONFIG.capture.viewport_width,
        DEFAULT_CONFIG.capture.viewport_height,
    ),
) -> VisualFeatures:
    """Extract standardized visual features from a screenshot and optional DOM metadata."""
    dom = dom_metadata or {}
    std_bgr = standardize_image(image_bgr, target_size[0], target_size[1])
    h, w = std_bgr.shape[:2]
    gray = cv2.cvtColor(std_bgr, cv2.COLOR_BGR2GRAY)
    missing: List[str] = []

    # 1. Dominant colour palette & HSV histogram
    palette = compute_dominant_palette(std_bgr, k=5)
    hsv_hist = compute_hsv_histogram(std_bgr)

    # 2. Structural edge map
    edge_map = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 50, 150)

    # 3. Form bounding boxes (DOM preferred, CV fallback)
    form_bboxes: List[Tuple[int, int, int, int]] = []
    for raw_box in dom.get("form_bboxes", []):
        clamped = _clamp_bbox(raw_box, w, h)
        if clamped:
            form_bboxes.append(clamped)
    if not form_bboxes:
        form_bboxes = _detect_form_bboxes_cv(gray)
    if not form_bboxes:
        missing.append("login_form_structure")

    # 4. Buttons
    button_info = list(dom.get("buttons", []))
    if not button_info:
        missing.append("button_metadata")

    # 5. Layout mask
    layout_mask = _extract_layout_mask(gray, edge_map, form_bboxes, button_info)

    # 6. ORB keypoints & descriptors
    orb = cv2.ORB_create(nfeatures=1000, scaleFactor=1.2, nlevels=8)
    keypoints, descriptors = orb.detectAndCompute(gray, None)
    if descriptors is None or len(keypoints) < 10:
        missing.append("orb_feature_points")

    # 7. Logo candidate region
    logo_bbox: Optional[Tuple[int, int, int, int]] = None
    logo_crop: Optional[np.ndarray] = None

    if logo_region_hint and len(logo_region_hint) == 4:
        x1f, y1f, x2f, y2f = logo_region_hint
        logo_bbox = _clamp_bbox(
            (x1f * w, y1f * h, (x2f - x1f) * w, (y2f - y1f) * h), w, h
        )
    elif dom.get("logo_bbox"):
        logo_bbox = _clamp_bbox(dom["logo_bbox"], w, h)

    if logo_bbox is not None:
        lx, ly, lw, lh = logo_bbox
        crop = std_bgr[ly : ly + lh, lx : lx + lw]
        if crop.size > 0 and float(np.std(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))) >= 4.0:
            logo_crop = crop.copy()
        else:
            logo_bbox = None

    if logo_crop is None:
        missing.append("logo_candidate")

    # 8. Branding elements (untrusted metadata summarized safely)
    branding = {
        "title": str(dom.get("title", ""))[:180],
        "headings": [str(t)[:120] for t in dom.get("headings", [])[:5]],
        "password_field_count": int(dom.get("password_field_count", 0)),
        "text_input_count": int(dom.get("text_input_count", 0)),
        "form_count": int(dom.get("form_count", len(form_bboxes))),
        "button_count": len(button_info),
    }

    return VisualFeatures(
        image_bgr=std_bgr,
        image_gray=gray,
        width=w,
        height=h,
        dominant_palette=palette,
        hsv_histogram=hsv_hist,
        edge_map=edge_map,
        layout_mask=layout_mask,
        orb_keypoints=list(keypoints),
        orb_descriptors=descriptors,
        logo_crop_bgr=logo_crop,
        logo_bbox=logo_bbox,
        form_bboxes=form_bboxes,
        button_info=button_info,
        branding_elements=branding,
        missing_features=missing,
    )


def _extract_dom_metadata_script() -> str:
    """JavaScript executed read-only inside the isolated page to inspect visual layout."""
    return """
    () => {
      const clampText = (s, n) => (s || "").replace(/\\s+/g, " ").trim().slice(0, n);
      const isVisible = (el) => {
        const rect = el.getBoundingClientRect();
        const style = window.getComputedStyle(el);
        return rect.width > 4 && rect.height > 4 && style.display !== "none" && style.visibility !== "hidden" && parseFloat(style.opacity || "1") > 0.05;
      };

      const title = clampText(document.title, 180);
      const headings = Array.from(document.querySelectorAll("h1, h2"))
        .filter(isVisible)
        .map(el => clampText(el.innerText, 120))
        .filter(Boolean)
        .slice(0, 5);

      const forms = Array.from(document.querySelectorAll("form"));
      const form_actions = forms.map(f => f.getAttribute("action") || "").slice(0, 10);
      const form_bboxes = forms
        .filter(isVisible)
        .map(f => {
          const r = f.getBoundingClientRect();
          return [r.left, r.top, r.width, r.height];
        })
        .slice(0, 6);

      // Count input types ONLY — never read input values!
      const password_field_count = document.querySelectorAll('input[type="password"]').length;
      const text_input_count = document.querySelectorAll('input[type="text"], input[type="email"], input[type="tel"], input:not([type])').length;

      const buttons = Array.from(document.querySelectorAll('button, input[type="submit"], input[type="button"], a[role="button"]'))
        .filter(isVisible)
        .map(b => {
          const r = b.getBoundingClientRect();
          const style = window.getComputedStyle(b);
          return {
            label: clampText(b.innerText || b.value || "", 60),
            background_color: style.backgroundColor,
            text_color: style.color,
            bbox: [r.left, r.top, r.width, r.height]
          };
        })
        .slice(0, 8);

      // Identify likely logo element in upper 28% of viewport
      let logo_bbox = null;
      const logoCandidates = Array.from(document.querySelectorAll('[data-brand-logo], header img, header svg, img[alt*="logo" i], img[class*="logo" i], .brand-logo, .logo'))
        .filter(isVisible)
        .map(el => el.getBoundingClientRect())
        .filter(r => r.top < window.innerHeight * 0.28 && r.width >= 32 && r.height >= 20 && r.width <= 520 && r.height <= 180)
        .sort((a, b) => a.top - b.top);
      if (logoCandidates.length > 0) {
        const r = logoCandidates[0];
        logo_bbox = [r.left, r.top, r.width, r.height];
      }

      return {
        title,
        headings,
        form_count: forms.length,
        form_actions,
        form_bboxes,
        password_field_count,
        text_input_count,
        buttons,
        logo_bbox
      };
    }
    """


def _find_chromium_fallback() -> Optional[str]:
    """Locate an already-cached Playwright Chromium executable if exact revision is missing."""
    import os

    cache_roots = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "ms-playwright",
        Path.home() / ".cache" / "ms-playwright",
    ]
    for root in cache_roots:
        if not root.is_dir():
            continue
        for pattern in (
            "chromium_headless_shell-*/chrome-headless-shell-win64/chrome-headless-shell.exe",
            "chromium-*/chrome-win64/chrome.exe",
            "chromium-*/chrome-win/chrome.exe",
            "chromium_headless_shell-*/chrome-linux/headless_shell",
        ):
            matches = sorted(root.glob(pattern), reverse=True)
            if matches:
                return str(matches[0])
    return None


def launch_headless_chromium(pw: Any, extra_args: Optional[List[str]] = None) -> Any:
    """Launch headless Chromium using Playwright's default binary, with cached fallback."""
    args = extra_args or [
        "--no-sandbox",
        "--disable-dev-shm-usage",
        "--disable-background-networking",
        "--disable-sync",
    ]
    try:
        return pw.chromium.launch(headless=True, args=args)
    except Exception:
        fallback = _find_chromium_fallback()
        if fallback:
            return pw.chromium.launch(headless=True, executable_path=fallback, args=args)
        raise


def capture_webpage(
    raw_url: str,
    config: CaptureConfig = DEFAULT_CONFIG.capture,
    authorized_domains: Optional[Sequence[str]] = None,
    resolve_dns: bool = True,
) -> ObservationResult:
    """Validate URL and capture webpage screenshot + visual metadata in an isolated browser."""
    validation = validate_url(
        raw_url,
        allow_external_hosts=config.allow_external_hosts,
        allow_local_demo_server=config.allow_local_demo_server,
        authorized_domains=authorized_domains,
        resolve_dns=resolve_dns,
    )
    if not validation.valid:
        return ObservationResult(
            success=False,
            requested_url=raw_url,
            requested_hostname=validation.hostname,
            error_code=validation.error_code or "INVALID_URL",
            error_message=validation.reason,
        )

    try:
        from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeoutError
    except ImportError:
        return ObservationResult(
            success=False,
            requested_url=validation.normalized_url,
            requested_hostname=validation.hostname,
            error_code="PLAYWRIGHT_UNAVAILABLE",
            error_message="Playwright is not installed. Run `pip install playwright && playwright install chromium`.",
        )

    warnings: List[str] = []
    redirect_chain: List[str] = [validation.normalized_url]
    blocked_redirect_reason: Optional[str] = None
    http_status: Optional[int] = None
    final_url = validation.normalized_url
    dom_metadata: Dict[str, Any] = {}
    screenshot_bgr: Optional[np.ndarray] = None

    try:
        with sync_playwright() as pw:
            browser = launch_headless_chromium(pw)
            context = browser.new_context(
                viewport={
                    "width": config.viewport_width,
                    "height": config.viewport_height,
                },
                user_agent=config.user_agent,
                accept_downloads=False,
                ignore_https_errors=False,
                java_script_enabled=True,
            )
            page = context.new_page()
            page.set_default_timeout(config.timeout_ms)

            def _route_guard(route: Any) -> None:
                nonlocal blocked_redirect_reason
                req = route.request
                req_url = req.url
                # Only guard main-frame navigation requests against authorized scope so CDNs/CSS/fonts
                # on legitimate banking pages render cleanly while still blocking private/metadata IPs!
                if req.resource_type in {"image", "font", "stylesheet"} and req_url.startswith("data:"):
                    route.continue_()
                    return

                is_nav = req.is_navigation_request() and req.frame == page.main_frame
                check = validate_url(
                    req_url,
                    allow_external_hosts=(config.allow_external_hosts or not is_nav),
                    allow_local_demo_server=config.allow_local_demo_server,
                    authorized_domains=authorized_domains,
                    resolve_dns=False,
                )
                if not check.valid:
                    if is_nav:
                        blocked_redirect_reason = check.reason
                    route.abort("blockedbyclient")
                    return
                route.continue_()

            page.route("**/*", _route_guard)

            def _on_response(response: Any) -> None:
                if response.request.is_navigation_request() and response.frame == page.main_frame:
                    if response.url not in redirect_chain:
                        redirect_chain.append(response.url)

            page.on("response", _on_response)

            response = page.goto(
                validation.normalized_url,
                wait_until="domcontentloaded",
                timeout=config.timeout_ms,
            )
            if response is not None:
                http_status = response.status
            if blocked_redirect_reason:
                context.close()
                browser.close()
                return ObservationResult(
                    success=False,
                    requested_url=validation.normalized_url,
                    final_url=page.url,
                    requested_hostname=validation.hostname,
                    final_hostname=normalize_hostname(urlsplit(page.url).hostname),
                    redirect_chain=redirect_chain,
                    error_code="BLOCKED_REDIRECT",
                    error_message=f"Navigation redirected to a restricted destination: {blocked_redirect_reason}",
                )

            if http_status is not None and http_status >= 400:
                warnings.append(f"Server returned HTTP status {http_status}.")

            try:
                page.wait_for_load_state("networkidle", timeout=min(4000, config.timeout_ms))
            except PlaywrightTimeoutError:
                warnings.append("Page did not reach network idle within timeout; captured rendered state.")

            page.wait_for_timeout(config.wait_after_load_ms)
            final_url = page.url

            try:
                dom_metadata = page.evaluate(_extract_dom_metadata_script())
            except Exception as exc:  # pragma: no cover - defensive DOM error handling
                warnings.append(f"DOM metadata extraction incomplete: {exc}")
                dom_metadata = {}

            # Detect CAPTCHA / bot-challenge screens without attempting to bypass them
            challenge_markers = (
                "access denied",
                "attention required",
                "checking your browser",
                "verify you are human",
                "captcha",
                "just a moment",
                "request blocked",
            )
            try:
                page_text_probe = (
                    (dom_metadata.get("title", "") or "") + " " + (page.inner_text("body") or "")[:1200]
                ).lower()
            except Exception:
                page_text_probe = (dom_metadata.get("title", "") or "").lower()

            if http_status is not None and http_status in (401, 403, 429, 503):
                context.close()
                browser.close()
                return ObservationResult(
                    success=False,
                    requested_url=validation.normalized_url,
                    final_url=final_url,
                    requested_hostname=validation.hostname,
                    final_hostname=normalize_hostname(urlsplit(final_url).hostname),
                    redirect_chain=redirect_chain,
                    http_status=http_status,
                    dom_metadata=dom_metadata,
                    error_code="ACCESS_RESTRICTED",
                    error_message=f"Server returned HTTP {http_status}; access restrictions were not bypassed.",
                )

            if any(marker in page_text_probe for marker in challenge_markers):
                context.close()
                browser.close()
                return ObservationResult(
                    success=False,
                    requested_url=validation.normalized_url,
                    final_url=final_url,
                    requested_hostname=validation.hostname,
                    final_hostname=normalize_hostname(urlsplit(final_url).hostname),
                    redirect_chain=redirect_chain,
                    http_status=http_status,
                    dom_metadata=dom_metadata,
                    error_code="ACCESS_CHALLENGE",
                    error_message="Bot-protection or CAPTCHA challenge detected; stopped without bypassing.",
                )

            png_bytes = page.screenshot(full_page=False, type="png")
            np_buf = np.frombuffer(png_bytes, dtype=np.uint8)
            screenshot_bgr = cv2.imdecode(np_buf, cv2.IMREAD_COLOR)

            context.close()
            browser.close()

    except PlaywrightTimeoutError:
        return ObservationResult(
            success=False,
            requested_url=validation.normalized_url,
            requested_hostname=validation.hostname,
            redirect_chain=redirect_chain,
            error_code="TIMEOUT",
            error_message=f"Timed out after {config.timeout_ms} ms while capturing the webpage.",
        )
    except Exception as exc:
        msg = str(exc)
        code = "CAPTURE_FAILED"
        if "ERR_CONNECTION_REFUSED" in msg or "ERR_NAME_NOT_RESOLVED" in msg:
            code = "WEBSITE_UNAVAILABLE"
        elif "ERR_CERT_" in msg or "SSL" in msg.upper():
            code = "TLS_ERROR"
        return ObservationResult(
            success=False,
            requested_url=validation.normalized_url,
            requested_hostname=validation.hostname,
            redirect_chain=redirect_chain,
            error_code=code,
            error_message=f"Failed to capture webpage: {msg.splitlines()[0]}",
        )

    if screenshot_bgr is None or screenshot_bgr.size == 0:
        return ObservationResult(
            success=False,
            requested_url=validation.normalized_url,
            final_url=final_url,
            requested_hostname=validation.hostname,
            final_hostname=normalize_hostname(urlsplit(final_url).hostname),
            redirect_chain=redirect_chain,
            http_status=http_status,
            error_code="EMPTY_SCREENSHOT",
            error_message="Browser returned an empty screenshot.",
        )

    # Resolve publicly observable form action URLs without submitting anything
    resolved_actions: List[str] = []
    for raw_action in dom_metadata.get("form_actions", []):
        if raw_action and isinstance(raw_action, str):
            resolved_actions.append(urljoin(final_url, raw_action.strip()))
        else:
            resolved_actions.append("")

    features = extract_visual_features(screenshot_bgr, dom_metadata=dom_metadata)
    if features.missing_features:
        warnings.append(
            "Some visual components were not detected: " + ", ".join(features.missing_features)
        )

    return ObservationResult(
        success=True,
        requested_url=validation.normalized_url,
        final_url=final_url,
        requested_hostname=validation.hostname,
        final_hostname=normalize_hostname(urlsplit(final_url).hostname),
        redirect_chain=redirect_chain,
        http_status=http_status,
        capture_mode="playwright",
        screenshot_bgr=features.image_bgr,
        dom_metadata=dom_metadata,
        features=features,
        form_action_urls=resolved_actions,
        warnings=warnings,
    )


def observe_from_uploaded_bytes(
    raw_bytes: bytes,
    source_url: str,
    max_bytes: int = 20 * 1024 * 1024,
) -> ObservationResult:
    """Safely decode and extract features from a user-uploaded blank screenshot."""
    parts = urlsplit((source_url or "").strip() or "https://uploaded-screenshot.invalid/")
    hostname = normalize_hostname(parts.hostname)

    if not raw_bytes:
        return ObservationResult(
            success=False,
            requested_url=source_url,
            requested_hostname=hostname,
            capture_mode="uploaded_screenshot",
            error_code="INVALID_IMAGE",
            error_message="Uploaded file is empty.",
        )

    if len(raw_bytes) > max_bytes:
        return ObservationResult(
            success=False,
            requested_url=source_url,
            requested_hostname=hostname,
            capture_mode="uploaded_screenshot",
            error_code="IMAGE_TOO_LARGE",
            error_message=f"Uploaded file exceeds maximum allowed size ({max_bytes // (1024 * 1024)} MB).",
        )

    np_buf = np.frombuffer(raw_bytes, dtype=np.uint8)
    decoded = cv2.imdecode(np_buf, cv2.IMREAD_COLOR)
    if decoded is None or decoded.size == 0:
        return ObservationResult(
            success=False,
            requested_url=source_url,
            requested_hostname=hostname,
            capture_mode="uploaded_screenshot",
            error_code="INVALID_IMAGE",
            error_message="Uploaded file is not a valid readable image (PNG/JPG/WEBP).",
        )

    h, w = decoded.shape[:2]
    if w < 120 or h < 80:
        return ObservationResult(
            success=False,
            requested_url=source_url,
            requested_hostname=hostname,
            capture_mode="uploaded_screenshot",
            error_code="INVALID_IMAGE_DIMENSIONS",
            error_message=f"Image dimensions ({w}x{h}) are too small for visual comparison (minimum 120x80).",
        )

    obs = observe_from_screenshot(decoded, source_url=source_url or "https://uploaded-screenshot.invalid/")
    obs.capture_mode = "uploaded_screenshot"
    return obs


def observe_from_screenshot(
    screenshot_bgr: np.ndarray,
    source_url: str,
    dom_metadata: Optional[Dict[str, Any]] = None,
) -> ObservationResult:
    """Create an ObservationResult directly from an already-captured screenshot array.

    Useful for unit testing, offline reference inspection, and fallback analysis.
    """
    parts = urlsplit(source_url)
    hostname = normalize_hostname(parts.hostname)
    if screenshot_bgr is None or screenshot_bgr.size == 0:
        return ObservationResult(
            success=False,
            requested_url=source_url,
            requested_hostname=hostname,
            capture_mode="static_image",
            error_code="EMPTY_SCREENSHOT",
            error_message="Provided screenshot image is empty or unreadable.",
        )

    features = extract_visual_features(screenshot_bgr, dom_metadata=dom_metadata)
    resolved_actions = [
        urljoin(source_url, a.strip()) if a else ""
        for a in (dom_metadata or {}).get("form_actions", [])
    ]
    return ObservationResult(
        success=True,
        requested_url=source_url,
        final_url=source_url,
        requested_hostname=hostname,
        final_hostname=hostname,
        redirect_chain=[source_url],
        capture_mode="static_image",
        screenshot_bgr=features.image_bgr,
        dom_metadata=dom_metadata or {},
        features=features,
        form_action_urls=resolved_actions,
        warnings=(
            ["Missing visual components: " + ", ".join(features.missing_features)]
            if features.missing_features
            else []
        ),
    )
