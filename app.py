"""BankLens — Visual Impersonation Detection of Bank Login Pages.

Team: Reactor X
Tagline: Detect the Fake. Discover the Real.
"""

from __future__ import annotations

import html
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from engines.config import (
    BANKS_DB_PATH,
    BankLensConfig,
    CaptureConfig,
    DEFAULT_CONFIG,
    has_usable_references,
    load_bank_registry,
    resolve_asset_path,
)
from engines.observation import observe_from_uploaded_bytes
from engines.pipeline import (
    InvestigationResult,
    STAGES,
    run_investigation,
    run_sbi_impersonation_demo,
)

# ---------------------------------------------------------------------------
# Page setup & preserved clean corporate cybersecurity theme
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="BankLens — Engineered by Reactor X",
    layout="wide",
    initial_sidebar_state="expanded",
)

LOGO_SVG = (
    '<svg width="32" height="32" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg" aria-label="BankLens logo">'
    '<rect width="32" height="32" rx="6" fill="#0F2747"/>'
    '<path d="M16 5.5L24.5 9V15.5C24.5 20.6 20.9 24.9 16 26.5C11.1 24.9 7.5 20.6 7.5 15.5V9L16 5.5Z" stroke="#FFFFFF" stroke-width="1.8" stroke-linejoin="round"/>'
    '<circle cx="16" cy="15.2" r="3.4" stroke="#FFFFFF" stroke-width="1.8"/>'
    '<line x1="18.6" y1="17.8" x2="21" y2="20.2" stroke="#FFFFFF" stroke-width="1.8" stroke-linecap="round"/>'
    '</svg>'
)

CORPORATE_CSS = """
<style>
  .block-container {
    padding-top: 1.2rem !important;
    padding-bottom: 1.4rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
    max-width: 1180px !important;
  }
  header[data-testid="stHeader"] {
    height: 2rem;
    background: transparent;
  }
  section[data-testid="stSidebar"] {
    background-color: #F8FAFC;
    border-right: 1px solid #E2E8F0;
    width: 220px !important;
  }
  section[data-testid="stSidebar"] .block-container {
    padding-top: 1.2rem !important;
    padding-left: 1rem !important;
    padding-right: 1rem !important;
  }
  section[data-testid="stSidebar"] div[role="radiogroup"] label {
    padding: 4px 2px !important;
    font-size: 13.5px !important;
    color: #1E293B !important;
  }
  .bl-sim-row {
    margin: 7px 0;
  }
  .bl-sim-head {
    display: flex;
    justify-content: space-between;
    font-size: 12.5px;
    color: #334155;
    margin-bottom: 3px;
  }
  .bl-sim-track {
    width: 100%;
    height: 6px;
    background: #E2E8F0;
    border-radius: 3px;
    overflow: hidden;
  }
  .bl-sim-fill {
    height: 100%;
    background: #0F2747;
    border-radius: 3px;
  }
  .bl-sim-overall .bl-sim-head {
    font-weight: 700;
    color: #0F172A;
    margin-top: 9px;
    padding-top: 7px;
    border-top: 1px solid #E2E8F0;
  }

  html, body, [class*="css"] {
    color: #1E293B;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  }
  h1, h2, h3 {
    color: #0F172A !important;
    font-weight: 700 !important;
    letter-spacing: -0.015em;
  }
  h2 { font-size: 1.4rem !important; margin: 0 0 0.5rem 0 !important; }
  h3 { font-size: 1rem !important; margin: 0.9rem 0 0.45rem 0 !important; }

  .bl-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding-bottom: 11px;
    margin-bottom: 16px;
    border-bottom: 1px solid #E2E8F0;
  }
  .bl-header-left { display: flex; align-items: center; gap: 11px; }
  .bl-wordmark { font-size: 22px; font-weight: 700; color: #0F2747; line-height: 1.1; }
  .bl-tagline { font-size: 12px; color: #64748B; margin-top: 2px; }
  .bl-owner {
    font-size: 11.5px;
    font-weight: 600;
    color: #475569;
    background: #F1F5F9;
    border: 1px solid #E2E8F0;
    border-radius: 4px;
    padding: 4px 10px;
    white-space: nowrap;
  }

  .bl-panel {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 6px;
    padding: 13px 15px;
    margin-bottom: 10px;
  }
  .bl-panel-subtle {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 6px;
    padding: 10px 13px;
    margin-bottom: 8px;
  }
  .bl-metric-label {
    font-size: 10.5px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #64748B;
    margin-bottom: 3px;
  }
  .bl-metric-value { font-size: 18px; font-weight: 700; color: #0F172A; line-height: 1.25; }
  .bl-metric-sub { font-size: 11.5px; color: #64748B; margin-top: 2px; }

  .bl-verdict {
    border-radius: 6px;
    padding: 13px 17px;
    margin-bottom: 12px;
    border: 1px solid;
    border-left-width: 4px;
  }
  .bl-verdict-red { background: #FEF2F2; border-color: #FECACA; border-left-color: #B91C1C; }
  .bl-verdict-green { background: #F0FDF4; border-color: #BBF7D0; border-left-color: #15803D; }
  .bl-verdict-amber { background: #FFFBEB; border-color: #FDE68A; border-left-color: #B45309; }
  .bl-verdict-label { font-size: 10.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; }
  .bl-verdict-title { font-size: 19px; font-weight: 700; color: #0F172A; margin: 2px 0 3px 0; }
  .bl-verdict-body { font-size: 13px; color: #334155; line-height: 1.45; }

  .bl-txt-red { color: #B91C1C; }
  .bl-txt-green { color: #15803D; }
  .bl-txt-amber { color: #B45309; }
  .bl-txt-navy { color: #0F2747; }

  .bl-official-box {
    background: #F0FDF4;
    border: 1px solid #BBF7D0;
    border-left: 4px solid #15803D;
    border-radius: 6px;
    padding: 12px 16px;
    margin: 10px 0 12px 0;
  }

  .bl-tag {
    display: inline-block;
    font-size: 11px;
    font-weight: 600;
    padding: 2px 7px;
    border-radius: 4px;
    border: 1px solid;
    white-space: nowrap;
  }
  .bl-tag-green { background: #F0FDF4; color: #15803D; border-color: #BBF7D0; }
  .bl-tag-amber { background: #FFFBEB; color: #B45309; border-color: #FDE68A; }

  .bl-stage {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-left: 3px solid #CBD5E1;
    border-radius: 5px;
    padding: 7px 12px;
    margin-bottom: 5px;
    font-size: 13px;
  }
  .bl-stage-running { border-left-color: #0F2747; background: #F8FAFC; }
  .bl-stage-done { border-left-color: #15803D; }
  .bl-stage-failed { border-left-color: #B91C1C; background: #FEF2F2; }
  .bl-stage-skipped { border-left-color: #94A3B8; color: #64748B; }

  .stButton > button {
    border-radius: 5px !important;
    font-weight: 600 !important;
    font-size: 13.5px !important;
    border: 1px solid #CBD5E1 !important;
    padding-top: 0.42rem !important;
    padding-bottom: 0.42rem !important;
  }
  .stButton > button[kind="primary"] {
    background-color: #0F2747 !important;
    border-color: #0F2747 !important;
    color: #FFFFFF !important;
  }
  .stButton > button[kind="primary"]:hover {
    background-color: #1E3A5F !important;
    border-color: #1E3A5F !important;
  }
  .stLinkButton > a {
    border-radius: 5px !important;
    font-weight: 600 !important;
    font-size: 13.5px !important;
    background-color: #0F2747 !important;
    color: #FFFFFF !important;
    border: 1px solid #0F2747 !important;
  }
  .stLinkButton > a:hover {
    background-color: #1E3A5F !important;
    color: #FFFFFF !important;
  }
</style>
"""
st.markdown(CORPORATE_CSS, unsafe_allow_html=True)

PAGES = ["Home", "Report", "Banks"]


def _init_state() -> None:
    st.session_state.setdefault("active_page", PAGES[0])
    st.session_state.setdefault("last_result", None)
    st.session_state.setdefault("pending_job", None)
    st.session_state.setdefault("url_input", "")
    st.session_state.setdefault("query_demo_handled", False)


def _esc(val: Any) -> str:
    return html.escape(str(val if val is not None else ""))


def _html(markup: str, target: Any = None) -> None:
    cleaned = "".join(line.strip() for line in markup.splitlines() if line.strip())
    (target or st).markdown(cleaned, unsafe_allow_html=True)


def _go_page(page_name: str) -> None:
    st.session_state["active_page"] = page_name


def _severity_styles(severity: str) -> tuple[str, str]:
    if severity == "red":
        return "bl-verdict-red", "bl-txt-red"
    if severity == "green":
        return "bl-verdict-green", "bl-txt-green"
    return "bl-verdict-amber", "bl-txt-amber"


def _render_header() -> None:
    _html(
        f'<div class="bl-header">'
        f'<div class="bl-header-left">{LOGO_SVG}'
        f'<div><div class="bl-wordmark">BankLens</div>'
        f'<div class="bl-tagline">Detect the Fake. Discover the Real.</div></div></div>'
        f'<div class="bl-owner">Engineered by Reactor X</div>'
        f'</div>'
    )


def _render_stage_list(container: Any, stage_states: List[Dict[str, Any]]) -> None:
    labels = {
        "pending": ("PENDING", "#64748B"),
        "running": ("RUNNING", "#0F2747"),
        "done": ("DONE", "#15803D"),
        "failed": ("FAILED", "#B91C1C"),
        "skipped": ("SKIPPED", "#64748B"),
    }
    rows = []
    for item in stage_states:
        status = item["status"]
        tag, color = labels[status]
        ms_txt = f"{item['ms']:.0f} ms" if item["ms"] > 0 else "-"
        rows.append(
            f'<div class="bl-stage bl-stage-{_esc(status)}">'
            f'<div><strong style="color:#0F172A;">{_esc(item["name"])}</strong>'
            f'<span style="color:#64748B;font-size:12px;margin-left:10px;">{_esc(item["detail"])}</span></div>'
            f'<div style="display:flex;align-items:center;gap:12px;white-space:nowrap;">'
            f'<span style="font-family:monospace;font-size:11px;color:#475569;">{_esc(ms_txt)}</span>'
            f'<span style="font-size:10.5px;font-weight:700;color:{color};min-width:54px;text-align:right;">'
            f'{tag}</span></div></div>'
        )
    _html("".join(rows), target=container)


def _sidebar() -> None:
    with st.sidebar:
        _html(
            '<div style="padding:2px 0 12px 0;border-bottom:1px solid #E2E8F0;margin-bottom:10px;">'
            '<div style="font-size:17px;font-weight:700;color:#0F2747;letter-spacing:-0.01em;line-height:1.15;">BankLens</div>'
            '<div style="font-size:11px;color:#64748B;margin-top:2px;">Reactor X</div></div>'
        )
        idx = PAGES.index(st.session_state["active_page"])
        choice = st.radio("Navigation", PAGES, index=idx, label_visibility="collapsed")
        if choice != st.session_state["active_page"]:
            st.session_state["active_page"] = choice
            st.rerun()


def _queue_url_scan(url: str) -> None:
    st.session_state["pending_job"] = {"mode": "url", "url": url}
    st.session_state["active_page"] = PAGES[1]
    st.rerun()


def _queue_demo() -> None:
    st.session_state["pending_job"] = {"mode": "demo"}
    st.session_state["active_page"] = PAGES[1]
    st.rerun()


def page_home() -> None:
    _render_header()

    c_input, c_scan, c_demo = st.columns([4.2, 1.15, 0.95])
    with c_input:
        url_val = st.text_input(
            "Website URL",
            value=st.session_state["url_input"],
            placeholder="https://sbi.bank.in/",
            label_visibility="collapsed",
        )
        st.session_state["url_input"] = url_val
    with c_scan:
        scan_clicked = st.button("Scan Website", type="primary", width="stretch")
    with c_demo:
        demo_clicked = st.button("Try Demo", width="stretch")

    if scan_clicked:
        cleaned = url_val.strip()
        if not cleaned:
            st.warning("Enter a website URL or click Try Demo.")
        else:
            _queue_url_scan(cleaned)

    if demo_clicked:
        _queue_demo()

    with st.expander("Upload a blank screenshot for analysis"):
        up_url = st.text_input(
            "Observed URL (optional metadata only — never fetched)",
            placeholder="https://suspected-site.example/",
            key="upload_source_url",
        )
        up_file = st.file_uploader(
            "Screenshot image (PNG, JPG, WEBP)",
            type=["png", "jpg", "jpeg", "webp"],
            key="upload_screenshot_file",
        )
        if st.button("Analyze Screenshot", key="btn_analyze_upload"):
            if up_file is None:
                st.warning("Select an image file first.")
            else:
                st.session_state["pending_job"] = {
                    "mode": "upload",
                    "raw_bytes": up_file.getvalue(),
                    "source_url": up_url.strip() or "https://uploaded-screenshot.example/",
                }
                st.session_state["active_page"] = PAGES[1]
                st.rerun()

    st.markdown("### Supported Banks")
    real_banks = load_bank_registry(BANKS_DB_PATH, environment="verified_registry")
    cols = st.columns(len(real_banks)) if real_banks else [st.container()]
    for col, bank in zip(cols, real_banks):
        ready = has_usable_references(bank)
        badge = (
            '<span class="bl-tag bl-tag-green">Reference Ready</span>'
            if ready
            else '<span class="bl-tag bl-tag-amber">Reference Pending</span>'
        )
        portal = bank.get("official_login_url") or "Not configured"
        with col:
            _html(
                f'<div class="bl-panel-subtle" style="height:100%;">'
                f'<div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:6px;">'
                f'<strong style="font-size:13.5px;color:#0F172A;">{_esc(bank["bank_name"])}</strong>'
                f'{badge}</div>'
                f'<div style="font-size:11.5px;color:#475569;line-height:1.5;">'
                f'Official: <code>{_esc(bank["official_website_url"])}</code><br>'
                f'Portal: <code>{_esc(portal)}</code></div></div>'
            )


def _execute_pending_job(pending: Dict[str, Any]) -> InvestigationResult:
    stage_states = [
        {"name": name, "status": "pending", "detail": "Waiting", "ms": 0.0}
        for name in STAGES
    ]
    progress_bar = st.progress(0.0, text="Running inspection...")
    stage_box = st.empty()
    _render_stage_list(stage_box, stage_states)

    def _on_stage(idx: int, status: str, detail: str, elapsed_ms: float) -> None:
        stage_states[idx]["status"] = status
        stage_states[idx]["detail"] = detail
        stage_states[idx]["ms"] = elapsed_ms
        done = sum(1 for s in stage_states if s["status"] in {"done", "failed", "skipped"})
        progress_bar.progress(done / len(STAGES), text=STAGES[idx])
        _render_stage_list(stage_box, stage_states)

    mode = pending["mode"]
    if mode == "demo":
        result = run_sbi_impersonation_demo(config=DEFAULT_CONFIG, progress_callback=_on_stage)
    elif mode == "upload":
        obs = observe_from_uploaded_bytes(pending["raw_bytes"], pending["source_url"])
        result = run_investigation(
            url=pending["source_url"],
            config=DEFAULT_CONFIG,
            environment_filter="verified_registry",
            is_demo_mode=False,
            pre_captured_observation=obs,
            progress_callback=_on_stage,
        )
    else:
        # Allow live public websites while keeping SSRF/private/metadata IP blocking strict
        live_cfg = BankLensConfig(
            weights=DEFAULT_CONFIG.weights,
            thresholds=DEFAULT_CONFIG.thresholds,
            capture=CaptureConfig(
                timeout_ms=DEFAULT_CONFIG.capture.timeout_ms,
                wait_after_load_ms=DEFAULT_CONFIG.capture.wait_after_load_ms,
                allow_external_hosts=True,
                allow_local_demo_server=True,
            ),
            registry_path=BANKS_DB_PATH,
        )
        result = run_investigation(
            url=pending["url"],
            config=live_cfg,
            environment_filter="verified_registry",
            is_demo_mode=False,
            progress_callback=_on_stage,
        )

    progress_bar.empty()
    stage_box.empty()
    return result


def _render_similarity_bars(ev: Any) -> None:
    """Render compact horizontal similarity bars directly under the Side-by-Side comparison."""
    comp_map = {c["key"]: c["score"] for c in (ev.component_scores or [])}
    rows = [
        ("Logo Similarity", comp_map.get("logo"), False),
        ("Colour Similarity", comp_map.get("colour"), False),
        ("Layout Similarity", comp_map.get("layout"), False),
        ("Structural Similarity", comp_map.get("structural"), False),
        ("Overall Visual Similarity", ev.overall_similarity_score, True),
    ]
    parts = ['<div class="bl-panel-subtle" style="margin-top:8px;padding:10px 14px;">']
    for label, score, is_overall in rows:
        if score is None:
            pct_text = "N/A"
            bar_w = 0.0
        else:
            val = max(0.0, min(100.0, score * 100.0))
            pct_text = f"{val:.1f}%"
            bar_w = val
        cls = "bl-sim-row bl-sim-overall" if is_overall else "bl-sim-row"
        parts.append(
            f'<div class="{cls}">'
            f'<div class="bl-sim-head"><span>{_esc(label)}</span>'
            f'<span style="font-family:monospace;">{_esc(pct_text)}</span></div>'
            f'<div class="bl-sim-track"><div class="bl-sim-fill" style="width:{bar_w:.1f}%;"></div></div>'
            f'</div>'
        )
    parts.append("</div>")
    _html("".join(parts))


def page_report() -> None:
    _render_header()

    pending = st.session_state.get("pending_job")
    if pending is not None:
        st.session_state["pending_job"] = None
        st.session_state["last_result"] = _execute_pending_job(pending)

    result: Optional[InvestigationResult] = st.session_state.get("last_result")
    if result is None:
        st.info("No investigation yet. Enter a URL or click Try Demo on Home.")
        st.button("Go to Home", on_click=_go_page, args=(PAGES[0],))
        return

    ev = result.evidence
    ct = result.contradiction
    rec = result.recovery
    box_cls, txt_cls = _severity_styles(ct.severity)

    st.markdown("## Investigation Report")
    _html(
        f'<div class="bl-verdict {box_cls}">'
        f'<div class="bl-verdict-label {txt_cls}">Detection Result</div>'
        f'<div class="bl-verdict-title">{_esc(ct.classification)}</div>'
        f'<div class="bl-verdict-body">{_esc(ev.conclusion)}</div></div>'
    )

    k1, k2, k3, k4 = st.columns(4)
    sim_txt = f"{ev.overall_similarity_score * 100:.1f}%" if ev.overall_similarity_score is not None else "Unavailable"
    dom_cls = (
        "bl-txt-green" if ct.domain_recognized is True
        else ("bl-txt-red" if ct.domain_status == "Domain mismatch" else "bl-txt-amber")
    )
    page_type_sub = (
        ct.page_type
        if ct.page_type not in ("Unknown", "")
        else ("Controlled test image" if result.is_demo_mode else "Page type undetermined")
    )
    with k1:
        _html(
            f'<div class="bl-panel"><div class="bl-metric-label">Identified Bank</div>'
            f'<div class="bl-metric-value" style="font-size:16.5px;">{_esc(ev.identified_bank_name)}</div>'
            f'<div class="bl-metric-sub">{_esc(page_type_sub)}</div></div>'
        )
    with k2:
        _html(
            f'<div class="bl-panel"><div class="bl-metric-label">Visual Similarity</div>'
            f'<div class="bl-metric-value bl-txt-navy">{_esc(sim_txt)}</div>'
            f'<div class="bl-metric-sub">{_esc(ct.visual_status)}</div></div>'
        )
    with k3:
        _html(
            f'<div class="bl-panel"><div class="bl-metric-label">Domain Verification</div>'
            f'<div class="bl-metric-value {dom_cls}" style="font-size:16px;">{_esc(ct.domain_status)}</div>'
            f'<div class="bl-metric-sub" style="font-family:monospace;font-size:11px;">{_esc(ct.final_hostname or "N/A")}</div></div>'
        )
    with k4:
        _html(
            f'<div class="bl-panel"><div class="bl-metric-label">Analysis Mode</div>'
            f'<div class="bl-metric-value" style="font-size:16px;">{"Controlled Demo" if result.is_demo_mode else "Live Check"}</div>'
            f'<div class="bl-metric-sub">{result.total_duration_ms:.0f} ms</div></div>'
        )

    # Inline Official Website link when impersonation is suspected & bank reliably identified
    if rec.recovery_recommended and rec.official_website_url:
        _html(
            f'<div class="bl-official-box">'
            f'<div class="bl-verdict-label bl-txt-green">Verified Official Website</div>'
            f'<div style="font-size:16px;font-weight:700;color:#0F172A;margin-top:2px;">{_esc(rec.bank_name)}</div>'
            f'<div style="font-size:13px;color:#334155;margin-top:2px;font-family:monospace;">'
            f'{_esc(rec.official_website_url)}</div></div>'
        )
        st.link_button(
            "Visit Official Website",
            url=rec.official_website_url,
            type="primary",
        )

    # Side-by-side comparison & optional visual overlays
    if ev.side_by_side_png or ev.diff_heatmap_png or ev.orb_matches_png:
        st.markdown("### Visual Comparison")
        t1, t2, t3 = st.tabs(["Side-by-Side", "Difference Heatmap", "ORB Matches"])
        with t1:
            if ev.side_by_side_png:
                st.image(ev.side_by_side_png, width="stretch")
                _render_similarity_bars(ev)
        with t2:
            if ev.diff_heatmap_png:
                st.image(ev.diff_heatmap_png, width="stretch")
        with t3:
            if ev.orb_matches_png:
                st.image(ev.orb_matches_png, width="stretch")

    # Brief visual evidence explanation
    st.markdown("### Evidence Summary")
    bullets = list(ev.supporting_evidence[:5])
    if ev.missing_or_inconclusive:
        bullets.extend(ev.missing_or_inconclusive[:3])
    for line in bullets:
        st.markdown(f"- {line}")

    st.button("Scan Another Website", on_click=_go_page, args=(PAGES[0],))


def page_banks() -> None:
    _render_header()
    st.markdown("## Supported Banks")
    real_banks = load_bank_registry(BANKS_DB_PATH, environment="verified_registry")
    for bank in real_banks:
        ready = has_usable_references(bank)
        with st.expander(
            f"{bank['bank_name']} — {'Reference Ready' if ready else 'Reference Pending'}",
            expanded=True,
        ):
            c1, c2 = st.columns([1.2, 1.3])
            with c1:
                st.markdown(f"**Official Website:** [{bank['official_website_url']}]({bank['official_website_url']})")
                if bank.get("official_login_url"):
                    st.markdown(f"**Login Portal:** `{bank['official_login_url']}`")
                st.markdown(
                    "**Verified Domains:** " + ", ".join(f"`{d}`" for d in bank["verified_domains"])
                )
                st.markdown(f"**Last Verified:** `{bank['last_verified_date']}`")
            with c2:
                logo_p = resolve_asset_path(bank.get("reference_logo"))
                if logo_p and logo_p.is_file():
                    st.image(str(logo_p), width=180)
                shots = [
                    resolve_asset_path(rel)
                    for rel in bank.get("reference_screenshots", [])
                ]
                shots = [p for p in shots if p and p.is_file()]
                if shots:
                    st.image([str(p) for p in shots], caption=[p.name for p in shots], width=280)
                else:
                    st.caption("Reference screenshots pending authorized capture.")


def main() -> None:
    _init_state()
    _sidebar()

    # Direct link: http://127.0.0.1:8501/?demo=sbi-impersonation
    if st.query_params.get("demo", "") == "sbi-impersonation" and not st.session_state.get("query_demo_handled"):
        st.session_state["query_demo_handled"] = True
        st.session_state["pending_job"] = {"mode": "demo"}
        st.session_state["active_page"] = PAGES[1]
        st.rerun()

    active = st.session_state["active_page"]
    if active == PAGES[0]:
        page_home()
    elif active == PAGES[1]:
        page_report()
    elif active == PAGES[2]:
        page_banks()


if __name__ == "__main__":
    main()
