"""Engine 03 — Identity Contradiction Engine.

Strictly separates:
1. Domain verification (exact/label-boundary hostname match against verified registry)
2. Page type estimation (institutional homepage vs. internet banking portal)
3. Visual verification (computed CV result or explicit unavailable state)

Classifications:
- Official domain recognized: hostname matches an independently verified banking domain.
- Suspected visual impersonation: strong visual resemblance combined with domain mismatch.
- Possible partial impersonation: some matching visual evidence, insufficient confidence.
- Inconclusive: insufficient evidence to identify a bank.
- Unable to capture: website could not be rendered and hostname is not verified.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence
from urllib.parse import urlsplit

from engines.observation import (
    ObservationResult,
    is_hostname_in_domains,
    normalize_hostname,
)
from engines.recognition import RecognitionResult


CLASSIFICATION_OFFICIAL = "Official domain recognized"
CLASSIFICATION_IMPERSONATION = "Suspected visual impersonation"
CLASSIFICATION_PARTIAL = "Possible partial impersonation"
CLASSIFICATION_UNSUPPORTED_BANK = "Unsupported Bank"
CLASSIFICATION_UNRECOGNIZED = "Unrecognized Website"
CLASSIFICATION_INCONCLUSIVE = "Inconclusive"
CLASSIFICATION_UNABLE_TO_CAPTURE = "Unable to Investigate"

# Independently verified major banking domains outside the 3 supported banks (SBI, HDFC, ICICI).
# Matched strictly by exact/label-boundary hostname — NEVER by substring or URL keywords.
KNOWN_UNSUPPORTED_BANK_DOMAINS: Dict[str, str] = {
    "axis.bank.in": "Axis Bank",
    "axisbank.com": "Axis Bank",
    "kotak.bank.in": "Kotak Mahindra Bank",
    "kotak.com": "Kotak Mahindra Bank",
    "pnb.bank.in": "Punjab National Bank",
    "pnbindia.in": "Punjab National Bank",
    "bankofbaroda.bank.in": "Bank of Baroda",
    "bankofbaroda.in": "Bank of Baroda",
    "canarabank.bank.in": "Canara Bank",
    "canarabank.com": "Canara Bank",
    "unionbankofindia.bank.in": "Union Bank of India",
    "unionbankofindia.co.in": "Union Bank of India",
    "idfcfirst.bank.in": "IDFC FIRST Bank",
    "idfcfirstbank.com": "IDFC FIRST Bank",
    "indusind.bank.in": "IndusInd Bank",
    "indusind.com": "IndusInd Bank",
    "yes.bank.in": "YES Bank",
    "yesbank.in": "YES Bank",
    "federal.bank.in": "Federal Bank",
    "federalbank.co.in": "Federal Bank",
    "bankofindia.bank.in": "Bank of India",
    "bankofindia.co.in": "Bank of India",
    "indianbank.bank.in": "Indian Bank",
    "indianbank.in": "Indian Bank",
}


def _find_unsupported_bank(hostname: str) -> Optional[str]:
    norm = normalize_hostname(hostname)
    if not norm:
        return None
    for domain, bank_label in KNOWN_UNSUPPORTED_BANK_DOMAINS.items():
        if norm == domain or norm.endswith("." + domain):
            return bank_label
    return None


@dataclass
class ContradictionResult:
    """Output of Engine 03."""

    classification: str
    severity: str  # "red" | "amber" | "green"
    domain_status: str  # "Recognized official domain" | "Unrecognized domain" | "Domain mismatch"
    domain_recognized: Optional[bool]
    page_type: str  # "Institutional homepage" | "Internet banking portal" | "Subpage / other" | "Unknown"
    visual_status: str  # clear description of actual CV outcome or unavailable reason
    recognized_bank_from_domain: Optional[str]
    recognized_bank_id_from_domain: Optional[str]
    requested_hostname: str
    final_hostname: str
    verified_domains_checked: List[str]
    redirect_contradictions: List[str] = field(default_factory=list)
    form_action_contradictions: List[str] = field(default_factory=list)
    uses_https: bool = False
    is_safe_guarantee: bool = False  # Always False
    findings: List[str] = field(default_factory=list)
    missing_or_inconclusive: List[str] = field(default_factory=list)
    safety_note: str = (
        "Recognizing an official domain does NOT guarantee complete website safety. "
        "Always confirm HTTPS certificate validity, exact URL spelling, and page integrity."
    )


def evaluate_domain_match(hostname: str, verified_domains: Sequence[str]) -> bool:
    """Strict label-boundary hostname validation (never substring matching)."""
    return is_hostname_in_domains(hostname, verified_domains)


def _extract_host(url: str) -> str:
    try:
        return normalize_hostname(urlsplit(url).hostname)
    except ValueError:
        return ""


def _find_owner_bank(hostname: str, bank_entries: Sequence[Dict]) -> Optional[Dict]:
    if not hostname:
        return None
    for bank in bank_entries:
        if evaluate_domain_match(hostname, bank.get("verified_domains", [])):
            return bank
    return None


def infer_page_type(
    url: str,
    hostname: str,
    owner_bank: Optional[Dict],
    dom_metadata: Optional[Dict] = None,
) -> str:
    """Classify observed page type without mislabeling an official homepage as a login page."""
    try:
        path = (urlsplit(url).path or "/").rstrip("/").lower()
    except ValueError:
        path = ""

    dom = dom_metadata or {}
    pw_count = int(dom.get("password_field_count", 0) or 0)

    if owner_bank is not None:
        official_host = _extract_host(owner_bank.get("official_website_url", ""))
        login_host = _extract_host(owner_bank.get("official_login_url", "") or "")
        # Exact internet banking portal check
        if login_host and hostname == login_host:
            return "Internet banking portal"
        if any(tok in hostname for tok in ("onlinesbi", "netbanking", "retailnetbanking", "now.")):
            return "Internet banking portal"
        if official_host and (hostname == official_host or hostname == f"www.{official_host}" or f"www.{hostname}" == official_host):
            if path in ("", "/", "/web/personal-banking", "/personal"):
                return "Institutional homepage"
        if pw_count > 0 or any(tok in path for tok in ("login", "signin", "sign-in", "netbanking")):
            return "Internet banking portal"
        if path in ("", "/"):
            return "Institutional homepage"
        return "Subpage / other"

    if pw_count > 0 or any(tok in path for tok in ("login", "signin", "sign-in", "netbanking")):
        return "Possible login page"
    return "Unknown"


def _describe_visual_status(observation: ObservationResult, recognition: RecognitionResult) -> str:
    if not observation.success:
        return f"Unavailable ({observation.error_code or 'capture failed'})"
    if not recognition.rankings:
        return "Insufficient reference data"
    if not recognition.sufficient_evidence or recognition.best_match is None or recognition.best_match.overall_score is None:
        return "Insufficient evidence"
    score_pct = recognition.best_match.overall_score * 100
    level = recognition.similarity_level
    if level == "high":
        return f"High visual match ({score_pct:.1f}%)"
    if level == "partial":
        return f"Partial visual match ({score_pct:.1f}%)"
    return f"Low visual match ({score_pct:.1f}%)"


def detect_contradiction(
    observation: ObservationResult,
    recognition: RecognitionResult,
    all_bank_entries: Optional[Sequence[Dict]] = None,
    override_hostname: Optional[str] = None,
) -> ContradictionResult:
    """Apply Engine 03 domain-first & visual-contradiction decision logic."""
    req_host = normalize_hostname(override_hostname or observation.requested_hostname)
    final_host = normalize_hostname(override_hostname or observation.final_hostname or req_host)
    uses_https = (
        observation.final_url.lower().startswith("https://")
        if observation.final_url
        else observation.requested_url.lower().startswith("https://")
    )

    banks = list(all_bank_entries or [])
    owner_bank = _find_owner_bank(final_host, banks)
    best = recognition.best_match
    visual_status = _describe_visual_status(observation, recognition)
    page_type = infer_page_type(
        url=observation.final_url or observation.requested_url,
        hostname=final_host,
        owner_bank=owner_bank,
        dom_metadata=observation.dom_metadata,
    )

    findings: List[str] = []
    missing: List[str] = []
    redirect_contradictions: List[str] = []
    form_contradictions: List[str] = []

    if override_hostname:
        findings.append(
            f"Controlled demo metadata active: evaluated hostname '{final_host}' "
            "(inert local fixture, not a live external website)."
        )

    # 1. Independently verify domain even when visual capture fails or references are absent
    if owner_bank is not None:
        owner_id = str(owner_bank.get("bank_id"))
        owner_name = str(owner_bank.get("bank_name"))
        verified_domains = list(owner_bank.get("verified_domains", []))

        # Check redirect chain & observable form actions for tampering
        if not override_hostname and len(observation.redirect_chain) > 1:
            for hop_url in observation.redirect_chain:
                hop_host = _extract_host(hop_url)
                if hop_host and not evaluate_domain_match(hop_host, verified_domains):
                    redirect_contradictions.append(
                        f"Redirect chain passed through unrecognized host '{hop_host}'."
                    )

        for action_url in observation.form_action_urls:
            if not action_url:
                continue
            action_host = _extract_host(action_url)
            if not action_host:
                continue
            if override_hostname and action_host in {"127.0.0.1", "localhost", "::1"}:
                continue
            if not evaluate_domain_match(action_host, verified_domains):
                form_contradictions.append(
                    f"Login form action targets unrecognized host '{action_host}' ({action_url})."
                )

        if redirect_contradictions or form_contradictions:
            findings.append(
                f"Hostname '{final_host}' matches {owner_name}, but a redirect or form action "
                "targets an unrecognized domain."
            )
            findings.extend(redirect_contradictions)
            findings.extend(form_contradictions)
            return ContradictionResult(
                classification=CLASSIFICATION_IMPERSONATION,
                severity="red",
                domain_status="Domain mismatch",
                domain_recognized=False,
                page_type=page_type,
                visual_status=visual_status,
                recognized_bank_from_domain=owner_name,
                recognized_bank_id_from_domain=owner_id,
                requested_hostname=req_host,
                final_hostname=final_host,
                verified_domains_checked=verified_domains,
                redirect_contradictions=redirect_contradictions,
                form_action_contradictions=form_contradictions,
                uses_https=uses_https,
                is_safe_guarantee=False,
                findings=findings,
                missing_or_inconclusive=missing,
            )

        # Genuine verified official domain!
        findings.append(
            f"Hostname '{final_host}' matches independently verified official domain(s) of "
            f"{owner_name}: {', '.join(verified_domains)}."
        )
        findings.append(f"Estimated page type: {page_type}.")
        if not observation.success:
            missing.append(
                f"Visual verification unavailable ({observation.error_code}): {observation.error_message}"
            )
        elif not recognition.rankings:
            missing.append(
                "Visual verification unavailable because no authorized reference screenshot was loaded."
            )
        elif recognition.similarity_level in {"low", "partial"} and best and best.overall_score is not None:
            findings.append(
                f"Visual similarity to stored reference is {best.overall_score * 100:.1f}%. "
                "Lower similarity on a verified official domain may reflect a layout update or "
                "comparing an institutional homepage against a login-page reference."
            )
        if not uses_https:
            findings.append("Warning: Requested URL does not use HTTPS transport.")

        return ContradictionResult(
            classification=CLASSIFICATION_OFFICIAL,
            severity="green",
            domain_status="Recognized official domain",
            domain_recognized=True,
            page_type=page_type,
            visual_status=visual_status,
            recognized_bank_from_domain=owner_name,
            recognized_bank_id_from_domain=owner_id,
            requested_hostname=req_host,
            final_hostname=final_host,
            verified_domains_checked=verified_domains,
            uses_https=uses_https,
            is_safe_guarantee=False,
            findings=findings,
            missing_or_inconclusive=missing,
        )

    # 1b. Independently verified bank domain OUTSIDE the 3 supported banks -> Unsupported Bank
    unsupported_name = _find_unsupported_bank(final_host)
    if unsupported_name is not None:
        findings.append(
            f"Hostname '{final_host}' belongs to {unsupported_name}, which is currently outside "
            "the BankLens reference database (SBI, HDFC Bank, ICICI Bank)."
        )
        return ContradictionResult(
            classification=CLASSIFICATION_UNSUPPORTED_BANK,
            severity="amber",
            domain_status="Unsupported bank domain",
            domain_recognized=False,
            page_type="Banking website (unsupported)",
            visual_status="Not compared (outside supported bank references)",
            recognized_bank_from_domain=unsupported_name,
            recognized_bank_id_from_domain=None,
            requested_hostname=req_host,
            final_hostname=final_host,
            verified_domains_checked=[],
            uses_https=uses_https,
            is_safe_guarantee=False,
            findings=findings,
            missing_or_inconclusive=[
                "This bank is currently outside the BankLens reference database."
            ],
        )

    # 2. Unrecognized hostname & capture failed -> Unable to Investigate
    if not observation.success:
        findings.append(
            f"Website could not be captured ({observation.error_code}): {observation.error_message}"
        )
        if final_host:
            findings.append(f"Hostname '{final_host}' is not in the trusted banking registry.")
        missing.extend(["Rendered screenshot", "Visual similarity comparison"])
        return ContradictionResult(
            classification=CLASSIFICATION_UNABLE_TO_CAPTURE,
            severity="amber",
            domain_status="Unrecognized domain" if final_host else "Unavailable",
            domain_recognized=False if final_host else None,
            page_type="Unknown",
            visual_status=visual_status,
            recognized_bank_from_domain=None,
            recognized_bank_id_from_domain=None,
            requested_hostname=req_host,
            final_hostname=final_host,
            verified_domains_checked=[],
            uses_https=uses_https,
            is_safe_guarantee=False,
            findings=findings,
            missing_or_inconclusive=missing,
        )

    # 3. Unrecognized hostname + visual capture succeeded -> evaluate visual match
    verified_domains_checked: List[str] = (
        list(best.bank_entry.get("verified_domains", [])) if best is not None else []
    )
    matched_name = best.bank_name if best is not None else "a trusted bank"

    if not recognition.sufficient_evidence or best is None or best.overall_score is None:
        missing.extend(recognition.notes or ["Insufficient visual evidence to compare references."])
        findings.append(
            f"Hostname '{final_host}' is not recognized, and visual evidence is insufficient to identify a bank."
        )
        return ContradictionResult(
            classification=CLASSIFICATION_INCONCLUSIVE,
            severity="amber",
            domain_status="Unrecognized domain",
            domain_recognized=False,
            page_type=page_type,
            visual_status=visual_status,
            recognized_bank_from_domain=None,
            recognized_bank_id_from_domain=None,
            requested_hostname=req_host,
            final_hostname=final_host,
            verified_domains_checked=[],
            uses_https=uses_https,
            is_safe_guarantee=False,
            findings=findings,
            missing_or_inconclusive=missing,
        )

    score_pct = best.overall_score * 100
    sim_level = recognition.similarity_level

    if sim_level == "high" and recognition.identity_confident:
        findings.append(
            f"Strong visual resemblance to {matched_name} ({score_pct:.1f}%), BUT hostname "
            f"'{final_host}' does NOT match verified domains ({', '.join(verified_domains_checked)})."
        )
        return ContradictionResult(
            classification=CLASSIFICATION_IMPERSONATION,
            severity="red",
            domain_status="Domain mismatch",
            domain_recognized=False,
            page_type=page_type,
            visual_status=visual_status,
            recognized_bank_from_domain=None,
            recognized_bank_id_from_domain=None,
            requested_hostname=req_host,
            final_hostname=final_host,
            verified_domains_checked=verified_domains_checked,
            uses_https=uses_https,
            is_safe_guarantee=False,
            findings=findings,
            missing_or_inconclusive=missing,
        )

    if sim_level == "partial" and recognition.identity_confident:
        # Partial overall similarity backed by strong logo match -> suspected visual impersonation
        findings.append(
            f"Partial visual match ({score_pct:.1f}%) with strong logo alignment to {matched_name} "
            f"on unrecognized hostname '{final_host}'."
        )
        return ContradictionResult(
            classification=CLASSIFICATION_IMPERSONATION,
            severity="red",
            domain_status="Domain mismatch",
            domain_recognized=False,
            page_type=page_type,
            visual_status=visual_status,
            recognized_bank_from_domain=None,
            recognized_bank_id_from_domain=None,
            requested_hostname=req_host,
            final_hostname=final_host,
            verified_domains_checked=verified_domains_checked,
            uses_https=uses_https,
            is_safe_guarantee=False,
            findings=findings,
            missing_or_inconclusive=missing,
        )

    if sim_level == "partial":
        findings.append(
            f"Some visual similarity ({score_pct:.1f}%) observed on unrecognized hostname '{final_host}', "
            "but confidence is insufficient to confirm impersonation of a specific bank."
        )
        missing.extend(recognition.notes)
        return ContradictionResult(
            classification=CLASSIFICATION_PARTIAL,
            severity="amber",
            domain_status="Unrecognized domain",
            domain_recognized=False,
            page_type=page_type,
            visual_status=visual_status,
            recognized_bank_from_domain=None,
            recognized_bank_id_from_domain=None,
            requested_hostname=req_host,
            final_hostname=final_host,
            verified_domains_checked=verified_domains_checked,
            uses_https=uses_https,
            is_safe_guarantee=False,
            findings=findings,
            missing_or_inconclusive=missing,
        )

    findings.append(
        "No significant visual resemblance to the supported banking references was detected."
    )
    findings.append(
        f"Hostname '{final_host}' is not in the BankLens banking registry. "
        "Absence from the registry does not indicate fraud."
    )
    return ContradictionResult(
        classification=CLASSIFICATION_UNRECOGNIZED,
        severity="amber",
        domain_status="Not a registered bank domain",
        domain_recognized=False,
        page_type="Non-banking or unrecognized website",
        visual_status="Insufficient",
        recognized_bank_from_domain=None,
        recognized_bank_id_from_domain=None,
        requested_hostname=req_host,
        final_hostname=final_host,
        verified_domains_checked=[],
        uses_https=uses_https,
        is_safe_guarantee=False,
        findings=findings,
        missing_or_inconclusive=missing,
    )
