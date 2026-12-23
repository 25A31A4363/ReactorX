"""Engine 05 — Verified Destination Recovery Engine.

Strictly retrieves independently verified official banking URLs ONLY from the trusted
JSON registry (`data/banks.json`). Never extracts destinations from investigated pages,
suspicious HTML, redirects, AI generation, or hostname construction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from urllib.parse import urlsplit

from engines.config import BASE_DIR, resolve_asset_path
from engines.contradiction import CLASSIFICATION_IMPERSONATION, ContradictionResult
from engines.recognition import RecognitionResult


@dataclass
class RecoveryRecommendation:
    """Verified safe-alternative destination output of Engine 05."""

    recovery_recommended: bool
    reason: str
    bank_id: Optional[str] = None
    bank_name: Optional[str] = None
    official_logo_path: Optional[str] = None
    official_website_url: Optional[str] = None
    official_login_url: Optional[str] = None
    verified_domains: List[str] = field(default_factory=list)
    verification_source: str = ""
    last_verified_date: str = ""
    warning_message: str = ""
    environment: str = ""
    is_demo_entity: bool = False


def _is_valid_registry_url(url: Optional[str]) -> bool:
    if not url or not isinstance(url, str):
        return False
    parts = urlsplit(url.strip())
    return parts.scheme in {"https", "http"} and bool(parts.hostname)


def recover_verified_destination(
    recognition: RecognitionResult,
    contradiction: ContradictionResult,
    trusted_banks: Sequence[Dict[str, Any]],
    base_dir: Path = BASE_DIR,
) -> RecoveryRecommendation:
    """Retrieve a verified official banking destination strictly from the trusted registry.

    Guarantees:
    - Never recommends a destination when classification is NOT suspected impersonation.
    - Never recommends a destination when bank identity is uncertain/low-confidence.
    - Only returns `official_login_url` when `login_url_independently_verified` is True.
    - Never uses URLs from the investigated webpage.
    """
    if contradiction.classification != CLASSIFICATION_IMPERSONATION:
        return RecoveryRecommendation(
            recovery_recommended=False,
            reason=(
                f"Destination recovery is triggered only for suspected visual impersonation "
                f"(current classification: '{contradiction.classification}')."
            ),
        )

    best = recognition.best_match
    if best is None or not recognition.identity_confident:
        return RecoveryRecommendation(
            recovery_recommended=False,
            reason=(
                "The impersonated bank identity could not be established with sufficient confidence. "
                "BankLens refuses to recommend an unverified destination automatically."
            ),
            warning_message=(
                f"The website '{contradiction.final_hostname}' could not be verified as an official "
                "banking portal. Do not enter credentials; navigate directly using a trusted bookmark."
            ),
        )

    # Re-lookup strictly from trusted_banks registry by bank_id (zero trust in any other source)
    registry_index = {str(b.get("bank_id")): b for b in trusted_banks}
    entry = registry_index.get(best.bank_id)
    if entry is None:
        return RecoveryRecommendation(
            recovery_recommended=False,
            reason=f"Bank ID '{best.bank_id}' was not found in the trusted reference registry.",
        )

    official_url = entry.get("official_website_url")
    if not _is_valid_registry_url(official_url):
        return RecoveryRecommendation(
            recovery_recommended=False,
            reason=f"Trusted registry entry for '{entry.get('bank_name')}' lacks a valid official URL.",
        )

    # Only return login URL if explicitly marked independently verified in the trusted JSON
    login_url: Optional[str] = None
    if entry.get("login_url_independently_verified") is True:
        candidate_login = entry.get("official_login_url")
        if _is_valid_registry_url(candidate_login):
            login_url = str(candidate_login).strip()

    logo_resolved = resolve_asset_path(entry.get("reference_logo"), base_dir=base_dir)
    logo_path_str = str(logo_resolved) if logo_resolved and logo_resolved.is_file() else None

    is_demo = entry.get("environment") == "demo_sandbox"
    bank_name = str(entry.get("bank_name", best.bank_name))

    warning_msg = (
        f"Warning: '{contradiction.final_hostname}' visually resembles {bank_name} "
        "but its identity could NOT be verified against the trusted banking registry. "
        "Do NOT enter usernames, passwords, PINs, or OTPs on the investigated site."
    )
    if is_demo:
        warning_msg += " (This recovery card uses a fictional offline demo bank entity.)"

    return RecoveryRecommendation(
        recovery_recommended=True,
        reason=(
            f"Suspected impersonation of {bank_name} identified with sufficient visual confidence. "
            "Verified official destination retrieved strictly from the trusted BankLens registry."
        ),
        bank_id=str(entry["bank_id"]),
        bank_name=bank_name,
        official_logo_path=logo_path_str,
        official_website_url=str(official_url).strip(),
        official_login_url=login_url,
        verified_domains=list(entry.get("verified_domains", [])),
        verification_source=str(entry.get("verification_source", "")),
        last_verified_date=str(entry.get("last_verified_date", "")),
        warning_message=warning_msg,
        environment=str(entry.get("environment", "")),
        is_demo_entity=is_demo,
    )
