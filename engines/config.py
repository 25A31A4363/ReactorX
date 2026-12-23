"""Central configuration and trusted bank reference registry loader for BankLens."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
BANKS_DB_PATH = DATA_DIR / "banks.json"
REFERENCES_DIR = BASE_DIR / "references"
DEMO_DIR = BASE_DIR / "demo"


@dataclass(frozen=True)
class ScoringWeights:
    """Configurable visual similarity weights.

    Initial experimental weights specified for BankLens:
    - Logo similarity: 40%
    - Login layout similarity: 25%
    - Structural similarity (SSIM): 20%
    - Colour similarity: 15%
    """

    logo: float = 0.40
    layout: float = 0.25
    structural: float = 0.20
    colour: float = 0.15

    def as_dict(self) -> Dict[str, float]:
        return {
            "logo": self.logo,
            "layout": self.layout,
            "structural": self.structural,
            "colour": self.colour,
        }

    def normalized(self) -> Dict[str, float]:
        total = self.logo + self.layout + self.structural + self.colour
        if total <= 0:
            raise ValueError("Scoring weights must sum to a positive value.")
        return {k: v / total for k, v in self.as_dict().items()}


@dataclass(frozen=True)
class DetectionThresholds:
    """Configurable thresholds separating high/low similarity and evidence sufficiency."""

    high_similarity: float = 0.65
    partial_similarity: float = 0.50
    min_bank_margin: float = 0.08
    min_component_coverage: float = 0.50
    min_orb_good_matches: int = 8
    good_match_orb_target: int = 45
    high_logo_similarity: float = 0.55


@dataclass(frozen=True)
class CaptureConfig:
    """Standardized viewport and security parameters for automated webpage capture."""

    viewport_width: int = 1280
    viewport_height: int = 800
    timeout_ms: int = 25000
    wait_after_load_ms: int = 900
    max_redirects: int = 5
    user_agent: str = "BankLens-Inspector/1.0 (+authorized-security-check)"
    allow_external_hosts: bool = False
    allow_local_demo_server: bool = True


@dataclass(frozen=True)
class BankLensConfig:
    """Top-level runtime configuration."""

    weights: ScoringWeights = field(default_factory=ScoringWeights)
    thresholds: DetectionThresholds = field(default_factory=DetectionThresholds)
    capture: CaptureConfig = field(default_factory=CaptureConfig)
    registry_path: Path = BANKS_DB_PATH


DEFAULT_CONFIG = BankLensConfig()


REQUIRED_BANK_FIELDS = {
    "bank_id",
    "bank_name",
    "environment",
    "verified_domains",
    "official_website_url",
    "verification_source",
    "last_verified_date",
}


def resolve_asset_path(rel_path: Optional[str], base_dir: Path = BASE_DIR) -> Optional[Path]:
    """Resolve a relative asset path inside the project safely (prevents path traversal)."""
    if not rel_path:
        return None
    candidate = (base_dir / rel_path).resolve()
    try:
        candidate.relative_to(base_dir.resolve())
    except ValueError:
        return None
    return candidate


def load_bank_registry(
    registry_path: Path = BANKS_DB_PATH,
    environment: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Load and validate trusted bank entries from the JSON database.

    Parameters
    ----------
    registry_path:
        Path to `banks.json`.
    environment:
        Optional filter: `"verified_registry"` or `"demo_sandbox"`. If `None`, returns all.
    """
    path = Path(registry_path)
    if not path.exists():
        return []

    with path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)

    banks = payload.get("banks", []) if isinstance(payload, dict) else []
    validated: List[Dict[str, Any]] = []
    for entry in banks:
        if not isinstance(entry, dict):
            continue
        if not REQUIRED_BANK_FIELDS.issubset(entry.keys()):
            continue
        if environment and entry.get("environment") != environment:
            continue
        validated.append(entry)
    return validated


def load_registry_metadata(registry_path: Path = BANKS_DB_PATH) -> Dict[str, Any]:
    """Return top-level metadata from the trusted registry JSON."""
    path = Path(registry_path)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    return {k: v for k, v in payload.items() if k != "banks"}


def add_bank_to_registry(
    bank_entry: Dict[str, Any],
    registry_path: Path = BANKS_DB_PATH,
) -> Dict[str, Any]:
    """Validate and append a new bank entry into the extensible JSON database.

    Core detection logic reads this JSON dynamically, so adding a bank requires zero
    code changes in the engines.
    """
    missing = REQUIRED_BANK_FIELDS - set(bank_entry.keys())
    if missing:
        raise ValueError(f"Bank entry missing required fields: {sorted(missing)}")

    if not isinstance(bank_entry.get("verified_domains"), list) or not bank_entry["verified_domains"]:
        raise ValueError("verified_domains must be a non-empty list of hostnames.")

    path = Path(registry_path)
    if path.exists():
        with path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
    else:
        payload = {
            "schema_version": "1.0",
            "description": "BankLens Trusted Bank Identity Registry",
            "banks": [],
        }

    existing_ids = {b.get("bank_id") for b in payload.get("banks", [])}
    if bank_entry["bank_id"] in existing_ids:
        raise ValueError(f"bank_id '{bank_entry['bank_id']}' already exists in registry.")

    normalized_entry = {
        "bank_id": str(bank_entry["bank_id"]).strip(),
        "bank_name": str(bank_entry["bank_name"]).strip(),
        "short_name": str(bank_entry.get("short_name") or bank_entry["bank_name"]).strip(),
        "environment": str(bank_entry["environment"]).strip(),
        "reference_logo": bank_entry.get("reference_logo"),
        "reference_screenshots": list(bank_entry.get("reference_screenshots", [])),
        "verified_domains": [str(d).strip().lower().rstrip(".") for d in bank_entry["verified_domains"]],
        "official_website_url": str(bank_entry["official_website_url"]).strip(),
        "official_login_url": bank_entry.get("official_login_url"),
        "login_url_independently_verified": bool(bank_entry.get("login_url_independently_verified", False)),
        "verification_source": str(bank_entry["verification_source"]).strip(),
        "last_verified_date": str(bank_entry["last_verified_date"]).strip(),
        "supported_layouts": list(bank_entry.get("supported_layouts", ["standard_login"])),
        "logo_region_hint": bank_entry.get("logo_region_hint"),
        "notes": str(bank_entry.get("notes", "")).strip(),
    }

    payload.setdefault("banks", []).append(normalized_entry)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    os.replace(tmp_path, path)
    return normalized_entry


def has_usable_references(bank_entry: Dict[str, Any], base_dir: Path = BASE_DIR) -> bool:
    """Return True if at least one reference screenshot file exists locally."""
    for rel in bank_entry.get("reference_screenshots", []):
        resolved = resolve_asset_path(rel, base_dir=base_dir)
        if resolved and resolved.is_file():
            return True
    return False
