# BankLens

**Tagline:** *Detect the Fake. Discover the Real.*

**Philosophy:** *Observe the appearance. Recognize the identity. Detect the contradiction. Reveal the evidence. Recover the original destination.*

BankLens is a functional cybersecurity application that automatically detects visual impersonation of banking login pages, identifies the most likely impersonated institution, explains the forensic evidence behind the classification, and recovers the independently verified official website from a trusted JSON registry.

---

## Architecture — 5 Core Intelligence Engines

| Engine | Module | Responsibility |
| --- | --- | --- |
| **01 · Observation** | `engines/observation.py` | Strict URL validation, SSRF/internal-network protection, isolated headless Chromium capture (`1280×800`) via Playwright, redirect tracking, read-only DOM metadata extraction, dominant colour palette, edge/layout mask, and ORB feature extraction. |
| **02 · Visual Recognition** | `engines/recognition.py` | Dynamic computer-vision comparison against trusted bank references using **Logo similarity (40%)**, **Login layout similarity (25%)**, **Structural Similarity / SSIM (20%)**, and **HSV Colour similarity (15%)**. Weights and thresholds are configurable. |
| **03 · Identity Contradiction** | `engines/contradiction.py` | Strict label-boundary hostname parsing (no substring matching), redirect chain inspection, publicly observable `<form action>` domain validation, and the 2×2 contradiction decision matrix. |
| **04 · Visual Evidence** | `engines/evidence.py` | Generates real forensic artifacts from OpenCV/scikit-image: annotated side-by-side comparison, SSIM difference heatmap, ORB matching feature points, component breakdown, supporting vs. missing evidence, and score disclaimers. |
| **05 · Verified Destination Recovery** | `engines/recovery.py` | Strictly queries `data/banks.json` for independently verified official bank URLs when impersonation is suspected and identity is confident. Never extracts URLs from suspicious pages or redirects automatically. |

Pipeline orchestration lives in `engines/pipeline.py`, configuration and extensible registry loading live in `engines/config.py`.

---

## Contradiction Decision Logic

| Visual Evidence | Domain Verification | Classification |
| --- | --- | --- |
| High similarity | Recognized domain | **Identity consistent** *(not a guarantee of complete safety)* |
| High similarity | Unrecognized domain | **Suspected visual impersonation** |
| Low / partial similarity | Recognized domain | **Possible visual update** |
| Low / partial similarity | Unrecognized domain | **Unknown or inconclusive** |
| Partial similarity + strong logo match | Unrecognized domain | **Suspected visual impersonation** |
| Capture error / timeout | Unavailable | **Capture failed** |

If a recognized domain's redirect chain or observable `<form action>` targets an unrecognized host, BankLens flags **Suspected visual impersonation**.

---

## Project Structure

```text
app.py                         # 5-page Streamlit cybersecurity interface
requirements.txt               # Python dependencies
README.md                      # Installation, architecture & usage guide
data/
  banks.json                   # Extensible trusted bank identity database
engines/
  __init__.py
  config.py                    # Weights, thresholds, registry loader & writer
  observation.py               # Engine 01: URL safety, Playwright capture & CV features
  recognition.py               # Engine 02: SSIM, ORB, colour & layout matching
  contradiction.py             # Engine 03: Strict hostname & contradiction engine
  evidence.py                  # Engine 04: Forensic comparison, heatmap & ORB report
  recovery.py                  # Engine 05: Verified destination recovery
  pipeline.py                  # End-to-end orchestrator with real stage callbacks
references/
  real_banks/README.md         # Onboarding guide for authorized real-bank captures
  demo/                        # Playwright-rendered fictional bank reference PNGs
demo/
  build_demo_assets.py         # Generates fictional demo fixtures & reference PNGs
  evaluate.py                  # Runs dynamic evaluation over all 7 labelled scenarios
  scenarios.json               # Metadata for the 7 required offline demo scenarios
  server.py                    # Ephemeral localhost-only HTTP fixture server
  pages/                       # Non-functional fictional HTML test pages
tests/
  test_banklens.py             # Automated pytest suite
```

---

## Windows Installation & Startup

### 1. Create / activate a virtual environment (optional, recommended)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2. Install Python dependencies

```powershell
pip install -r requirements.txt
playwright install chromium
```

*(Note: BankLens uses Playwright's installed Chromium binary automatically and falls back to any already-cached revision under `%LOCALAPPDATA%\ms-playwright` if available.)*

### 3. Generate offline demo fixtures (already pre-generated in this workspace)

```powershell
python -m demo.build_demo_assets
```

### 4. Start BankLens

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit (typically `http://localhost:8501`).

---

## Running Automated Tests & Demo Evaluation

```powershell
pytest -v -s
python -m demo.evaluate
```

### Measured Offline Demo Evaluation (Actual Dynamic Results)

Executed on **2026-12-23** against the 7 labelled synthetic offline fixtures (`demo/scenarios.json`) using default weights (Logo 40%, Layout 25%, SSIM 20%, Colour 15%):

| # | Scenario | Overall | Logo | Layout | SSIM | Colour | Identified Bank | Classification | Result |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 | Genuine Match | 97.1% | 92.8% | 100.0% | 100.0% | 100.0% | `demo-apex` | Identity consistent | PASS |
| 2 | Visual Impersonation | 96.9% | 92.8% | 99.7% | 99.5% | 99.8% | `demo-apex` | Suspected visual impersonation | PASS |
| 3 | Partial Match | 68.6% | 97.4% | 42.9% | 48.3% | 61.6% | `demo-apex` | Suspected visual impersonation | PASS |
| 4 | Unrelated Site | 45.0% | 45.4% | 48.1% | 52.7% | 28.2% | `none` | Unknown or inconclusive | PASS |
| 5 | Visual Update | 34.9% | 13.6% | 55.6% | 56.6% | 28.5% | `none` | Possible visual update | PASS |
| 6 | Capture Failure | N/A | N/A | N/A | N/A | N/A | `none` | Capture failed | PASS |
| 7 | Destination Recovery | 97.4% | 94.1% | 99.5% | 99.7% | 99.7% | `demo-solstice` | Suspected visual impersonation | PASS |

**Result:** `7/7` synthetic offline demo scenarios matched expected outcome, and `30/30` automated `pytest` tests passed.  
*Important:* These numbers reflect **only** the 7 controlled offline demonstration fixtures above and must **not** be generalized as real-world phishing detection accuracy.

---

## Trusted Reference Registry & Extensibility

`data/banks.json` stores two clearly separated scopes:

1. **`verified_registry` (Real Banks):**
   - **State Bank of India** (`sbi.bank.in`, `onlinesbi.sbi`, `sbi.co.in`)
   - **ICICI Bank** (`icici.bank.in`, `icicibank.com`)
   - **HDFC Bank** (`hdfc.bank.in`, `hdfcbank.com`)
   - Reference screenshots and logos are **intentionally omitted** until authorized operator capture (`references/real_banks/README.md`). No fabricated real-bank screenshots are bundled.
2. **`demo_sandbox` (Offline Demonstration):**
   - Fictional institutions (`Apex Trust Bank`, `Meridian National Bank`, `Solstice Federal Bank`) using RFC 2606 `.test` domains and clearly watermarked non-functional local HTML fixtures.

You can add new trusted bank references directly via **05 · Trusted Reference Registry → Add New Bank Reference** or by appending to `data/banks.json` — zero engine code changes are required.

---

## Security & Privacy Guarantees

- **Zero credential collection:** BankLens never reads input field values, fills forms, submits credentials, or attempts automated logins.
- **Isolated browser context:** Playwright launches headless Chromium with empty storage, no cookies, no personal sessions, and downloads disabled.
- **SSRF & redirect protection:** Only `http`/`https` schemes are allowed; embedded credentials, private/RFC1918 IPs, link-local/cloud metadata endpoints (`169.254.169.254`), and unauthorized hosts are blocked both before navigation and inside Playwright's route guard.
- **Untrusted content handling:** Scraped page metadata is HTML-escaped before rendering in Streamlit.
- **Safe recovery:** Official URLs are retrieved strictly from `data/banks.json`, displayed with verification metadata, and opened in a new tab only after explicit user click.
- **Honest scoring:** Visual similarity scores represent measured image resemblance (`0–100%`), **not** fraud probabilities or real-world detection accuracy claims.
