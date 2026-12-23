# BankLens — Visual Impersonation Detection of Bank Login Pages

**Team:** Reactor X  
**Tagline:** *Detect the Fake. Discover the Real.*

BankLens automatically detects visual impersonation of banking login pages by separating **domain verification** from **computer-vision visual similarity** (Logo template + ORB feature matching, layout mask similarity, SSIM, and HSV colour histograms).

---

## Supported Banks (Trusted Registry — `data/banks.json`)

| Bank | Official Website | Internet Banking Portal | Authorized Reference Captures |
| --- | --- | --- | --- |
| **State Bank of India (SBI)** | `https://sbi.bank.in/` | `https://onlinesbi.sbi.bank.in/` | Homepage, Login landing page, Logo |
| **HDFC Bank** | `https://www.hdfc.bank.in/` | `https://now.hdfc.bank.in/` | Homepage, Login landing page, Logo |
| **ICICI Bank** | `https://www.icici.bank.in/` | `https://retailnetbanking.icici.bank.in/` | Homepage, Logo *(login page stopped on bot/CAPTCHA check without bypassing)* |

Synthetic demonstration fixtures remain strictly isolated under `demo_sandbox` / `demo/` and are never mixed into normal real-bank comparisons.

---

## Classifications

- **Official domain recognized** — Hostname strictly matches a verified domain (even if capture fails or homepage layout changes; never claimed as a guarantee of complete safety).
- **Suspected visual impersonation** — Strong visual match combined with a domain mismatch, or a redirect/form-action targeting an unrecognized host. Displays the identified bank, verified official URL, and a **Visit Official Website** button directly inside the report.
- **Possible partial impersonation** — Partial visual match on an unrecognized domain without sufficient confidence.
- **Inconclusive** — Insufficient visual/domain evidence to identify a bank (never silently marked safe).
- **Unable to capture** — Unrecognized website could not be rendered; no scores fabricated.

---

## Application Pages

1. **Home** — Website URL input, **Scan Website**, **Try Demo** (controlled offline SBI visual impersonation demo using inert watermarked image under `https://sbi-training.example/`), optional blank screenshot uploader, and the 3 supported banks.
2. **Investigation Report** — Real 5-stage progress inline, detection result, identified bank, visual similarity score, domain verification, inline **Visit Official Website** button when impersonation is suspected, side-by-side comparison (plus SSIM heatmap & ORB match tabs), and brief evidence summary.
3. **Supported Banks** — Verified domains, official URLs, last verification dates, logos, and authorized public reference captures.

Direct demo link: `http://127.0.0.1:8501/?demo=sbi-impersonation`

---

## Project Structure

```text
app.py                         # Simplified 3-page Streamlit interface
requirements.txt               # Python dependencies
data/banks.json                # Trusted 3-bank registry (+ isolated demo_sandbox)
engines/
  config.py                    # Internal weights, thresholds & registry loader
  observation.py               # URL/SSRF guard, Playwright capture & upload decoder
  recognition.py               # Logo, Layout, SSIM & HSV colour matching
  contradiction.py             # Domain-first 5-class contradiction engine
  evidence.py                  # Side-by-side, heatmap, ORB & concise summary builder
  recovery.py                  # Registry-only verified official URL lookup
  pipeline.py                  # Orchestrator + controlled SBI demo runner
references/real_banks/         # Authorized blank public captures & cropped logos
demo/sbi_training/             # Inert watermarked SBI demo probe (no credentials)
scripts/                       # Reference capture & logo cropping helpers
tests/test_banklens.py         # Automated pytest & regression suite
```

---

## Windows Installation & Startup

```powershell
pip install -r requirements.txt
playwright install chromium
python -m streamlit run app.py --server.headless true --server.address 127.0.0.1 --server.port 8501
```

Run automated tests:

```powershell
python -m pytest -q
```

---

## Security & Privacy

- Never collects, reads, stores, or submits usernames, passwords, PINs, OTPs, or cookies.
- Uses isolated headless Chromium contexts with strict SSRF protection (blocks internal/RFC1918/metadata IPs and non-HTTP schemes).
- Never bypasses CAPTCHAs or bot-protection checks.
- Official website links are retrieved exclusively from `data/banks.json` and open only on explicit user click.
- Visual similarity scores reflect measured image resemblance (`0–100%`), not fraud probabilities or real-world detection accuracy claims.
