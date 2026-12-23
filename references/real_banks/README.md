# Real Bank Reference Assets

BankLens intentionally **does not** bundle fabricated screenshots, logos, or replicas of real banking login pages.

To enable live visual matching against **State Bank of India**, **ICICI Bank**, and **HDFC Bank** (or any additional bank added through the Registry UI):

1. Capture an authorized, unauthenticated screenshot (`1280x800` PNG) of the bank's official login landing page using an isolated browser session with **no credentials entered**.
2. Crop the bank's official logo image as a PNG.
3. Place the files under:
   - `references/real_banks/<bank_id>/logo.png`
   - `references/real_banks/<bank_id>/login_desktop.png`
4. Update the corresponding bank entry in `data/banks.json` with the relative file paths, `verification_source`, and `last_verified_date`.

Until authorized reference images are provided, BankLens honestly reports those banks as **"Reference assets pending operator capture"** and handles missing reference data gracefully without fabricating similarity scores.
