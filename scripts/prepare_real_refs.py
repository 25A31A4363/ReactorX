"""Build cropped reference logos from captured public screenshots and the inert SBI demo probe."""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = Path(__file__).resolve().parent.parent
REAL_DIR = BASE_DIR / "references" / "real_banks"
SBI_DEMO_DIR = BASE_DIR / "demo" / "sbi_training"


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in ("C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"):
        if Path(p).is_file():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def main() -> None:
    # 1. Crop crisp header logos directly from the captured 1280x800 authorized screenshots
    crops = [
        ("sbi", "login.png", (18, 6, 152, 66)),
        ("hdfc", "homepage.png", (162, 6, 322, 42)),
        ("icici", "homepage.png", (18, 48, 240, 100)),
    ]
    for bank_id, src_name, box in crops:
        src = REAL_DIR / bank_id / src_name
        if not src.is_file():
            print(f"SKIP missing {src}")
            continue
        img = Image.open(src).convert("RGB")
        logo = img.crop(box)
        out = REAL_DIR / bank_id / "logo.png"
        logo.save(out, "PNG")
        print(f"CROPPED {bank_id}/logo.png size={logo.size}")

    # 2. Build inert, clearly watermarked synthetic probe image for ?demo=sbi-impersonation
    # Derived from the public authorized SBI reference image with NO credential fields & clear demo banner.
    sbi_ref = REAL_DIR / "sbi" / "login.png"
    if sbi_ref.is_file():
        SBI_DEMO_DIR.mkdir(parents=True, exist_ok=True)
        base = Image.open(sbi_ref).convert("RGBA")
        overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        # Prominent red demo badge bar placed clear of the top-left SBI logo (x=210..1280)
        # plus bottom full-width ribbon so the inert demo status is unmistakable.
        draw.rectangle((210, 6, base.width - 12, 48), fill=(153, 27, 27, 238))
        f_banner = _load_font(15)
        draw.text(
            (228, 18),
            "SYNTHETIC DEMO PROBE  |  SIMULATED HOST: https://sbi-training.example/  |  INERT IMAGE — NOT A REAL WEBSITE",
            fill=(255, 255, 255, 255),
            font=f_banner,
        )

        draw.rectangle((0, base.height - 36, base.width, base.height), fill=(15, 39, 71, 228))
        f_small = _load_font(13)
        draw.text(
            (18, base.height - 26),
            "BankLens Controlled Demonstration Fixture (Team Reactor X) — Zero Credential Collection or Banking Functionality",
            fill=(241, 245, 249, 255),
            font=f_small,
        )

        merged = Image.alpha_composite(base, overlay).convert("RGB")
        out_probe = SBI_DEMO_DIR / "sbi_synthetic_probe.png"
        merged.save(out_probe, "PNG")
        print(f"BUILT {out_probe} size={merged.size}")


if __name__ == "__main__":
    main()
