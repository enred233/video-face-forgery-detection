"""Render faceguard_defense.html to a 16:9 vector PDF via Chrome Headless using a multi-route
local HTTP server (/ -> repo root, /winfonts/ -> C:/Windows/Fonts, /slide_assets/ -> D:/dl_track_cache/slide_assets),
verify exact font embedding (STZhongsong + FangSong + TimesNewRoman, zero fake bold),
export 150-DPI PNG previews via pdftoppm, and generate a 12-slide 4x3 storyboard overview.
"""

from __future__ import annotations

import functools
import http.server
import os
from pathlib import Path
import socketserver
import subprocess
import threading

from PIL import Image, ImageDraw, ImageFont
from pypdf import PdfReader

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
HTML_PATH = HERE / "faceguard_defense.html"
PDF_PATH = HERE / "faceguard_defense.pdf"
PREVIEW_DIR = HERE / "previews"
OVERVIEW_PATH = HERE / "deck_overview.png"

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
PDFTOPPM = r"D:\texlive\2025\bin\windows\pdftoppm.exe"
WINFONTS = r"C:\Windows\Fonts"
SLIDE_ASSETS = r"D:\dl_track_cache\slide_assets"

FONT_ZS = r"C:\Windows\Fonts\STZHONGS.TTF"
FONT_FS = r"C:\Windows\Fonts\simfang.ttf"


class MultiRootHandler(http.server.SimpleHTTPRequestHandler):
    """Serve repo files at `/`, Windows fonts at `/winfonts/`, and external slide assets at `/slide_assets/`."""

    def translate_path(self, path: str) -> str:
        clean_path = path.split("?", 1)[0].split("#", 1)[0]
        if clean_path.startswith("/winfonts/"):
            rel = clean_path[len("/winfonts/") :].lstrip("/")
            return os.path.join(WINFONTS, rel)
        if clean_path.startswith("/slide_assets/"):
            rel = clean_path[len("/slide_assets/") :].lstrip("/")
            return os.path.join(SLIDE_ASSETS, rel)
        return super().translate_path(path)

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        pass


class ThreadingServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def collect_pdf_fonts(pdf_path: Path) -> list[str]:
    reader = PdfReader(str(pdf_path))
    fonts: set[str] = set()
    for page in reader.pages:
        res = page.get("/Resources")
        if not res:
            continue
        font_dict = res.get("/Font")
        if not font_dict:
            continue
        for _, fobj in font_dict.items():
            f = fobj.get_object()
            base = f.get("/BaseFont")
            if base:
                fonts.add(str(base))
    return sorted(fonts)


def verify_fonts(pdf_path: Path) -> None:
    fonts = collect_pdf_fonts(pdf_path)
    print("Embedded /BaseFont entries in PDF:")
    for f in fonts:
        print(f"  - {f}")

    joined = " | ".join(fonts)
    has_zs = any("STZhongsong" in f for f in fonts)
    has_fs = any("FangSong" in f for f in fonts)
    has_tnr = any("TimesNewRoman" in f for f in fonts)
    bad_cn_bold = [f for f in fonts if ("STZhongsong" in f or "FangSong" in f) and "Bold" in f]
    bad_fallback = [f for f in fonts if any(k in f for k in ("YaHei", "SimHei", "SimSun", "PlusJakarta", "NotoSans"))]

    assert has_zs, f"Missing STZhongsong in PDF fonts: {joined}"
    assert has_fs, f"Missing FangSong in PDF fonts: {joined}"
    assert has_tnr, f"Missing TimesNewRoman in PDF fonts: {joined}"
    assert not bad_cn_bold, f"Detected prohibited fake-bold CJK fonts: {bad_cn_bold}"
    assert not bad_fallback, f"Detected unexpected fallback fonts: {bad_fallback}"
    print("Font embedding verification PASSED (STZhongsong + FangSong + TimesNewRoman, zero fake bold).")


def build_overview(pngs: list[Path]) -> None:
    main_imgs = [Image.open(p).convert("RGB").resize((640, 360), Image.Resampling.LANCZOS) for p in pngs[:12]]
    W, H = 640, 360
    cols, rows = 4, 3
    pad_x, pad_top, pad_bot = 48, 108, 40
    gap_x, gap_y = 28, 30
    cw = pad_x * 2 + cols * W + (cols - 1) * gap_x
    ch = pad_top + rows * H + (rows - 1) * gap_y + pad_bot

    canvas = Image.new("RGB", (cw, ch), (244, 246, 249))
    draw = ImageDraw.Draw(canvas)
    f_h = ImageFont.truetype(FONT_ZS, 34)
    f_s = ImageFont.truetype(FONT_FS, 21)

    draw.text((pad_x, 24), "面向肖像维权的 AI 视频鉴别与换脸定位系统（正片 12 页总览 + 备页 B1–B2）", font=f_h, fill=(32, 33, 36))
    draw.text(
        (pad_x, 68),
        "双分支级联架构：DefakerOne2 AIGC 视频路由 + FaceGuard 实拍轨迹定位 · 华文中宋 + 仿宋 + Times New Roman",
        font=f_s,
        fill=(95, 99, 104),
    )

    for i, im in enumerate(main_imgs):
        r, c = divmod(i, cols)
        x = pad_x + c * (W + gap_x)
        y = pad_top + r * (H + gap_y)
        draw.rounded_rectangle([x + 3, y + 4, x + W + 3, y + H + 4], radius=5, fill=(226, 230, 236))
        canvas.paste(im, (x, y))
        draw.rectangle([x, y, x + W - 1, y + H - 1], outline=(206, 212, 222), width=2)

    canvas.save(OVERVIEW_PATH, optimize=True)
    print(f"Saved overview: {OVERVIEW_PATH} ({cw}x{ch}, {OVERVIEW_PATH.stat().st_size} bytes)")


def main() -> None:
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    for old in PREVIEW_DIR.glob("slide-*.png"):
        old.unlink()
    if PDF_PATH.exists():
        PDF_PATH.unlink()

    handler = functools.partial(MultiRootHandler, directory=str(REPO_ROOT))
    server = ThreadingServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        url = f"http://127.0.0.1:{port}/slides/final_defense/{HTML_PATH.name}"
        cmd = [
            CHROME,
            "--headless=new",
            "--disable-gpu",
            "--no-proxy-server",
            "--no-pdf-header-footer",
            "--print-to-pdf-no-header",
            f"--print-to-pdf={PDF_PATH}",
            url,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or not PDF_PATH.exists():
            raise RuntimeError(f"Chrome PDF failed ({res.returncode}): {res.stderr}")
    finally:
        server.shutdown()
        server.server_close()

    print(f"Rendered PDF: {PDF_PATH} ({PDF_PATH.stat().st_size} bytes)")
    verify_fonts(PDF_PATH)

    res2 = subprocess.run(
        [PDFTOPPM, "-png", "-r", "150", str(PDF_PATH), str(PREVIEW_DIR / "slide")],
        capture_output=True,
        text=True,
    )
    if res2.returncode != 0:
        raise RuntimeError(f"pdftoppm failed: {res2.stderr}")

    pngs = sorted(PREVIEW_DIR.glob("slide-*.png"))
    print(f"Exported {len(pngs)} PNG previews:")
    for p in pngs:
        print(f"  {p.name}: {p.stat().st_size} bytes")
    assert len(pngs) == 14, f"Expected 14 slides (12 main + 2 backup), got {len(pngs)}"
    build_overview(pngs)


if __name__ == "__main__":
    main()
