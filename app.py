import base64
import hashlib
import io
import json
import re
import sys
import tempfile
import time
from datetime import datetime, timedelta
from html import escape as _esc
from pathlib import Path
from urllib.parse import quote

import matplotlib
import numpy as np
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

HISTORY_FILE = Path(__file__).parent / "analysis_history.json"
FONT_FILE = Path(__file__).parent / "fonts" / "BricolageGrotesque.ttf"
SERIF_FILE = Path(__file__).parent / "fonts" / "InstrumentSerif-Italic.ttf"


# Model scripts directory
PROJECT_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = PROJECT_DIR / "scripts"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

# Import model functions
from run_unifd import load_unifd_model, run_unifd
from run_trufor import run_trufor


# Load UniFD only once
@st.cache_resource(show_spinner=False)
def get_unifd_model():
    return load_unifd_model()

matplotlib.use("Agg")

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="Digital Image Forensics",
    page_icon="",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --------------------------------------------------
# COLOR PALETTE  (change a hex here and the whole app updates)
# --------------------------------------------------
PAL = {
    "BG": "#673DE6",        # page
    "BG_HI": "#673DE6",     # page, lighter glow (slightly darker so text on it keeps 4.5:1)
    "BG_LO": "#673DE6",     # page, darker edge
    "SIDE": "#452299",      # tracks / dark tiles
    "GLASS": "#452299",     # solid glass fallback
    "LINE": "#9D92F0",      # borders
    "CARAMEL": "#E6DEFF",   # main accent (lavender). Key name kept so nothing breaks
    "CARAMEL_HI": "#F7F3FF",
    "PINK": "#D92D35",      # hot pink touch
    "PINK_HI": "#FF8A8F",
    "CREAM": "#F1ECFF",     # main text
    "MUTED": "#E6DFFB",     # secondary text (lightened for 4.5:1 contrast)
    "DEEP": "#2A1B6B",      # text on lavender
    "GHOST": "#6C5CE6",     # kept, not used now
    "BAD": "#C8102E",       # flagged (pink)
    "OK": "#0B7A53",        # clear
}
CARAMEL, CREAM, MUTED = PAL["CARAMEL"], PAL["CREAM"], PAL["MUTED"]

# heatmap colour scale: low -> high (hot pink at the peak)
HEAT_STOPS = [
    (0.00, "#150C3A"),
    (0.30, "#3B2A9A"),
    (0.55, "#8E7CFF"),
    (0.80, PAL["PINK_HI"]),
    (1.00, CREAM),
]
HEAT_CMAP = LinearSegmentedColormap.from_list("forensic", HEAT_STOPS)

LABELS = {
    "AI-GENERATED": "AI-generated",
    "REAL CLASS": "Likely real",
    "FLAGGED": "Flagged",
    "NOT FLAGGED": "Not flagged",
}


def _rgb(h):
    h = h.lstrip("#")
    return ",".join(str(int(h[i:i + 2], 16)) for i in (0, 2, 4))


def pal(s):
    """Replace __NAME__ / __NAME_RGB__ tokens with palette values."""
    for k, v in PAL.items():
        s = s.replace(f"__{k}_RGB__", _rgb(v)).replace(f"__{k}__", v)
    return s


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------
if "page" not in st.session_state:
    st.session_state.page = "Home"
if "run" not in st.session_state:
    st.session_state.run = 0
if "model_results" not in st.session_state:
    st.session_state.model_results = None
# Streamlit deletes a widget's value when its page isn't shown, so the thresholds
# chosen on Settings are kept here (cfg_*) and read by the Home page.
if "cfg_unifd" not in st.session_state:
    st.session_state.cfg_unifd = 0.50
if "cfg_trufor" not in st.session_state:
    st.session_state.cfg_trufor = 0.20

# --------------------------------------------------
# HELPERS
# --------------------------------------------------
ICONS = {
    "cloud": '<path d="M4 14.9A7 7 0 1 1 15.7 8h1.8a4.5 4.5 0 0 1 2.5 8.2"/><path d="M12 12v9"/><path d="m16 16-4-4-4 4"/>',
    "brain": '<path d="M12 5a3 3 0 1 0-5.997.125 4 4 0 0 0-2.526 5.77 4 4 0 0 0 .556 6.588A4 4 0 1 0 12 18Z"/><path d="M12 5a3 3 0 1 1 5.997.125 4 4 0 0 1 2.526 5.77 4 4 0 0 1-.556 6.588A4 4 0 1 1 12 18Z"/><path d="M12 5v13"/>',
    "shield": '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/><path d="m9 12 2 2 4-4"/>',
    "file": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/>',
    "check": '<path d="M20 6 9 17l-5-5"/>',
    "ok": '<circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/>',
    "alert": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/><path d="M12 9v4"/><path d="M12 17h.01"/>',
    "home": '<path d="M15 21v-8a1 1 0 0 0-1-1h-4a1 1 0 0 0-1 1v8"/><path d="M3 10a2 2 0 0 1 .709-1.528l7-5.999a2 2 0 0 1 2.582 0l7 5.999A2 2 0 0 1 21 10v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>',
    "history": '<path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/><path d="M12 7v5l4 2"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
    "sliders": '<path d="M21 4h-7"/><path d="M10 4H3"/><path d="M21 12h-9"/><path d="M8 12H3"/><path d="M21 20h-5"/><path d="M12 20H3"/><path d="M14 2v4"/><path d="M8 10v4"/><path d="M16 18v4"/>',
}

def mask_url(name):
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="black" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        + ICONS[name] + "</svg>"
    )
    return "url('data:image/svg+xml," + quote(svg) + "')"


# icons for the sidebar buttons (drawn with CSS, so the buttons stay normal Streamlit buttons)
NAV_ICON_CSS = "".join(
    f".st-key-{key} button p::before{{-webkit-mask-image:{mask_url(icon)};mask-image:{mask_url(icon)};}}"
    for key, icon in (
        ("nav_home", "home"),
        ("nav_hist", "history"),
        ("nav_about", "info"),
        ("nav_set", "sliders"),
    )
)

# P(n) = "n pixels at the reference design width (1536px)", scaled to the window.
P_RE = re.compile(r"P\((-?\d+(?:\.\d+)?)\)")


def scale(s):
    return P_RE.sub(r"calc(\1 * var(--p))", s)


def ic(name, size=20, color="currentColor", sw=2, fixed=False):
    dim = f"{size}px" if fixed else f"P({size})"
    return (
        f'<svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="{sw}" '
        f'stroke-linecap="round" stroke-linejoin="round" '
        f'style="flex:none;width:{dim};height:{dim}">{ICONS[name]}</svg>'
    )


def html(s):
    """Strip indentation / blank lines so markdown never treats HTML as code."""
    return scale("\n".join(l.strip() for l in s.splitlines() if l.strip()))


def to_b64(img, fmt="JPEG"):
    buf = io.BytesIO()
    img.save(buf, format=fmt, quality=90)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


@st.cache_data(show_spinner=False)
def font_face_css():
    """Self-hosted fonts (work without internet). Missing files are skipped."""
    css = ""
    for family, file, style, weight in (
        ("Bricolage Grotesque", FONT_FILE, "normal", "200 800"),
        ("Instrument Serif", SERIF_FILE, "italic", "400"),
    ):
        try:
            b64 = base64.b64encode(file.read_bytes()).decode()
        except OSError:
            continue
        css += (
            f"@font-face{{font-family:'{family}';"
            f"src:url(data:font/ttf;base64,{b64}) format('truetype');"
            f"font-weight:{weight};font-style:{style};font-display:swap;}}"
        )
    return css


def load_image(uploaded):
    data = uploaded.getvalue()
    raw = Image.open(io.BytesIO(data))

    fmt = (raw.format or "").upper()
    fmt = "JPEG" if fmt in ("JPG", "JPEG") else fmt

    # Extract image metadata
    try:
        exif = raw.getexif()

        make = str(exif.get(271, "")).strip()
        model = str(exif.get(272, "")).strip()

        camera = " ".join(part for part in [make, model] if part)
        if not camera:
            camera = "Not available"

        date_taken = (
            exif.get(36867)
            or exif.get(306)
            or "Not available"
        )

        date_taken = str(date_taken)

    except Exception:
        camera = "Not available"
        date_taken = "Not available"

    img = raw.convert("RGB")
    digest = hashlib.sha256(data).hexdigest()

    info = {
        "dims": f"{img.width} × {img.height}",
        "fmt": fmt,
        "size": f"{len(data) / 1024:,.0f} KB",
        "hash": digest[:10] + "..." + digest[-4:],
        "name": uploaded.name,
        "camera": camera,
        "date_taken": date_taken,
    }

    return img, info


def make_heatmaps(img, trufor_output_path):
    w = 640
    h = min(max(round(w * img.height / img.width), 1), 960)

    # Resize original image for dashboard display
    base = img.resize((w, h))

    # Load actual TruFor localization map
    with np.load(trufor_output_path) as results:
        localization_map = results["map"]

    localization_map = np.squeeze(localization_map)

    if localization_map.ndim != 2:
        raise ValueError("Invalid TruFor localization map.")

    # Resize localization map to dashboard dimensions
    map_image = Image.fromarray(localization_map.astype(np.float32))
    map_image = map_image.resize((w, h), Image.Resampling.BILINEAR)

    m = np.clip(np.array(map_image), 0, 1)

    # Generate heatmap using TruFor responses
    jet = (HEAT_CMAP(m)[:, :, :3] * 255).astype(np.uint8)

    gray = np.array(base.convert("L"))[..., None]
    gray = np.repeat(gray, 3, axis=2)

    heat = Image.fromarray((jet * 0.80 + gray * 0.20).astype(np.uint8))

    # Generate overlay
    alpha = (np.clip((m - 0.28) / 0.72, 0, 1) * 0.88)[..., None]

    over = Image.fromarray(
        (np.array(base) * (1 - alpha) + jet * alpha).astype(np.uint8)
    )

    return to_b64(heat), to_b64(over)


def run_trufor_analysis(img, original_bytes, original_format):

    with tempfile.TemporaryDirectory() as temp_dir:

        temp_dir = Path(temp_dir)
        output_dir = temp_dir / "results"

        # Preserve original uploaded bytes for images up to 1024x1024
        if img.width <= 1024 and img.height <= 1024:

            extension = {
                "JPEG": ".jpg",
                "PNG": ".png",
                "TIFF": ".tiff"
            }.get(original_format.upper())

            if extension is None:
                raise ValueError(f"Unsupported image format: {original_format}")

            input_path = temp_dir / f"input{extension}"
            input_path.write_bytes(original_bytes)

        else:
            # Resize larger images to avoid memory problems
            trufor_image = img.copy()
            trufor_image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)

            input_path = temp_dir / "input.jpg"
            trufor_image.save(input_path, format="JPEG", quality=95)

        print("TruFor input dimensions:", img.size)

        # Run actual TruFor inference
        output_path = run_trufor(input_path, output_dir)

        # Read actual TruFor detection score
        with np.load(output_path) as results:
            score = float(np.asarray(results["score"]).squeeze())

        # Generate heatmap using the original display image
        heat_b64, over_b64 = make_heatmaps(img, output_path)

        return {
            "score": score,
            "heatmap": heat_b64,
            "overlay": over_b64,
        }


def run_unifd_analysis(img):

    with tempfile.TemporaryDirectory() as temp_dir:

        temp_dir = Path(temp_dir)
        input_path = temp_dir / "input.png"

        # Save original image for UniFD
        img.save(input_path, format="PNG")

        # Load cached UniFD model
        model = get_unifd_model()

        # Run actual UniFD inference
        results = run_unifd(input_path, model)

        return results


def make_pdf(lines):
    esc = lambda s: s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    content = "BT /F1 12 Tf 50 790 Td 18 TL\n" + "".join(f"({esc(l)}) Tj T*\n" for l in lines) + "ET"
    clen = len(content.encode("latin-1", "replace"))
    objs = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R "
        "/Resources << /Font << /F1 5 0 R >> >> >>",
        f"<< /Length {clen} >>\nstream\n{content}\nendstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = b"%PDF-1.4\n"
    offs = []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += f"{i} 0 obj\n{o}\nendobj\n".encode("latin-1", "replace")
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for o in offs:
        out += f"{o:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF"
    ).encode()
    return out


def load_history():
    if HISTORY_FILE.exists():
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as file:
                return json.load(file)
        except (json.JSONDecodeError, OSError):
            return []

    return []


def save_history(record):
    history = load_history()
    history.insert(0, record)

    with open(HISTORY_FILE, "w", encoding="utf-8") as file:
        json.dump(history, file, indent=4)


# ---------- history page helpers (display only) ----------
def record_flagged(record):
    """A record counts as flagged when TruFor flagged it or UniFD called it AI-generated."""
    return (
        record.get("trufor_label") == "FLAGGED"
        or record.get("unifd_label") == "AI-GENERATED"
    )


def record_matches(record, query, status):
    if query and query.strip().lower() not in str(record.get("filename", "")).lower():
        return False
    flagged = record_flagged(record)
    if status == "Flagged":
        return flagged
    if status == "Not flagged":
        return not flagged
    return True


def history_day_label(date_str):
    try:
        day = datetime.strptime(str(date_str), "%Y-%m-%d %H:%M:%S").date()
    except (ValueError, TypeError):
        return "Earlier"
    today = datetime.now().date()
    short = f"{day.day} {day.strftime('%b')}"
    if day == today:
        return f"Today, {short}"
    if day == today - timedelta(days=1):
        return f"Yesterday, {short}"
    return f"{short} {day.year}"


def history_model_cell(name, label, score, thr):
    """One model column of a history row: verdict pill + gauge (bar = score, tick = threshold)."""
    flag = label in ("AI-GENERATED", "FLAGGED")
    s = min(max(score, 0.0), 1.0) * 100
    t = min(max(thr, 0.0), 1.0) * 100
    color = PAL["BAD"] if flag else PAL["OK"]
    return (
        f'<div><div class="hmh"><span>{name}</span>'
        f'<span class="vpill {"bad" if flag else "ok"}">{LABELS.get(label, label)}</span></div>'
        f'<div class="gg hg" style="--s:{s:.1f};--t:{t:.1f};--vc:{color}">'
        f'<div class="f"></div><div class="t"></div></div>'
        f'<div class="hsc">{score:.6f}</div></div>'
    )


def verdict_card(title, sub, label, score, thr, raw=None):
    """Result card with a gauge: bar = score, tick = threshold."""
    flag = score >= thr
    s = min(max(score, 0.0), 1.0) * 100
    t = min(max(thr, 0.0), 1.0) * 100
    raw_row = (
        f'<div class="srow"><span>Raw output</span><span class="v">{raw:.6f}</span></div>'
        if raw is not None
        else ""
    )
    icon = ic("alert" if flag else "ok", 22, "currentColor", 2)
    return f"""
    <div class="gl {'bad gc' if flag else 'ok'}">
        <div class="ct">{title}</div>
        <div class="cs">{sub}</div>
        <div class="vl">{icon}{LABELS.get(label, label)}</div>
        <div class="gg" style="--s:{s:.1f};--t:{t:.1f}"><div class="f"></div><div class="t"></div></div>
        <div class="srow"><span>Score</span><span class="v">{score:.4f}</span></div>
        <div class="srow"><span>Threshold</span><span class="v">{thr:.2f}</span></div>
        {raw_row}
    </div>
    """


def page_head(num, eyebrow, title, ghost, sub=""):
    sub_html = f'<div class="main-subtitle">{sub}</div>' if sub else ""
    return html(
        f"""
        <div class="gw">{ghost}</div>
        <div class="hdr">
            <div class="eb">{num} <span class="ln"></span> {eyebrow}</div>
            <div class="main-title">{title}</div>
            {sub_html}
        </div>
        """
    )

LOADER_STEPS = [
    "Preparing image for forensic analysis...",
    "Checking for AI-generated content...",
    "Analyzing image manipulation and alterations...",
]


def loader_html(message):
    active = LOADER_STEPS.index(message) if message in LOADER_STEPS else 0
    rows = ""
    for i, text in enumerate(LOADER_STEPS):
        state = "done" if i < active else "act" if i == active else ""
        rows += (
            f'<div class="stp {state}"><span class="dt">'
            f'{ic("check", 13, "currentColor", 3)}</span>{text}</div>'
        )
    pct = int((active + 1) / len(LOADER_STEPS) * 100)
    return html(
        f"""
        <div class="analysis-loader">
            <div class="loader-title">Analyzing your image</div>
            <div class="loader-note">This can take a minute or more. Please keep this tab open.</div>
            {rows}
            <div class="loader-track"><div class="loader-bar" style="width:{pct}%"></div></div>
        </div>
        """
    )


# --------------------------------------------------
# CUSTOM CSS   (P(n) values scale with the window width)
# --------------------------------------------------
CSS = """
<style>
:root { --p: clamp(0.55px, calc((100vw - 208px) / 1352), 1.4px); }

html, body, [class*="css"], .stApp { font-family: 'Bricolage Grotesque','Segoe UI',sans-serif; }

.stApp {
    background:
        radial-gradient(620px 460px at 8% 100%, rgba(__PINK_RGB__, .20), transparent 70%),
        radial-gradient(1100px 700px at 62% 35%, __BG_HI__ 0%, __BG__ 55%, __BG_LO__ 100%);
    color: __CREAM__;
}
.stApp::before {
    content: ""; position: fixed; z-index: 0; pointer-events: none; width: 90px; height: 90px; right: 7%; top: 10%;
    border-radius: 50%; background: radial-gradient(circle at 35% 30%, #9A8BFF, #3B2A9A 60%, #1c1245);
    animation: drift 9s ease-in-out infinite;
}
.stApp::after {
    content: ""; position: fixed; z-index: 0; pointer-events: none; width: 46px; height: 46px; left: 150px; bottom: 9%;
    border-radius: 50%; background: radial-gradient(circle at 35% 30%, __PINK_HI__, __PINK__ 60%, #7a1457);
    filter: blur(1px); animation: drift 7s ease-in-out infinite reverse;
}
[data-testid="stAppViewContainer"] { position: relative; z-index: 1; }

#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stAppDeployButton"],
.stDeployButton, [data-testid="stDecoration"], [data-testid="stStatusWidget"] { display: none !important; }
[data-testid="stSidebarCollapseButton"], [data-testid="collapsedControl"],
[data-testid="stSidebarHeader"] { display: none !important; }

.block-container { padding: 1.4rem 1.6rem 1.5rem 1.6rem; max-width: 100%; position: relative; isolation: isolate; }

::selection { background: rgba(__PINK_RGB__, .55); color: #fff; }
::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(255,255,255,.22); border-radius: 10px; border: 2px solid transparent; background-clip: content-box; }
::-webkit-scrollbar-thumb:hover { background: rgba(__PINK_RGB__, .6); background-clip: content-box; }

[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] h3,
[data-testid="stWidgetLabel"] p { color: __CREAM__; }
[data-testid="stMarkdownContainer"] h3 { font-weight: 700; letter-spacing: -0.5px; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: __MUTED__; }

/* ================= MESSAGES (glass) ================= */
[data-testid="stAlert"] {
    background: rgba(255,255,255,.09) !important; border: 1px solid rgba(255,255,255,.18) !important;
    border-radius: P(16) !important; overflow: hidden !important; backdrop-filter: blur(16px);
}
[data-testid="stAlert"] > div,
[data-testid="stAlert"] [data-testid="stAlertContainer"],
[data-testid="stAlert"] [data-baseweb="notification"] { background: transparent !important; }
[data-testid="stAlert"] p, [data-testid="stAlert"] svg { color: __CREAM__ !important; }
[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) { background: rgba(__OK_RGB__, .12) !important; border-color: rgba(__OK_RGB__, .4) !important; }
[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]),
[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) { background: rgba(__PINK_RGB__, .14) !important; border-color: rgba(__PINK_RGB__, .45) !important; }
[data-testid="stToast"] { background: rgba(20,10,60,.75); border: 1px solid rgba(255,255,255,.2); color: __CREAM__; border-radius: 14px; backdrop-filter: blur(16px); }

/* ================= GHOST WORD ================= */
.gw {
    position: fixed; right: P(-6); top: P(170); font-size: P(150); font-weight: 800; color: rgba(255,255,255,.07);
    letter-spacing: P(-5); line-height: 1; z-index: -1; pointer-events: none; white-space: nowrap; user-select: none;
    animation: floaty 8s ease-in-out infinite;
}

/* ================= SIDEBAR (floating glass panel) ================= */
section[data-testid="stSidebar"] {
    width: 208px !important; min-width: 208px !important; background: transparent;
    border: none !important; border-right: none !important; box-shadow: none !important;
}
section[data-testid="stSidebar"] > div,
section[data-testid="stSidebar"] > div:first-child,
[data-testid="stSidebarContent"] {
    width: 208px !important; border: none !important; border-right: none !important;
    box-shadow: none !important; background: transparent !important;
}
[data-testid="stSidebarResizeHandle"], [data-testid="stSidebarResizer"] { display: none !important; }
[data-testid="stSidebarUserContent"] {
    position: relative; overflow: hidden; box-sizing: border-box; margin: 8px; padding: 14px 10px 12px 10px;
    min-height: calc(100vh - 16px); border-radius: 20px; border: 1px solid rgba(255,255,255,.2);
    background: linear-gradient(165deg, rgba(255,255,255,.17), rgba(255,255,255,.05));
    backdrop-filter: blur(22px);
    box-shadow: inset 0 1px 0 rgba(255,255,255,.28), 0 18px 36px rgba(10,5,40,.4);
}
[data-testid="stSidebarUserContent"]::before {
    content: ""; position: absolute; top: 0; left: 20px; right: 20px; height: 1px;
    background: linear-gradient(90deg, transparent, rgba(255,255,255,.8), transparent);
}
[data-testid="stSidebarUserContent"]::after {
    content: ""; position: absolute; left: -40px; bottom: -50px; width: 140px; height: 140px; border-radius: 50%;
    background: __PINK__; filter: blur(40px); opacity: .35; pointer-events: none; animation: breathe 8s ease-in-out infinite;
}
[data-testid="stSidebarUserContent"] > * { position: relative; z-index: 1; }
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: .3rem; }

.brand-row { display: flex; align-items: center; gap: 7px; min-width: 0; }
.brand-mark {
    position: relative; overflow: hidden; display: grid; place-items: center; width: 30px; height: 30px; flex: none;
    border-radius: 10px; background: linear-gradient(140deg, __CARAMEL_HI__, __PINK_HI__); color: __DEEP__;
    box-shadow: 0 6px 16px rgba(__PINK_RGB__, .45); animation: glowm 3.4s ease-in-out infinite;
}
.brand-mark::after {
    content: ""; position: absolute; top: 0; left: -70%; width: 45%; height: 100%;
    background: linear-gradient(100deg, transparent, rgba(255,255,255,.8), transparent);
    transform: skewX(-14deg); animation: sweep 4s infinite;
}
.brand-title { font-family: 'Instrument Serif', Georgia, serif; font-style: italic; font-weight: 400; font-size: 22px; line-height: 1; color: __CREAM__; white-space: nowrap; overflow: visible; letter-spacing: -.3px; }
.brand-subtitle { color: __MUTED__; font-size: 12px; margin: 8px 2px 14px 2px; font-weight: 500; white-space: nowrap; }
.nav-label { display: block; position: relative; z-index: 2; font-size: 12px; letter-spacing: 2px; text-transform: uppercase; color: rgba(__MUTED_RGB__, .92); padding: 2px 6px 4px 6px; margin-bottom: 10px; line-height: 1.4; }
.nl2 { margin-top: 14px; }
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.nav-label) { position: relative; z-index: 2; }

/* general buttons (outline pill) */
.stButton button, .stDownloadButton button {
    border-radius: 22px; border: 1px solid __CARAMEL__; background: transparent; color: __CARAMEL__; box-shadow: none;
    transition: background .2s, transform .2s, box-shadow .2s;
}
.stButton button p, .stDownloadButton button p { color: inherit; font-weight: 700; }
.stButton button:hover, .stDownloadButton button:hover {
    background: rgba(__CARAMEL_RGB__, .16); border-color: __CARAMEL__; color: __CREAM__;
}
.stButton button:focus-visible, .stDownloadButton button:focus-visible { outline: 2px solid #fff; outline-offset: 2px; }

/* nav buttons */
section[data-testid="stSidebar"] .stButton { width: 100%; }
section[data-testid="stSidebar"] .stButton button {
    width: 100%; min-height: 0; height: auto; padding: 9px 10px; border-radius: 12px;
    border: none; background: transparent; color: __MUTED__; box-shadow: none;
    justify-content: flex-start; text-align: left;
    transition: transform .25s, background .25s, color .25s;
}
section[data-testid="stSidebar"] .stButton button > div { justify-content: flex-start; width: 100%; }
section[data-testid="stSidebar"] .stButton button p {
    font-size: 13px; font-weight: 600; margin: 0; white-space: nowrap; color: inherit; display: flex; align-items: center;
}
section[data-testid="stSidebar"] .stButton button p::before {
    content: ""; flex: none; width: 17px; height: 17px; margin-right: 9px; background: currentColor;
    -webkit-mask-size: contain; mask-size: contain; -webkit-mask-repeat: no-repeat; mask-repeat: no-repeat;
    -webkit-mask-position: center; mask-position: center;
}
section[data-testid="stSidebar"] .stButton button:hover { background: rgba(255,255,255,.09); color: __CREAM__; transform: translateX(3px); }
section[data-testid="stSidebar"] .stButton button[kind="primary"],
section[data-testid="stSidebar"] .stButton button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(135deg, __CARAMEL_HI__, #CFC3FF) !important; color: __DEEP__ !important;
    box-shadow: 0 8px 20px rgba(__PINK_RGB__, .28), inset 0 0 0 1px rgba(255,255,255,.5);
    transform: none !important; animation: pop .45s cubic-bezier(.34,1.45,.5,1);
}
section[data-testid="stSidebar"] .stButton button[kind="primary"] p,
section[data-testid="stSidebar"] .stButton button[data-testid="stBaseButton-primary"] p { color: __DEEP__ !important; font-weight: 800; }
section[data-testid="stSidebar"] .stButton button[kind="primary"]:hover,
section[data-testid="stSidebar"] .stButton button[data-testid="stBaseButton-primary"]:hover { color: __DEEP__ !important; }

/* model cards */
.mc {
    display: flex; align-items: center; gap: 8px; margin-bottom: 6px; padding: 8px 10px; border-radius: 12px;
    background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.13); transition: transform .25s, background .25s;
}
.mc:hover { background: rgba(255,255,255,.12); transform: translateY(-2px); }
.mname { display: flex; align-items: center; gap: 6px; font-weight: 700; font-size: 13px; color: __CREAM__; }
.mname .dt { width: 7px; height: 7px; border-radius: 50%; background: __OK__; animation: ping 2.2s infinite; }
.mdesc { color: __MUTED__; font-size: 12px; margin-top: 1px; line-height: 1.25; }
.eq { margin-left: auto; display: flex; align-items: flex-end; gap: 2px; height: 14px; flex: none; }
.eq b { width: 3px; height: 100%; border-radius: 2px; background: linear-gradient(to top, __PINK__, __CARAMEL__); transform-origin: bottom; animation: eq 1s ease-in-out infinite alternate; }
.eq b:nth-child(2) { animation-delay: -.4s; }
.eq b:nth-child(3) { animation-delay: -.8s; }

/* ================= HEADER ================= */
.hdr { position: relative; padding-bottom: P(8); margin-bottom: P(14); animation: rise .55s both; }
.eb { display: flex; align-items: center; gap: P(10); font-size: P(14); letter-spacing: 1px; color: __MUTED__; text-transform: uppercase; }
.eb .ln { width: P(34); height: 1px; background: __PINK__; display: block; }
.main-title { font-family: 'Instrument Serif', Georgia, serif; font-style: italic; font-weight: 400; font-size: P(68); letter-spacing: P(-1); color: __CREAM__; line-height: 1; margin: P(12) 0 P(10) 0; white-space: nowrap; }
.main-subtitle { color: __MUTED__; font-size: P(18); max-width: P(560); line-height: 1.45; }

/* ================= CARDS (glass) ================= */
.gl {
    position: relative; background: rgba(255,255,255,.09); border: 1px solid rgba(255,255,255,.18); border-radius: P(18);
    padding: P(14) P(18) P(12) P(18); box-sizing: border-box; line-height: 1.3; backdrop-filter: blur(16px);
    transition: transform .3s, background .3s; animation: rise .55s both;
}
.gl:hover { transform: translateY(-3px); background: rgba(255,255,255,.13); }
.gl.bad { --vc: __BAD__; }
.gl.ok { --vc: __OK__; }
.gl.bad.gc {
    box-shadow: 0 0 0 1px rgba(__PINK_RGB__, .4), 0 10px 30px rgba(__PINK_RGB__, .22);
    animation: rise .55s both, alertglow 3s ease-in-out .6s infinite;
}
.g-res .gl:nth-child(2), .g-loc .gl:nth-child(2) { animation-delay: .08s; }
.g-res .gl:nth-child(3) { animation-delay: .16s; }
.ct { font-size: P(19); font-weight: 700; color: __CREAM__; line-height: 1.2; }
.cs { font-size: P(14); margin-top: P(3); color: __MUTED__; }
.vl { display: flex; align-items: center; gap: P(8); font-size: P(32); font-weight: 700; letter-spacing: P(-1); margin-top: P(12); line-height: 1.05; color: var(--vc); }
.gg { position: relative; height: P(9); background: rgba(0,0,0,.3); border-radius: P(8); margin: P(16) 0 P(8) 0; }
.gg .f { position: absolute; left: 0; top: 0; height: 100%; width: max(calc(var(--s) * 1%), 2px); background: var(--vc); border-radius: P(8); animation: grow 1.1s .3s both; }
.gg .t { position: absolute; top: P(-5); left: calc(var(--t) * 1%); width: 2px; height: P(19); margin-left: -1px; background: __CREAM__; }

.grid2 { display: grid; gap: P(14); margin-bottom: P(14); align-items: stretch; }
.g-res { grid-template-columns: 1fr 1fr 1fr; }
.g-loc { grid-template-columns: 1fr 1fr; }
.g-res .gl { min-height: P(215); }

.srow { display: flex; align-items: center; justify-content: space-between; gap: P(12); margin-top: P(8); font-size: P(15); color: __MUTED__; white-space: nowrap; font-variant-numeric: tabular-nums; }
.srow .v { font-weight: 700; color: __CREAM__; }
.ct + .srow { margin-top: P(14); }

.rhead { margin-bottom: P(16); animation: rise .55s both; }
.rtitle { font-family: 'Instrument Serif', Georgia, serif; font-style: italic; font-weight: 400; font-size: P(54); letter-spacing: P(-1); line-height: 1.02; color: __CREAM__; margin: P(10) 0 P(12) 0; }
.chip { display: inline-block; border: 1px solid rgba(__MUTED_RGB__, .8); border-radius: 20px; padding: P(4) P(12); font-size: P(12.5); letter-spacing: .5px; text-transform: uppercase; margin: 0 P(8) P(6) 0; color: __CREAM__; }

/* image frames (heatmap + overlay) */
.pic {
    position: relative; width: 100%; aspect-ratio: 4 / 3; max-height: P(420); margin-top: P(12); border-radius: P(12);
    overflow: hidden; border: 1px solid rgba(255,255,255,.2); box-shadow: 0 10px 24px rgba(10,5,40,.35); background: rgba(0,0,0,.2);
}
.pic img { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; display: block; transition: opacity .45s; }
.pic.cmp:hover .ov { opacity: 0; }
.tagorig { position: absolute; left: 8px; top: 8px; z-index: 2; padding: 2px 9px; border-radius: 12px; background: rgba(20,10,60,.65); font-size: 11px; opacity: 0; transition: opacity .4s; }
.pic.cmp:hover .tagorig { opacity: 1; }
.pic.cmp.on .ov { opacity: 0; }
.pic.cmp.on .tagorig { opacity: 1; }
.note { margin-top: P(6); font-size: P(13.5); line-height: 1.5; color: __MUTED__; max-width: P(900); }
.loader-note { font-size: 13px; color: __MUTED__; margin-bottom: 4px; }
.lgd { display: flex; align-items: center; gap: P(8); margin-top: P(10); font-size: P(12.5); color: __MUTED__; }
.lgd .bar { flex: 1; height: P(6); border-radius: P(6); background: linear-gradient(90deg, #150C3A, #3B2A9A, #8E7CFF, __PINK_HI__, __CREAM__); }

.vpill { display: inline-block; font-size: 13px; font-weight: 800; border-radius: 20px; padding: 4px 14px; color: __DEEP__; }
.vpill.bad { background: __BAD__; }
.vpill.ok { background: __OK__; }
.abt-t { font-size: P(18); font-weight: 700; color: __CARAMEL__; }
.abt-p { font-size: P(15); color: __MUTED__; line-height: 1.55; margin-top: P(6); }

/* ================= UPLOAD ROW ================= */
.upload-zone {
    height: P(160); border: 1.5px dashed rgba(__CARAMEL_RGB__, .75); border-radius: P(18); background: rgba(255,255,255,.08);
    backdrop-filter: blur(16px); display: flex; align-items: stretch; overflow: hidden;
    animation: rise .55s both, pulseb 3s ease-in-out .6s infinite;
}
.uz-l, .uz-r { display: flex; flex-direction: column; justify-content: center; gap: P(9); flex: none; padding: 0 P(18); }
.uz-l { width: P(150); }
.uz-r { width: P(215); border-left: 1px solid rgba(255,255,255,.14); }
.uz-c {
    flex: 1; border-left: 1px solid rgba(255,255,255,.14); display: flex; flex-direction: column; align-items: center;
    justify-content: center; gap: P(2); text-align: center; min-width: 0; padding: 0 P(10);
}
.uz-c svg { animation: bob 2.6s ease-in-out infinite; }
.fm { display: flex; align-items: center; gap: P(9); font-size: P(13.5); font-weight: 600; color: __CREAM__; white-space: nowrap; }
.fm b {
    width: P(36); height: P(36); border-radius: P(10); background: rgba(0,0,0,.25); border: 1px solid rgba(255,255,255,.16);
    display: flex; align-items: center; justify-content: center; font-size: P(12); color: __CARAMEL__; font-weight: 700; flex: none;
}
.ft { display: flex; align-items: center; gap: P(9); font-size: P(13.5); color: __MUTED__; line-height: 1.25; }
.upload-zone .ut { font-size: P(22); font-weight: 700; color: __CREAM__; white-space: nowrap; margin-top: P(2); }
.upload-zone .ud { font-size: P(14); color: __MUTED__; margin: P(3) 0 P(9) 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 100%; }
.upload-zone .ub { background: __CARAMEL__; color: __DEEP__; font-weight: 700; font-size: P(13); border-radius: 20px; padding: P(6) P(18); }

[data-testid="stFileUploader"] {
    margin-top: calc(-1 * P(160) - 1rem); height: P(160); opacity: 0; position: relative; z-index: 5;
}
[data-testid="stFileUploaderDropzone"] { height: P(160); padding: 0; }

.st-key-trusted_original [data-testid="stFileUploader"] { margin-top: 0; height: auto; opacity: 1; position: relative; z-index: 1; }
.st-key-trusted_original [data-testid="stFileUploaderDropzone"] {
    height: auto; padding: 12px 16px !important; background: rgba(255,255,255,.06) !important;
    border: 1px dashed rgba(255,255,255,.3) !important; border-radius: 16px !important;
}
.st-key-trusted_original [data-testid="stFileUploaderDropzoneInstructions"] * { color: __MUTED__ !important; }
.st-key-trusted_original [data-testid="stFileUploaderFileName"] { color: __CREAM__ !important; }
.st-key-trusted_original button { background: rgba(0,0,0,.25); border: 1px solid rgba(255,255,255,.16); color: __CREAM__; border-radius: 10px; }
.st-key-trusted_original [data-testid="stWidgetLabel"] p { color: __MUTED__; font-size: 14px; letter-spacing: .5px; }

.st-key-analyze_btn button {
    position: relative; overflow: hidden; width: 100%; height: P(58); border: none; border-radius: P(30);
    background: __CARAMEL__; box-shadow: none; transition: transform .25s, background .25s, box-shadow .25s;
}
.st-key-analyze_btn button::after {
    content: ""; position: absolute; top: 0; left: -60%; width: 40%; height: 100%; pointer-events: none;
    background: linear-gradient(100deg, transparent, rgba(255,255,255,.85), transparent); animation: shine 2.8s infinite;
}
.st-key-analyze_btn button p { color: __DEEP__; font-size: P(19); font-weight: 800; white-space: nowrap; }
.st-key-analyze_btn button:hover { background: __CARAMEL_HI__; border: none; transform: translateY(-2px); box-shadow: 0 12px 30px rgba(__PINK_RGB__, .45); }
.st-key-analyze_btn button:focus { box-shadow: none; }

/* ================= LOADER (steps) ================= */
.analysis-loader { background: rgba(255,255,255,.09); border: 1px solid rgba(255,255,255,.18); border-radius: P(18); padding: P(20) P(22); margin: 16px 0; backdrop-filter: blur(16px); }
.loader-title { font-size: 18px; font-weight: 700; color: __CREAM__; margin-bottom: 6px; }
.stp { display: flex; align-items: center; gap: 10px; padding: 6px 0; font-size: 14px; color: rgba(__MUTED_RGB__, .8); transition: color .3s; }
.stp .dt { display: grid; place-items: center; width: 22px; height: 22px; flex: none; border-radius: 50%; border: 1.5px solid rgba(__MUTED_RGB__, .4); color: transparent; }
.stp.act { color: __CREAM__; }
.stp.act .dt { border-color: rgba(__CARAMEL_RGB__, .25); border-top-color: __PINK__; animation: spin 1s linear infinite; }
.stp.done { color: __MUTED__; }
.stp.done .dt { background: __OK__; border-color: __OK__; color: #1d3d31; }
.loader-track { height: 4px; background: rgba(0,0,0,.3); border-radius: 10px; margin-top: 12px; overflow: hidden; }
.loader-bar { height: 100%; border-radius: 10px; background: linear-gradient(90deg, __CARAMEL__, __PINK__); }

/* ================= HISTORY / SETTINGS ================= */
div[data-testid="stVerticalBlockBorderWrapper"]:has(.rec-mark),
div[data-testid="stVerticalBlockBorderWrapper"]:has(.set-mark) {
    position: relative; overflow: hidden; background: rgba(255,255,255,.09); border: 1px solid rgba(255,255,255,.18) !important;
    border-radius: P(18); backdrop-filter: blur(16px);
}

/* keyed containers: history rows + settings panel */
[class*="st-key-rec_"], .st-key-set_panel {
    position: relative; overflow: hidden; background: rgba(__GLASS_RGB__, .72) !important;
    border: 1px solid rgba(255,255,255,.2) !important; border-radius: P(16) !important; backdrop-filter: blur(16px);
}
[class*="st-key-rec_"] > *, .st-key-set_panel > * { position: relative; z-index: 1; }
[class*="st-key-rec_"]::before {
    content: ""; position: absolute; z-index: 2; left: P(7); top: P(14); bottom: P(14); width: 3px; border-radius: 2px; background: __LINE__;
}
[class*="st-key-rec_bad_"]::before { background: __BAD__; }
[class*="st-key-rec_ok_"]::before { background: __OK__; }
[class*="st-key-history_pdf_"] { margin-top: P(10); }

/* summary strip, day headings, rows */
.hstats { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: P(12); margin: P(6) 0 P(14); }
.hst { background: rgba(__GLASS_RGB__, .72); border: 1px solid rgba(255,255,255,.18); border-radius: P(14); padding: P(10) P(16); backdrop-filter: blur(16px); animation: rise .55s both; }
.hst b { display: block; font-size: P(26); font-weight: 700; color: __CREAM__; line-height: 1.2; }
.hst span { font-size: P(13); color: __MUTED__; }
.hday { font-size: P(12); letter-spacing: 1px; text-transform: uppercase; color: __MUTED__; margin: P(14) 2px P(6) 2px; }
.hrow { display: grid; grid-template-columns: minmax(0, 1.5fr) minmax(0, 1fr) minmax(0, 1fr); gap: P(18); align-items: center; padding-left: P(8); }
.hfn { font-size: P(15); font-weight: 700; color: __CREAM__; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.hmeta { font-size: P(12.5); color: __MUTED__; margin-top: P(3); }
.hmh { display: flex; align-items: center; justify-content: space-between; gap: P(8); font-size: P(12); color: __MUTED__; }
.hmh .vpill { font-size: P(11.5); padding: P(2) P(10); }
.hsc { font-size: P(12); color: __MUTED__; margin-top: P(2); font-variant-numeric: tabular-nums; }
.gg.hg { height: P(6); margin: P(8) 0 P(6) 0; }
.gg.hg .t { top: P(-3); height: P(12); }
.drow { display: flex; justify-content: space-between; gap: P(16); padding: P(5) 0; font-size: P(14); color: __MUTED__; border-bottom: 1px solid rgba(255,255,255,.08); }
.drow .v { color: __CREAM__; font-weight: 600; text-align: right; word-break: break-all; }

/* filter controls + expander */
[data-testid="stTextInput"] [data-baseweb="input"] { background: rgba(255,255,255,.10) !important; border: 1px solid rgba(255,255,255,.28) !important; border-radius: 20px !important; }
[data-testid="stTextInput"] [data-baseweb="input"]:focus-within { border-color: __PINK_HI__ !important; box-shadow: 0 0 0 3px rgba(__PINK_RGB__, .30); }
[data-testid="stTextInput"] [data-baseweb="base-input"] { background: transparent !important; border-radius: 20px !important; }
[data-testid="stTextInput"] input { background: transparent !important; }
[data-testid="stTextInput"] input { color: __CREAM__ !important; -webkit-text-fill-color: __CREAM__; padding-left: P(14); }
[data-testid="stTextInput"] input::placeholder { color: __MUTED__ !important; -webkit-text-fill-color: __MUTED__; opacity: .9; }
[data-testid="stRadio"] label p { color: __CREAM__; font-size: P(14); }
[data-testid="stButtonGroup"] { gap: 6px; }
[data-testid="stBaseButton-segmented_control"], [data-testid="stBaseButton-segmented_controlActive"] {
    border-radius: 20px !important; border: 1px solid rgba(255,255,255,.28) !important; background: rgba(255,255,255,.08) !important;
    color: __CREAM__ !important; transition: background .2s, transform .2s;
}
[data-testid="stBaseButton-segmented_control"]:hover { background: rgba(255,255,255,.16) !important; }
[data-testid="stBaseButton-segmented_controlActive"] { background: linear-gradient(135deg, __CARAMEL_HI__, #CFC3FF) !important; color: __DEEP__ !important; border-color: transparent !important; }
[data-testid="stBaseButton-segmented_control"] p, [data-testid="stBaseButton-segmented_controlActive"] p { color: inherit !important; font-weight: 700; font-size: P(14); }
[data-testid="stBaseButton-segmented_control"]:focus-visible, [data-testid="stBaseButton-segmented_controlActive"]:focus-visible { outline: 2px solid #fff; outline-offset: 2px; }
[data-testid="stExpander"] details { background: rgba(0,0,0,.14) !important; border: 1px solid rgba(255,255,255,.16) !important; border-radius: P(12) !important; }
[data-testid="stExpander"] summary p { color: __CREAM__; font-weight: 600; font-size: P(14); }

/* ================= ANIMATIONS ================= */
@keyframes rise { from { opacity: 0; transform: translateY(14px); } }
@keyframes drift { 50% { transform: translate(10px, -18px) rotate(8deg); } }
@keyframes breathe { 50% { transform: scale(1.2); opacity: .6; } }
@keyframes floaty { 50% { transform: translateY(-14px); } }
@keyframes glowm { 50% { box-shadow: 0 6px 24px rgba(__PINK_RGB__, .8); } }
@keyframes sweep { 60%, 100% { left: 140%; } }
@keyframes shine { to { left: 130%; } }
@keyframes ping { 0% { box-shadow: 0 0 0 0 rgba(__OK_RGB__, .7); } 100% { box-shadow: 0 0 0 7px rgba(__OK_RGB__, 0); } }
@keyframes eq { from { transform: scaleY(.25); } to { transform: scaleY(1); } }
@keyframes pop { 0% { transform: scale(.94); } 100% { transform: scale(1); } }
@keyframes pulseb { 50% { border-color: rgba(__CARAMEL_RGB__, .3); } }
@keyframes bob { 50% { transform: translateY(-5px); } }
@keyframes spin { to { transform: rotate(360deg); } }
@keyframes alertglow { 50% { box-shadow: 0 0 0 1px rgba(__PINK_RGB__, .7), 0 10px 38px rgba(__PINK_RGB__, .42); } }
@keyframes grow { from { width: 0; } }

@media (max-width: 900px) {
    .g-res, .g-loc { grid-template-columns: 1fr; }
    .hrow { grid-template-columns: 1fr; }
    .hstats { grid-template-columns: 1fr; }
}
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after { animation-duration: .001s !important; animation-iteration-count: 1 !important; transition: none !important; }
}
/* force the fonts onto Streamlit's own text elements */
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea,
.stApp button, .stApp select, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
[data-testid="stMarkdownContainer"], [data-testid="stWidgetLabel"],
[data-testid="stCaptionContainer"] {
    font-family: 'Bricolage Grotesque', 'Segoe UI', sans-serif !important;
}
.main-title, .rtitle, .brand-title {
    font-family: 'Instrument Serif', Georgia, serif !important;
}
</style>
"""
st.markdown(f"<style>{font_face_css()}</style>", unsafe_allow_html=True)
st.markdown(scale(pal(CSS)), unsafe_allow_html=True)
st.markdown(f"<style>{NAV_ICON_CSS}</style>", unsafe_allow_html=True)

THEME = """<style>
.stApp{background:#673DE6}
.stApp::before{width:45%;height:560px;right:0;top:130px;border-radius:0;background:#452299;animation:sway 9s ease-in-out infinite;
clip-path:polygon(0 0,76% 0,100% 22%,100% 58%,67% 58%,100% 90%,100% 100%,0 100%,0 58%,33% 58%,0 26%)}
.stApp::after,section[data-testid="stSidebar"]{display:none!important}
.block-container{max-width:1280px;padding-top:0}
.strip{overflow:hidden;white-space:nowrap;background:#D92D35;color:#fff;font-weight:700;padding:8px 0;margin:0 calc(50% - 50vw)}
.strip div{display:inline-block;animation:run 25s linear infinite}.strip span{padding:0 28px}
.st-key-topbar{background:#fff;border-radius:18px;padding:10px 18px}
.brand{color:#1A1A1F;font-size:22px;font-weight:800}
.st-key-topbar button{border:0;color:#1A1A1F}.st-key-topbar button:hover{background:#EEEAFB;color:#1A1A1F}
.st-key-topbar button[data-testid="stBaseButton-primary"]{background:#1A1A1F;color:#fff}
.gw{position:static;font-size:clamp(60px,13vw,170px);height:.85em;margin-bottom:-.35em;color:rgba(255,255,255,.16);animation:drift 8s ease-in-out infinite}
.hero{position:relative;height:480px;text-align:center}
.hero .word{font-size:clamp(70px,18vw,230px);font-weight:800;color:#fff;line-height:1}
.layer{position:absolute;left:calc(50% - 150px);width:300px;height:180px;animation:float 6s ease-in-out infinite}
.layer i{display:block;height:100%;border:2px solid #fff;border-radius:22px;transform:rotateX(58deg) rotateZ(-30deg)}
.lens{position:absolute;left:55%;top:290px;width:150px;animation:mag 7s ease-in-out infinite}
.hero h1{position:absolute;left:0;bottom:0;color:#fff;font-size:40px;text-align:left}
.gl,.gl:hover,.hst,[class*="st-key-rec_"],.st-key-set_panel{background:#fff!important;color:#1A1A1F}
.gl,.hst{animation:rise .7s both,float 6s ease-in-out 1s infinite}
[class*="st-key-rec_"]{animation:rise .7s both,float 7s ease-in-out 1s infinite}
.st-key-set_panel{animation:rise .7s both;padding:18px}
.gl.bad.gc{animation:rise .7s both,alertglow 3s ease-in-out infinite}
.gl.ok{--vc:#0B7A53}.gl.bad{--vc:#C8102E}
.ct,.srow,.srow .v,.cs,.hst b,.hst span,.hfn,.hmeta,.hmh,.hsc,.drow,.drow .v,.abt-t,.abt-p,.gl .lgd{color:#1A1A1F!important}
.st-key-set_panel p,.st-key-set_panel h3,[class*="st-key-rec_"] summary p{color:#1A1A1F!important}
.gg{background:#E9E5F8}.gg .t{background:#1A1A1F}.vpill{color:#fff}
[class*="st-key-rec_"] button{background:#452299;color:#fff;border:0}
[class*="st-key-rec_"] [data-testid="stExpander"] details{background:#F4F2FC!important}
.pic{max-height:none;background:#E9E5F8}
.g-loc .pic::after{content:"";position:absolute;left:0;right:0;height:3px;background:#673DE6;box-shadow:0 0 16px 4px #8C6BFF;pointer-events:none;animation:scan 2.8s ease-in-out infinite alternate}
@keyframes run{to{transform:translateX(-50%)}}@keyframes sway{50%{translate:-30px 0}}
@keyframes drift{50%{transform:translateX(45px)}}@keyframes float{50%{translate:0 -10px}}
@keyframes mag{50%{transform:translate(-70px,30px)}}@keyframes scan{from{top:5%}to{top:93%}}
@media(max-width:700px){.lens{left:60%;width:100px}.hero h1{font-size:28px}}
@media(prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important}}
/* banner at top, navbar fixed below it with a gap */
.strip{position:fixed;top:0;left:0;right:0;margin:0;height:42px;box-sizing:border-box;z-index:1001}
.st-key-topbar{position:fixed!important;top:54px;left:50%;transform:translateX(-50%);width:min(1216px,calc(100% - 32px))!important;z-index:1000;box-shadow:0 8px 24px rgba(20,8,70,.3)}
.block-container{padding-top:140px!important}
@media(max-width:640px){.st-key-topbar{position:relative!important;top:0;left:0;transform:none;width:100%!important}.block-container{padding-top:54px!important}}
/* white cards with moving zigzag line */
.gl,.hst,[class*="st-key-rec_"],.st-key-set_panel{position:relative;overflow:hidden;padding-bottom:70px!important}
.gl>*,.hst>*{position:relative;z-index:1}
.gl::after,.hst::after,[class*="st-key-rec_"]::after,.st-key-set_panel::after{content:"";position:absolute;left:12px;right:12px;bottom:6px;height:60px;pointer-events:none;background:url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A//www.w3.org/2000/svg%22%20viewBox%3D%220%200%20400%20105%22%20preserveAspectRatio%3D%22none%22%3E%3Cstyle%3E.m%7Bstroke-dasharray%3A28%2072%3Banimation%3Az%203s%20linear%20infinite%7D%40keyframes%20z%7Bto%7Bstroke-dashoffset%3A-100%7D%7D%40media%28prefers-reduced-motion%3Areduce%29%7B.m%7Banimation%3Anone%7D%7D%3C/style%3E%3Cdefs%3E%3ClinearGradient%20id%3D%22g%22%20gradientUnits%3D%22userSpaceOnUse%22%20x1%3D%220%22%20x2%3D%22400%22%3E%3Cstop%20stop-color%3D%22%23C9B6FF%22/%3E%3Cstop%20offset%3D%22.45%22%20stop-color%3D%22%239B10D8%22/%3E%3Cstop%20offset%3D%22.75%22%20stop-color%3D%22%23E8217A%22/%3E%3Cstop%20offset%3D%221%22%20stop-color%3D%22%23FF7A2F%22/%3E%3C/linearGradient%3E%3C/defs%3E%3Cg%20fill%3D%22none%22%20stroke%3D%22url%28%23g%29%22%20stroke-width%3D%225%22%20stroke-linecap%3D%22round%22%3E%3Cpath%20opacity%3D%22.35%22%20d%3D%22M4%2092%20L70%2062%20Q80%2058%2084%2068%20L96%2090%20Q100%2098%20108%2090%20L165%2045%20Q175%2038%20180%2050%20L192%2078%20Q197%2088%20206%2080%20L268%2030%20Q278%2022%20283%2034%20L294%2062%20Q299%2072%20308%2064%20L396%2012%22/%3E%3Cpath%20class%3D%22m%22%20pathLength%3D%22100%22%20d%3D%22M4%2092%20L70%2062%20Q80%2058%2084%2068%20L96%2090%20Q100%2098%20108%2090%20L165%2045%20Q175%2038%20180%2050%20L192%2078%20Q197%2088%20206%2080%20L268%2030%20Q278%2022%20283%2034%20L294%2062%20Q299%2072%20308%2064%20L396%2012%22/%3E%3C/g%3E%3C/svg%3E") center/100% 100% no-repeat}
.gl .ct,.gl .abt-t,.hst b{color:#1B1250!important}
.help .gl{display:grid;grid-template-columns:52px 1fr;column-gap:16px;align-content:start}
.help .ico{grid-row:span 2;width:52px;height:52px;border-radius:12px;background:#2E1A78;display:grid;place-items:center}
/* center the TrueLens name in the navbar */
.st-key-topbar [data-testid="stMarkdownContainer"]{margin-bottom:0!important}
.st-key-topbar .brand{display:flex;align-items:center;height:40px;line-height:1}
</style>"""
st.markdown(THEME, unsafe_allow_html=True)

# Sliders/radios take Streamlit's primary colour. With .streamlit/config.toml (primaryColor = pink)
# nothing else is needed. Without it, fall back to the old hue-rotate trick so nothing turns default red.
try:
    _theme_primary = (st.get_option("theme.primaryColor") or "").lower()
except Exception:
    _theme_primary = ""
if _theme_primary != PAL["PINK"].lower():
    st.markdown(
        '<style>[data-testid="stSlider"] [data-baseweb="slider"] '
        "{ filter: hue-rotate(330deg) saturate(1.25) brightness(1.1); }</style>",
        unsafe_allow_html=True,
    )

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
# (button text, page name used by the app, button key)
NAV = [
    ("Home", "Home", "nav_home"),
    ("History", "Analysis History", "nav_hist"),
    ("About", "About", "nav_about"),
    ("Settings", "Settings", "nav_set"),
]


def go(page_name):
    st.session_state.page = page_name


words = "".join(f"<span>✦ {w}</span>" for w in ["JPEG", "PNG", "TIFF", "UniFD", "TruFor", "SHA-256", "EXIF metadata", "PDF report"])
st.markdown(f'<div class="strip"><div>{words}{words}</div></div>', unsafe_allow_html=True)

with st.container(key="topbar"):
    cols = st.columns([3, 1, 1, 1, 1], vertical_alignment="center")
    cols[0].markdown('<div class="brand">⬢ Digital Image Forensics</div>', unsafe_allow_html=True)
    for col, (text, page_name, key) in zip(cols[1:], NAV):
        col.button(
            text,
            key=key,
            type="primary" if st.session_state.page == page_name else "secondary",
            on_click=go,
            args=(page_name,),
            use_container_width=True,
        )

selected_page = st.session_state.page

# --------------------------------------------------
# MAIN PAGE
# --------------------------------------------------

def restore_default_settings():
    st.session_state.unifd_threshold = 0.50
    st.session_state.trufor_threshold = 0.20
    st.session_state.cfg_unifd = 0.50
    st.session_state.cfg_trufor = 0.20


def save_thresholds():
    st.session_state.cfg_unifd = st.session_state.unifd_threshold
    st.session_state.cfg_trufor = st.session_state.trufor_threshold


if selected_page == "Home":

    st.markdown('<div class="hero"><div class="word">VERIFY</div><div class="layer" style="top:280px;animation-delay:-2s"><i style="background:rgba(255,255,255,.3)"></i></div><div class="layer" style="top:220px;animation-delay:-1s"><i style="background:rgba(190,215,255,.65)"></i></div><div class="layer" style="top:150px;animation-delay:0s"><i style="background:linear-gradient(135deg,#fff,#8C6BFF 45%,#2F1C6A)"></i></div><svg class="lens" viewBox="0 0 100 100" fill="rgba(255,255,255,.2)" stroke="#fff" stroke-width="6" stroke-linecap="round"><circle cx="40" cy="40" r="32"/><path d="M64 64l28 28"/></svg><h1>Check any image</h1></div>', unsafe_allow_html=True)

    # ---------- Upload row ----------
    up_col = st.container()

    with up_col:
        panel = st.empty()

        uploaded_file = st.file_uploader(
            "Upload an image",
            type=["jpg", "jpeg", "png", "tif", "tiff"],
            label_visibility="collapsed",
        )

        trusted_original = st.file_uploader(
            "Upload trusted original image (optional, for SHA-256 comparison)",
            type=["jpg", "jpeg", "png", "tif", "tiff"],
            key="trusted_original",
        )

        desc = (
            f"Selected: {_esc(uploaded_file.name)}"
            if uploaded_file is not None
            else "Drag and drop here, or click to browse"
        )

        panel.markdown(
            html(
                f"""
                <div class="upload-zone">
                    <div class="uz-l">
                        <div class="fm"><b>JPG</b>JPEG</div>
                        <div class="fm"><b>PNG</b>Lossless</div>
                        <div class="fm"><b>TIF</b>TIFF</div>
                    </div>
                    <div class="uz-c">
                        {ic("cloud", 34, CARAMEL, 1.8)}
                        <div class="ut">Upload an image</div>
                        <div class="ud">{desc}</div>
                        <div class="ub">Browse files</div>
                    </div>
                    <div class="uz-r">
                        <div class="ft">{ic("shield", 18, CARAMEL, 2)}Runs on your machine</div>
                        <div class="ft">{ic("brain", 18, CARAMEL, 2)}UniFD and TruFor in one run</div>
                        <div class="ft">{ic("file", 18, CARAMEL, 2)}PDF report per image</div>
                    </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

        if uploaded_file is not None and trusted_original is not None:

            uploaded_hash = hashlib.sha256(uploaded_file.getvalue()).hexdigest()
            trusted_hash = hashlib.sha256(trusted_original.getvalue()).hexdigest()

            if uploaded_hash == trusted_hash:
                st.success("MATCH — Both files are byte-for-byte identical.")
            else:
                st.warning(
                    "MISMATCH — The files are different. "
                    "This does not automatically mean manipulation."
                )

    # ---------- Centered Analyze Button ----------
    left_space, center_button, right_space = st.columns([1, 2, 1])

    with center_button:
        analyze_clicked = st.button(
            "Analyze image",
            key="analyze_btn",
            use_container_width=True,
        )

    # ---------- Data ----------
    if uploaded_file is None:
        st.session_state.model_results = None
        if analyze_clicked:
            st.warning("Please upload an image first.")
        else:
            st.info("Upload an image, then click Analyze image.")
        cards = "".join(
            f'<div class="gl"><div class="ico"><svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{d}</svg></div><div class="abt-t">{a}</div><div class="abt-p">{b}</div></div>'
            for d, a, b in [
                ('<rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="9" cy="9" r="2"/><path d="m21 15-5-5L5 21"/>', "Upload any image", "JPEG, PNG or TIFF."),
                ('<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/>', "Two models, one run", "UniFD checks for AI generation. TruFor finds edited regions."),
                ('<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M8 18v-3M12 18v-7M16 18v-5"/>', "A report to keep", "Scores and file hash in a PDF."),
            ]
        )
        st.markdown(f'<h3>How can Digital Image Forensics help?</h3><div class="grid2 g-res help">{cards}</div>', unsafe_allow_html=True)
        st.stop()

    file_id = hashlib.sha256(uploaded_file.getvalue()).hexdigest()

    # Clear old results if the image was changed
    saved = st.session_state.model_results
    if saved is not None and saved["file_id"] != file_id:
        st.session_state.model_results = None

    # Placeholder for the dashboard
    dash = st.container()

    try:
        img, info = load_image(uploaded_file)
    except Exception as e:
        st.error(f"Could not open the image: {e}")
        st.stop()


    # Run both models only when Analyze is clicked
    if analyze_clicked:
        st.session_state.model_results = None

        # Custom animated loading panel
        loading_panel = st.empty()

        def show_analysis_loader(message):
            loading_panel.markdown(loader_html(message), unsafe_allow_html=True)

        try:
            start = time.perf_counter()

            show_analysis_loader("Preparing image for forensic analysis...")

            show_analysis_loader("Checking for AI-generated content...")
            unifd_results = run_unifd_analysis(img)

            show_analysis_loader("Analyzing image manipulation and alterations...")
            trufor_results = run_trufor_analysis(
                img,
                uploaded_file.getvalue(),
                info["fmt"]
            )

            total_time = time.perf_counter() - start

            st.session_state.model_results = {
                "file_id": file_id,
                "unifd": unifd_results,
                "trufor": trufor_results,
                "time": total_time,
            }

            st.session_state.run += 1

            save_history({
                "filename": info["name"],
                "date": time.strftime("%Y-%m-%d %H:%M:%S"),
                "file_id": file_id,
                "dimensions": info["dims"],
                "format": info["fmt"],
                "size": info["size"],
                "camera": info["camera"],
                "date_taken": info["date_taken"],

                "unifd_threshold": float(st.session_state.cfg_unifd),
                "trufor_threshold": float(st.session_state.cfg_trufor),

                "unifd_score": float(unifd_results["fake_score"]),
                "unifd_label": (
                    "AI-GENERATED"
                    if unifd_results["fake_score"] >= st.session_state.cfg_unifd
                    else "REAL CLASS"
                ),
                "trufor_score": float(trufor_results["score"]),
                "trufor_label": (
                    "FLAGGED"
                    if trufor_results["score"] >= st.session_state.cfg_trufor
                    else "NOT FLAGGED"
                ),
                "processing_time": float(total_time),
            })

            loading_panel.empty()

            st.toast("Analysis complete.", icon="✅")

        except Exception as e:
            loading_panel.empty()
            print(f"Analysis failed: {e}")
            st.error(
                "Analysis could not be completed. "
                "Please check the terminal for technical details."
            )


    # ---------- Display Real Model Results ----------
    if st.session_state.model_results is not None:

        results = st.session_state.model_results
        uni = results["unifd"]
        tru = results["trufor"]

        uni_threshold = st.session_state.cfg_unifd
        tru_threshold = st.session_state.cfg_trufor

        uni_label = (
            "AI-GENERATED"
            if uni["fake_score"] >= uni_threshold
            else "REAL CLASS"
        )

        tru_label = (
            "FLAGGED"
            if tru["score"] >= tru_threshold
            else "NOT FLAGGED"
        )

        uni_flag = uni["fake_score"] >= uni_threshold
        tru_flag = tru["score"] >= tru_threshold

        if tru_flag and uni_flag:
            headline = "Manipulation and AI generation detected"
        elif tru_flag:
            headline = "Manipulation detected"
        elif uni_flag:
            headline = "AI-generated image detected"
        else:
            headline = "No issues flagged"

        dash.markdown(
            html(
                f"""
                <div class="gw">RESULT</div>
                <div class="rhead">
                    <div class="eb">02 <span class="ln"></span> Result · {_esc(info["name"])}</div>
                    <div class="rtitle">{headline}</div>
                    <div>
                        <span class="chip">UniFD · {LABELS[uni_label]}</span>
                        <span class="chip">TruFor · {LABELS[tru_label]}</span>
                        <span class="chip">{results["time"]:.2f} sec</span>
                    </div>
                </div>

                <div class="grid2 g-res">

                    {verdict_card("UniFD analysis", "AI-generated image detection", uni_label, uni["fake_score"], uni_threshold, uni["raw_output"])}

                    {verdict_card("TruFor analysis", "Image manipulation detection", tru_label, tru["score"], tru_threshold)}

                    <div class="gl">
                        <div class="ct">Analysis summary</div>
                        <div class="srow">
                            <span>Image</span>
                            <span class="v">{info["dims"]}</span>
                        </div>
                        <div class="srow">
                            <span>Format</span>
                            <span class="v">{info["fmt"]}</span>
                        </div>
                        <div class="srow">
                            <span>File size</span>
                            <span class="v">{info["size"]}</span>
                        </div>
                        <div class="srow">
                            <span>Total time</span>
                            <span class="v">{results["time"]:.2f} sec</span>
                        </div>
                    </div>

                </div>
                """
            ),
            unsafe_allow_html=True,
        )

        # ---------- TruFor Localization Results ----------

        # small copy of the original (shown when you hover over the overlay)
        preview = img.copy()
        preview.thumbnail((640, 640))
        orig_src = to_b64(preview)
        ar = f"{img.width} / {img.height}"
        orig_on = bool(st.session_state.get("show_orig", False))

        dash.markdown(
            html(
                f"""
                <div class="grid2 g-loc">

                    <div class="gl">
                        <div class="ct">Localization heatmap</div>
                        <div class="cs">TruFor manipulation response</div>
                        <div class="pic" style="aspect-ratio:{ar}">
                            <img src="{tru["heatmap"]}" alt="TruFor localization heatmap" />
                        </div>
                        <div class="lgd"><span>Low</span><div class="bar"></div><span>High</span></div>
                    </div>

                    <div class="gl">
                        <div class="ct">Localization overlay</div>
                        <div class="cs">Heatmap over the uploaded image</div>
                        <div class="pic cmp{' on' if orig_on else ''}" style="aspect-ratio:{ar}">
                            <img src="{orig_src}" alt="Original image" />
                            <img class="ov" src="{tru["overlay"]}" alt="TruFor localization overlay" />
                            <span class="tagorig">Original</span>
                        </div>
                        <div class="lgd" style="justify-content:center">Hover the image, or use the switch below, to see the original</div>
                    </div>

                </div>
                """
            ),
            unsafe_allow_html=True,
        )

        report = make_pdf([
            "Digital Image Forensics Report",
            "",
            f"Filename: {info['name']}",
            f"UniFD Result: {uni_label} (score {uni['fake_score']:.6f}, threshold {uni_threshold:.2f})",
            f"TruFor Status: {tru_label} (score {tru['score']:.6f}, threshold {tru_threshold:.2f})",
            f"Image: {info['dims']} {info['fmt']} {info['size']}",
            "SHA-256:",
            results["file_id"],
            "",
            "Note: Model scores are not calibrated probabilities.",
        ])
        dash.download_button("Download PDF", report, "analysis_report.pdf", "application/pdf")

        dash.toggle("Show original image (compare without the overlay)", key="show_orig")
        dash.markdown(
            '<div class="note">Scores are model estimates, not calibrated probabilities, and a flag on its '
            "own does not prove an image was manipulated. Treat the result as one piece of evidence.</div>",
            unsafe_allow_html=True,
        )


# --------------------------------------------------
# OTHER NAVIGATION PAGES
# --------------------------------------------------


elif selected_page == "Analysis History":
    history = load_history()

    st.markdown(
        page_head(
            "03",
            f"{len(history)} saved analyses",
            "Analysis history",
            "HISTORY",
        ),
        unsafe_allow_html=True,
    )

    if not history:
        st.info("No analysis records found. Analyze an image to create your first record.")

    else:
        # ---------- Summary strip ----------
        total_count = len(history)
        flagged_count = sum(1 for r in history if record_flagged(r))
        avg_time = sum(float(r.get("processing_time", 0) or 0) for r in history) / total_count

        st.markdown(
            html(
                f"""
                <div class="hstats">
                    <div class="hst"><b>{total_count}</b><span>Total analyses</span></div>
                    <div class="hst"><b>{flagged_count}</b><span>Flagged by either model</span></div>
                    <div class="hst"><b>{avg_time:.1f} sec</b><span>Average time</span></div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

        # ---------- Search and filter ----------
        f1, f2 = st.columns([2, 3])
        with f1:
            search_query = st.text_input(
                "Search by filename",
                placeholder="Search by filename",
                label_visibility="collapsed",
                key="hist_search",
            )
        with f2:
            if hasattr(st, "segmented_control"):
                status_filter = (
                    st.segmented_control(
                        "Show",
                        ["All", "Flagged", "Not flagged"],
                        default="All",
                        label_visibility="collapsed",
                        key="hist_filter",
                    )
                    or "All"
                )
            else:  # older Streamlit versions
                status_filter = st.radio(
                    "Show",
                    ["All", "Flagged", "Not flagged"],
                    horizontal=True,
                    label_visibility="collapsed",
                    key="hist_filter",
                )

        shown = 0
        last_day = None

        for index, record in enumerate(history):

            if not record_matches(record, search_query, status_filter):
                continue
            shown += 1

            # day heading
            day_label = history_day_label(record.get("date", ""))
            if day_label != last_day:
                st.markdown(f'<div class="hday">{_esc(day_label)}</div>', unsafe_allow_html=True)
                last_day = day_label

            flagged = record_flagged(record)
            rec_date = str(record.get("date", ""))
            rec_time = rec_date[11:16]
            rec_dims = record.get("dimensions", "—")
            rec_fmt = record.get("format", "—")
            rec_size = record.get("size", "—")
            rec_pt = float(record.get("processing_time", 0) or 0)

            uni_cell = history_model_cell(
                "UniFD",
                record.get("unifd_label", ""),
                float(record.get("unifd_score", 0) or 0),
                float(record.get("unifd_threshold", 0.50)),
            )
            tru_cell = history_model_cell(
                "TruFor",
                record.get("trufor_label", ""),
                float(record.get("trufor_score", 0) or 0),
                float(record.get("trufor_threshold", 0.20)),
            )

            row_html = html(
                f"""
                <div class="hrow">
                    <div>
                        <div class="hfn">{_esc(str(record.get("filename", "")))}</div>
                        <div class="hmeta">{_esc(rec_time)} · {_esc(str(rec_dims))} · {_esc(str(rec_fmt))} · {rec_pt:.2f} sec</div>
                    </div>
                    {uni_cell}
                    {tru_cell}
                </div>
                """
            )

            history_pdf = make_pdf([
                "Digital Image Forensics Report",
                "",
                f"Filename: {record['filename']}",
                f"Analysis Date: {record['date']}",
                f"UniFD Result: {record['unifd_label']}",
                f"UniFD Fake Score: {record['unifd_score']:.6f}",
                f"UniFD Threshold: {record.get('unifd_threshold', 0.50)}",
                f"TruFor Status: {record['trufor_label']} (threshold {record.get('trufor_threshold', 0.20)})",
                f"TruFor Detection Score: {record['trufor_score']:.6f}",
                f"Processing Time: {record['processing_time']:.2f} sec",
                f"Image Dimensions: {record['dimensions']}",
                f"Image Format: {record['format']}",
                f"Camera Info: {record['camera']}",
                f"Date Taken: {record['date_taken']}",
                f"File Size: {record['size']}",
                "SHA-256:",
                record['file_id'],
                "Integrity: not verified against a trusted original.",
                "",
                "Note: Model scores are not calibrated probabilities.",
                "TruFor responses alone do not prove image manipulation.",
            ])

            with st.container(border=True, key=f"rec_{'bad' if flagged else 'ok'}_{index}"):

                row_col, pdf_col = st.columns([6, 1])

                with row_col:
                    st.markdown(row_html, unsafe_allow_html=True)

                with pdf_col:
                    st.download_button(
                        label="Download PDF",
                        data=history_pdf,
                        file_name=f"analysis_{index + 1}_report.pdf",
                        mime="application/pdf",
                        key=f"history_pdf_{index}",
                        use_container_width=True,
                    )

                with st.expander("Details"):
                    detail_rows = [
                        ("Dimensions", rec_dims),
                        ("Format", rec_fmt),
                        ("File size", rec_size),
                        ("Camera", record.get("camera", "Not available")),
                        ("Date taken", record.get("date_taken", "Not available")),
                        ("UniFD threshold", f"{float(record.get('unifd_threshold', 0.50)):.2f}"),
                        ("TruFor threshold", f"{float(record.get('trufor_threshold', 0.20)):.2f}"),
                        ("SHA-256", record.get("file_id", "—")),
                    ]
                    st.markdown(
                        html(
                            "".join(
                                f'<div class="drow"><span>{_esc(str(k))}</span>'
                                f'<span class="v">{_esc(str(v))}</span></div>'
                                for k, v in detail_rows
                            )
                        ),
                        unsafe_allow_html=True,
                    )

        if shown == 0:
            st.info("No records match your filters.")


elif selected_page == "About":
    st.markdown(
        page_head(
            "04",
            "Project",
            "About the system",
            "ABOUT",
            "An AI-powered digital image forensics system. It checks one image with two models and saves every result.",
        ),
        unsafe_allow_html=True,
    )
    st.markdown(
        html(
            """
            <div class="grid2" style="grid-template-columns:1fr 1fr;max-width:P(760);margin-top:P(14)">
                <div class="gl"><div class="abt-t">UniFD</div><div class="abt-p">Detects AI-generated images.</div></div>
                <div class="gl"><div class="abt-t">TruFor</div><div class="abt-p">Detects and localizes possible image manipulation.</div></div>
                <div class="gl"><div class="abt-t">Metadata</div><div class="abt-p">Reads camera and capture details from the file.</div></div>
                <div class="gl"><div class="abt-t">SHA-256</div><div class="abt-p">Checks file integrity against a trusted original.</div></div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )



elif selected_page == "Settings":
    st.markdown(
        page_head(
            "05",
            "Model configuration",
            "System settings",
            "SETTINGS",
        ),
        unsafe_allow_html=True,
    )

    if "unifd_threshold" not in st.session_state:
        st.session_state.unifd_threshold = st.session_state.cfg_unifd
    if "trufor_threshold" not in st.session_state:
        st.session_state.trufor_threshold = st.session_state.cfg_trufor

    with st.container(border=True, key="set_panel"):

        st.markdown('<span class="set-mark"></span>', unsafe_allow_html=True)

        st.markdown("### Model Configuration")

        st.write("UniFD Detection Threshold")
        unifd_threshold = st.slider(
            "UniFD Threshold",
            min_value=0.0,
            max_value=1.0,
            step=0.01,
            key="unifd_threshold",
            on_change=save_thresholds,
        )
        st.caption("Images scoring at or above this value are labelled AI-generated. Lower = more sensitive.")

        st.write("TruFor Detection Threshold")
        trufor_threshold = st.slider(
            "TruFor Threshold",
            min_value=0.0,
            max_value=1.0,
            step=0.01,
            key="trufor_threshold",
            on_change=save_thresholds,
        )
        st.caption("Images scoring at or above this value are flagged for possible manipulation. Default 0.20. Raise it if too many images are flagged.")

        st.button(
            "Restore Default Settings",
            on_click=restore_default_settings,
        )