import base64
import hashlib
import html
import json
import os
import subprocess
import sys
import tempfile
import uuid
from datetime import datetime, timedelta
from pathlib import Path

import streamlit as st

# Ensure ai-service is on the path when launched from project root
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
VENV_PYTHON = PROJECT_ROOT / "env" / "Scripts" / "python.exe"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from services.disease_info import CLASS_NAMES, DISEASE_INFO
from services.env_config import get_llm_api_key, load_app_env
from ui_assets import corner_leaves, disease_image, hero_background, logo_img, slugify

load_app_env()

APP_NAME = "TeaCare AI"
APP_TAGLINE = "Tea Plant Health Assistant"
LOW_CONFIDENCE = 0.60
DISEASES = [n for n in CLASS_NAMES if n != "Healthy leaf"]
RISK = {
    "High": ("high", "High Risk"),
    "Moderate": ("moderate", "Moderate Risk"),
    "None": ("none", "Healthy"),
}
# Words people use for each condition, for spotting it in a chat question.
ALIASES = {
    "Tea algal leaf spot": ["algal", "red rust"],
    "Brown Blight": ["brown blight"],
    "Gray Blight": ["gray blight", "grey blight"],
    "Helopeltis": ["helopeltis", "tea mosquito"],
    "Red spider": ["red spider", "spider mite"],
    "Green mirid bug": ["mirid"],
}

st.set_page_config(
    page_title=f"{APP_NAME} · {APP_TAGLINE}",
    page_icon="🍃",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ---------------------------------------------------------------------------
# Small HTML helpers
# ---------------------------------------------------------------------------
def icon(name: str, cls: str = "") -> str:
    return f'<span class="msr {cls}">{name}</span>'


def risk_badge(severity: str) -> str:
    cls, label = RISK.get(severity, ("moderate", severity))
    ic = "verified" if cls == "none" else "shield"
    return f'<span class="risk {cls}">{icon(ic)}{label}</span>'


def page_header(ic: str, title_html: str, subtitle: str, banner: bool = False, square: bool = False) -> None:
    head = (
        f'<div class="page-head"><div class="bubble{" square" if square else ""}">{icon(ic, "fill")}</div>'
        f'<div><h1>{title_html}</h1><div class="page-sub">{subtitle}</div></div></div>'
    )
    st.html(f'<div class="page-banner">{head}</div>' if banner else head)


def how_it_works(compact: bool = False) -> None:
    steps = [
        ("photo_camera", "Take a Photo", "Capture a clear photo of a tea leaf in good light."),
        ("auto_awesome", "Get a Diagnosis", "Our AI checks the leaf for common diseases and pests."),
        ("health_and_safety", "Take Action", "See symptoms and treatment, and ask the tea expert for more advice."),
    ]
    chev = '<span class="msr chev">chevron_right</span>'
    cards = chev.join(
        f'<div class="step{" card" if compact else ""}"><div class="ic">{icon(ic)}</div><div>'
        f'<div class="t"><b>{i}.</b> {t}</div><div class="d">{d}</div></div></div>'
        for i, (ic, t, d) in enumerate(steps, start=1)
    )
    if compact:
        st.html(
            f'<div class="how loose"><div class="how-title">{logo_img(height=34)}<div><h2>How It Works</h2>'
            f'<div class="sub">Get a diagnosis and expert guidance in three simple steps.</div></div></div>{cards}</div>'
        )
    else:
        st.html(
            '<div class="card how"><div><h2>How It Works</h2><div class="sub">Get a diagnosis and expert '
            f'guidance in three simple steps.</div></div><div class="vr"></div>{cards}</div>'
        )


def inject_css() -> None:
    css = (APP_DIR / "assets" / "style.css").read_text(encoding="utf-8")
    hero = (
        "linear-gradient(90deg, rgba(10,38,13,.82) 0%, rgba(10,38,13,.55) 40%, "
        f"rgba(10,38,13,.08) 66%, rgba(10,38,13,0) 100%), {hero_background()}"
    )
    dynamic = (
        f".st-key-hero {{ background-image: {hero}; }}\n"
        f".page-banner::after {{ background-image: {hero_background()}; }}\n"
        f".tips-card {{ background-image: {corner_leaves()}; }}\n"
        f'[class*="st-key-dropzone"] {{ background-image: {corner_leaves(faint=True)}, {corner_leaves(faint=True)}; }}'
    )
    st.html(f"<style>{css}\n{dynamic}</style>")


def now_label(dt: datetime) -> str:
    return dt.strftime("%I:%M %p").lstrip("0")


def find_disease(text: str) -> str | None:
    low = text.lower()
    for name in DISEASES:
        if name.lower() in low or any(a in low for a in ALIASES.get(name, [])):
            return name
    return None


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading disease detection model…")
def load_predictor():
    from services.predictor import predict_disease_detailed

    return predict_disease_detailed


@st.cache_resource(show_spinner="Starting the tea expert…")
def load_chatbot():
    from chatBot import tea_chatbot

    return tea_chatbot


def tensorflow_available() -> bool:
    try:
        import tensorflow  # noqa: F401

        return True
    except ImportError:
        return False


def _parse_subprocess_json(stdout: str) -> dict:
    text = (stdout or "").strip()
    if not text:
        raise RuntimeError("Prediction subprocess returned empty output")

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        for line in reversed(text.splitlines()):
            line = line.strip()
            if line.startswith("{"):
                return json.loads(line)
        raise RuntimeError(f"Invalid prediction output: {text[:200]}")


def run_prediction(image_path: str) -> dict:
    """Run prediction in-process or via project venv subprocess."""
    use_venv = VENV_PYTHON.exists() and (
        not tensorflow_available()
        or Path(sys.executable).resolve() != VENV_PYTHON.resolve()
    )

    if not use_venv:
        return load_predictor()(image_path)

    proc = subprocess.run(
        [str(VENV_PYTHON), str(APP_DIR / "predict_cli.py"), image_path],
        capture_output=True,
        text=True,
        cwd=str(APP_DIR),
        env={
            **os.environ,
            "TF_CPP_MIN_LOG_LEVEL": "3",
            "TF_ENABLE_ONEDNN_OPTS": "0",
        },
    )

    if proc.returncode != 0:
        try:
            err = _parse_subprocess_json(proc.stdout)
            if "error" in err:
                raise RuntimeError(err["error"])
        except (json.JSONDecodeError, RuntimeError):
            pass
        raise RuntimeError(
            proc.stderr.strip() or proc.stdout.strip() or "Prediction failed"
        )

    data = _parse_subprocess_json(proc.stdout)
    if "error" in data:
        raise RuntimeError(data["error"])
    return data


def model_weights_exist() -> bool:
    from services.predictor import model_exists

    return model_exists()


def chatbot_ready() -> bool:
    chroma = APP_DIR / "chatBot" / "chroma_db"
    return chroma.exists() and any(chroma.iterdir())


def analyze_image(data: bytes, suffix: str) -> dict:
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    try:
        return run_prediction(tmp_path)
    finally:
        os.unlink(tmp_path)


def chat_problem() -> str | None:
    if not chatbot_ready():
        return "the tea knowledge base hasn't been built yet"
    if not get_llm_api_key():
        return "no API key has been set up"
    return None


def setup_status_panel() -> None:
    """Technical status for whoever installs the app; collapsed by default."""
    checks = [
        (model_weights_exist(), "Disease model file (<code>final_tea_model2.h5</code>)"),
        (tensorflow_available() or VENV_PYTHON.exists(), "TensorFlow runtime"),
        (chatbot_ready(), "Chat knowledge base (<code>chatBot/chroma_db</code>)"),
        (bool(get_llm_api_key()), "Chat API key (<code>GEMINI_API_KEY</code> in <code>chatBot/.env</code>)"),
    ]
    with st.expander("⚙️ Setup status (for administrators)"):
        st.html("".join(
            f'<div class="status-row">{icon("check_circle" if ok else "cancel", "fill " + ("ok" if ok else "bad"))}{label}</div>'
            for ok, label in checks
        ))
        if not checks[0][0]:
            st.caption("Place `final_tea_model2.h5` in `ai-service/DiseasePrediction/prediction Model2/`.")
        if not checks[2][0]:
            st.caption("Run `chatBot/chatBot.ipynb` to build the knowledge base.")


# ---------------------------------------------------------------------------
# Shared actions
# ---------------------------------------------------------------------------
def ask_expert_about(question: str) -> None:
    new_conversation()
    send_message(question)
    st.switch_page(chat_page)


@st.dialog("Disease details", width="large")
def disease_dialog(name: str) -> None:
    info = DISEASE_INFO.get(name, {})
    c1, c2 = st.columns([1, 1.3], gap="medium")
    with c1:
        st.html(f'<img class="dthumb" src="{disease_image(name)}" alt="{html.escape(name)}">')
    with c2:
        st.html(
            f'<div class="dname" style="font-size:1.6rem">{html.escape(name)}</div>{risk_badge(info.get("severity", ""))}'
            f'<div class="facts" style="grid-template-columns:1fr;margin-top:1rem">'
            f'<div class="box"><div class="h">{icon("visibility")}What you may see</div><p>{info.get("symptoms", "")}</p></div>'
            f'<div class="box"><div class="h">{icon("eco")}Control &amp; management</div><p>{info.get("treatment", "")}</p></div>'
            f"</div>"
        )
    if name != "Healthy leaf":
        if st.button(f"Ask the expert about {name}", icon=":material/forum:", type="primary", width="stretch"):
            ask_expert_about(f"What causes {name} in tea and how can I control it?")


def disease_card(name: str, key_prefix: str) -> None:
    info = DISEASE_INFO.get(name, {})
    with st.container(key=f"dcard_{key_prefix}_{slugify(name)}"):
        c1, c2 = st.columns([1, 1.45], gap="small", vertical_alignment="center")
        with c1:
            st.html(f'<img class="dthumb" src="{disease_image(name)}" alt="{html.escape(name)}">')
        with c2:
            st.html(
                f'<div class="dname">{html.escape(name)}</div>{risk_badge(info.get("severity", ""))}'
                f'<div class="dsym">{info.get("symptoms", "")}</div>'
            )
            if st.button("View Details", key=f"view_{key_prefix}_{slugify(name)}", type="tertiary",
                         icon=":material/arrow_forward:", icon_position="right"):
                disease_dialog(name)


# ---------------------------------------------------------------------------
# Top bar
# ---------------------------------------------------------------------------
def top_bar(current) -> None:
    with st.container(key="topbar"):
        brand_col, nav_col = st.columns([1.15, 2], vertical_alignment="center")
        with brand_col:
            st.html(
                f'<div class="brand">{logo_img()}<span class="name">TeaCare <b>AI</b></span>'
                f'<span class="sep"></span><span class="tag">{APP_TAGLINE}</span></div>'
            )
        with nav_col:
            with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center", gap="small"):
                for page in NAV_PAGES:
                    active = page.url_path == current.url_path
                    key = f"{'navactive' if active else 'nav'}_{page.url_path.replace('-', '_')}"
                    with st.container(key=key, width="content"):
                        st.page_link(page)


# ---------------------------------------------------------------------------
# HOME
# ---------------------------------------------------------------------------
def home() -> None:
    with st.container(key="hero"):
        left, right = st.columns([1.22, 1], gap="large", vertical_alignment="center")
        with left:
            st.html(
                f"""<div class="hero-text">
                <span class="hero-pill">{icon("auto_awesome", "fill")}AI-Powered Tea Health Assistant</span>
                <h1>Keep Your Tea Plants<br><span class="accent">Healthy and Productive</span></h1>
                <p class="lead">Detect diseases from a leaf photo, get an instant diagnosis
                and expert advice on treatment, fertilizers and good farming practice.</p>
                <div class="hero-feats">
                  <div class="hero-feat"><div class="ic">{icon("center_focus_strong")}</div><span class="t">AI Disease<br>Detection</span></div>
                  <div class="hero-feat"><div class="ic">{icon("eco")}</div><span class="t">Expert<br>Recommendations</span></div>
                  <div class="hero-feat"><div class="ic">{icon("bar_chart")}</div><span class="t">Better Yield<br>&amp; Plant Health</span></div>
                </div></div>"""
            )
        with right:
            with st.container(key="hero_card"):
                mode = st.segmented_control(
                    "Mode",
                    ["Analyze Tea Leaf", "Ask the Tea Expert"],
                    format_func=lambda m: (":material/photo_camera: " if m.startswith("Analyze") else ":material/forum: ") + m,
                    default="Analyze Tea Leaf",
                    required=True,
                    key="hero_mode",
                    label_visibility="collapsed",
                )
                if mode == "Analyze Tea Leaf":
                    with st.container(key="dropzone_home"):
                        st.html(
                            f'<div class="drop-head">{icon("add_photo_alternate", "ic")}'
                            '<div class="t">Upload or drop a tea leaf photo</div>'
                            '<div class="s">JPG, PNG or WEBP &nbsp;•&nbsp; Max 10 MB</div></div>'
                        )
                        photo = st.file_uploader(
                            "Tea leaf photo", type=["jpg", "jpeg", "png", "webp"],
                            label_visibility="collapsed", key="home_upload",
                        )
                    if photo is not None:
                        st.session_state.pending_photo = {"data": photo.getvalue(), "name": photo.name}
                        st.switch_page(detect_page)
                else:
                    with st.form("hero_ask", border=False):
                        q = st.text_area(
                            "Your question", placeholder="e.g. How do I treat brown blight on my tea bushes?",
                            height=130, label_visibility="collapsed",
                        )
                        sent = st.form_submit_button("Ask the Expert", icon=":material/send:", type="primary", width="stretch")
                    st.caption("Answers come from tea research and fertilizer guides.")
                    if sent and q.strip():
                        ask_expert_about(q.strip())

    how_it_works()

    head, link = st.columns([4, 1], vertical_alignment="bottom")
    with head:
        st.html(
            f'<div class="sec-head">{icon("eco", "fill")}<h2>Disease Guide</h2></div>'
            '<div class="sec-sub">Common tea plant diseases and their management.</div>'
        )
    with link:
        with st.container(key="viewall", horizontal=True, horizontal_alignment="right"):
            st.page_link(guide_page, label="View All Diseases", icon=":material/arrow_forward:")

    cols = st.columns(3, gap="medium")
    for col, name in zip(cols, DISEASES[:3]):
        with col:
            disease_card(name, "home")

    st.write("")
    setup_status_panel()


# ---------------------------------------------------------------------------
# CHECK A LEAF
# ---------------------------------------------------------------------------
def detect() -> None:
    page_header("photo_camera", 'Check a <span class="hl">Leaf</span>',
                "Add a photo of a tea leaf and we'll check it for diseases and pests.", banner=True, square=True)

    model_ok = model_weights_exist()
    if not model_ok:
        st.html(
            f'<div class="notice warn wide">{icon("info", "fill")}<div><b>Leaf checking isn\'t available yet.</b> '
            "The disease detection model hasn't been installed on this computer. You can still "
            "browse the disease guide or ask the tea expert.</div></div>"
        )
        c1, c2, _ = st.columns([1, 1, 2.1], gap="medium")
        with c1:
            if st.button("Ask the tea expert", icon=":material/forum:", type="primary", width="stretch"):
                st.switch_page(chat_page)
        with c2:
            if st.button("Open disease guide", icon=":material/menu_book:", width="stretch"):
                st.switch_page(guide_page)

    st.session_state.setdefault("upload_key", 0)
    st.session_state.setdefault("use_camera", False)
    up_col, tips_col = st.columns([2.15, 1], gap="medium")

    with up_col:
        with st.container(key="card_leaf_input"):
            with st.container(key="dropzone_leaf"):
                if st.session_state.use_camera:
                    photo = st.camera_input("Take a photo of the leaf", key=f"cam_{st.session_state.upload_key}")
                    label, ic = "Upload a photo instead", ":material/upload:"
                else:
                    st.html(
                        f'<div class="drop-head">{icon("add_photo_alternate", "ic")}'
                        '<div class="t">Upload or drop a tea leaf photo</div>'
                        '<div class="s">JPG, PNG or WEBP &nbsp;•&nbsp; Max 10 MB</div></div>'
                    )
                    photo = st.file_uploader(
                        "Tea leaf photo", type=["jpg", "jpeg", "png", "webp"],
                        key=f"upload_{st.session_state.upload_key}", label_visibility="collapsed",
                    )
                    label, ic = "Use camera instead", ":material/photo_camera:"
                with st.container(horizontal=True, horizontal_alignment="center"):
                    if st.button(label, icon=ic, type="tertiary", key="toggle_camera"):
                        st.session_state.use_camera = not st.session_state.use_camera
                        st.rerun()

    with tips_col:
        tips = [
            "Use a clear, well-focused leaf image",
            "Take the photo in natural daylight",
            "Avoid shadows and blurry photos",
            "Capture visible spots, discoloration or damage",
        ]
        st.html(
            f'<div class="card tips-card"><div class="tips-head"><span class="tip-ic">{icon("lightbulb", "fill")}</span>'
            "Tips for a good photo</div>"
            + "".join(f'<div class="tip-row">{icon("check_circle", "fill")}{t}</div>' for t in tips)
            + "</div>"
        )

    if photo is not None:
        data, name = photo.getvalue(), getattr(photo, "name", "") or "leaf.jpg"
        st.session_state.pop("pending_photo", None)
    elif "pending_photo" in st.session_state:
        data, name = st.session_state.pending_photo["data"], st.session_state.pending_photo["name"]
    else:
        data = None

    if data is not None:
        if not model_ok:
            st.html(
                f'<div class="notice warn wide">{icon("info", "fill")}<div>We received your photo, but it can\'t be '
                "checked until the disease detection model is installed. Try describing the leaf to the tea expert instead.</div></div>"
            )
            st.session_state.pop("pending_photo", None)
        else:
            with st.container(key="card_leaf_result"):
                show_result(data, name)

    setup_status_panel()
    st.write("")
    how_it_works(compact=True)


def show_result(data: bytes, name: str) -> None:
    digest = hashlib.md5(data).hexdigest()
    if st.session_state.get("result_digest") != digest:
        st.session_state.pop("result", None)
        with st.spinner("Checking the leaf… this can take a few seconds the first time."):
            try:
                st.session_state.result = analyze_image(data, Path(name).suffix or ".jpg")
                st.session_state.result_digest = digest
            except Exception as exc:
                st.html(
                    f'<div class="notice bad">{icon("error")}<div><b>Sorry, we couldn\'t check this photo.</b> '
                    "Please try another photo. If the problem continues, contact the person who set up this app.</div></div>"
                )
                with st.expander("Technical details"):
                    st.code(str(exc))
                return

    result = st.session_state.result
    disease = result["disease"]
    conf = float(result["confidence"])
    info = DISEASE_INFO.get(disease, {})
    healthy = disease == "Healthy leaf"
    mime = "image/png" if name.lower().endswith(".png") else "image/jpeg"

    if conf < LOW_CONFIDENCE:
        notice = ("warn", "help", "The AI isn't very sure about this one. Try a closer, sharper photo in daylight, "
                  "or compare with the other possibilities below.")
    elif healthy:
        notice = ("ok", "check_circle", "Good news! This leaf looks healthy.")
    else:
        notice = ("bad", "warning", "Signs of disease or pest damage were found. See what to do below.")

    img_col, res_col = st.columns([1, 1.5], gap="large")
    with img_col:
        st.html(f'<img class="result-img" src="data:{mime};base64,{base64.b64encode(data).decode()}" alt="Your leaf photo">')
    with res_col:
        result_details(result, disease, conf, info, healthy, notice)


def result_details(result, disease, conf, info, healthy, notice) -> None:
    st.html(
        f'<div class="result-name">{info.get("icon", "🍃")} {html.escape(disease)}</div>{risk_badge(info.get("severity", ""))}'
        f'<div class="conf"><div class="row"><span>How sure the AI is</span><b>{conf:.0%}</b></div>'
        f'<div class="bar"><div class="{"low" if conf < LOW_CONFIDENCE else ""}" style="width:{conf * 100:.0f}%"></div></div></div>'
        f'<div class="notice {notice[0]}">{icon(notice[1], "fill")}<div>{notice[2]}</div></div>'
        f'<div class="facts" style="grid-template-columns:1fr 1fr;margin-top:0.9rem">'
        f'<div class="box"><div class="h">{icon("visibility")}What you may see</div><p>{info.get("symptoms", "")}</p></div>'
        f'<div class="box"><div class="h">{icon("eco")}What to do</div><p>{info.get("treatment", "")}</p></div></div>'
    )

    b1, b2 = st.columns(2)
    with b1:
        if healthy:
            q, label = "My tea leaves look healthy. How can I keep my tea plants healthy and prevent disease?", "Ask how to keep plants healthy"
        else:
            q, label = (f"My tea leaf was diagnosed with {disease}. What causes it, how do I treat it, "
                        "and how can I prevent it?"), f"Ask the expert about {disease}"
        if st.button(label, icon=":material/forum:", type="primary", width="stretch"):
            ask_expert_about(q)
    with b2:
        if st.button("Check another leaf", icon=":material/refresh:", width="stretch"):
            st.session_state.upload_key += 1
            for k in ("result", "result_digest", "pending_photo"):
                st.session_state.pop(k, None)
            st.rerun()

    with st.expander("See all possibilities"):
        for cls, p in sorted(result["probabilities"].items(), key=lambda x: x[1], reverse=True):
            st.progress(float(p), text=f"{DISEASE_INFO.get(cls, {}).get('icon', '')} {cls}: {p:.1%}")
        st.caption(f"Model: `{result.get('model', 'unknown')}`")

    st.html(f'<div class="disclaimer">{icon("info")}This result is a guide only. Before spraying chemicals, '
            "confirm with your local tea extension officer or agronomist.</div>")


# ---------------------------------------------------------------------------
# CHAT
# ---------------------------------------------------------------------------
WELCOME = ("Hello! 👋 I'm your tea cultivation assistant. Ask me about tea leaf diseases, fertilizers, "
           "pest control or good farming practice, or attach a leaf photo with the 📎 button.")
SUGGESTIONS = {
    "Which NPK fertilizer should I use for tea?": ":material/eco:",
    "How do I control red spider mites?": ":material/pest_control:",
    "How do I prevent blister blight?": ":material/spa:",
    "What is a good spraying schedule?": ":material/calendar_month:",
}


def _convs() -> dict:
    return st.session_state.setdefault("convs", {})


def current_conv() -> dict:
    convs = _convs()
    cid = st.session_state.get("conv_id")
    if cid not in convs:
        cid = new_conversation()
    return convs[cid]


def new_conversation() -> str:
    convs = _convs()
    cid = st.session_state.get("conv_id")
    if cid in convs and not convs[cid]["messages"]:
        return cid  # reuse the empty chat instead of piling up blank ones
    cid = uuid.uuid4().hex[:10]
    now = datetime.now()
    convs[cid] = {"id": cid, "title": "New chat", "created": now, "updated": now, "messages": []}
    st.session_state.conv_id = cid
    return cid


def send_message(text: str, image: bytes | None = None, image_name: str = "") -> None:
    conv = current_conv()
    now = datetime.now()
    conv["messages"].append({"role": "user", "content": text, "time": now, "image": image, "image_name": image_name})
    if conv["title"] == "New chat":
        title = text or "Leaf photo"
        conv["title"] = title if len(title) <= 30 else title[:28].rstrip() + "…"
    conv["updated"] = now
    st.session_state.awaiting = conv["id"]


def _history(conv: dict) -> list[tuple[str, str]]:
    pairs, msgs = [], conv["messages"]
    for u, a in zip(msgs, msgs[1:]):
        if u["role"] == "user" and a["role"] == "assistant":
            pairs.append((u.get("llm_text", u["content"]), a["content"]))
    return pairs


def _llm_answer(question: str, history: list) -> str:
    try:
        return load_chatbot().ask_question(question, history=history)
    except Exception as exc:
        err = str(exc)
        if any(s in err for s in ("401", "invalid_api_key", "Incorrect API key", "API_KEY_INVALID", "API key not valid")):
            return ("Sorry, I can't answer right now: the assistant's API key is invalid or expired. "
                    "Please ask the person who set up this app to update `GEMINI_API_KEY` in `ai-service/chatBot/.env`.")
        if "429" in err or "RESOURCE_EXHAUSTED" in err or "quota" in err.lower():
            return "Sorry, I'm receiving too many questions right now. Please wait a minute and try again."
        return f"Sorry, something went wrong while answering. Please try again.\n\n`{exc}`"


def produce_answer(conv: dict) -> None:
    user = conv["messages"][-1]
    history = _history({"messages": conv["messages"][:-1]})
    question = user["content"]
    disease = None

    if user.get("image") is not None:
        if not model_weights_exist():
            answer = ("I can't check photos yet because the leaf detection model isn't installed. "
                      "Please describe what you see on the leaf (spot colour, size, where on the plant) and I'll help.")
            conv["messages"].append({"role": "assistant", "content": answer, "time": datetime.now()})
            return
        try:
            res = analyze_image(user["image"], Path(user.get("image_name") or "leaf.jpg").suffix or ".jpg")
        except Exception:
            conv["messages"].append({"role": "assistant", "time": datetime.now(),
                                     "content": "Sorry, I couldn't check that photo. Please try a different, clearer photo."})
            return
        disease = res["disease"] if res["disease"] != "Healthy leaf" else None
        note = f"(My leaf photo was checked by the leaf scanner: {res['disease']}, {res['confidence']:.0%} confidence.)"
        question = (question or "What is wrong with my tea leaf and what should I do?") + "\n\n" + note
        user["llm_text"] = question
        user["diagnosis"] = f"{res['disease']} · {res['confidence']:.0%}"

    answer = _llm_answer(question, history)
    disease = disease or find_disease(user["content"]) or find_disease(answer)
    conv["messages"].append({"role": "assistant", "content": answer, "time": datetime.now(), "disease": disease})
    conv["updated"] = datetime.now()


def render_user(msg: dict, key: str) -> None:
    with st.container(key=f"umsg_{key}"):
        img = ""
        if msg.get("image") is not None:
            img = f'<img class="umsg-img" src="data:image/jpeg;base64,{base64.b64encode(msg["image"]).decode()}">'
        diag = f'<div class="meta" style="margin:0.3rem 0 0">{icon("biotech")} {html.escape(msg["diagnosis"])}</div>' if msg.get("diagnosis") else ""
        st.html(
            f'<div class="umsg"><div class="av">{icon("person", "fill")}</div>'
            f'<div><div class="txt">{html.escape(msg["content"] or "Leaf photo")}</div>{img}{diag}</div>'
            f'<span class="meta">{now_label(msg["time"])} {icon("done_all")}</span></div>'
        )


def render_assistant(msg: dict, key: str, feedback: bool = True) -> None:
    av, body = st.columns([0.6, 9.4], gap="small")
    with av:
        st.html(f'<div class="bot-av">{logo_img(light=True, height=28)}</div>')
    with body:
        with st.container(key=f"amsg_{key}"):
            st.html(f'<div class="amsg-head"><span class="n">{APP_NAME}</span><span class="t">{now_label(msg["time"])}</span></div>')
            st.markdown(msg["content"])
            name = msg.get("disease")
            if name:
                info = DISEASE_INFO.get(name, {})
                st.html(
                    f'<div class="facts"><img src="{disease_image(name)}" alt="{html.escape(name)}">'
                    f'<div class="box"><div class="h">{icon("warning", "warn")}Signs of {html.escape(name)}</div><p>{info.get("symptoms", "")}</p></div>'
                    f'<div class="box"><div class="h">{icon("eco")}Control &amp; Management</div><p>{info.get("treatment", "")}</p></div>'
                    f'<div class="tip">{icon("lightbulb", "fill")}<span><b>Pro Tip:</b> Regular field inspection and early removal '
                    f"of affected leaves helps stop {html.escape(name)} from spreading.</span></div></div>"
                )
            if feedback:
                st.feedback("thumbs", key=f"fb_{key}")


def _pick_suggestion() -> None:
    choice = st.session_state.get("chat_suggestion")
    st.session_state.chat_suggestion = None
    if choice:
        send_message(choice)


def chat() -> None:
    conv = current_conv()
    problem = chat_problem()
    side, main = st.columns([1.2, 3], gap="large")

    with side:
        with st.container(key="chat_side"):
            if st.button("New Chat", icon=":material/add:", type="primary", width="stretch"):
                new_conversation()
                st.rerun()
            st.html('<div class="side-title">Chat History</div>')
            search = st.text_input("Search chats", placeholder="Search chats…", label_visibility="collapsed",
                                   icon=":material/search:", key="chat_search")
            today = datetime.now().date()
            groups: dict[str, list] = {"Today": [], "Yesterday": [], "Earlier": []}
            for c in sorted(_convs().values(), key=lambda c: c["updated"], reverse=True):
                if not c["messages"] or (search and search.lower() not in c["title"].lower()):
                    continue
                d = c["updated"].date()
                g = "Today" if d == today else "Yesterday" if d == today - timedelta(days=1) else "Earlier"
                groups[g].append(c)
            if not any(groups.values()):
                st.caption("Your conversations will appear here.")
            for g, items in groups.items():
                if not items:
                    continue
                st.html(f'<div class="side-group">{g}</div>')
                for c in items:
                    active = c["id"] == conv["id"]
                    b, t = st.columns([3.4, 1.1], gap="small", vertical_alignment="center")
                    with b:
                        with st.container(key=f"{'convactive' if active else 'conv'}_{c['id']}"):
                            if st.button(c["title"], key=f"open_{c['id']}", type="tertiary",
                                         icon=":material/chat:" if active else ":material/chat_bubble:"):
                                st.session_state.conv_id = c["id"]
                                st.rerun()
                    with t:
                        stamp = now_label(c["updated"]) if g != "Earlier" else c["updated"].strftime("%b %d")
                        st.html(f'<div class="conv-time">{stamp}</div>')
            st.html(
                f'<div class="guide-card"><div class="ic">{icon("menu_book")}</div><div>'
                '<div class="t">Tea Growing Guide</div><div class="d">Diseases, symptoms and how to manage them.</div></div></div>'
            )
            st.page_link(guide_page, label="Open the guide", icon=":material/arrow_forward:")

    with main:
        h1, h2 = st.columns([3, 1], vertical_alignment="center")
        with h1:
            page_header("chat", 'Ask the Tea <span class="hl">Expert</span>',
                        "Get AI-powered answers on tea leaf diseases, fertilizers, pest control and good farming practice.")
        with h2:
            st.html(
                f'<div class="powered">{logo_img(height=30)}<div><div class="k">Powered by</div><div class="v">{APP_NAME}</div></div>'
                f'<span class="msr" title="Answers are written by Google Gemini using tea research and fertilizer guides. '
                f'Always confirm chemical treatments with your local extension officer.">info</span></div>'
            )

        if problem:
            st.html(f'<div class="notice warn">{icon("info")}<div><b>The tea expert isn\'t available yet</b>: {problem}.</div></div>')
            setup_status_panel()

        msgs = conv["messages"]
        # The welcome card always stays first, so the layout doesn't jump while an answer loads.
        render_assistant({"content": WELCOME, "time": conv["created"]}, f"{conv['id']}_welcome", feedback=False)
        for i, m in enumerate(msgs):
            key = f"{conv['id']}_{i}"
            if m["role"] == "user":
                render_user(m, key)
            else:
                render_assistant(m, key)

        if st.session_state.get("awaiting") == conv["id"]:
            if problem:
                conv["messages"].append({"role": "assistant", "time": datetime.now(),
                                         "content": f"Sorry, I can't answer yet: {problem}."})
            else:
                with st.spinner("Looking through the tea guides…"):
                    produce_answer(conv)
            st.session_state.awaiting = None
            st.rerun()

        if not problem:
            st.html(f'<div class="try-label">{icon("auto_awesome", "fill")}Try asking:</div>')
            st.pills(
                "Try asking", list(SUGGESTIONS), key="chat_suggestion",
                format_func=lambda s: f"{SUGGESTIONS[s]} {s}", on_change=_pick_suggestion,
                label_visibility="collapsed",
            )

        submitted = st.chat_input(
            "Type your question about tea farming…", accept_file=True,
            file_type=["jpg", "jpeg", "png", "webp"], disabled=bool(problem), key="chat_box",
        )
        if submitted and not problem:
            text = (submitted.text or "").strip()
            files = submitted.files or []
            if text or files:
                f = files[0] if files else None
                send_message(text, f.getvalue() if f else None, f.name if f else "")
                st.rerun()


# ---------------------------------------------------------------------------
# DISEASE GUIDE
# ---------------------------------------------------------------------------
def guide() -> None:
    page_header("menu_book", 'Disease <span class="hl">Guide</span>',
                "Common tea plant diseases and pests, what they look like, and how to manage them.",
                banner=True, square=True)
    c1, c2 = st.columns([2, 1.4], vertical_alignment="center")
    with c1:
        q = st.text_input("Search", placeholder="Search by name or symptom…", icon=":material/search:",
                          label_visibility="collapsed")
    with c2:
        risk = st.pills("Risk", ["All", "High Risk", "Moderate Risk"], default="All", label_visibility="collapsed")

    names = []
    for n in CLASS_NAMES:
        info = DISEASE_INFO.get(n, {})
        text = f"{n} {info.get('symptoms', '')} {info.get('treatment', '')}".lower()
        if q and q.lower() not in text:
            continue
        if risk == "High Risk" and info.get("severity") != "High":
            continue
        if risk == "Moderate Risk" and info.get("severity") != "Moderate":
            continue
        names.append(n)

    if not names:
        st.html(f'<div class="empty-state">{icon("search_off")}<div class="t">No matches</div>'
                "<div>Try a different word, like “spots” or “brown”.</div></div>")
        return
    for row in range(0, len(names), 3):
        cols = st.columns(3, gap="medium")
        for col, n in zip(cols, names[row:row + 3]):
            with col:
                disease_card(n, "guide")
    st.html(f'<div class="disclaimer">{icon("info")}Illustrations are drawings for reference. '
            "Confirm diagnoses with your local tea extension officer.</div>")


# ---------------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------------
home_page = st.Page(home, title="Home", icon=":material/home:", url_path="home", default=True)
detect_page = st.Page(detect, title="Check a Leaf", icon=":material/photo_camera:", url_path="check-leaf")
chat_page = st.Page(chat, title="Ask the Expert", icon=":material/forum:", url_path="ask-expert")
guide_page = st.Page(guide, title="Disease Guide", icon=":material/menu_book:", url_path="disease-guide")
NAV_PAGES = [home_page, detect_page, chat_page, guide_page]

current = st.navigation(NAV_PAGES, position="hidden")
inject_css()
top_bar(current)
current.run()
