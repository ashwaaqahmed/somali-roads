"""Somali road condition classifier - Streamlit app."""
import hashlib
import time
from pathlib import Path
from urllib.parse import quote

import joblib
import numpy as np
import streamlit as st
from PIL import Image

from road_features import load_image, model_input

HERE = Path(__file__).parent
UNSURE = 0.55          # below this the app says that it is not sure
MIN_LOADING = 1.2      # seconds, so that the loading animation does not just flash

ROADS = {
    'GOOD': {'so': 'Laami fiican', 'en': 'Good paved road', 'color': '#17694a',
             'text': 'Laamigu waa siman yahay, godad waaweynna kama muuqdaan.'},
    'ROUGH': {'so': 'Laami burbursan', 'en': 'Damaged paved road', 'color': '#a83226',
              'text': 'Laamigu wuu dillaacsan yahay ama godad ayaa ku yaal. Si tartiib ah u wad.'},
    'SANDY': {'so': 'Waddo bacaad ama carro ah', 'en': 'Sandy / earth road', 'color': '#85560d',
              'text': 'Waddadu laami ma laha. Gaari 4x4 ah ayaa ku habboon.'},
}

# ---- drawings: the road seen from above, one piece per class ------------------------------------
SMOOTH = ("<rect width='400' height='120' fill='#3d444b'/><path d='M0 8H400M0 112H400' stroke='#e9ecee' stroke-width='3'/>"
          "<path d='M10 60H400' stroke='#f5bd1f' stroke-width='5' stroke-dasharray='40 40'/>")
BROKEN = ("<rect width='400' height='120' fill='#4a4f54'/><path d='M0 8H60M110 8H210M300 8H400M0 112H130M200 112H330' stroke='#c9cdd0' stroke-width='3'/>"
          "<path d='M10 60H50M170 60H200M330 60H370' stroke='#c79a26' stroke-width='5'/>"
          "<path d='M70 30l22-9 30 5 14 15-12 17-31 5-24-12zM232 74l26-12 34 7 10 16-20 15-36-2-17-12z' fill='#8a6d4b'/>"
          "<path d='M80 34l16-6 20 4 9 10-9 10-20 3-16-9zM244 77l17-7 22 5 6 9-13 9-24-2-10-7z' fill='#2a2622'/>"
          "<path d='M136 42l24 14 12 26 28 10 6 28M232 74l-20-18 4-26-14-30M302 86l26-10 14-30 34-8M70 30L48 12 40 0M92 63l-10 24 14 33' fill='none' stroke='#22262a' stroke-width='3'/>")
SAND = ("<rect width='400' height='120' fill='#d3ab6d'/>"
        "<path d='M0 38C80 30 140 46 220 36S340 30 400 38M0 82C80 74 140 90 220 80S340 74 400 82' fill='none' stroke='#b0874b' stroke-width='11' stroke-dasharray='7 5'/>"
        "<path d='M20 14q18-8 36 0M150 60q20-9 40 0M300 12q18-8 36 0M330 60q16-7 32 0M60 106q18-8 36 0M240 106q16-7 32 0' fill='none' stroke='#e8ca97' stroke-width='4'/>"
        "<path d='M112 18h7v5h-7zM262 57h8v6h-8zM372 104h7v5h-7zM30 58h6v5h-6z' fill='#96703a'/>")
CAR = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 84 44'><path d='M12 1h14v5H12zM56 1h14v5H56zM12 38h14v5H12zM56 38h14v5H56z' fill='#14181b'/>"
       "<rect x='2' y='4' width='80' height='36' rx='10' fill='#fff'/><path d='M54 9q8 13 0 26l-9-4V13zM16 11l8 3v16l-8 3q-4-11 0-22z' fill='#26323b'/>"
       "<path d='M26 9h17l-2 3H28zM26 35h17l-2-3H28z' fill='#26323b'/><path d='M76 8h5v7h-5zM76 29h5v7h-5z' fill='#f5bd1f'/></svg>")


def art(*parts):
    inner = ''.join(f"<g transform='translate({i * 400} 0)'>{p}</g>" for i, p in enumerate(parts))
    svg = f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {400 * len(parts)} 120' preserveAspectRatio='none'>{inner}</svg>"
    return f'url("data:image/svg+xml,{quote(svg)}")'


CSS = f"""
@import url('https://fonts.googleapis.com/css2?family=Overpass:wght@400;600;800&display=swap');
.stApp {{ --ink:#1b2126; --soft:#56616a; --line:#d3d9dd; --paint:#f5bd1f; background:#eceff1; color:var(--ink); }}
.stApp, .stApp p, .stApp label, .stApp button, .stApp h1, .stApp h2 {{ font-family:'Overpass','Segoe UI',sans-serif; }}
[data-testid="stHeader"] {{ background:transparent; }}
[data-testid="stMainBlockContainer"] {{ max-width:860px; padding:3.5rem 1.25rem 3rem; }}
.rd-title {{ font-size:clamp(2.1rem,7vw,3.7rem); font-weight:800; line-height:1.04; letter-spacing:-.025em; color:var(--ink); text-wrap:balance; }}
.rd-lead {{ font-size:1.12rem; line-height:1.5; color:var(--soft); max-width:34rem; margin:.9rem 0 1.6rem; }}
.rd-strip {{ position:relative; height:clamp(84px,17vw,132px); border-radius:14px; overflow:hidden; background:{art(SMOOTH, BROKEN, SAND)} center/100% 100% no-repeat; }}
.rd-car {{ position:absolute; top:50%; width:clamp(52px,10vw,84px); aspect-ratio:84/44; margin-top:clamp(2px,.9vw,8px); background:url("data:image/svg+xml,{quote(CAR)}") center/contain no-repeat; }}
.rd-hero .rd-car {{ left:12%; animation:rd-arrive 1.5s cubic-bezier(.2,.7,.2,1) both; }}
.rd-names {{ display:grid; grid-template-columns:repeat(3,1fr); gap:.5rem; margin:.6rem 0 1.4rem; font-size:clamp(.82rem,2.6vw,1rem); font-weight:600; line-height:1.25; text-align:center; color:var(--ink); }}
.rd-load {{ margin:1rem 0; }}
.rd-load .rd-car {{ left:-12%; animation:rd-drive 1.5s linear infinite; }}
.rd-load p {{ margin:.7rem 0 0; font-weight:600; text-align:center; color:var(--ink); }}
.rd-result {{ border-radius:14px; overflow:hidden; color:#fff; animation:rd-rise .45s ease-out both; }}
.rd-result .tex {{ height:64px; background-size:cover; background-position:center; }}
.rd-result .in {{ padding:1.3rem 1.4rem 1.5rem; }}
.rd-result .so {{ font-size:clamp(1.7rem,5vw,2.2rem); font-weight:800; line-height:1.1; letter-spacing:-.015em; }}
.rd-result .en {{ margin-top:.35rem; }}
.rd-text {{ margin:1rem 0 0; font-size:1.08rem; line-height:1.5; color:var(--ink); }}
.rd-model {{ margin-top:2rem; padding-top:1.6rem; border-top:1px solid var(--line); color:var(--ink); }}
.rd-model .h {{ font-size:1.45rem; font-weight:800; letter-spacing:-.01em; margin-bottom:.6rem; }}
.rd-model p {{ font-size:1.03rem; line-height:1.6; max-width:40rem; margin:0 0 .8rem; color:var(--ink); }}
[data-testid="stWidgetLabel"] p {{ font-size:1.05rem; font-weight:600; color:var(--ink); }}
[data-testid="stFileUploaderDropzone"] {{ background:#fff; border:2px dashed #9aa6ae; border-radius:14px; padding:1.3rem; }}
[data-testid="stFileUploaderDropzone"]:hover {{ border-color:var(--ink); }}
[data-testid="stFileUploader"] span, [data-testid="stFileUploader"] small, [data-testid="stFileUploader"] div {{ color:var(--soft); }}
[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"] {{ background:var(--paint); border:0; border-radius:10px; min-height:48px; padding:.5rem 1.3rem; color:var(--ink); font-weight:600; }}
[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"] * {{ color:var(--ink); }}
[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"]:hover {{ background:#ffce45; }}
.stApp button:focus-visible {{ outline:3px solid var(--ink); outline-offset:2px; }}
[role="radiogroup"] {{ gap:.6rem; }}
[role="radiogroup"] label {{ background:#fff; border:1px solid var(--line); border-radius:10px; padding:.6rem .95rem; margin:0; min-height:44px; }}
[role="radiogroup"] label:hover, [role="radiogroup"] label:has(input:checked) {{ border-color:var(--ink); }}
[role="radiogroup"] label p {{ color:var(--ink); }}
[data-testid="stImage"] img {{ border-radius:14px; }}
@keyframes rd-arrive {{ from {{ left:-14%; }} }}
@keyframes rd-drive {{ to {{ left:102%; }} }}
@keyframes rd-rise {{ from {{ opacity:0; transform:translateY(12px); }} }}
@media (max-width:640px) {{
[data-testid="stMainBlockContainer"] {{ padding:3.2rem 1rem 2rem; }}
[role="radiogroup"], [role="radiogroup"] label {{ width:100%; }}
}}
@media (prefers-reduced-motion:reduce) {{
.rd-hero .rd-car, .rd-result {{ animation:none; }}
.rd-load .rd-car {{ left:44%; animation:none; }}
}}
""".strip()


def html(text):
    st.markdown(text, unsafe_allow_html=True)


def loading(text):
    return ("<div class='rd-load' role='status'><div class='rd-strip'><div class='rd-car'></div></div>"
            f"<p>{text}</p></div>")


@st.cache_resource(show_spinner=False)
def load_model():
    return joblib.load(HERE / 'model.joblib')


@st.cache_resource(show_spinner=False)
def load_gate():
    """The first check: does the picture show a road at all? Returns None when its files are not there."""
    if not ((HERE / 'road_gate.npz').exists() and (HERE / 'mobilenetv2.onnx').exists()):
        return None
    import onnxruntime as ort
    with np.load(HERE / 'road_gate.npz') as f:
        gate = {k: f[k] for k in f.files}
    gate['net'] = ort.InferenceSession(str(HERE / 'mobilenetv2.onnx'), providers=['CPUExecutionProvider'])
    return gate


def is_road(image):
    gate = load_gate()
    if gate is None:
        return True
    x = np.asarray(image.resize((224, 224), Image.BILINEAR), np.float32) / 255
    x = (x - np.float32([.485, .456, .406])) / np.float32([.229, .224, .225])
    look = gate['net'].run(None, {'input': x.transpose(2, 0, 1)[None]})[0][0]
    score = ((look - gate['mean']) / gate['scale']) @ gate['coef'] + gate['intercept']
    return float(score) >= float(gate['limit'])


def predict(image):
    model = load_model()
    probs = model.predict_proba(model_input(image)[None])[0]
    best = probs.argmax()
    return str(model.classes_[best]), float(probs[best])


st.set_page_config(page_title='Xaaladda Waddooyinka Soomaaliya', page_icon='🛣️', layout='centered')
html(f'<style>{CSS}</style>')
html("<div class='rd-hero'><div class='rd-title' role='heading' aria-level='1'>Waddadu ma fiican tahay?</div>"
     "<div class='rd-lead'>Soo geli sawir waddo, waxaan kuu sheegaynaa nooca ay tahay.</div>"
     "<div class='rd-strip'><div class='rd-car'></div></div>"
     "<div class='rd-names'><div>Laami fiican</div><div>Laami burbursan</div><div>Bacaad ama carro</div></div></div>")

start = st.empty()
start.markdown(loading('App-ka waa la diyaarinayaa...'), unsafe_allow_html=True)
model = load_model()
gate = load_gate()
start.empty()

upload = st.file_uploader('Dooro sawir, ama telefoonka ku qaad mid cusub', type=['jpg', 'jpeg', 'png', 'webp'])
source, source_id = upload, None
if upload is not None:
    source_id = hashlib.md5(upload.getvalue()).hexdigest()
else:
    names = {ROADS[p.stem]['so']: p for p in sorted((HERE / 'examples').glob('*.jpg')) if p.stem in ROADS}
    if names:
        choice = st.radio('Sawir ma haysid? Mid kan ka mid ah ku tijaabi:', list(names), index=None, horizontal=True)
        source, source_id = names.get(choice), choice

if source is not None:
    box = st.empty()
    is_new = st.session_state.get('shown') != source_id
    if is_new:
        box.markdown(loading('Waddada waa la eegayaa...'), unsafe_allow_html=True)
    began = time.time()
    try:
        image = load_image(source)
    except Exception:
        image = None
    if image is None:
        box.empty()
        st.error('Sawirkan lama furi karo. Isku day sawir kale oo JPG ama PNG ah.')
    else:
        road_seen = is_road(image)
        label, confidence = predict(image)
        if is_new:
            time.sleep(max(0, MIN_LOADING - (time.time() - began)))
            st.session_state['shown'] = source_id
        box.empty()
        road = ROADS[label]
        texture = {'GOOD': SMOOTH, 'ROUGH': BROKEN, 'SANDY': SAND}[label]
        if not road_seen:
            title, small, color = 'Sawir aan la aqoon', 'Unknown picture', '#46525b'
            text = 'Sawirkani waddo uma eka. Soo geli sawir ay waddadu si cad uga muuqato.'
        elif confidence < UNSURE:
            title, small, color = 'Ma hubo', f"Waxay ugu eg tahay: {road['so']}", '#46525b'
            text = 'Isku day sawir kale oo ay waddadu si cad uga muuqato.'
        else:
            title, small, color, text = road['so'], road['en'], road['color'], road['text']
        left, right = st.columns(2, gap='medium')
        left.image(image)
        with right:
            html(f"<style>.rd-result .tex {{ background-image:{art(texture)}; display:{'block' if road_seen else 'none'}; }}</style>"
                 f"<div class='rd-result' role='status' style='background:{color}'><div class='tex'></div>"
                 f"<div class='in'><div class='so'>{title}</div><div class='en'>{small}</div></div></div>"
                 f"<div class='rd-text'>{text}</div>")

trees = len(model.steps[-1][1].estimators_)
html("<div class='rd-model'><div class='h' role='heading' aria-level='2'>Model-ka go'aanka gaara</div>"
     f"<p>Waa <b>Random Forest</b>, model Machine Learning ah oo ka kooban {trees} geed-go'aan (decision trees). "
     "Waxaa lagu tababaray sawirro waddooyin ah oo loo kala saaray saddex nooc.</p>"
     "<p>Marka aad sawir soo geliso, wuxuu eegaa midabka, dusha iyo dillaacyada waddada. Geed kasta wuu codeeyaa, "
     "nooca codadka ugu badan helana waa jawaabta aad aragto.</p>"
     + ("<p>Marka hore model labaad oo <b>MobileNetV2</b> ku dhisan ayaa hubiya in sawirku waddo yahay. Haddii kale, "
        "app-ku wuxuu ku siinayaa <b>Sawir aan la aqoon</b>.</p></div>" if gate is not None else
        "<p>Saddexdan nooc oo keliya ayuu yaqaan, markaa soo geli sawir ay waddadu si cad uga muuqato.</p></div>"))
