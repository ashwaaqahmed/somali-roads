"""Somali road condition classifier - Streamlit app."""
import json
from pathlib import Path

import joblib
import numpy as np
import streamlit as st
from PIL import Image

from road_features import load_image, model_input

HERE = Path(__file__).parent
INFO = json.loads((HERE / 'info.json').read_text(encoding='utf-8'))
UNSURE = 0.55        # below this the app says that it is not sure

ROADS = {
    'GOOD': {'so': 'Laami fiican', 'en': 'Good paved road', 'color': '#1f7a4d',
             'text': 'Laamigu waa siman yahay, godad waaweynna kama muuqdaan.'},
    'ROUGH': {'so': 'Laami burbursan', 'en': 'Damaged paved road', 'color': '#b3392b',
              'text': 'Laamigu wuu dillaacsan yahay ama godad ayaa ku yaal. Si tartiib ah u wad.'},
    'SANDY': {'so': 'Waddo bacaad ama carro ah', 'en': 'Sandy / earth road', 'color': '#9a6a12',
              'text': 'Waddadu laami ma laha. Gaari 4x4 ah ayaa ku habboon.'},
}

st.set_page_config(page_title='Xaaladda Waddooyinka Soomaaliya', page_icon='🛣️', layout='centered')


@st.cache_resource
def load_model():
    return joblib.load(HERE / 'model.joblib')


def predict(image):
    model = load_model()
    probs = model.predict_proba(model_input(image)[None])[0]
    return sorted(zip(model.classes_, probs), key=lambda x: -x[1])


st.title('Waddadu ma fiican tahay?')
st.write('Soo geli sawir waddo. App-ku wuxuu kuu sheegayaa inay tahay **laami fiican**, '
         '**laami burbursan** ama **waddo bacaad ah**.')

upload = st.file_uploader('Dooro sawir, ama telefoonka ku qaad mid cusub', type=['jpg', 'jpeg', 'png', 'webp'])

examples = sorted((HERE / 'examples').glob('*.jpg'))
source = upload
if upload is None and examples:
    names = {ROADS[p.stem]['so']: p for p in examples if p.stem in ROADS}
    choice = st.radio('Sawir ma haysid? Mid kan ka mid ah ku tijaabi:', list(names), index=None, horizontal=True)
    source = names.get(choice)

if source is not None:
    try:
        image = load_image(source)
    except Exception:
        st.error('Sawirkan lama furi karo. Isku day sawir kale oo JPG ama PNG ah.')
        st.stop()

    with st.spinner('Waddada waa la eegayaa...'):
        ranked = predict(image)
    label, confidence = ranked[0]
    road = ROADS[label]

    left, right = st.columns(2)
    left.image(image)
    with right:
        if confidence < UNSURE:
            st.warning('**Ma hubo.** Isku day sawir ay waddadu si cad uga muuqato.')
            st.write(f"Waxay ugu eg tahay: **{road['so']}**")
        else:
            st.markdown(
                f"<div style='background:{road['color']};color:#fff;padding:1.1rem 1.25rem;border-radius:.6rem'>"
                f"<div style='font-size:1.6rem;font-weight:700;line-height:1.2'>{road['so']}</div>"
                f"<div>{road['en']}</div></div>", unsafe_allow_html=True)
            st.write('')
            st.write(road['text'])
        for name, p in ranked:
            st.progress(float(p), text=f"{ROADS[name]['so']}: {p:.0%}")

st.divider()
with st.expander('Ku saabsan model-ka'):
    c = INFO['test_support']
    st.write(f"Model: {INFO['model']}. Waxaa lagu tababaray {INFO['n_train']:,} sawir, waxaana lagu imtixaamay "
             f"{INFO['n_test']:,} sawir oo aanu hore u arag.")
    a, b = st.columns(2)
    a.metric('Test accuracy', f"{INFO['test_accuracy']:.1%}")
    b.metric('Test macro-F1', f"{INFO['test_macro_f1']:.1%}")
    st.write('Inta uu ka helay class kasta (test recall):')
    for name, r in INFO['test_recall'].items():
        st.write(f"- {ROADS[name]['so']}: {r:.0%} ({c[name]} sawir)")
    st.write('App-ku wuxuu yaqaan saddexdan nooc oo keliya. Sawir aan waddo ahayn xitaa mid ka mid ah ayuu u '
             'qoondeynayaa. Go\'aan ammaan ha ku saleyn.')
st.caption('Sawirka aad soo geliso app-ku ma keydiyo. Mashruuc waxbarasho oo Machine Learning ah.')
