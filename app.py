import streamlit as st
import cv2
import time
import pandas as pd
from deepface import DeepFace
import numpy as np
from PIL import Image
import plotly.express as px
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")
st.set_option('client.showErrorDetails', False)

# Streamlit Page Setup
st.set_page_config(page_title="Face Expression Monitor", layout="centered")

# ----------------------------
# Helper utilities
# ----------------------------
def current_time_str():
    return time.strftime("%H:%M:%S", time.localtime())

def pil_from_cv2(frame_bgr):
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(frame_rgb)

EMOTIONS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

# ----------------------------
# Session state initialization
# ----------------------------
if 'page' not in st.session_state:
    st.session_state['page'] = 'intro'
if 'running' not in st.session_state:
    st.session_state['running'] = False
if 'records' not in st.session_state:
    st.session_state['records'] = []
if 'capture' not in st.session_state:
    st.session_state['capture'] = None
if 'last_analyze_time' not in st.session_state:
    st.session_state['last_analyze_time'] = 0
if 'last_emotion' not in st.session_state:
    st.session_state['last_emotion'] = None

# ----------------------------
# Inject custom CSS
# ----------------------------
st.markdown("""
<style>
body {
    background-image: url('https://i.ibb.co/4tZhVnW/background.jpg');
    background-size: cover;
    background-position: center;
    font-family: 'OCR A Std', monospace;
    color: white;
}

h1, h2, h3, h4, h5 {
    font-family: 'Imprint MT Shadow', serif !important;
    text-shadow: 1px 1px 3px black;
}

button, .stButton>button {
    background-color: #222;
    color: #f0f0f0;
    font-family: 'OCR A Std', monospace;
    font-size: 18px;
    border-radius: 12px;
    border: 2px solid #fff;
    transition: all 0.3s ease;
}
button:hover {
    background-color: #444;
    transform: scale(1.05);
}
</style>
""", unsafe_allow_html=True)

# ----------------------------
# Page 1: Intro
# ----------------------------
def show_intro():
    st.markdown("<h1 style='text-align:center;'>Face Expression Monitor!</h1>", unsafe_allow_html=True)
    st.write("")
    name = st.text_input("Enter your name:", key="username_input", placeholder="Your name here")
    st.write("Welcome! Click below to begin your emotion monitoring session.")
    
    if st.button("Let's Go!"):
        if not name.strip():
            st.warning("Please enter your name before starting.")
            return

        st.session_state['name'] = name.strip()
        st.session_state['records'] = []
        st.session_state['running'] = True
        st.session_state['page'] = 'live'

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("Could not access webcam. Check permissions.")
            st.session_state['running'] = False
            return
        st.session_state['capture'] = cap

# ----------------------------
# Page 2: Live session
# ----------------------------
def show_live_session():
    st.markdown("<h2>Your Session!</h2>", unsafe_allow_html=True)
    name = st.session_state.get('name', 'User')

    col1, col2 = st.columns([3, 1])
    with col1:
        video_placeholder = st.image(np.zeros((480,640,3), dtype=np.uint8), channels="RGB")
    with col2:
        emotion_text = st.empty()
        time_text = st.empty()
        st.write("") 
        if st.button("End"):
            st.session_state['running'] = False
            st.session_state['page'] = 'summary'
            if st.session_state['capture'] is not None:
                st.session_state['capture'].release()
                st.session_state['capture'] = None
            return

    cap = st.session_state['capture']
    if cap is None:
        st.error("Webcam not initialized.")
        st.session_state['running'] = False
        return

    sample_interval = 0.6
    ret, frame = cap.read()
    if not ret:
        st.error("Failed to read frame from webcam.")
        st.session_state['running'] = False
        return

    video_placeholder.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_container_width=True)
    time_text.markdown(f"**Time:** {current_time_str()}")

    now = time.time()
    if now - st.session_state['last_analyze_time'] > sample_interval:
        st.session_state['last_analyze_time'] = now
        try:
            result = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)
            top_emotion = result[0]['dominant_emotion']
            confidence = result[0]['emotion'][top_emotion]
        except Exception:
            top_emotion = "neutral"
            confidence = 0.0

        if top_emotion != st.session_state['last_emotion']:
            st.session_state['last_emotion'] = top_emotion
            snapshot = pil_from_cv2(frame.copy())
            st.session_state['records'].append({
                "time": current_time_str(),
                "ts": now,
                "emotion": top_emotion,
                "confidence": float(confidence),
                "frame": snapshot
            })
            emotion_text.markdown(f"**{name} is {top_emotion.upper()}**")
        else:
            emotion_text.markdown(f"**{name} is {top_emotion.upper()}**")

    time.sleep(0.05)
    st.rerun()

# ----------------------------
# Page 3: Summary
# ----------------------------
def show_summary():
    st.markdown("<h2 style='text-align:center;'>Summary</h2>", unsafe_allow_html=True)
    name = st.session_state.get('name', 'User')
    records = st.session_state.get('records', [])

    if not records:
        st.info("No emotions recorded.")
        if st.button("Home"):
            st.session_state['page'] = 'intro'
        return

    df = pd.DataFrame([{"time": r["time"], "ts": r["ts"], "emotion": r["emotion"], "confidence": r["confidence"]} for r in records])

    st.subheader("Emotion Distribution")
    counts = df['emotion'].value_counts().reset_index()
    counts.columns = ['emotion', 'count']
    fig = px.pie(counts, names='emotion', values='count', title='Emotion Share')
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Emotion Timeline")
    emotion_order = {e:i for i,e in enumerate(EMOTIONS)}
    df['emotion_idx'] = df['emotion'].map(lambda e: emotion_order.get(e, 6))
    timeline_fig = px.line(df.sort_values('ts'), x='time', y='emotion_idx', markers=True,
                           labels={'emotion_idx':'emotion (index)', 'time':'time'},
                           title='Emotion Changes')
    timeline_fig.update_yaxes(tickmode='array', tickvals=list(emotion_order.values()), ticktext=list(emotion_order.keys()))
    st.plotly_chart(timeline_fig, use_container_width=True)

    st.subheader("Snapshots")
    cols = st.columns(3)
    for i, rec in enumerate(records):
        with cols[i % 3]:
            st.image(rec['frame'], caption=f"{rec['time']} — {rec['emotion']}", use_container_width=True)

    top = df['emotion'].mode()[0] if not df.empty else "neutral"
    st.markdown(f"### {name} were mostly **{top.upper()}** in this session.")

    c1, c2 = st.columns(2)
    if c1.button("Go Home"):
        st.session_state['page'] = 'intro'
    if c2.button("End / Quit"):
        st.session_state['page'] = 'intro'
        st.success("Session ended. Thank you!")

# ----------------------------
# Main
# ----------------------------
def main():
    page = st.session_state.get('page', 'intro')
    if page == 'intro':
        show_intro()
    elif page == 'live':
        if not st.session_state.get('running', False):
            st.session_state['page'] = 'intro'
            st.rerun()
        else:
            show_live_session()
    elif page == 'summary':
        show_summary()

if __name__ == "__main__":
    main()
