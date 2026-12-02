import os
import shutil
import subprocess
import tempfile

import cv2
import numpy as np
import streamlit as st

st.set_page_config(page_title="Ratio Changer", page_icon="🎬", layout="centered")


# ---------- ffmpeg ढूँढना ----------
def get_ffmpeg():
    path = shutil.which("ffmpeg")
    if path:
        return path
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


FFMPEG = get_ffmpeg()


def find_cascade(name):
    """Haar फ़ाइल कई जगह ढूँढता है; न मिले तो इंटरनेट से डाउनलोड करता है।"""
    candidates = []
    try:
        candidates.append(cv2.data.haarcascades)
    except Exception:
        pass
    candidates.append(os.path.join(os.path.dirname(cv2.__file__), "data"))
    candidates.append("/usr/share/opencv4/haarcascades")
    candidates.append("/usr/share/opencv/haarcascades")
    candidates.append(os.path.join(tempfile.gettempdir(), "haar_cache"))
    for c in candidates:
        p = os.path.join(c, name)
        if os.path.exists(p):
            return p

    try:
        import urllib.request
        cache = os.path.join(tempfile.gettempdir(), "haar_cache")
        os.makedirs(cache, exist_ok=True)
        dest = os.path.join(cache, name)
        url = ("https://raw.githubusercontent.com/opencv/opencv/master/"
               "data/haarcascades/" + name)
        urllib.request.urlretrieve(url, dest)
        if os.path.exists(dest):
            return dest
    except Exception:
        pass
    return None


@st.cache_resource
def load_detectors():
    front = profile = None
    try:
        p1 = find_cascade("haarcascade_frontalface_default.xml")
        if p1:
            c = cv2.CascadeClassifier(p1)
            if not c.empty():
                front = c
        p2 = find_cascade("haarcascade_profileface.xml")
        if p2:
            c = cv2.CascadeClassifier(p2)
            if not c.empty():
                profile = c
    except Exception:
        front = profile = None
    return front, profile


# ---------- साइज़ ----------
MODE_V2H = "9:16 → 16:9 (वर्टिकल से हॉरिज़ॉन्टल)"
MODE_H2V = "16:9 → 9:16 (हॉरिज़ॉन्टल से वर्टिकल)"


def target_size(mode, quality):
    short = 1080 if quality == "1080p" else 720
    long_ = 1920 if quality == "1080p" else 1280
    if mode == MODE_V2H:
        return long_, short      # चौड़ा
    return short, long_          # लंबा


def crop_window(fw, fh, tw, th):
    """फ्रेम के अंदर टारगेट अनुपात की सबसे बड़ी खिड़की और पैन की दिशा।"""
    target = tw / th
    if fw / fh > target:
        ch = fh
        cw = int(round(fh * target))
        axis = "x"
    else:
        cw = fw
        ch = int(round(fw / target))
        axis = "y"
    cw = min(fw, cw - cw % 2)
    ch = min(fh, ch - ch % 2)
    return cw, ch, axis


# ---------- चेहरा/इंसान ढूँढना ----------
def detect_subject(frame, front, profile):
    h, w = frame.shape[:2]
    s = min(1.0, 640.0 / max(h, w))
    small = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    sh, sw = gray.shape[:2]
    min_size = max(20, int(0.04 * min(sh, sw)))

    faces = []
    if front is not None:
        faces = front.detectMultiScale(gray, 1.1, 5, minSize=(min_size, min_size))
    if len(faces) == 0 and profile is not None:
        faces = profile.detectMultiScale(gray, 1.1, 5, minSize=(min_size, min_size))
        if len(faces) == 0:
            flipped = cv2.flip(gray, 1)
            f2 = profile.detectMultiScale(flipped, 1.1, 5, minSize=(min_size, min_size))
            if len(f2) > 0:
                faces = np.array([[sw - x - fw_, y, fw_, fh_] for (x, y, fw_, fh_) in f2])
    if len(faces) == 0:
        return None

    x, y, fw_, fh_ = max(faces, key=lambda r: r[2] * r[3])
    return ((x + fw_ / 2) / sw, (y + fh_ / 2) / sh)


def smooth(arr, win):
    win = max(3, win | 1)
    pad = win // 2
    padded = np.pad(arr, (pad, pad), mode="edge")
    kernel = np.ones(win) / win
    return np.convolve(padded, kernel, mode="valid")


def build_track(samples, n, axis, focus_mode, manual, fps):
    """हर फ्रेम के लिए पैन-दिशा में विषय की नॉर्मलाइज़्ड पोज़िशन (0 से 1)।"""
    if focus_mode == "manual":
        return np.full(n, manual / 100.0)
    if focus_mode == "center" or not samples:
        return np.full(n, 0.5)

    k = 0 if axis == "x" else 1
    idxs = np.array(sorted(samples))
    vals = np.array([samples[i][k] for i in idxs], dtype=float)

    # झूठी पहचान हटाने के लिए मीडियन फ़िल्टर
    if len(vals) >= 5:
        med = np.copy(vals)
        for j in range(len(vals)):
            a, b = max(0, j - 2), min(len(vals), j + 3)
            med[j] = np.median(vals[a:b])
        vals = med

    track = np.interp(np.arange(n), idxs, vals)
    track = smooth(track, int(fps * 1.5))
    return track


# ---------- मुख्य काम ----------
def convert(in_path, out_path, tw, th, focus_mode, manual, crf, sharpen, progress_cb):
    front, profile = load_detectors()

    # पास 1: विषय की पोज़िशन ढूँढना
    cap = cv2.VideoCapture(in_path)
    if not cap.isOpened():
        return False, "वीडियो खुल नहीं पाया"
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = max(1, int(round(fps / 5)))
    samples = {}
    fw = fh = None
    idx = 0
    while True:
        if not cap.grab():
            break
        if idx % stride == 0:
            ok, frame = cap.retrieve()
            if ok:
                if fw is None:
                    fh, fw = frame.shape[:2]
                if focus_mode == "auto":
                    r = detect_subject(frame, front, profile)
                    if r:
                        samples[idx] = r
        idx += 1
        if idx % 30 == 0:
            progress_cb(0.0)
    n_frames = idx
    cap.release()

    if fw is None or n_frames == 0:
        return False, "वीडियो में फ्रेम नहीं मिले"

    cw, ch, axis = crop_window(fw, fh, tw, th)
    track = build_track(samples, n_frames, axis, focus_mode, manual, fps)

    # पास 2: क्रॉप करके ffmpeg को भेजना
    cap = cv2.VideoCapture(in_path)
    err_path = out_path + ".log"
    errlog = open(err_path, "wb")
    cmd = [
        FFMPEG, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{tw}x{th}",
        "-r", f"{fps:.3f}", "-i", "pipe:0",
        "-i", in_path,
        "-map", "0:v", "-map", "1:a?",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest", "-movflags", "+faststart",
        out_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=errlog)

    upscale = (tw > cw) or (th > ch)
    interp = cv2.INTER_CUBIC if upscale else cv2.INTER_AREA

    i = 0
    broken = False
    try:
        while i < n_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[0] != fh or frame.shape[1] != fw:
                frame = cv2.resize(frame, (fw, fh))

            pos = float(track[min(i, n_frames - 1)])
            if axis == "x":
                x0 = int(round(pos * fw - cw * 0.5))
                y0 = 0
            else:
                x0 = 0
                y0 = int(round(pos * fh - ch * 0.4))   # चेहरे के ऊपर थोड़ी जगह
            x0 = max(0, min(fw - cw, x0))
            y0 = max(0, min(fh - ch, y0))

            crop = frame[y0:y0 + ch, x0:x0 + cw]
            out = cv2.resize(crop, (tw, th), interpolation=interp)
            if sharpen and upscale:
                blur = cv2.GaussianBlur(out, (0, 0), 1.2)
                out = cv2.addWeighted(out, 1.5, blur, -0.5, 0)

            proc.stdin.write(out.tobytes())
            i += 1
            if i % 10 == 0:
                progress_cb(i / n_frames)
    except BrokenPipeError:
        broken = True
    finally:
        cap.release()
        try:
            proc.stdin.close()
        except Exception:
            pass
        proc.wait()
        errlog.close()

    ok = (proc.returncode == 0) and not broken and os.path.exists(out_path)
    err = ""
    if not ok:
        try:
            with open(err_path, "r", errors="ignore") as fh_:
                err = fh_.read()[-1500:]
        except Exception:
            pass
    return ok, err


# ---------- UI ----------
st.title("🎬 Ratio Changer")
st.caption("वीडियो को स्मार्ट क्रॉप से 9:16 ↔ 16:9 में बदलें। न ब्लर, न पट्टी। फ्रेम चेहरे को फॉलो करता है।")

if not FFMPEG:
    st.error("ffmpeg नहीं मिला। packages.txt और requirements.txt GitHub में डालिए।")
    st.stop()

_front, _profile = load_detectors()
if _front is None:
    st.warning("चेहरा पहचानने वाला टूल इस सर्वर पर नहीं चला, इसलिए 'ऑटो' में भी बीच के हिस्से से क्रॉप होगा। "
               "requirements.txt में opencv-python-headless<5 रखिए।")

files = st.file_uploader(
    "वीडियो अपलोड करें (एक या कई)",
    type=["mp4", "mov", "mkv", "avi", "webm", "m4v"],
    accept_multiple_files=True,
)

mode = st.radio("क्या बदलना है?", [MODE_V2H, MODE_H2V])

focus_label = st.radio(
    "फ्रेम किस पर रहे?",
    ["ऑटो (चेहरा फॉलो करे)", "बीच में", "मैन्युअल पोज़िशन"],
)
focus_mode = {"ऑटो (चेहरा फॉलो करे)": "auto", "बीच में": "center", "मैन्युअल पोज़िशन": "manual"}[focus_label]

manual = 50
if focus_mode == "manual":
    if mode == MODE_V2H:
        manual = st.slider("ऊपर ←→ नीचे (कौन सा हिस्सा रखना है)", 0, 100, 40)
    else:
        manual = st.slider("बाएँ ←→ दाएँ (कौन सा हिस्सा रखना है)", 0, 100, 50)

c1, c2 = st.columns(2)
quality = c1.selectbox("क्वालिटी", ["1080p", "720p"])
file_q = c2.selectbox("फ़ाइल क्वालिटी", ["बढ़िया (बड़ी फ़ाइल)", "सामान्य", "छोटी फ़ाइल"], index=1)
crf = {"बढ़िया (बड़ी फ़ाइल)": 18, "सामान्य": 22, "छोटी फ़ाइल": 27}[file_q]

sharpen = st.checkbox("शार्पनिंग (बड़ा करने पर वीडियो थोड़ा साफ़ दिखे)", value=True)

if mode == MODE_V2H:
    st.info("ध्यान दें: 9:16 से 16:9 में ऊपर-नीचे का कुछ हिस्सा कटेगा। सोर्स वीडियो जितनी अच्छी क्वालिटी का होगा, नतीजा उतना साफ़ आएगा।")

if files and st.button("🚀 कन्वर्ट करें", type="primary", use_container_width=True):
    tw, th = target_size(mode, quality)
    st.write(f"आउटपुट साइज़: {tw} x {th}")

    with tempfile.TemporaryDirectory() as tmp:
        for i, f in enumerate(files):
            name = os.path.splitext(f.name)[0]
            in_path = os.path.join(tmp, f"in_{i}_{f.name}")
            out_path = os.path.join(tmp, f"out_{i}.mp4")
            with open(in_path, "wb") as fh:
                fh.write(f.getbuffer())

            st.write(f"**{f.name}** बदल रहा है...")
            bar = st.progress(0.0)

            def cb(p, bar=bar):
                bar.progress(min(max(p, 0.0), 1.0))

            ok, err = convert(in_path, out_path, tw, th, focus_mode, manual, crf, sharpen, cb)
            bar.progress(1.0)

            if ok:
                st.success(f"✅ {f.name} तैयार")
                with open(out_path, "rb") as fh:
                    data = fh.read()
                st.video(data)
                st.download_button(
                    f"⬇️ {name}_{tw}x{th}.mp4 डाउनलोड करें",
                    data,
                    file_name=f"{name}_{tw}x{th}.mp4",
                    mime="video/mp4",
                    key=f"dl_{i}",
                    use_container_width=True,
                )
            else:
                st.error(f"❌ {f.name} में दिक्कत आई")
                with st.expander("एरर देखें"):
                    st.code(err or "कोई डिटेल नहीं मिली")

    st.balloons()
elif not files:
    st.write("👆 पहले वीडियो अपलोड कीजिए")
