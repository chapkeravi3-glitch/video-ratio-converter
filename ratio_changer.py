import os
import shutil
import subprocess
import tempfile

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


# ---------- साइज़ ----------
def target_size(mode, quality):
    h_small = 1080 if quality == "1080p" else 720
    w_big = 1920 if quality == "1080p" else 1280
    if mode == "9:16 → 16:9 (वर्टिकल से हॉरिज़ॉन्टल)":
        return w_big, h_small          # 1920x1080 / 1280x720
    return h_small, w_big              # 1080x1920 / 720x1280


# ---------- फ़िल्टर ----------
def build_filter(W, H, bg_type, blur, color_hex):
    if bg_type == "ब्लर बैकग्राउंड":
        sw, sh = max(W // 4, 2), max(H // 4, 2)
        sigma = max(blur / 4, 1)
        return (
            "[0:v]split=2[bg][fg];"
            f"[bg]scale={sw}:{sh}:force_original_aspect_ratio=increase,"
            f"crop={sw}:{sh},gblur=sigma={sigma},scale={W}:{H},setsar=1[b];"
            f"[fg]scale={W}:{H}:force_original_aspect_ratio=decrease,setsar=1[f];"
            "[b][f]overlay=(W-w)/2:(H-h)/2,format=yuv420p[v]"
        )
    color = color_hex.lstrip("#")
    return (
        f"[0:v]scale={W}:{H}:force_original_aspect_ratio=decrease,"
        f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=0x{color},setsar=1,format=yuv420p[v]"
    )


# ---------- कन्वर्ट ----------
def convert(in_path, out_path, W, H, bg_type, blur, color_hex, crf):
    flt = build_filter(W, H, bg_type, blur, color_hex)
    cmd = [
        FFMPEG, "-y", "-i", in_path,
        "-filter_complex", flt,
        "-map", "[v]", "-map", "0:a?",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart",
        out_path,
    ]
    p = subprocess.run(cmd, capture_output=True, text=True)
    return p.returncode == 0, p.stderr[-1500:]


# ---------- UI ----------
st.title("🎬 Ratio Changer")
st.caption("वीडियो को बिना काटे 9:16 ↔ 16:9 में बदलें")

if not FFMPEG:
    st.error("ffmpeg नहीं मिला। requirements.txt और packages.txt GitHub में डालिए (नीचे गाइड देखें)।")
    st.stop()

files = st.file_uploader(
    "वीडियो अपलोड करें (एक या कई)",
    type=["mp4", "mov", "mkv", "avi", "webm", "m4v"],
    accept_multiple_files=True,
)

mode = st.radio(
    "क्या बदलना है?",
    ["9:16 → 16:9 (वर्टिकल से हॉरिज़ॉन्टल)", "16:9 → 9:16 (हॉरिज़ॉन्टल से वर्टिकल)"],
)

bg_type = st.radio("बैकग्राउंड", ["ब्लर बैकग्राउंड", "सादा रंग"], horizontal=True)

blur = 40
color_hex = "#000000"
if bg_type == "ब्लर बैकग्राउंड":
    blur = st.slider("ब्लर कितना हो", 10, 100, 40)
else:
    color_hex = st.color_picker("रंग चुनें", "#000000")

c1, c2 = st.columns(2)
quality = c1.selectbox("क्वालिटी", ["1080p", "720p"])
speed_q = c2.selectbox("फ़ाइल क्वालिटी", ["बढ़िया (बड़ी फ़ाइल)", "सामान्य", "छोटी फ़ाइल"], index=1)
crf = {"बढ़िया (बड़ी फ़ाइल)": 18, "सामान्य": 22, "छोटी फ़ाइल": 27}[speed_q]

if files and st.button("🚀 कन्वर्ट करें", type="primary", use_container_width=True):
    W, H = target_size(mode, quality)
    st.info(f"आउटपुट साइज़: {W} x {H}")
    bar = st.progress(0.0)

    with tempfile.TemporaryDirectory() as tmp:
        for i, f in enumerate(files):
            name = os.path.splitext(f.name)[0]
            in_path = os.path.join(tmp, f"in_{i}_{f.name}")
            out_path = os.path.join(tmp, f"out_{i}.mp4")
            with open(in_path, "wb") as fh:
                fh.write(f.getbuffer())

            with st.spinner(f"{f.name} बदल रहा है..."):
                ok, err = convert(in_path, out_path, W, H, bg_type, blur, color_hex, crf)

            if ok and os.path.exists(out_path):
                st.success(f"✅ {f.name} तैयार")
                with open(out_path, "rb") as fh:
                    data = fh.read()
                st.video(data)
                st.download_button(
                    f"⬇️ {name}_{W}x{H}.mp4 डाउनलोड करें",
                    data,
                    file_name=f"{name}_{W}x{H}.mp4",
                    mime="video/mp4",
                    key=f"dl_{i}",
                    use_container_width=True,
                )
            else:
                st.error(f"❌ {f.name} में दिक्कत आई")
                with st.expander("एरर देखें"):
                    st.code(err)

            bar.progress((i + 1) / len(files))

    st.balloons()
elif not files:
    st.write("👆 पहले वीडियो अपलोड कीजिए")
