"""
app.py
------
Streamlit UI for Stage 1 — Image Face Detection.
Run with:  streamlit run app.py
"""

import streamlit as st
from pathlib import Path

from face_detector import bytes_to_bgr, detect_faces, bgr_to_rgb, FaceResult
from video_processor import process_video_bytes, VideoStats
from face_comparator import (
    DEFAULT_COSINE_THRESHOLD,
    ComparisonResult,
    compare_faces,
)

# ─────────────────────────────────────────────
#  Page configuration  (must be the FIRST st.* call)
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Face Detection | Stage 1",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────
#  Custom CSS — Botanical Green & Beige theme
#  Palette:
#    Dark green     #0A3323
#    Moss green     #839958
#    Beige          #F7F4D5
#    Rosy brown     #D3968C
#    Midnight green #105666
# ─────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* ── Global ── */
    html, body, [class*="css"] {
        font-family: 'Inter', 'Segoe UI', sans-serif;
        color: #0A3323;
    }
    .stApp {
        background-color: #F7F4D5;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1100px;
    }

    /* ── Header banner ── */
    .hero {
        background: linear-gradient(135deg, #0A3323 0%, #105666 100%);
        border-radius: 14px;
        padding: 2rem 2.5rem;
        margin-bottom: 1.8rem;
        color: #F7F4D5;
        border-bottom: 4px solid #839958;
        box-shadow: 0 6px 20px rgba(10, 51, 35, 0.14);
    }
    .hero h1 { font-size: 2rem; margin: 0 0 .4rem; font-weight: 700; color: #F7F4D5; }
    .hero p  { font-size: 1rem; margin: 0; color: #F7F4D5; opacity: .9; }

    /* ── Upload card ── */
    .upload-card {
        background: rgba(255, 255, 255, 0.55);
        border: 2px dashed #839958;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        margin-bottom: 1.2rem;
    }

    /* ── Metric pill ── */
    .metric-pill {
        display: inline-block;
        background: #eaf1dd;
        color: #0A3323;
        font-size: 1.15rem;
        font-weight: 700;
        padding: .45rem 1.2rem;
        border-radius: 50px;
        border: 2px solid #839958;
        margin-bottom: .5rem;
    }
    .metric-pill.zero {
        background: #f8e6e3;
        color: #0A3323;
        border-color: #D3968C;
    }

    /* ── Image section heading ── */
    .img-heading {
        font-size: .85rem;
        font-weight: 700;
        letter-spacing: .06em;
        text-transform: uppercase;
        color: #105666;
        margin-bottom: .4rem;
    }

    /* ── Info / warning banners ── */
    .info-box {
        background: #e5f0f2;
        border-left: 5px solid #105666;
        border-radius: 6px;
        padding: .75rem 1rem;
        font-size: .92rem;
        color: #0A3323;
        margin-top: 1rem;
    }
    .warn-box {
        background: #faece9;
        border-left: 5px solid #D3968C;
        border-radius: 6px;
        padding: .75rem 1rem;
        font-size: .92rem;
        color: #0A3323;
        margin-top: .5rem;
    }

    /* ── Tabs & buttons accent polish ── */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        border-bottom: 2px solid #dcd7b4;
    }
    .stTabs [data-baseweb="tab"] {
        color: #105666;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        color: #0A3323 !important;
        border-bottom-color: #105666 !important;
    }
    .stButton > button[kind="primary"] {
        background-color: #105666;
        color: #F7F4D5;
        border: none;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #0A3323;
        color: #F7F4D5;
    }

    /* ── Divider ── */
    .custom-hr {
        border: none;
        border-top: 1px solid #d7d2af;
        margin: 1.5rem 0;
    }

    /* ── Footer ── */
    .footer {
        text-align: center;
        color: #5b6e58;
        font-size: .78rem;
        margin-top: 3rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────
#  Hero header
# ─────────────────────────────────────────────
st.markdown(
    """
    <div class="hero">
        <h1>🔍 Face Detection &amp; Comparison</h1>
        <p>Stage 1, 2 &amp; 3 · Image Detection, Video Detection &amp; Face Comparison
        &nbsp;|&nbsp; MediaPipe + OpenCV SFace</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────
#  Sidebar — MediaPipe tuning parameters
# ─────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Detection Settings")
    st.caption("Adjust to control sensitivity and detection range.")

    min_confidence = st.slider(
        "Min Confidence",
        min_value=0.1, max_value=0.95, value=0.5, step=0.05,
        help="Minimum score (0–1) for a detection to be kept. "
             "Lower → catches more faces (useful for group photos). "
             "Higher → fewer but more certain detections.",
    )
    model_selection = st.radio(
        "Detection Mode",
        options=[0, 1],
        format_func=lambda x: "Standard (portraits & close-ups)"
                              if x == 0 else "Group-photo boost (multi-tile)",
        index=1,
        help="Standard runs a single pass over the full image. "
             "Group-photo boost also scans overlapping tiles to catch "
             "smaller or distant faces in wide group photos.",
    )

    st.markdown("---")
    st.markdown(
        "**ℹ️ MediaPipe BlazeFace** is a lightweight deep-learning "
        "face detector from Google. It is significantly more accurate "
        "than Haar Cascade on group photos, angled faces and varying "
        "lighting conditions, with virtually no false positives on "
        "clothing or background textures.",
    )

# ─────────────────────────────────────────────
#  Helper — format seconds as MM:SS
# ─────────────────────────────────────────────
def _format_duration(seconds: float) -> str:
    mins, secs = divmod(int(round(seconds)), 60)
    return f"{mins:02d}:{secs:02d} ({seconds:.1f}s)"


# ─────────────────────────────────────────────
#  Tabs: Image Detection (Stage 1) | Video Detection (Stage 2) | Face Comparison (Stage 3)
# ─────────────────────────────────────────────
tab_image, tab_video, tab_compare = st.tabs(
    ["🖼️ Image Face Detection", "🎬 Video Face Detection", "🪪 Face Comparison"]
)

# ═════════════════════════════════════════════
#  TAB 1 — Stage 1: Image Face Detection
# ═════════════════════════════════════════════
with tab_image:
    st.markdown('<div class="upload-card">', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "📂  Drop an image here or click to browse",
        type=["jpg", "jpeg", "png"],
        label_visibility="visible",
        key="image_uploader",
    )
    st.markdown(
        "<small style='color:#78909c;'>Supported formats: JPG · JPEG · PNG</small>",
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

    if uploaded_file is None:
        st.markdown(
            '<div class="info-box">👆 Upload an image above to start face detection.</div>',
            unsafe_allow_html=True,
        )
    else:
        raw_bytes = uploaded_file.read()
        image_bgr = bytes_to_bgr(raw_bytes)

        if image_bgr is None:
            st.error(
                "❌ Could not decode the uploaded file as an image. "
                "Please upload a valid JPG or PNG."
            )
        else:
            try:
                annotated_bgr, faces = detect_faces(
                    image_bgr,
                    min_confidence=min_confidence,
                    model_selection=model_selection,
                )
            except Exception as exc:
                st.error(f"❌ Detection error: {exc}")
                faces = None

            if faces is not None:
                face_count = len(faces)
                original_rgb = bgr_to_rgb(image_bgr)
                annotated_rgb = bgr_to_rgb(annotated_bgr)

                st.markdown('<hr class="custom-hr">', unsafe_allow_html=True)

                res_col, _ = st.columns([3, 1])
                with res_col:
                    st.subheader("📊 Detection Results")

                pill_class = "metric-pill" if face_count > 0 else "metric-pill zero"
                icon = "🟢" if face_count > 0 else "🔴"
                noun = "face" if face_count == 1 else "faces"

                st.markdown(
                    f'<div class="{pill_class}">{icon} &nbsp;{face_count} {noun} detected</div>',
                    unsafe_allow_html=True,
                )

                if face_count == 0:
                    st.markdown(
                        '<div class="warn-box">'
                        "⚠️ No faces were detected in this image. "
                        "Try lowering the <b>Min Confidence</b> in the sidebar, "
                        "switching to <b>Group-photo boost</b> mode, or upload an image "
                        "with clearer, more visible faces."
                        "</div>",
                        unsafe_allow_html=True,
                    )

                st.markdown('<hr class="custom-hr">', unsafe_allow_html=True)

                col_orig, col_det = st.columns(2, gap="large")
                h, w = image_bgr.shape[:2]
                dim_text = f"{w} × {h} px"

                with col_orig:
                    st.markdown('<p class="img-heading">🖼️ Original Image</p>', unsafe_allow_html=True)
                    st.image(original_rgb, use_container_width=True)
                    st.caption(f"Filename: {uploaded_file.name} &nbsp;·&nbsp; {dim_text}")

                with col_det:
                    st.markdown('<p class="img-heading">✅ Detected Faces</p>', unsafe_allow_html=True)
                    st.image(annotated_rgb, use_container_width=True)
                    if face_count > 0:
                        st.caption(
                            f"{face_count} face(s) highlighted with green bounding boxes."
                        )
                    else:
                        st.caption("No faces highlighted — none were detected.")

                if face_count > 0:
                    with st.expander("📋 Face Bounding-Box Coordinates", expanded=False):
                        import pandas as pd

                        rows = [
                            {
                                "Face #": i + 1,
                                "X (left)": fr.box[0],
                                "Y (top)": fr.box[1],
                                "Width (px)": fr.box[2],
                                "Height (px)": fr.box[3],
                                "Confidence": f"{fr.confidence * 100:.1f}%",
                            }
                            for i, fr in enumerate(faces)
                        ]
                        df = pd.DataFrame(rows)
                        st.dataframe(df, use_container_width=True, hide_index=True)

# ═════════════════════════════════════════════
#  TAB 2 — Stage 2: Video Face Detection
# ═════════════════════════════════════════════
with tab_video:
    st.markdown('<div class="upload-card">', unsafe_allow_html=True)
    uploaded_video = st.file_uploader(
        "🎬  Drop a video here or click to browse",
        type=["mp4", "mov", "avi"],
        label_visibility="visible",
        key="video_uploader",
    )
    st.markdown(
        "<small style='color:#78909c;'>Supported formats: MP4 · MOV · AVI "
        "&nbsp;|&nbsp; Tip: Standard mode is fastest for video</small>",
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

    if uploaded_video is None:
        st.markdown(
            '<div class="info-box">👆 Upload a video above to detect faces frame by frame.</div>',
            unsafe_allow_html=True,
        )
    else:
        raw_video_bytes = uploaded_video.getvalue()
        cache_key = (
            uploaded_video.name,
            len(raw_video_bytes),
            min_confidence,
            model_selection,
        )

        run_btn = st.button(
            "▶️ Detect Faces in Video",
            type="primary",
            use_container_width=False,
        )

        if run_btn:
            progress_bar = st.progress(0, text="Initializing video processor...")

            def _on_progress(done: int, total: int) -> None:
                pct = min(int((done / max(total, 1)) * 100), 100)
                progress_bar.progress(
                    pct,
                    text=f"Processing frame {done} / {total} ({pct}%)...",
                )

            try:
                out_bytes, stats = process_video_bytes(
                    raw_video_bytes,
                    filename=uploaded_video.name,
                    min_confidence=min_confidence,
                    model_selection=model_selection,
                    progress_callback=_on_progress,
                )
                progress_bar.empty()
                st.session_state["video_result"] = {
                    "key": cache_key,
                    "bytes": out_bytes,
                    "stats": stats,
                }
            except ValueError as exc:
                progress_bar.empty()
                st.error(f"❌ Invalid or unreadable video: {exc}")
            except Exception as exc:
                progress_bar.empty()
                st.error(f"❌ Video processing error: {exc}")

        cached = st.session_state.get("video_result")
        if cached and cached.get("key") == cache_key:
            out_bytes: bytes = cached["bytes"]
            stats: VideoStats = cached["stats"]

            st.markdown('<hr class="custom-hr">', unsafe_allow_html=True)
            st.subheader("📊 Video Statistics")

            m1, m2, m3 = st.columns(3)
            m1.metric("Duration", _format_duration(stats.duration_seconds))
            m2.metric("Original Frame Rate", f"{stats.fps:.2f} FPS")
            m3.metric("Resolution", f"{stats.width} × {stats.height} px")

            m4, m5, m6 = st.columns(3)
            m4.metric("Frames Processed", f"{stats.frames_processed:,}")
            m5.metric("Max Faces in Single Frame", f"{stats.max_faces_in_frame}")
            m6.metric("Total Face Detections", f"{stats.total_face_detections:,}")

            st.caption(
                "ℹ️ **Total Face Detections** is the sum of faces detected in every "
                "individual frame (detections per frame), **not** the number of unique people."
            )

            if stats.total_face_detections == 0:
                st.markdown(
                    '<div class="warn-box">'
                    "⚠️ No faces were detected in any frame of this video. "
                    "Try lowering <b>Min Confidence</b> in the sidebar or switching "
                    "to <b>Group-photo boost</b> mode."
                    "</div>",
                    unsafe_allow_html=True,
                )

            st.markdown('<hr class="custom-hr">', unsafe_allow_html=True)

            vcol_orig, vcol_proc = st.columns(2, gap="large")
            with vcol_orig:
                st.markdown('<p class="img-heading">🎥 Original Video</p>', unsafe_allow_html=True)
                st.video(raw_video_bytes)
                st.caption(f"Filename: {uploaded_video.name}")

            with vcol_proc:
                st.markdown('<p class="img-heading">✅ Processed Video</p>', unsafe_allow_html=True)
                st.video(out_bytes)
                st.caption("Annotated with green bounding boxes and confidence scores.")

            out_stem = Path(uploaded_video.name).stem
            st.download_button(
                label="⬇️ Download Processed Video (MP4)",
                data=out_bytes,
                file_name=f"{out_stem}_detected.mp4",
                mime="video/mp4",
            )
        elif not run_btn:
            st.markdown(
                '<div class="info-box">🎬 Video loaded. Click <b>Detect Faces in Video</b> above to process it.</div>',
                unsafe_allow_html=True,
            )

# ═════════════════════════════════════════════
#  TAB 3 — Stage 3: Face Comparison
# ═════════════════════════════════════════════
with tab_compare:
    st.markdown(
        '<div class="info-box">'
        "🔒 <b>Consent &amp; Privacy Notice:</b> Only upload images you have "
        "permission to compare. Images and facial embeddings are processed "
        "strictly in memory and are never saved or stored."
        "</div>",
        unsafe_allow_html=True,
    )
    st.markdown("")

    up_col1, up_col2 = st.columns(2, gap="large")
    with up_col1:
        st.markdown('<p class="img-heading">📸 Face Image 1</p>', unsafe_allow_html=True)
        cmp_file_1 = st.file_uploader(
            "Upload first face image",
            type=["jpg", "jpeg", "png"],
            key="compare_uploader_1",
        )
    with up_col2:
        st.markdown('<p class="img-heading">📸 Face Image 2</p>', unsafe_allow_html=True)
        cmp_file_2 = st.file_uploader(
            "Upload second face image",
            type=["jpg", "jpeg", "png"],
            key="compare_uploader_2",
        )

    opt_col1, opt_col2 = st.columns([2, 1])
    with opt_col1:
        allow_multi = st.checkbox(
            "If an image has multiple faces, automatically select the largest face",
            value=False,
            help="By default, multi-face images are rejected to avoid ambiguous comparisons.",
        )
    with opt_col2:
        cosine_threshold = st.slider(
            "Similarity Threshold (Cosine)",
            min_value=0.15,
            max_value=0.75,
            value=DEFAULT_COSINE_THRESHOLD,
            step=0.01,
            help="OpenCV SFace's published default threshold is 0.363.",
        )

    if cmp_file_1 is None or cmp_file_2 is None:
        st.markdown(
            '<div class="info-box">👆 Upload two face images above to compare their facial embeddings.</div>',
            unsafe_allow_html=True,
        )
    else:
        bgr1 = bytes_to_bgr(cmp_file_1.getvalue())
        bgr2 = bytes_to_bgr(cmp_file_2.getvalue())

        if bgr1 is None or bgr2 is None:
            st.error(
                "❌ Could not decode one or both uploaded files. "
                "Please upload valid JPG, JPEG, or PNG images."
            )
        else:
            # Show both uploaded images side by side immediately
            prev_c1, prev_c2 = st.columns(2, gap="large")

            try:
                cmp_res: ComparisonResult = compare_faces(
                    bgr1,
                    bgr2,
                    min_confidence=min_confidence,
                    model_selection=model_selection,
                    threshold=cosine_threshold,
                    allow_largest_on_multi=allow_multi,
                )

                for w_msg in cmp_res.warnings:
                    st.warning(f"⚠️ {w_msg}")

                with prev_c1:
                    st.markdown('<p class="img-heading">🖼️ Image 1 (Detected Face)</p>', unsafe_allow_html=True)
                    st.image(bgr_to_rgb(cmp_res.annotated_img1), use_container_width=True)
                    st.caption(
                        f"{cmp_file_1.name} · Detection confidence: {cmp_res.face1.confidence * 100:.1f}%"
                    )

                with prev_c2:
                    st.markdown('<p class="img-heading">🖼️ Image 2 (Detected Face)</p>', unsafe_allow_html=True)
                    st.image(bgr_to_rgb(cmp_res.annotated_img2), use_container_width=True)
                    st.caption(
                        f"{cmp_file_2.name} · Detection confidence: {cmp_res.face2.confidence * 100:.1f}%"
                    )

                st.markdown('<hr class="custom-hr">', unsafe_allow_html=True)
                st.subheader("📊 Comparison Result")

                score = cmp_res.cosine_similarity
                pill_cls = "metric-pill" if cmp_res.is_similar else "metric-pill zero"
                status_icon = "🟢" if cmp_res.is_similar else "🟠"
                status_label = (
                    "Likely Same Person (Above Threshold)"
                    if cmp_res.is_similar
                    else "Likely Different People (Below Threshold)"
                )

                st.markdown(
                    f'<div class="{pill_cls}">{status_icon} &nbsp;{status_label}</div>',
                    unsafe_allow_html=True,
                )

                sc1, sc2, sc3 = st.columns(3)
                sc1.metric(
                    "Cosine Similarity",
                    f"{score:.3f}",
                    delta=f"{score - cmp_res.threshold:+.3f} vs threshold",
                )
                sc2.metric("Decision Threshold", f"{cmp_res.threshold:.3f}")
                sc3.metric(
                    "Similarity (%)",
                    f"{max(0.0, min(1.0, score)) * 100.0:.1f}%",
                )

                st.markdown(
                    '<div class="warn-box">'
                    "ℹ️ <b>Important Limitation:</b> A cosine similarity score estimates "
                    "embedding proximity only and is <b>not proof of identity</b>. "
                    "Lighting, head pose, facial expression, age, and image resolution "
                    "can all affect the score."
                    "</div>",
                    unsafe_allow_html=True,
                )

                with st.expander("🔬 Prepared Face Crops (112 × 112 px inputs to SFace)", expanded=False):
                    cr1, cr2 = st.columns(2)
                    with cr1:
                        st.image(cmp_res.crop1_rgb, caption="Prepared Face 1", width=160)
                    with cr2:
                        st.image(cmp_res.crop2_rgb, caption="Prepared Face 2", width=160)

            except ValueError as exc:
                with prev_c1:
                    st.image(bgr_to_rgb(bgr1), caption=cmp_file_1.name, use_container_width=True)
                with prev_c2:
                    st.image(bgr_to_rgb(bgr2), caption=cmp_file_2.name, use_container_width=True)
                st.error(f"❌ Cannot compare: {exc}")
            except Exception as exc:
                st.error(f"❌ Comparison error: {exc}")

# ─────────────────────────────────────────────
#  Footer
# ─────────────────────────────────────────────
st.markdown(
    """
    <div class="footer">
        Stage 1, 2 &amp; 3 — Image Detection, Video Detection &amp; Face Comparison &nbsp;·&nbsp;
        MediaPipe + OpenCV SFace &nbsp;·&nbsp;
        Built with Streamlit
    </div>
    """,
    unsafe_allow_html=True,
)

