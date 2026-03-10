import glob
import random
import re
import atexit
import gradio as gr
import pandas as pd
import numpy as np
from datetime import datetime
from scipy import stats
import matplotlib.pyplot as plt
import io, os
from PIL import Image
import tempfile
from filelock import FileLock

# === CONFIGURATION ===
AUDIO_FOLDER = os.environ.get("EVAL_AUDIO_FOLDER", "./eval_data")
RATINGS_CSV = os.environ.get("EVAL_RATINGS_CSV", "./ratings.csv")
USERS_CSV = os.environ.get("EVAL_USERS_CSV", "./allowed_users.csv")
ADMIN_ID = os.environ.get("EVAL_ADMIN_ID", "admin")
RANDOM_SEED = 42
GRID_SIZE = 2
RATING_STEP = 0.1
RATINGS_LOCK = RATINGS_CSV + ".lock"

# === THEME & STYLING ===
CUSTOM_THEME = gr.themes.Default(
    primary_hue="gray",
    secondary_hue="gray",
    neutral_hue="gray",
).set(
    body_background_fill="#ffffff",
    body_background_fill_dark="#0b0f19",
    body_text_color="#374151",
    body_text_color_dark="#d1d5db",
)

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

body {
    --lb-bg: #f8fafc;
    --lb-card: #ffffff;
    --lb-text: #0f172a;
    --lb-muted: #475569;
    --lb-border: rgba(15, 23, 42, 0.12);
    --lb-border-soft: rgba(15, 23, 42, 0.08);
    --lb-accent: #228B22;
    --lb-row-hover: rgba(15, 23, 42, 0.03);
    background: var(--lb-bg) !important;
}

@media (prefers-color-scheme: dark) {
    body {
        --lb-bg: #0b0f19;
        --lb-card: #0f172a;
        --lb-text: #e5e7eb;
        --lb-muted: #94a3b8;
        --lb-border: rgba(226, 232, 240, 0.14);
        --lb-border-soft: rgba(226, 232, 240, 0.10);
        --lb-accent: #228B22;
        --lb-row-hover: rgba(226, 232, 240, 0.05);
        background: var(--lb-bg) !important;
    }
}

body.dark,
.dark body,
[data-theme="dark"] body {
    --lb-bg: #0b0f19;
    --lb-card: #0f172a;
    --lb-text: #e5e7eb;
    --lb-muted: #94a3b8;
    --lb-border: rgba(226, 232, 240, 0.14);
    --lb-border-soft: rgba(226, 232, 240, 0.10);
    --lb-accent: #228B22;
    --lb-row-hover: rgba(226, 232, 240, 0.05);
    background: var(--lb-bg) !important;
}

.gradio-container,
.gradio-container * {
    font-family: Inter, Roboto, "Open Sans", sans-serif !important;
}

.gradio-container {
    max-width: 100% !important;
    padding: 0.75rem 0.75rem 2rem !important;
}

h1, h2, h3, label {
    color: var(--lb-text) !important;
}

.gradio-container p,
.gradio-container li {
    color: var(--lb-muted) !important;
    font-size: 0.92rem !important;
    line-height: 1.5 !important;
}

.login-card {
    border: 1px solid var(--lb-border) !important;
    border-radius: 12px !important;
    background: var(--lb-card) !important;
    padding: 1rem !important;
    max-width: 480px !important;
    margin: 1rem auto !important;
}

.sample-card {
    border: 1px solid var(--lb-border) !important;
    border-radius: 12px !important;
    background: var(--lb-card) !important;
    padding: 0.7rem !important;
}

.submit-btn button {
    min-height: 44px !important;
    font-size: 0.95rem !important;
    font-weight: 700 !important;
    background: var(--lb-accent) !important;
    color: #ffffff !important;
    border: 1px solid var(--lb-accent) !important;
    border-radius: 10px !important;
}

.submit-btn button:hover {
    filter: brightness(0.94) !important;
}

.status-box textarea {
    min-height: 40px !important;
    background: var(--lb-card) !important;
    border: 1px solid var(--lb-border-soft) !important;
    color: var(--lb-text) !important;
    border-radius: 10px !important;
}

.admin-card {
    border: 2px solid var(--lb-accent) !important;
    border-radius: 12px !important;
    background: var(--lb-card) !important;
    padding: 1rem !important;
}

.refresh-btn button {
    min-height: 44px !important;
    font-size: 0.95rem !important;
    font-weight: 700 !important;
    background: var(--lb-accent) !important;
    color: #ffffff !important;
    border: 1px solid var(--lb-accent) !important;
    border-radius: 10px !important;
}

.refresh-btn button:hover {
    filter: brightness(0.94) !important;
}

.gr-button {
    border-radius: 10px !important;
}
"""

# === LOAD AUDIO SAMPLES ===
AUDIO_FILES = {}      # dummy_name -> audio_path
mapping = {}          # dummy_name -> real system name
sentence_groups = {}  # sentence_num -> list of dummy_names

# Discover system subdirectories
_system_dirs = sorted([
    d for d in os.listdir(AUDIO_FOLDER)
    if os.path.isdir(os.path.join(AUDIO_FOLDER, d))
])

if not _system_dirs:
    print(f"ERROR: No system subdirectories found in {AUDIO_FOLDER}", flush=True)
else:
    # Shuffle system order with RANDOM_SEED for anonymization
    _system_order = list(_system_dirs)
    random.Random(RANDOM_SEED).shuffle(_system_order)

    # Collect wav files per system, keyed by sentence number
    # _sys_files[system_name][sentence_num] = audio_path
    _sys_files = {}
    for sys_name in _system_dirs:
        sys_dir = os.path.join(AUDIO_FOLDER, sys_name)
        _sys_files[sys_name] = {}
        for f in sorted(os.listdir(sys_dir)):
            if not f.lower().endswith('.wav'):
                continue
            m = re.match(r'^sentence(\d+)_', f)
            if not m:
                print(f"Warning: skipping file with unexpected name format: {sys_name}/{f}", flush=True)
                continue
            s_num = int(m.group(1))
            _sys_files[sys_name][s_num] = os.path.join(sys_dir, f)

    # Discover all sentence numbers across all systems
    _all_sentence_nums = sorted({
        s_num for sys_data in _sys_files.values() for s_num in sys_data
    })

    # Build AUDIO_FILES, mapping, sentence_groups
    _counter = 0
    for s_num in _all_sentence_nums:
        sentence_groups[s_num] = []
        for sys_name in _system_order:
            if s_num not in _sys_files.get(sys_name, {}):
                print(f"Warning: no sentence {s_num} for system '{sys_name}', skipping", flush=True)
                continue
            _counter += 1
            dummy_name = f"s_{_counter:03d}.wav"
            AUDIO_FILES[dummy_name] = _sys_files[sys_name][s_num]
            mapping[dummy_name] = sys_name
            sentence_groups[s_num].append(dummy_name)

    print(f"Found {len(_system_dirs)} systems, {len(_all_sentence_nums)} sentences, "
          f"{len(AUDIO_FILES)} total audio samples", flush=True)

# === CACHE ALLOWED USERS AT STARTUP ===
_allowed_users = {ADMIN_ID}
if os.path.exists(USERS_CSV):
    _users_df = pd.read_csv(USERS_CSV)
    _allowed_users.update(_users_df['user_id'].values)


# === BACKEND HELPERS ===
def fig_to_numpy(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    buf.seek(0)
    img = Image.open(buf)
    return np.array(img)


def make_boxplot_image(df, title_prefix=""):
    """Create a side-by-side boxplot image for naturalness and pronunciation."""
    fig, axs = plt.subplots(1, 2, figsize=(14, 5))

    df.boxplot(column="naturalness", by="system", ax=axs[0])
    axs[0].set_title(f"{title_prefix}Naturalness by System")
    axs[0].set_xlabel("System")
    axs[0].set_ylabel("Rating")
    axs[0].set_xticklabels(axs[0].get_xticklabels(), rotation=45, ha='right', fontsize=9)
    axs[0].grid(True)

    df.boxplot(column="pronunciation", by="system", ax=axs[1])
    axs[1].set_title(f"{title_prefix}Pronunciation by System")
    axs[1].set_xlabel("System")
    axs[1].set_ylabel("Rating")
    axs[1].set_xticklabels(axs[1].get_xticklabels(), rotation=45, ha='right', fontsize=9)
    axs[1].grid(True)

    plt.suptitle("")
    plt.tight_layout()
    img_array = fig_to_numpy(fig)
    plt.close(fig)
    return img_array


def is_valid_user(user_id):
    return user_id in _allowed_users


def record_rating(sample_name, naturalness, pronunciation, user_id):
    if naturalness is None or pronunciation is None:
        return "⚠️ Please provide both ratings."
    if not user_id:
        return "⚠️ Please enter your user ID."
    if not is_valid_user(user_id):
        return "⚠️ Invalid user ID. Please contact admin."

    entry = {
        "timestamp": datetime.now().isoformat(),
        "sample": sample_name,
        "system": mapping.get(sample_name, "unknown"),
        "naturalness": float(naturalness),
        "pronunciation": float(pronunciation),
        "user": user_id
    }

    try:
        with FileLock(RATINGS_LOCK, timeout=10):
            if os.path.exists(RATINGS_CSV):
                df = pd.read_csv(RATINGS_CSV)
                df = df[~((df['user'] == user_id) & (df['sample'] == sample_name))]
            else:
                df = pd.DataFrame()
            df = pd.concat([df, pd.DataFrame([entry])], ignore_index=True)
            df.to_csv(RATINGS_CSV, index=False)
    except Exception as e:
        return f"❌ Error saving rating: {e}"

    return "✅ Ratings submitted successfully!"


# === STATS COMPUTATION ===
def ci95(series):
    if len(series) < 2:
        return np.nan
    m, se = np.mean(series), stats.sem(series, nan_policy='omit')
    return 1.96 * se


def summarize(df_in, group_col, rating_col):
    out = (
        df_in.groupby(group_col)[rating_col]
        .agg(Count="count", MOS="mean", CI95=lambda x: ci95(x))
        .reset_index()
    )
    out["MOS"] = out["MOS"].round(3)
    out["CI95"] = out["CI95"].round(3)
    return out.sort_values("MOS", ascending=False).reset_index(drop=True)


def _zscore_normalize(x):
    std = x.std(ddof=0)
    if std == 0:
        return pd.Series(0.0, index=x.index)
    return (x - x.mean()) / std


_last_summary_tmp = None


def _cleanup_summary_tmp():
    global _last_summary_tmp
    if _last_summary_tmp and os.path.exists(_last_summary_tmp):
        os.unlink(_last_summary_tmp)


atexit.register(_cleanup_summary_tmp)


def get_stats():
    global _last_summary_tmp
    if not os.path.exists(RATINGS_CSV):
        return *([pd.DataFrame()]*6), None, None

    df = pd.read_csv(RATINGS_CSV)
    if df.empty:
        return *([pd.DataFrame()]*6), None, None

    if "system" not in df.columns:
        df["system"] = df["sample"].map(mapping).fillna("unknown")

    # Per-user z-score normalization
    for col in ["naturalness", "pronunciation"]:
        df[col + "_norm"] = df.groupby("user")[col].transform(_zscore_normalize)

    # Add "Sample (System)" column
    df["Sample (System)"] = df["sample"] + " (" + df["system"] + ")"

    # Sample-level stats
    nat_raw = summarize(df, "Sample (System)", "naturalness")
    pro_raw = summarize(df, "Sample (System)", "pronunciation")
    nat_norm = summarize(df, "Sample (System)", "naturalness_norm")
    pro_norm = summarize(df, "Sample (System)", "pronunciation_norm")

    # System-level stats
    nat_sys = summarize(df, "system", "naturalness")
    pro_sys = summarize(df, "system", "pronunciation")

    # === Global Distribution Plot ===
    img_array = make_boxplot_image(df)

    # === Summary CSV to temporary file ===
    if _last_summary_tmp and os.path.exists(_last_summary_tmp):
        os.unlink(_last_summary_tmp)

    tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
    summary_df = pd.concat({
        "Sample_Nat_Raw": nat_raw,
        "Sample_Pro_Raw": pro_raw,
        "System_Nat": nat_sys,
        "System_Pro": pro_sys
    }, axis=1)
    summary_df.to_csv(tmp_file.name, index=False)
    tmp_file.close()
    _last_summary_tmp = tmp_file.name

    return nat_raw, pro_raw, nat_norm, pro_norm, nat_sys, pro_sys, img_array, _last_summary_tmp


def get_user_distribution(user_id):
    if not os.path.exists(RATINGS_CSV):
        return None
    df = pd.read_csv(RATINGS_CSV)
    if "user" not in df.columns or user_id not in df["user"].values:
        return None
    user_df = df[df["user"] == user_id].copy()
    user_df["system"] = user_df["sample"].map(mapping).fillna("unknown")
    return make_boxplot_image(user_df, title_prefix=f"{user_id}: ")


def check_admin(user_id): return gr.update(visible=(user_id == ADMIN_ID))
def validate_user(user_id): return gr.update(visible=is_valid_user(user_id) and user_id != ADMIN_ID)


# === GRADIO UI ===
with gr.Blocks(theme=CUSTOM_THEME, css=CUSTOM_CSS, title="TTS Audio Rating System") as demo:
    gr.Markdown("# 🎧 Audio Rating System")

    with gr.Row(elem_classes=["login-card"]):
        user_id = gr.Textbox(label="Enter your User ID", placeholder="e.g. john")

    # --- USER RATING SECTION ---
    with gr.Column(visible=False) as rating_section:
        gr.Markdown("### Please rate the following audio samples")
        for s_num in sorted(sentence_groups.keys()):
            dummy_names = sentence_groups[s_num]
            if not dummy_names:
                continue
            gr.Markdown(f"---")
            gr.Markdown(f"#### Sentence {s_num}")
            for i in range(0, len(dummy_names), GRID_SIZE):
                with gr.Row():
                    for name in dummy_names[i:i+GRID_SIZE]:
                        with gr.Column(scale=1, elem_classes=["sample-card"]):
                            gr.Markdown(f"#### {name}")
                            audio = gr.Audio(AUDIO_FILES[name], type="filepath", label=None)
                            naturalness = gr.Slider(1, 5, step=RATING_STEP, label="Naturalness")
                            pronunciation = gr.Slider(1, 5, step=RATING_STEP, label="Pronunciation")
                            btn = gr.Button("Submit Ratings", size="sm", elem_classes=["submit-btn"])
                            output = gr.Textbox(label="Status", visible=True, elem_classes=["status-box"])
                            btn.click(
                                fn=record_rating,
                                inputs=[gr.State(name), naturalness, pronunciation, user_id],
                                outputs=output
                            )

    # --- ADMIN SECTION ---
    with gr.Column(visible=False, elem_classes=["admin-card"]) as admin_section:
        gr.Markdown("## Analytics Dashboard")

        btn_stats = gr.Button("🔄 Refresh All Stats", elem_classes=["refresh-btn"])

        gr.Markdown("### Sample-level MOS (Raw) [Naturalness & Pronunciation]")
        nat_raw_df = gr.Dataframe(interactive=False)
        pro_raw_df = gr.Dataframe(interactive=False)

        gr.Markdown("### Sample-level Normalized MOS (Z-score) [Naturalness & Pronunciation]")
        nat_norm_df = gr.Dataframe(interactive=False)
        pro_norm_df = gr.Dataframe(interactive=False)

        gr.Markdown("### System-level MOS (Aggregated) [Naturalness & Pronunciation]")
        nat_sys_df = gr.Dataframe(interactive=False)
        pro_sys_df = gr.Dataframe(interactive=False)

        gr.Markdown("### Global System Rating Distributions")
        global_plot = gr.Image()

        gr.Markdown("### Inspect User-specific Distributions")
        user_select = gr.Textbox(label="Enter User ID to Inspect")
        user_plot = gr.Image()
        btn_user = gr.Button("Show User Distribution")

        gr.Markdown("### Download Summary CSV")
        download_summary = gr.File(label="Summary CSV")

        # Actions
        btn_stats.click(
            fn=get_stats,
            inputs=None,
            outputs=[
                nat_raw_df, pro_raw_df, nat_norm_df, pro_norm_df,
                nat_sys_df, pro_sys_df, global_plot, download_summary
            ]
        )
        btn_user.click(fn=get_user_distribution, inputs=[user_select], outputs=user_plot)

    # Section visibility
    user_id.change(fn=validate_user, inputs=[user_id], outputs=rating_section)
    user_id.change(fn=check_admin, inputs=[user_id], outputs=admin_section)

# === AUTH & LAUNCH ===
_auth_list = [(u, u) for u in _allowed_users]

print("Launching the Audio Rating System ...", flush=True)
demo.launch(share=True, auth=_auth_list)
