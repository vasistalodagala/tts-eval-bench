import argparse
import glob
import hashlib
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

_parser = argparse.ArgumentParser(description="TTS Audio Rating System")
_parser.add_argument("--clear-ratings", action="store_true", default=False,
                     help="Delete ratings.csv before launching")
_app_args, _ = _parser.parse_known_args()

if _app_args.clear_ratings:
    for _f in [RATINGS_CSV, RATINGS_LOCK]:
        if os.path.exists(_f):
            os.remove(_f)
    print("Cleared ratings data.", flush=True)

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
    slider_color="#2563EB",
    button_primary_background_fill="#228B22",
    button_primary_background_fill_hover="#1e7b1e",
    button_primary_text_color="#ffffff",
    button_primary_border_color="#228B22",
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
    --lb-accent-secondary: #FF8C00;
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
        --lb-accent-secondary: #FF8C00;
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
    --lb-accent-secondary: #FF8C00;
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

.submit-btn button,
.submit-btn > button,
button.submit-btn,
.gradio-container .submit-btn button,
.gradio-container button.submit-btn {
    min-height: 44px !important;
    font-size: 0.95rem !important;
    font-weight: 700 !important;
    background: #228B22 !important;
    background-color: #228B22 !important;
    color: #ffffff !important;
    border: 1px solid #228B22 !important;
    border-radius: 10px !important;
}

.submit-btn button:hover,
.submit-btn > button:hover,
button.submit-btn:hover,
.gradio-container .submit-btn button:hover,
.gradio-container button.submit-btn:hover {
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

.app-title h1 {
    color: var(--lb-accent) !important;
}

.sentence-dropdown label {
    color: var(--lb-accent) !important;
    font-weight: 700 !important;
}

.sentence-dropdown select,
.sentence-dropdown input {
    border: 2px solid var(--lb-accent) !important;
    border-radius: 10px !important;
}

.sentence-text {
    border-left: 4px solid var(--lb-accent) !important;
    padding: 0.75rem 1rem !important;
    background: var(--lb-card) !important;
    border-radius: 0 10px 10px 0 !important;
    margin-bottom: 0.5rem !important;
}

.sentence-text p {
    direction: rtl !important;
    text-align: right !important;
    font-size: 1.1rem !important;
    color: var(--lb-text) !important;
    line-height: 1.8 !important;
}

/* Keep audio waveform orange */
.sample-card [data-testid="waveform-x"] *,
.sample-card .waveform-container *,
.sample-card audio + div {
    --color-accent: var(--lb-accent-secondary) !important;
    --primary-500: var(--lb-accent-secondary) !important;
}

.sample-card .controls .play-pause-button,
.sample-card [data-testid="waveform"] canvas {
    accent-color: var(--lb-accent-secondary) !important;
}

.sample-card .audio-container,
.sample-card [class*="audio"] {
    --color-accent: var(--lb-accent-secondary) !important;
    --primary-color: var(--lb-accent-secondary) !important;
}

/* Blue slider fallback */
.sample-card input[type="range"] {
    accent-color: #2563EB !important;
}
.sample-card input[type="range"]::-webkit-slider-thumb {
    background: #2563EB !important;
}
.sample-card input[type="range"]::-moz-range-thumb {
    background: #2563EB !important;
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

# Max systems in any sentence (determines number of UI slots)
_max_systems = max((len(g) for g in sentence_groups.values()), default=0)

# === LOAD SENTENCE TEXTS ===
sentence_texts = {}
_sentences_file = os.path.join(AUDIO_FOLDER, "sentences.txt")
if os.path.exists(_sentences_file):
    with open(_sentences_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t", 1)
            if len(parts) == 2:
                sentence_texts[int(parts[0])] = parts[1]
    print(f"Loaded {len(sentence_texts)} sentence texts", flush=True)
else:
    print(f"Warning: {_sentences_file} not found, sentence texts will not be displayed", flush=True)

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
    _audio_basename = {name: os.path.basename(path) for name, path in AUDIO_FILES.items()}
    df["Sample (System)"] = df["sample"].map(_audio_basename).fillna(df["sample"]) + " (" + df["system"] + ")"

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


# === PER-USER SHUFFLING HELPERS ===
def _deterministic_hash(s):
    """Stable hash that doesn't change across Python restarts."""
    return int(hashlib.sha256(s.encode()).hexdigest(), 16)


def _parse_sentence_num(selected):
    """Extract sentence number from dropdown value like 'Sentence 3' or 'Sentence 3 ✓'."""
    if not selected:
        return None
    m = re.match(r'Sentence (\d+)', selected)
    return int(m.group(1)) if m else None


def _build_sentence_updates(s_num, uid, current_order):
    """Build UI updates for displaying a sentence with per-user shuffled system order."""
    if s_num is None or s_num not in sentence_groups:
        updates = [gr.update(value="")]
        for _ in range(_max_systems):
            updates += [gr.update(visible=False), gr.update(value=""),
                        gr.update(value=None), gr.update(value=1), gr.update(value=1)]
        updates.append(current_order)
        return updates

    dummy_names = list(sentence_groups[s_num])
    random.Random(_deterministic_hash(uid) + s_num).shuffle(dummy_names)
    current_order[s_num] = dummy_names

    text = sentence_texts.get(s_num, "")
    updates = [gr.update(value=text if text else f"*Sentence {s_num}*")]

    for i in range(_max_systems):
        if i < len(dummy_names):
            name = dummy_names[i]
            updates += [
                gr.update(visible=True),
                gr.update(value=f"#### {name}"),
                gr.update(value=AUDIO_FILES[name]),
                gr.update(value=1),
                gr.update(value=1),
            ]
        else:
            updates += [
                gr.update(visible=False),
                gr.update(value=""),
                gr.update(value=None),
                gr.update(value=1),
                gr.update(value=1),
            ]

    updates.append(current_order)
    return updates


def on_sentence_change(selected, uid, current_order):
    s_num = _parse_sentence_num(selected)
    return _build_sentence_updates(s_num, uid, current_order)


def on_login(user_id, current_order):
    """Handle login: show rating section or admin section, and populate first sentence."""
    is_valid = is_valid_user(user_id) and user_id != ADMIN_ID
    is_admin = (user_id == ADMIN_ID)

    if is_valid:
        choices = [f"Sentence {s}" for s in sorted(sentence_groups.keys())]
        first_choice = choices[0] if choices else None
        s_num = _parse_sentence_num(first_choice)
        sentence_updates = _build_sentence_updates(s_num, user_id, current_order)
        return [gr.update(visible=True),
                gr.update(choices=choices, value=first_choice),
                gr.update(visible=False)] + sentence_updates
    elif is_admin:
        empty = _build_sentence_updates(None, user_id, current_order)
        return [gr.update(visible=False), gr.update(), gr.update(visible=True)] + empty
    else:
        empty = _build_sentence_updates(None, user_id, current_order)
        return [gr.update(visible=False), gr.update(), gr.update(visible=False)] + empty


def submit_all(uid, current_dd, current_order, *slider_values):
    """Submit ratings for all systems in the current sentence."""
    if not uid or not is_valid_user(uid):
        return "⚠️ Invalid user ID.", gr.update()

    s_num = _parse_sentence_num(current_dd)
    if s_num is None:
        return "⚠️ No sentence selected.", gr.update()

    names = current_order.get(s_num, [])
    if not names:
        return "⚠️ No systems for this sentence.", gr.update()

    entries = []
    for j, sname in enumerate(names):
        nat_val = slider_values[j * 2]
        pron_val = slider_values[j * 2 + 1]
        if nat_val is None or pron_val is None:
            return f"⚠️ {sname}: Please provide both ratings.", gr.update()
        entries.append({
            "timestamp": datetime.now().isoformat(),
            "sample": sname,
            "system": mapping.get(sname, "unknown"),
            "audio_file": os.path.basename(AUDIO_FILES.get(sname, "")),
            "naturalness": float(nat_val),
            "pronunciation": float(pron_val),
            "user": uid,
        })

    sample_names = [e['sample'] for e in entries]
    try:
        with FileLock(RATINGS_LOCK, timeout=10):
            if os.path.exists(RATINGS_CSV):
                df = pd.read_csv(RATINGS_CSV)
                mask = (df['user'] == uid) & (df['sample'].isin(sample_names))
                df = df[~mask]
            else:
                df = pd.DataFrame()
            df = pd.concat([df, pd.DataFrame(entries)], ignore_index=True)
            df.to_csv(RATINGS_CSV, index=False)
            user_rated = set(df[df['user'] == uid]['sample'].values)
    except Exception as e:
        return f"❌ Error saving ratings: {e}", gr.update()

    choices = []
    for s in sorted(sentence_groups.keys()):
        done = all(n in user_rated for n in sentence_groups[s])
        choices.append(f"Sentence {s} ✓" if done else f"Sentence {s}")

    current_value = None
    if current_dd:
        m_val = re.match(r'Sentence (\d+)', current_dd)
        if m_val:
            sn = m_val.group(1)
            current_value = next(
                (c for c in choices if f"Sentence {sn}" in c),
                choices[0] if choices else None
            )

    status = "\n".join(f"{e['sample']}: ✅ Saved" for e in entries)
    return status, gr.update(choices=choices, value=current_value)


# === GRADIO UI ===
_sorted_sentence_nums = sorted(sentence_groups.keys())

with gr.Blocks(title="TTS Audio Rating System") as demo:
    gr.Markdown("# 🎧 Audio Rating System", elem_classes=["app-title"])

    with gr.Row(elem_classes=["login-card"]):
        user_id = gr.Textbox(label="Enter your User ID", placeholder="e.g. john (press Enter)")

    # --- USER RATING SECTION ---
    with gr.Column(visible=False) as rating_section:
        gr.Markdown("### Rate audio samples sentence by sentence")
        sentence_dropdown = gr.Dropdown(
            label="Select Sentence",
            choices=[f"Sentence {s}" for s in _sorted_sentence_nums],
            value=f"Sentence {_sorted_sentence_nums[0]}" if _sorted_sentence_nums else None,
            elem_classes=["sentence-dropdown"],
        )

        current_order = gr.State({})
        sentence_text_md = gr.Markdown("", elem_classes=["sentence-text"])

        # Dynamic audio slots — populated on sentence/user change
        _slot_cols = []
        _slot_labels = []
        _slot_audios = []
        _slot_nat_sliders = []
        _slot_pron_sliders = []

        for _i in range(0, _max_systems, GRID_SIZE):
            with gr.Row():
                for _j in range(_i, min(_i + GRID_SIZE, _max_systems)):
                    _col = gr.Column(scale=1, visible=False, elem_classes=["sample-card"])
                    with _col:
                        _lbl = gr.Markdown("")
                        _aud = gr.Audio(type="filepath", label=None)
                        _ns = gr.Slider(1, 5, step=RATING_STEP, label="Naturalness")
                        _ps = gr.Slider(1, 5, step=RATING_STEP, label="Pronunciation")
                    _slot_cols.append(_col)
                    _slot_labels.append(_lbl)
                    _slot_audios.append(_aud)
                    _slot_nat_sliders.append(_ns)
                    _slot_pron_sliders.append(_ps)

        submit_btn = gr.Button("Submit Ratings", size="sm", variant="primary", elem_classes=["submit-btn"])
        status_box = gr.Textbox(label="Status", visible=True, elem_classes=["status-box"])

    # Sentence-change handler — shuffles system order per user per sentence
    _all_slot_outputs = []
    for _i in range(_max_systems):
        _all_slot_outputs.extend([
            _slot_cols[_i], _slot_labels[_i], _slot_audios[_i],
            _slot_nat_sliders[_i], _slot_pron_sliders[_i],
        ])
    _sentence_view_outputs = [sentence_text_md] + _all_slot_outputs + [current_order]

    sentence_dropdown.change(
        fn=on_sentence_change,
        inputs=[sentence_dropdown, user_id, current_order],
        outputs=_sentence_view_outputs,
    )

    # Submit handler
    _all_sliders = []
    for _i in range(_max_systems):
        _all_sliders.extend([_slot_nat_sliders[_i], _slot_pron_sliders[_i]])

    submit_btn.click(
        fn=submit_all,
        inputs=[user_id, sentence_dropdown, current_order] + _all_sliders,
        outputs=[status_box, sentence_dropdown],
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

    # Section visibility + initial sentence population — single round-trip on Enter
    _login_outputs = [rating_section, sentence_dropdown, admin_section] + _sentence_view_outputs
    user_id.submit(fn=on_login, inputs=[user_id, current_order], outputs=_login_outputs)

# === LAUNCH ===
print("Launching the Audio Rating System ...", flush=True)
demo.launch(share=True, theme=CUSTOM_THEME, css=CUSTOM_CSS)
