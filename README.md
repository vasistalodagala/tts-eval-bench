# TTS Audio Rating System

A Gradio-based web application for blind evaluation of Text-to-Speech (TTS) systems. Evaluators rate audio samples on naturalness and pronunciation using a Mean Opinion Score (MOS) scale, while an admin dashboard provides real-time analytics with z-score normalization and exportable results.

## Features

- **Blind evaluation** — TTS systems are anonymized with randomized names and the display order is shuffled independently per user and per sentence
- **Dual-axis MOS ratings** — Each sample is rated on both naturalness (1-5) and pronunciation (1-5) with 0.1 step granularity
- **Multi-user support** — Concurrent evaluators identified by user ID; each user's latest rating per sample is kept (re-rating overwrites)
- **Admin analytics dashboard** — Sample-level and system-level MOS tables, z-score normalized scores, box plots, per-user distributions, and CSV export
- **Z-score normalization** — Per-user z-score normalization corrects for individual rating biases
- **Environment variable configuration** — All paths and settings are configurable via environment variables with sensible defaults

## Quick Start

### Prerequisites

- Python 3.9+
- pip

### Install

```bash
pip install -r requirements.txt
```

### Run

```bash
python app.py                  # normal launch (preserves existing ratings)
python app.py --clear-ratings  # delete ratings.csv before launching
```

The app launches with a shareable Gradio link. Enter any user ID from `allowed_users.csv` (e.g., `john`, `sarah`) to start rating. Enter `admin` to access the analytics dashboard.

## Configuration

All settings can be overridden with environment variables:

| Variable | Default | Description |
|---|---|---|
| `EVAL_AUDIO_FOLDER` | `./eval_data` | Root folder containing one subdirectory per TTS system |
| `EVAL_RATINGS_CSV` | `./ratings.csv` | Path to the ratings CSV file (created automatically) |
| `EVAL_USERS_CSV` | `./allowed_users.csv` | Path to the allowed users CSV file |
| `EVAL_ADMIN_ID` | `admin` | User ID that unlocks the admin analytics dashboard |

Example with custom paths:

```bash
EVAL_AUDIO_FOLDER=/data/tts_outputs EVAL_RATINGS_CSV=/data/ratings.csv python app.py
```

## Directory Structure

```
eval_suite/
├── app.py                  # Main application
├── allowed_users.csv       # Authorized user IDs (one per line)
├── requirements.txt        # Python dependencies
├── .gitignore
├── README.md
└── eval_data/              # Sample audio data
    ├── sentences.txt       # Tab-separated sentence texts (num\ttext)
    ├── System1/            # TTS system "System1"
    │   ├── sentence1_DEV_System1.wav
    │   └── ...
    ├── System2/            # TTS system "System2"
    │   ├── sentence1_DEV_System2.wav
    │   └── ...
    └── SystemN/            # TTS system "SystemN"
        ├── sentence1_DEV_SystemN.wav
        └── ...
```

## Audio Data Format

The `EVAL_AUDIO_FOLDER` directory should contain one subdirectory per TTS system. Each subdirectory contains WAV files named with the pattern `sentence{N}_*.wav`, where `{N}` is the sentence number. The app automatically discovers all systems and sentences at startup.

```
EVAL_AUDIO_FOLDER/
├── system_a/
│   ├── sentence1_something.wav
│   ├── sentence2_something.wav
│   └── ...
└── system_b/
    ├── sentence1_something.wav
    ├── sentence2_something.wav
    └── ...
```

Systems are anonymized with shuffled dummy names (e.g., `s_001.wav`, `s_002.wav`) so evaluators cannot identify which system produced each sample. The admin dashboard resolves these back to actual audio filenames for clarity.

## How It Works

1. **Login** — User enters their ID (must be in `allowed_users.csv`). The admin ID shows the analytics dashboard instead of the rating interface.
2. **Rating** — Evaluators select a sentence from a dropdown. The sentence text is shown for reference. Only that sentence's audios are displayed, with system order randomized per user so no two evaluators see the same arrangement. Each sample has a player, a naturalness slider (1-5), and a pronunciation slider (1-5). Clicking "Submit Ratings" saves the rating. Re-submitting for the same sample overwrites the previous rating. Completed sentences are marked with ✓ in the dropdown.
3. **Analytics** — The admin dashboard shows MOS scores at both sample and system level, with raw and z-score normalized views, box plots, and CSV export.

## Note on Authentication

This application does not implement an authentication mechanism. The user ID prompt is solely for associating ratings with evaluators — any ID present in `allowed_users.csv` is accepted without a password. If your deployment requires access control, authentication can be added as derivative work (e.g., via Gradio's built-in auth, a reverse proxy, or an OAuth layer).

## Admin Dashboard

The admin dashboard (accessible by logging in as the `EVAL_ADMIN_ID` user) provides:

- **Sample-level MOS (Raw)** — Mean, count, and 95% CI for each sample's naturalness and pronunciation ratings, displayed with actual audio filenames
- **Sample-level MOS (Z-score)** — Per-user z-score normalized ratings to correct for individual rating biases
- **System-level MOS** — Aggregated scores across all samples for each TTS system
- **Global Distribution Box Plots** — Visual comparison of rating distributions across systems
- **Per-User Distributions** — Inspect any individual evaluator's rating patterns
- **CSV Export** — Download a summary CSV with all computed statistics; the raw `ratings.csv` also includes an `audio_file` column with actual filenames for external analysis

## Screenshots

**Evaluator rating interface** — sentence dropdown with checkmarks for completed items, anonymized audio players, naturalness/pronunciation sliders, and batch submit.

![User View](assets/user_view_1.png)

**Sample-level MOS tables** — raw scores with count and 95% CI per sample.

![Admin View – Sample MOS](assets/admin_view_1.png)

**System-level MOS and global rating distribution box plots.**

![Admin View – System MOS & Box Plots](assets/admin_view_2.png)

**Per-user distribution inspection and summary CSV download.**

![Admin View – Per-User Distributions](assets/admin_view_3.png)

## License

This project is licensed under the [MIT License](LICENSE).
