# TTS Audio Rating System

A Gradio-based web application for blind evaluation of Text-to-Speech (TTS) systems. Evaluators rate audio samples on naturalness and pronunciation using a Mean Opinion Score (MOS) scale, while an admin dashboard provides real-time analytics with z-score normalization and exportable results.

## Features

- **Blind evaluation** — TTS systems are anonymized with randomized dummy names so raters cannot identify which system produced each sample
- **Dual-axis MOS ratings** — Each sample is rated on both naturalness (1-5) and pronunciation (1-5) with 0.1 step granularity
- **Multi-user support** — Concurrent evaluators with user authentication; each user's latest rating per sample is kept (re-rating overwrites)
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
python app.py
```

The app launches with a shareable Gradio link. Log in with any user ID from `allowed_users.csv` (e.g., `john`, `sarah`). Log in as `admin` to access the analytics dashboard.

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
    ├── female/             # TTS system "female"
    │   ├── sentence1_DEV_female.wav
    │   ├── sentence2_DEV_female.wav
    │   └── ...
    └── male/               # TTS system "male"
        ├── sentence1_DEV_male.wav
        ├── sentence2_DEV_male.wav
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

Systems are anonymized with shuffled dummy names (e.g., `s_001.wav`, `s_002.wav`) so evaluators cannot identify which system produced each sample.

## How It Works

1. **Login** — User enters their ID (must be in `allowed_users.csv`). The admin ID shows the analytics dashboard instead of the rating interface.
2. **Rating** — Evaluators see audio samples grouped by sentence. Each sample has a player, a naturalness slider (1-5), and a pronunciation slider (1-5). Clicking "Submit Ratings" saves the rating. Re-submitting for the same sample overwrites the previous rating.
3. **Analytics** — The admin dashboard shows MOS scores at both sample and system level, with raw and z-score normalized views, box plots, and CSV export.

## Admin Dashboard

The admin dashboard (accessible by logging in as the `EVAL_ADMIN_ID` user) provides:

- **Sample-level MOS (Raw)** — Mean, count, and 95% CI for each sample's naturalness and pronunciation ratings
- **Sample-level MOS (Z-score)** — Per-user z-score normalized ratings to correct for individual rating biases
- **System-level MOS** — Aggregated scores across all samples for each TTS system
- **Global Distribution Box Plots** — Visual comparison of rating distributions across systems
- **Per-User Distributions** — Inspect any individual evaluator's rating patterns
- **CSV Export** — Download a summary CSV with all computed statistics

## Screenshots

<!-- To capture screenshots, run the app and take browser screenshots of:
     1. The login screen
     2. The evaluator rating interface (logged in as a regular user)
     3. The admin analytics dashboard (logged in as admin)

     Example placeholder:
     ![Evaluator View](docs/screenshots/evaluator.png)
     ![Admin Dashboard](docs/screenshots/admin.png)
-->

*Screenshots can be added by running the app and capturing the evaluator and admin views.*

## License

This project is provided as-is for research and evaluation purposes.
