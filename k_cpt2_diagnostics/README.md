# K-CPT2 Dual-Process Diagnostic (Isolated)

This folder is standalone and does not modify your current game code.

## Files

- `dual_process_session.py`: Starts both processes (Pygame + vision) with shared shutdown event.
- `game_engine.py`: Go/No-Go task (Star target, Soccer Ball no-go), randomized ISI, logs behavior.
- `vision_engine.py`: Webcam face pose + ROI frame-difference motion energy logging.
- `report_analyzer.py`: Post-session ADHD-oriented metric summary and threshold flags.

## Setup

From repo root:

```powershell
cd k_cpt2_diagnostics
pip install -r requirements.txt
```

If `face_landmarker.task` is not in repo root, copy it into this folder or pass `--model-path`.

## Run Session

```powershell
cd k_cpt2_diagnostics
python dual_process_session.py --trials 120 --output-dir .
```

Controls:
- `SPACE`: respond to **Star (Target)** only
- no key press for **Soccer Ball (No-Go)**
- `ESC` or window close: clean shutdown of both processes

Outputs:
- `game_log.csv`
- `vision_log.csv`

Both logs use `Timestamp_ns` from `time.time_ns()` for synchronization.

## Analyze Report

```powershell
cd k_cpt2_diagnostics
python report_analyzer.py --game-log game_log.csv --vision-log vision_log.csv
```

To save directly as PDF:

```powershell
python report_analyzer.py --game-log game_log.csv --vision-log vision_log.csv --pdf-out diagnostic_report.pdf
```

Flags:
- Omissions (inattention): `MISS / TARGET_SHOWN > 20%`
- Commissions (impulsivity): `COMMISSION_ERROR / NOGO_SHOWN > 25%`
- HRT consistency: `std(HIT reaction times) > 150 ms`
- Motion index: mean motion significantly above first 10-second baseline (`baseline_mean + 2*baseline_std`)
