import argparse
import time
from multiprocessing import Event, Process
from pathlib import Path

from game_engine import run_game_engine
from vision_engine import run_vision_engine


def main() -> None:
    parser = argparse.ArgumentParser(description="Run dual-process K-CPT2 diagnostic session.")
    parser.add_argument("--trials", type=int, default=120, help="Total number of game trials.")
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Optional path to face_landmarker.task model file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=".",
        help="Directory where game_log.csv and vision_log.csv are written.",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    game_log = out_dir / "game_log.csv"
    vision_log = out_dir / "vision_log.csv"

    stop_event = Event()
    game_process = Process(target=run_game_engine, args=(stop_event, game_log, args.trials), name="GameEngine")
    vision_process = Process(
        target=run_vision_engine,
        args=(stop_event, vision_log, args.model_path),
        name="VisionEngine",
    )

    game_process.start()
    vision_process.start()
    print("Session started. Close game window or press ESC to end.")

    try:
        while game_process.is_alive() and vision_process.is_alive():
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("Keyboard interrupt received, shutting down...")
    finally:
        stop_event.set()
        game_process.join(timeout=5)
        vision_process.join(timeout=5)

        if game_process.is_alive():
            game_process.terminate()
        if vision_process.is_alive():
            vision_process.terminate()

        print(f"Session ended.\nGame log: {game_log}\nVision log: {vision_log}")


if __name__ == "__main__":
    main()
