import csv
import random
import time
from pathlib import Path

import pygame


WINDOW_WIDTH = 900
WINDOW_HEIGHT = 650
FPS = 60
STIMULUS_DURATION_S = 1.0
ISI_OPTIONS_S = (1.5, 3.0)

TARGET = "TARGET"
NOGO = "NOGO"


def _draw_star(surface: pygame.Surface, center: tuple[int, int], radius: int) -> None:
    cx, cy = center
    points = []
    for i in range(10):
        angle = i * 36 - 90
        r = radius if i % 2 == 0 else radius * 0.45
        x = cx + r * pygame.math.Vector2(1, 0).rotate(angle).x
        y = cy + r * pygame.math.Vector2(1, 0).rotate(angle).y
        points.append((x, y))
    pygame.draw.polygon(surface, (255, 215, 0), points)
    pygame.draw.polygon(surface, (255, 255, 255), points, 2)


def _draw_soccer_ball(surface: pygame.Surface, center: tuple[int, int], radius: int) -> None:
    pygame.draw.circle(surface, (240, 240, 240), center, radius)
    pygame.draw.circle(surface, (20, 20, 20), center, radius, 3)

    pentagon = []
    for i in range(5):
        angle = i * 72 - 90
        v = pygame.math.Vector2(1, 0).rotate(angle)
        pentagon.append((center[0] + radius * 0.35 * v.x, center[1] + radius * 0.35 * v.y))
    pygame.draw.polygon(surface, (30, 30, 30), pentagon)

    for i in range(5):
        p1 = pentagon[i]
        p2 = pentagon[(i + 1) % 5]
        edge_mid = ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)
        vec = pygame.math.Vector2(edge_mid[0] - center[0], edge_mid[1] - center[1]).normalize()
        outer = (center[0] + vec.x * radius * 0.85, center[1] + vec.y * radius * 0.85)
        tri = [p1, p2, outer]
        pygame.draw.polygon(surface, (30, 30, 30), tri, 2)


def _write_log_row(writer: csv.writer, event_type: str, reaction_time_ms: float | str = "") -> None:
    writer.writerow([time.time_ns(), event_type, reaction_time_ms])


def run_game_engine(stop_event, log_path: str | Path = "game_log.csv", total_trials: int = 120) -> None:
    pygame.init()
    pygame.display.set_caption("K-CPT2 Go/No-Go Diagnostic")
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("arial", 28)

    log_path = Path(log_path)
    with log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Timestamp_ns", "Event_Type", "Reaction_Time_ms"])

        trial_count = 0
        awaiting_next_stimulus = True
        isi_end = time.monotonic() + random.choice(ISI_OPTIONS_S)
        current_stimulus = None
        stimulus_onset_monotonic = 0.0
        responded = False
        running = True

        while running and not stop_event.is_set():
            now_mono = time.monotonic()
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    stop_event.set()
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        stop_event.set()
                        running = False
                    elif event.key == pygame.K_SPACE and current_stimulus is not None and not responded:
                        rt_ms = (now_mono - stimulus_onset_monotonic) * 1000.0
                        if current_stimulus == TARGET:
                            _write_log_row(writer, "HIT", round(rt_ms, 3))
                            responded = True
                        else:
                            _write_log_row(writer, "COMMISSION_ERROR", round(rt_ms, 3))
                            responded = True
                        f.flush()

            if awaiting_next_stimulus and now_mono >= isi_end and trial_count < total_trials:
                current_stimulus = TARGET if random.random() < 0.7 else NOGO
                event_name = "TARGET_SHOWN" if current_stimulus == TARGET else "NOGO_SHOWN"
                _write_log_row(writer, event_name, "")
                f.flush()
                stimulus_onset_monotonic = now_mono
                responded = False
                awaiting_next_stimulus = False
                trial_count += 1

            if not awaiting_next_stimulus and (now_mono - stimulus_onset_monotonic) >= STIMULUS_DURATION_S:
                if current_stimulus == TARGET and not responded:
                    _write_log_row(writer, "MISS", "")
                    f.flush()
                current_stimulus = None
                awaiting_next_stimulus = True
                isi_end = now_mono + random.choice(ISI_OPTIONS_S)

            if trial_count >= total_trials and awaiting_next_stimulus:
                stop_event.set()
                running = False

            screen.fill((16, 24, 32))
            instruction = font.render("Star = SPACE, Soccer Ball = NO PRESS, ESC = Quit", True, (220, 220, 220))
            screen.blit(instruction, (40, 40))

            if current_stimulus == TARGET:
                _draw_star(screen, (WINDOW_WIDTH // 2, WINDOW_HEIGHT // 2 + 30), 90)
            elif current_stimulus == NOGO:
                _draw_soccer_ball(screen, (WINDOW_WIDTH // 2, WINDOW_HEIGHT // 2 + 30), 90)

            counter = font.render(f"Trial: {trial_count}/{total_trials}", True, (210, 210, 210))
            screen.blit(counter, (40, WINDOW_HEIGHT - 70))
            pygame.display.flip()
            clock.tick(FPS)

    pygame.quit()


if __name__ == "__main__":
    from multiprocessing import Event

    evt = Event()
    run_game_engine(evt)
