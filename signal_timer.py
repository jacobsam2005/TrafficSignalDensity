"""
signal_timer.py — Dynamic Traffic Signal Timer Simulation

Simulates a 4-junction traffic signal system where:
- Congested junctions get priority (longer green time)
- Less congested junctions get reduced wait times
- Shows live countdown in terminal

USAGE:
    # With real junction images:
    python signal_timer.py j1="img1.jpg" j2="img2.jpg" j3="img3.jpg" j4="img4.jpg"

    # Demo mode (no images needed):
    python signal_timer.py demo

    # With custom cycle time:
    python signal_timer.py demo cycle=60
"""

import sys
import os
import time
import threading
from collections import Counter

# ── Config ────────────────────────────────────────────────────────────────────
MIN_GREEN       = 7     # minimum green time (seconds) for low congestion
MAX_GREEN       = 60    # maximum green time (seconds) for high congestion
BASE_CYCLE      = 40    # default cycle time before density adjustment
YELLOW_TIME     = 3     # yellow light duration
LOW_THRESHOLD   = 5     # below this = low congestion
HIGH_THRESHOLD  = 20    # above this = high congestion

# ── Terminal colors (ANSI) ────────────────────────────────────────────────────
RED    = "\033[91m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
ORANGE = "\033[38;5;208m"
CYAN   = "\033[96m"
WHITE  = "\033[97m"
BOLD   = "\033[1m"
DIM    = "\033[2m"
RESET  = "\033[0m"

CLEAR  = "\033[2J\033[H"   # clear screen + move cursor to top


# ── Signal state ──────────────────────────────────────────────────────────────

class Junction:
    def __init__(self, name, vehicle_count):
        self.name          = name
        self.vehicle_count = vehicle_count
        self.signal        = "RED"
        self.time_left     = 0
        self.green_duration= 0
        self.original_time = 0   # what it would have been without density logic

    @property
    def density_label(self):
        if self.vehicle_count >= HIGH_THRESHOLD:
            return f"{RED}HIGH{RESET}"
        elif self.vehicle_count >= LOW_THRESHOLD:
            return f"{YELLOW}MEDIUM{RESET}"
        else:
            return f"{GREEN}LOW{RESET}"

    @property
    def signal_display(self):
        if self.signal == "GREEN":
            return f"{GREEN}🟢 GREEN {RESET}"
        elif self.signal == "YELLOW":
            return f"{YELLOW}🟡 YELLOW{RESET}"
        else:
            return f"{RED}🔴 RED   {RESET}"


def compute_green_times(junctions):
    """
    Allocate green time proportional to vehicle count.
    - Most congested gets up to MAX_GREEN
    - Least congested gets MIN_GREEN
    - Others scale in between
    """
    counts = [j.vehicle_count for j in junctions]
    max_count = max(counts) if max(counts) > 0 else 1
    min_count = min(counts)

    for j in junctions:
        if max_count == min_count:
            j.green_duration = BASE_CYCLE
        else:
            # Linear interpolation between MIN_GREEN and MAX_GREEN
            ratio = (j.vehicle_count - min_count) / (max_count - min_count)
            j.green_duration = int(MIN_GREEN + ratio * (MAX_GREEN - MIN_GREEN))

        # Enforce bounds
        j.green_duration = max(MIN_GREEN, min(MAX_GREEN, j.green_duration))

        # Store original (what fixed timer would give = BASE_CYCLE)
        j.original_time = BASE_CYCLE


def compute_time_left(junctions, active_idx):
    """
    For each junction, compute how long until it gets green.
    Active junction: its own remaining green time.
    Others: sum of remaining greens + yellows of junctions before them in queue.
    """
    n = len(junctions)
    active = junctions[active_idx]

    for i, j in enumerate(junctions):
        if i == active_idx:
            j.time_left = active.time_left
        else:
            # How many junctions are between active and this one?
            steps_ahead = (i - active_idx) % n
            wait = active.time_left + YELLOW_TIME  # finish current
            for step in range(1, steps_ahead):
                idx = (active_idx + step) % n
                wait += junctions[idx].green_duration + YELLOW_TIME
            j.time_left = wait


def signal_color_block(signal):
    if signal == "GREEN":
        return f"{GREEN}██ GREEN ██{RESET}"
    elif signal == "YELLOW":
        return f"{YELLOW}██ YELLOW██{RESET}"
    else:
        return f"{RED}██  RED  ██{RESET}"


def time_bar(time_left, max_time, width=20):
    """Progress bar showing time remaining."""
    if max_time <= 0:
        return "[" + "░" * width + "]"
    filled = int((time_left / max_time) * width)
    filled = max(0, min(width, filled))
    bar = "█" * filled + "░" * (width - filled)
    return f"[{bar}]"


def savings_text(original, actual):
    """Show how much time was saved/added vs fixed timer."""
    diff = original - actual
    if diff > 0:
        return f"{GREEN}↓ {diff}s saved (was {original}s){RESET}"
    elif diff < 0:
        return f"{RED}↑ {abs(diff)}s added (was {original}s){RESET}"
    else:
        return f"{WHITE}= no change{RESET}"


def render(junctions, active_idx, cycle_num, elapsed_in_cycle):
    """Render the terminal dashboard."""
    print(CLEAR, end="")

    print(f"{BOLD}{CYAN}{'='*65}{RESET}")
    print(f"{BOLD}{CYAN}   🚦 DYNAMIC TRAFFIC SIGNAL CONTROLLER — Cycle #{cycle_num}{RESET}")
    print(f"{BOLD}{CYAN}{'='*65}{RESET}")
    print()

    # Explanation header
    print(f"  {WHITE}Logic: Congested junctions get more green time.{RESET}")
    print(f"  {WHITE}       Less congested junctions get reduced wait.{RESET}")
    print()

    for i, j in enumerate(junctions):
        is_active = (i == active_idx)
        prefix = f"{BOLD}→ " if is_active else "  "
        reset_p = RESET if is_active else ""

        print(f"  {prefix}{BOLD}{j.name}{RESET}")
        print(f"    Vehicles : {BOLD}{j.vehicle_count:>3}{RESET}  |  Density: {j.density_label}")
        print(f"    Signal   : {j.signal_display}")

        if j.signal == "GREEN":
            bar = time_bar(j.time_left, j.green_duration)
            print(f"    Time left: {GREEN}{BOLD}{j.time_left:>3}s{RESET}  {bar}")
        elif j.signal == "YELLOW":
            print(f"    Time left: {YELLOW}{BOLD}{j.time_left:>3}s{RESET}  (yellow)")
        else:
            bar = time_bar(j.time_left, j.time_left + 5, width=20)
            print(f"    Wait     : {RED}{BOLD}{j.time_left:>3}s{RESET}  until green")

        # Show savings vs fixed timer
        print(f"    Allocated: {j.green_duration}s green  |  {savings_text(j.original_time, j.green_duration)}")
        print()

    # Summary box
    print(f"  {BOLD}{CYAN}{'─'*60}{RESET}")
    active = junctions[active_idx]
    print(f"  {BOLD}Currently active: {GREEN}{active.name}{RESET}  "
          f"({active.vehicle_count} vehicles, {active.time_left}s left)")

    # Most congested gets priority notice
    most_congested = max(junctions, key=lambda j: j.vehicle_count)
    if most_congested != active:
        print(f"  {BOLD}{ORANGE}⚠  Next priority: {most_congested.name} "
              f"({most_congested.vehicle_count} vehicles){RESET}")
    else:
        print(f"  {BOLD}{GREEN}✓  Priority junction is active — signal optimised{RESET}")

    print(f"  {DIM}Cycle time elapsed: {elapsed_in_cycle}s{RESET}")
    print(f"  {DIM}Press Ctrl+C to stop{RESET}")
    print(f"  {BOLD}{CYAN}{'─'*60}{RESET}")


def run_simulation(junctions, cycles=5, speed=1.0):
    """
    Main simulation loop.
    speed: 1.0 = real time, 2.0 = 2x faster, etc.
    """
    compute_green_times(junctions)
    cycle_num = 0
    # Sort: most congested first in first cycle
    order = sorted(range(len(junctions)),
                   key=lambda i: junctions[i].vehicle_count, reverse=True)

    try:
        while cycle_num < cycles:
            cycle_num += 1
            elapsed_in_cycle = 0

            for queue_pos, active_idx in enumerate(order):
                active = junctions[active_idx]

                # ── GREEN phase ────────────────────────────────────────────
                active.signal    = "GREEN"
                active.time_left = active.green_duration

                for t in range(active.green_duration, 0, -1):
                    active.time_left = t
                    for j in junctions:
                        j.signal = "GREEN" if j == active else "RED"
                    compute_time_left(junctions, active_idx)
                    render(junctions, active_idx, cycle_num, elapsed_in_cycle)
                    time.sleep(1.0 / speed)
                    elapsed_in_cycle += 1

                # ── YELLOW phase ───────────────────────────────────────────
                active.signal = "YELLOW"
                for t in range(YELLOW_TIME, 0, -1):
                    active.time_left = t
                    render(junctions, active_idx, cycle_num, elapsed_in_cycle)
                    time.sleep(1.0 / speed)
                    elapsed_in_cycle += 1

                active.signal    = "RED"
                active.time_left = 0

            # Re-evaluate order each cycle (counts could change in real use)
            order = sorted(range(len(junctions)),
                           key=lambda i: junctions[i].vehicle_count, reverse=True)

    except KeyboardInterrupt:
        print(f"\n\n{YELLOW}Simulation stopped by user.{RESET}\n")


# ── Image-based junction counting ─────────────────────────────────────────────

def count_from_image(model, path):
    from ultralytics import YOLO
    from collections import Counter
    VEHICLE_CLASSES = {'car','truck','bus','motorcycle','bicycle','ambulance'}
    results = model(path, conf=0.10, imgsz=1536)
    names   = model.names
    classes = [names[int(c)] for r in results for c in r.boxes.cls
               if names[int(c)] in VEHICLE_CLASSES]
    return len(classes)


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = sys.argv[1:]

    if not args or args[0] == "demo":
        # ── Demo mode with fake counts ─────────────────────────────────────
        print(f"{CYAN}Running in DEMO mode with simulated vehicle counts...{RESET}\n")
        cycle_time = BASE_CYCLE
        speed      = 5.0   # 5x speed for demo

        for arg in args[1:]:
            if arg.startswith("cycle="):
                cycle_time = int(arg.split("=")[1])
            if arg.startswith("speed="):
                speed = float(arg.split("=")[1])

        demo_counts = {
            "Junction-1 (North)": 35,   # very congested
            "Junction-2 (South)": 12,   # medium
            "Junction-3 (East)":   3,   # low
            "Junction-4 (West)":   7,   # low-medium
        }

        print(f"  Demo vehicle counts:")
        for name, count in demo_counts.items():
            print(f"    {name}: {count} vehicles")
        print(f"\n  Starting simulation at {speed}x speed...")
        print(f"  Notice: Junction-1 has 35 vehicles — it gets ~{MAX_GREEN}s green")
        print(f"          Junction-3 has  3 vehicles — it gets only ~{MIN_GREEN}s green")
        print(f"\n  Starting in 3 seconds...")
        time.sleep(3)

        junctions = [Junction(name, count) for name, count in demo_counts.items()]
        run_simulation(junctions, cycles=3, speed=speed)

    else:
        # ── Real image mode ────────────────────────────────────────────────
        junction_paths = {}
        speed = 1.0
        for arg in args:
            for key in ["j1", "j2", "j3", "j4"]:
                if arg.startswith(f"{key}="):
                    junction_paths[key] = arg.split("=", 1)[1].strip('"').strip("'")
            if arg.startswith("speed="):
                speed = float(arg.split("=")[1])

        if not junction_paths:
            print(__doc__)
            sys.exit(1)

        print(f"{CYAN}Loading YOLO model and scanning junction images...{RESET}\n")
        from ultralytics import YOLO
        model = YOLO("yolo11x.pt")

        label_map = {
            "j1": "Junction-1 (North)",
            "j2": "Junction-2 (South)",
            "j3": "Junction-3 (East)",
            "j4": "Junction-4 (West)",
        }

        junctions = []
        for key, path in sorted(junction_paths.items()):
            if not os.path.exists(path):
                print(f"  ✗ {path} not found, using count=0")
                count = 0
            else:
                print(f"  Scanning {path}...")
                count = count_from_image(model, path)
                print(f"    → {count} vehicles detected")
            junctions.append(Junction(label_map.get(key, key), count))

        print(f"\n  Starting signal simulation at {speed}x speed...")
        print(f"  Press Ctrl+C to stop.\n")
        time.sleep(2)

        run_simulation(junctions, cycles=5, speed=speed)
