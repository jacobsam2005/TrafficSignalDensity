"""
count.py — Vehicle counter + 4-junction traffic signal priority system.

SINGLE IMAGE/VIDEO:
    python count.py source="image.jpg"
    python count.py source="video.mp4"

4-JUNCTION COMPARISON:
    python count.py junction j1="img1.jpg" j2="img2.jpg" j3="img3.jpg" j4="img4.jpg"
    python count.py junction j1="img1.jpg" j2="img2.jpg" j3="img3.jpg" j4="img4.jpg" threshold=15
"""

import cv2
import numpy as np
from ultralytics import YOLO
from collections import Counter
import sys
import os

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_NAME      = 'yolo11x.pt'
VEHICLE_CLASSES = {'car', 'truck', 'bus', 'motorcycle', 'bicycle', 'ambulance'}
CONF            = 0.15
IMGSZ           = 1280

# Priority colours
COLOR_GREEN  = (0, 255, 0)
COLOR_ORANGE = (0, 165, 255)
COLOR_RED    = (0, 0, 255)
COLOR_WHITE  = (255, 255, 255)
COLOR_BLACK  = (0, 0, 0)
COLOR_YELLOW = (0, 215, 255)

# ── Helpers ───────────────────────────────────────────────────────────────────

def load_model():
    print("Loading model...")
    return YOLO(MODEL_NAME)


def count_vehicles(model, image_path):
    """Run detection on one image, return (total, counts_dict, annotated_img)."""
    results = model(image_path, conf=CONF, imgsz=IMGSZ)
    names   = model.names
    classes = [names[int(c)] for r in results for c in r.boxes.cls
               if names[int(c)] in VEHICLE_CLASSES]
    counts  = Counter(classes)
    total   = len(classes)
    annotated = results[0].plot()
    return total, counts, annotated


def density_label(count, threshold_medium=10, threshold_high=20):
    if count >= threshold_high:
        return "HIGH",   COLOR_RED
    elif count >= threshold_medium:
        return "MEDIUM", COLOR_ORANGE
    else:
        return "LOW",    COLOR_GREEN


def signal_decision(junction_counts, threshold=15):
    """
    Decide which junction gets GREEN signal priority.
    Returns list of (junction_name, count, signal, color) sorted by priority.
    """
    sorted_junctions = sorted(junction_counts.items(), key=lambda x: x[1], reverse=True)
    decisions = []
    for rank, (name, count) in enumerate(sorted_junctions):
        if rank == 0:
            signal = "GREEN  ← PRIORITY"
            color  = COLOR_GREEN
        elif count >= threshold:
            signal = "ORANGE — MONITOR"
            color  = COLOR_ORANGE
        else:
            signal = "RED"
            color  = COLOR_RED
        decisions.append((name, count, signal, color))
    return decisions


def build_dashboard(junction_data, decisions, threshold):
    """
    junction_data: list of (name, total, counts, annotated_img)
    decisions:     list of (name, count, signal, color)
    Returns a single dashboard image.
    """
    n = len(junction_data)
    if n == 0:
        return None

    # Resize all junction images to same size
    TARGET_W, TARGET_H = 640, 400
    panels = []
    decision_map = {d[0]: d for d in decisions}

    for name, total, counts, img in junction_data:
        panel = cv2.resize(img, (TARGET_W, TARGET_H))

        # Signal color bar at top
        _, sig_color = decision_map[name][2], decision_map[name][3]
        cv2.rectangle(panel, (0, 0), (TARGET_W, 50), sig_color, -1)

        # Junction name + count
        cv2.putText(panel, f"{name}  |  Vehicles: {total}",
                    (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLOR_BLACK, 2)

        # Signal text
        signal_text = decision_map[name][2]
        cv2.putText(panel, signal_text,
                    (10, TARGET_H - 15), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, sig_color, 2)

        # Breakdown
        breakdown = "  ".join([f"{k}:{v}" for k, v in counts.items()])
        cv2.putText(panel, breakdown,
                    (10, TARGET_H - 40), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, COLOR_WHITE, 1)

        panels.append(panel)

    # Arrange in 2x2 grid
    while len(panels) < 4:
        blank = np.zeros((TARGET_H, TARGET_W, 3), dtype=np.uint8)
        cv2.putText(blank, "No Image", (TARGET_W//2 - 60, TARGET_H//2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, COLOR_WHITE, 2)
        panels.append(blank)

    top    = np.hstack(panels[:2])
    bottom = np.hstack(panels[2:4])
    grid   = np.vstack([top, bottom])

    # Summary sidebar
    sidebar_w = 320
    sidebar   = np.zeros((TARGET_H * 2, sidebar_w, 3), dtype=np.uint8)
    cv2.putText(sidebar, "SIGNAL PRIORITY", (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_YELLOW, 2)
    cv2.putText(sidebar, f"Threshold: {threshold}", (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_WHITE, 1)
    cv2.line(sidebar, (0, 75), (sidebar_w, 75), COLOR_WHITE, 1)

    y = 110
    for rank, (name, count, signal, color) in enumerate(decisions, 1):
        cv2.putText(sidebar, f"#{rank} {name}", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(sidebar, f"   Count: {count}", (10, y + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_WHITE, 1)
        cv2.putText(sidebar, f"   {signal}", (10, y + 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
        y += 90

    # Recommendation box
    top_junction = decisions[0]
    rec_y = TARGET_H * 2 - 120
    cv2.rectangle(sidebar, (5, rec_y), (sidebar_w - 5, TARGET_H * 2 - 5),
                  COLOR_GREEN, 2)
    cv2.putText(sidebar, "GIVE GREEN TO:", (10, rec_y + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOR_GREEN, 2)
    cv2.putText(sidebar, top_junction[0], (10, rec_y + 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLOR_GREEN, 2)
    cv2.putText(sidebar, f"({top_junction[1]} vehicles)", (10, rec_y + 95),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_WHITE, 1)

    dashboard = np.hstack([grid, sidebar])
    return dashboard


# ── Mode: single image/video ──────────────────────────────────────────────────

def run_single(source):
    model = load_model()
    ext = os.path.splitext(source)[1].lower()
    is_image = ext in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}

    if is_image:
        total, counts, annotated = count_vehicles(model, source)

        print('\n=== VEHICLE COUNT ===')
        for k, v in counts.items():
            print(f'  {k}: {v}')
        print(f'  TOTAL: {total}')

        level, color = density_label(total)
        cv2.putText(annotated, f'Total Vehicles: {total}  [{level}]',
                    (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
        cv2.imshow('Vehicle Count', annotated)
        print('Press any key to close...')
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    else:
        results_gen = model(source, conf=0.2, imgsz=640, stream=True)
        names = model.names
        frame_num = 0
        for result in results_gen:
            frame_num += 1
            classes = [names[int(c)] for c in result.boxes.cls
                       if names[int(c)] in VEHICLE_CLASSES]
            total  = len(classes)
            counts = Counter(classes)
            annotated = result.plot()
            level, color = density_label(total)
            cv2.putText(annotated, f'Vehicles: {total}  [{level}]',
                        (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
            cv2.imshow('Vehicle Count', annotated)
            print(f'Frame {frame_num}: {total} vehicles — {dict(counts)}')
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print('Stopped by user.')
                break
        cv2.destroyAllWindows()


# ── Mode: 4-junction comparison ───────────────────────────────────────────────

def run_junction_comparison(junction_paths, threshold):
    model = load_model()

    print(f"\n{'='*55}")
    print(f"  4-JUNCTION TRAFFIC DENSITY ANALYSIS")
    print(f"  Priority threshold: {threshold} vehicles")
    print(f"{'='*55}")

    junction_data   = []   # (name, total, counts, annotated_img)
    junction_counts = {}   # name -> total

    for name, path in junction_paths.items():
        if not os.path.exists(path):
            print(f"  ✗ {name}: File not found — {path}")
            continue
        print(f"\n  Scanning {name}: {path}")
        total, counts, annotated = count_vehicles(model, path)
        junction_data.append((name, total, counts, annotated))
        junction_counts[name] = total

        level, _ = density_label(total, threshold_high=threshold)
        print(f"    Vehicles detected: {total}  [{level}]")
        for k, v in counts.items():
            print(f"      {k}: {v}")

    if not junction_data:
        print("No valid junction images found.")
        return

    # Signal decisions
    decisions = signal_decision(junction_counts, threshold=threshold)

    print(f"\n{'='*55}")
    print(f"  SIGNAL PRIORITY RANKING")
    print(f"{'='*55}")
    for rank, (name, count, signal, _) in enumerate(decisions, 1):
        print(f"  #{rank}  {name:<15}  {count:>3} vehicles  →  {signal}")

    print(f"\n  ✅ RECOMMENDATION: Give GREEN signal to {decisions[0][0]}")
    print(f"     ({decisions[0][1]} vehicles detected — highest density)")

    # Build and show dashboard
    dashboard = build_dashboard(junction_data, decisions, threshold)
    if dashboard is not None:
        cv2.imshow("4-Junction Traffic Signal Dashboard", dashboard)
        print("\n  Dashboard open — press any key to close.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

        # Save dashboard
        out_path = "junction_dashboard.jpg"
        cv2.imwrite(out_path, dashboard)
        print(f"  Dashboard saved to: {out_path}")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = sys.argv[1:]

    if not args:
        print(__doc__)
        sys.exit(1)

    mode = args[0].lower()

    if mode == "junction":
        # Parse j1= j2= j3= j4= and optional threshold=
        junction_paths = {}
        threshold = 15
        for arg in args[1:]:
            if arg.startswith("j1="):
                junction_paths["Junction-1"] = arg.split("=", 1)[1].strip('"').strip("'")
            elif arg.startswith("j2="):
                junction_paths["Junction-2"] = arg.split("=", 1)[1].strip('"').strip("'")
            elif arg.startswith("j3="):
                junction_paths["Junction-3"] = arg.split("=", 1)[1].strip('"').strip("'")
            elif arg.startswith("j4="):
                junction_paths["Junction-4"] = arg.split("=", 1)[1].strip('"').strip("'")
            elif arg.startswith("threshold="):
                threshold = int(arg.split("=", 1)[1])

        if not junction_paths:
            print("Usage: python count.py junction j1=img1.jpg j2=img2.jpg j3=img3.jpg j4=img4.jpg")
            sys.exit(1)

        run_junction_comparison(junction_paths, threshold)

    else:
        # Single image/video mode
        source = None
        for arg in args:
            if arg.startswith("source="):
                source = arg.split("=", 1)[1].strip('"').strip("'")
        if not source:
            # treat first arg as source directly
            source = args[0]
        run_single(source)