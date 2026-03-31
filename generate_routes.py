"""
generate_routes.py
Generates SUMO route files for all training and evaluation scenarios.
"""
import os
import random

SCENARIOS = {
    # --- Training scenarios ---
    "low":          {"ns": 0.05, "ew": 0.05, "duration": 3600, "seed": 1},
    "medium":       {"ns": 0.15, "ew": 0.15, "duration": 3600, "seed": 2},
    "high":         {"ns": 0.30, "ew": 0.30, "duration": 3600, "seed": 3},
    "ns_heavy":     {"ns": 0.35, "ew": 0.08, "duration": 3600, "seed": 4},
    "ew_heavy":     {"ns": 0.08, "ew": 0.35, "duration": 3600, "seed": 5},
    # --- Stress scenarios ---
    "burst":        {"ns": 0.40, "ew": 0.40, "duration": 3600, "seed": 6},
    "asymmetric":   {"ns": 0.45, "ew": 0.05, "duration": 3600, "seed": 7},
    # --- Holdout evaluation scenarios ---
    "eval_balanced":{"ns": 0.20, "ew": 0.20, "duration": 3600, "seed": 42},
    "eval_ns":      {"ns": 0.38, "ew": 0.10, "duration": 3600, "seed": 43},
    "eval_ew":      {"ns": 0.10, "ew": 0.38, "duration": 3600, "seed": 44},
    "eval_peak":    {"ns": 0.35, "ew": 0.35, "duration": 3600, "seed": 45},
}

ROUTES = [
    ("N2J", "J2S"), ("N2J", "J2E"), ("N2J", "J2W"),
    ("S2J", "J2N"), ("S2J", "J2E"), ("S2J", "J2W"),
    ("E2J", "J2W"), ("E2J", "J2N"), ("E2J", "J2S"),
    ("W2J", "J2E"), ("W2J", "J2N"), ("W2J", "J2S"),
]

NS_EDGES = {"N2J", "S2J"}
EW_EDGES = {"E2J", "W2J"}


def generate_routes(scenario_name, cfg, out_dir):
    random.seed(cfg["seed"])
    duration = cfg["duration"]
    ns_prob = cfg["ns"]
    ew_prob = cfg["ew"]

    vehicles = []
    veh_id = 0
    t = 0.0

    while t < duration:
        for from_edge, to_edge in ROUTES:
            if from_edge in NS_EDGES:
                prob = ns_prob / len([r for r in ROUTES if r[0] in NS_EDGES])
            else:
                prob = ew_prob / len([r for r in ROUTES if r[0] in EW_EDGES])

            if random.random() < prob:
                vehicles.append((t, veh_id, from_edge, to_edge))
                veh_id += 1
        t += 1.0

    vehicles.sort(key=lambda x: x[0])

    os.makedirs(out_dir, exist_ok=True)
    rou_file = os.path.join(out_dir, f"{scenario_name}.rou.xml")

    with open(rou_file, "w") as f:
        f.write('<routes>\n')
        # Route definitions
        written_routes = set()
        for _, _, fe, te in vehicles:
            rname = f"{fe}__{te}"
            if rname not in written_routes:
                f.write(f'    <route id="{rname}" edges="{fe} {te}"/>\n')
                written_routes.add(rname)
        f.write('\n')
        # Vehicle definitions
        for depart, vid, fe, te in vehicles:
            rname = f"{fe}__{te}"
            f.write(f'    <vehicle id="v{vid}" route="{rname}" depart="{depart:.1f}" departLane="best" departSpeed="max"/>\n')
        f.write('</routes>\n')

    print(f"  Generated {scenario_name}: {veh_id} vehicles -> {rou_file}")
    return rou_file


def generate_sumo_cfg(scenario_name, out_dir):
    cfg_content = f"""<configuration>
    <input>
        <net-file value="../timer_intersection/intersection.net.xml"/>
        <route-files value="{scenario_name}.rou.xml"/>
    </input>
    <time>
        <begin value="0"/>
        <end value="3600"/>
        <step-length value="1"/>
    </time>
    <processing>
        <time-to-teleport value="300"/>
    </processing>
</configuration>
"""
    cfg_file = os.path.join(out_dir, f"{scenario_name}.sumocfg")
    with open(cfg_file, "w") as f:
        f.write(cfg_content)
    return cfg_file


if __name__ == "__main__":
    base_dir = os.path.join("sumo_scenarios", "routes")
    print("Generating route files for all scenarios...")
    for name, cfg in SCENARIOS.items():
        generate_routes(name, cfg, base_dir)
        generate_sumo_cfg(name, base_dir)
    print(f"\nDone! All files written to: {base_dir}")
