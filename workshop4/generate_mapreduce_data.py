import os
import json
import random
from datetime import datetime, timedelta
import pandas as pd

AIRPORTS = ["BOG", "MDE", "CTG", "CLO", "BAQ", "MIA", "JFK", "LAX", "ATL", "MAD"]
AIRLINES = ["AV", "LA", "CM", "AA", "DL", "IB", "VV"]
STATUSES = ["checked_in", "loaded", "transferred", "delivered", "lost"]
SCANNERS = ["SCN-CHECKIN-A", "SCN-CHECKIN-B", "SCN-TRANSFER-01", "SCN-GATE-01", "SCN-GATE-02", "SCN-ARRIVALS"]


def _generate_scan_records(n_records: int, seed: int = 42, skewed_hub: str | None = None, hub_share: float = 0.42):
    rng = random.Random(seed)
    base_dt = datetime(2026, 10, 18, 0, 0, 0)
    records = []

    other_airports = [a for a in AIRPORTS if a != skewed_hub] if skewed_hub else AIRPORTS

    for seq in range(1, n_records + 1):
        bag_num = (seq - 1) // 2 + 1
        bag_id = f"BAG-{bag_num:07d}"
        flight_no = f"{rng.choice(AIRLINES)}{rng.randint(100, 999)}-1018"

        if skewed_hub and rng.random() < hub_share:
            if rng.random() < 0.5:
                origin = skewed_hub
                dest = rng.choice(other_airports)
            else:
                origin = rng.choice(other_airports)
                dest = skewed_hub
        else:
            origin = rng.choice(AIRPORTS)
            dest_pool = [a for a in AIRPORTS if a != origin]
            dest = rng.choice(dest_pool)

        dt = base_dt + timedelta(seconds=rng.randint(0, 86399))
        status = rng.choices(STATUSES, weights=[25, 30, 20, 22, 3], k=1)[0]
        is_priority = rng.random() < 0.15
        weight_kg = round(rng.uniform(5.0, 32.0), 2)

        records.append({
            "bag_id": bag_id,
            "timestamp": dt.strftime("%Y-%m-%d %H:%M:%S"),
            "flight_no": flight_no,
            "origin_airport": origin,
            "dest_airport": dest,
            "weight_kg": weight_kg,
            "status": status,
            "is_priority": is_priority,
            "stream_seq": seq,
            "scanner_id": rng.choice(SCANNERS),
        })
    return records


def write_fragments(records: list[dict], out_dir: str, prefix: str = "fragment", n_fragments: int = 8):
    os.makedirs(out_dir, exist_ok=True)
    chunk_size = (len(records) + n_fragments - 1) // n_fragments
    paths = []
    for idx in range(n_fragments):
        part = records[idx * chunk_size : (idx + 1) * chunk_size]
        path = os.path.join(out_dir, f"{prefix}_{idx + 1:02d}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(part, f)
        paths.append(path)
    return paths


def build_edge_and_node_summaries(records: list[dict], out_dir: str):
    edge_agg = {}
    node_out = {a: 0 for a in AIRPORTS}
    node_in = {a: 0 for a in AIRPORTS}
    node_weight_sum = {a: 0.0 for a in AIRPORTS}
    node_lost_sum = {a: 0 for a in AIRPORTS}
    node_total_scans = {a: 0 for a in AIRPORTS}

    for r in records:
        u = r["origin_airport"]
        v = r["dest_airport"]
        w = float(r["weight_kg"])
        lost_flag = 1 if r["status"] == "lost" else 0

        key = (u, v)
        if key not in edge_agg:
            edge_agg[key] = {"count": 0, "weight_sum": 0.0, "lost_sum": 0}
        edge_agg[key]["count"] += 1
        edge_agg[key]["weight_sum"] += w
        edge_agg[key]["lost_sum"] += lost_flag

        node_out[u] += 1
        node_in[v] += 1
        node_weight_sum[u] += w
        node_lost_sum[u] += lost_flag
        node_total_scans[u] += 1

    edges = []
    for idx, ((u, v), st) in enumerate(sorted(edge_agg.items()), start=1):
        cnt = st["count"]
        edges.append({
            "edge_id": f"e{idx:03d}",
            "from_airport": u,
            "to_airport": v,
            "bag_count": cnt,
            "avg_weight_kg": round(st["weight_sum"] / cnt, 2),
            "lost_frac": round(st["lost_sum"] / cnt, 4),
        })

    nodes = []
    for a in sorted(AIRPORTS):
        out_c = node_out[a]
        in_c = node_in[a]
        tot_s = node_total_scans[a]
        nodes.append({
            "airport_id": a,
            "out_bag_count": out_c,
            "in_bag_count": in_c,
            "net_flow": in_c - out_c,
            "avg_weight_kg": round(node_weight_sum[a] / tot_s, 2) if tot_s else 0.0,
            "lost_frac": round(node_lost_sum[a] / tot_s, 4) if tot_s else 0.0,
        })

    edge_path = os.path.join(out_dir, "baggage_graph_dataset.json")
    node_path = os.path.join(out_dir, "node_summary_dataset.json")
    with open(edge_path, "w", encoding="utf-8") as f:
        json.dump(edges, f, indent=2)
    with open(node_path, "w", encoding="utf-8") as f:
        json.dump(nodes, f, indent=2)
    return edges, nodes


def generate_mapreduce_data(n_records: int = 100_000, n_fragments: int = 8, seed: int = 42):
    print("================================================================")
    print("=== WORKSHOP 4: GENERADOR DE FRAGMENTOS MAPREDUCE (100k+)     ===")
    print("================================================================")
    records = _generate_scan_records(n_records=n_records, seed=seed)
    frag_paths = write_fragments(records, "whorkshop4/fragments", prefix="fragment", n_fragments=n_fragments)
    edges, nodes = build_edge_and_node_summaries(records, "whorkshop4")

    # Dataset sesgado (hub BOG >= 40% del tráfico) para S14
    skewed_records = _generate_scan_records(n_records=n_records, seed=seed + 100, skewed_hub="BOG", hub_share=0.44)
    skewed_paths = write_fragments(skewed_records, "whorkshop4/skewed_fragments", prefix="skew_fragment", n_fragments=n_fragments)
    build_edge_and_node_summaries(skewed_records, "whorkshop4/skewed_fragments")

    print(f"[OK] Generados {len(records):,} registros en {len(frag_paths)} fragmentos ('whorkshop4/fragments/').")
    print(f"[OK] Generados {len(edges)} aristas ('whorkshop4/baggage_graph_dataset.json') y {len(nodes)} nodos ('whorkshop4/node_summary_dataset.json').")
    print(f"[OK] Generados {len(skewed_records):,} registros sesgados en {len(skewed_paths)} fragmentos ('whorkshop4/skewed_fragments/').")


if __name__ == "__main__":
    generate_mapreduce_data()
