import os
import glob
import json
import time
from concurrent.futures import ProcessPoolExecutor
import pandas as pd


def _map_job1_fragment(frag_path: str):
    """Map Job 1: emite ((origin_airport, dest_airport), (1, weight_kg, is_lost))."""
    emitted = []
    with open(frag_path, "r", encoding="utf-8") as f:
        rows = json.load(f)
    for r in rows:
        key = (r["origin_airport"], r["dest_airport"])
        is_lost = 1 if r["status"] == "lost" else 0
        emitted.append((key, (1, float(r["weight_kg"]), is_lost)))
    return emitted


def _reduce_job1(kv_pairs):
    """Reduce Job 1: agrega conteo, promedio de peso y fracción de pérdida por ruta."""
    grouped = {}
    for (u, v), (cnt, w, lost_flag) in kv_pairs:
        st = grouped.setdefault((u, v), {"count": 0, "w_sum": 0.0, "lost_sum": 0})
        st["count"] += cnt
        st["w_sum"] += w
        st["lost_sum"] += lost_flag

    edges = []
    for idx, ((u, v), st) in enumerate(sorted(grouped.items()), start=1):
        cnt = st["count"]
        edges.append({
            "edge_id": f"e{idx:03d}",
            "from_airport": u,
            "to_airport": v,
            "bag_count": cnt,
            "avg_weight_kg": round(st["w_sum"] / cnt, 2),
            "lost_frac": round(st["lost_sum"] / cnt, 4),
        })
    return edges


def _map_job2_edge(edge_row: dict):
    """Map Job 2: emite (from_airport, (bag_count, 0)) y (to_airport, (0, bag_count))."""
    u = edge_row["from_airport"]
    v = edge_row["to_airport"]
    cnt = int(edge_row["bag_count"])
    return [(u, (cnt, 0)), (v, (0, cnt))]


def _reduce_job2(kv_pairs, edges):
    """Reduce Job 2: construye el resumen de nodos (out_bag_count, in_bag_count, net_flow)."""
    totals = {}
    for airport, (out_c, in_c) in kv_pairs:
        st = totals.setdefault(airport, {"out": 0, "in": 0, "w_num": 0.0, "lost_num": 0.0, "denom": 0})
        st["out"] += out_c
        st["in"] += in_c

    for e in edges:
        u = e["from_airport"]
        cnt = e["bag_count"]
        if u in totals:
            totals[u]["w_num"] += e["avg_weight_kg"] * cnt
            totals[u]["lost_num"] += e["lost_frac"] * cnt
            totals[u]["denom"] += cnt

    nodes = []
    for airport in sorted(totals.keys()):
        st = totals[airport]
        out_c = st["out"]
        in_c = st["in"]
        denom = st["denom"]
        nodes.append({
            "airport_id": airport,
            "out_bag_count": out_c,
            "in_bag_count": in_c,
            "net_flow": in_c - out_c,
            "avg_weight_kg": round(st["w_num"] / denom, 2) if denom else 0.0,
            "lost_frac": round(st["lost_num"] / denom, 4) if denom else 0.0,
        })
    return nodes


def run_mapreduce_pipeline(frag_dir: str = "fragments", workers: int = 2, pattern: str = "fragment_*.json"):
    base_dir = os.path.dirname(os.path.abspath(__file__)) if os.path.basename(os.getcwd()) != "whorkshop4" else "."
    full_frag_dir = os.path.join(base_dir, frag_dir) if not os.path.isabs(frag_dir) else frag_dir
    frag_files = sorted(glob.glob(os.path.join(full_frag_dir, pattern)))
    if not frag_files:
        raise FileNotFoundError(f"No se encontraron fragmentos en '{full_frag_dir}' con patrón '{pattern}'.")

    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        mapped_chunks = list(ex.map(_map_job1_fragment, frag_files))
    job1_pairs = [item for chunk in mapped_chunks for item in chunk]
    edges = _reduce_job1(job1_pairs)

    job2_pairs = [item for e in edges for item in _map_job2_edge(e)]
    nodes = _reduce_job2(job2_pairs, edges)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    return edges, nodes, len(frag_files), len(job1_pairs), elapsed_ms


def workshop4_task1():
    print("================================================================")
    print("=== W4 TASK 1: MAPREDUCE PIPELINE (100,000+ SCANS, >=8 FRAGS) ===")
    print("================================================================")
    try:
        edges, nodes, n_frags, n_pairs, elapsed_ms = run_mapreduce_pipeline(workers=2)
    except FileNotFoundError as exc:
        print(f"⚠️ {exc}")
        return

    df_edges = pd.DataFrame(edges)
    df_nodes = pd.DataFrame(nodes)

    out_edges = "baggage_graph_dataset.json"
    out_nodes = "node_summary_dataset.json"
    with open(out_edges, "w", encoding="utf-8") as f:
        json.dump(edges, f, indent=2)
    with open(out_nodes, "w", encoding="utf-8") as f:
        json.dump(nodes, f, indent=2)

    print(f"[INFO] Fragmentos procesados:     {n_frags} (workers=2)")
    print(f"[INFO] Registros de escaneo (Job1): {n_pairs:,}")
    print(f"[INFO] Tiempo total pipeline:       {elapsed_ms:.2f} ms")
    print(f"[INFO] Aristas generadas:           {len(df_edges)} | Total maletas: {df_edges['bag_count'].sum():,}")
    print("\n[Parte A] Muestra de Aristas (Job 1):")
    print(df_edges.head(5).to_string(index=False))
    print("\n[Parte B] Resumen de Nodos / Aeropuertos (Job 2):")
    print(df_nodes.to_string(index=False))
    print("================================================================")


if __name__ == "__main__":
    workshop4_task1()
