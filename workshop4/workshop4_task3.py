import json
import pandas as pd

RECORD_BYTES = 48
BASE_N = 100_000

def shuffle_sizes(scale):
    n_bags = int(BASE_N * scale)
    n_mappers = 8 * scale
    no_comb = n_bags * RECORD_BYTES
    with_comb = n_mappers * 900 * RECORD_BYTES
    return n_bags, n_mappers, no_comb, with_comb

def workshop4_task3():
    print("=== W4 TASK 3: COST ANALYSIS ===")
    print("Combiner valido: suma y conteo son asociativas y conmutativas.")
    rows = []
    for scale in [1, 2, 4]:
        n_bags, n_map, no_c, with_c = shuffle_sizes(scale)
        rows.append({
            "Escala": f"{scale}x",
            "Bags": n_bags,
            "Mappers": n_map,
            "Sin Combiner (KB)": round(no_c / 1024, 1),
            "Con Combiner (KB)": round(with_c / 1024, 1),
            "Reduccion": f"{(1 - with_c / no_c) * 100:.1f}%"
        })
    _, _, no_10, with_10 = shuffle_sizes(10)
    print(f"[Extrapolacion 10x] Sin: {no_10/1024:.1f} KB | Con: {with_10/1024:.1f} KB")
    try:
        edges = json.load(open("baggage_graph_dataset.json"))
        nodes = json.load(open("node_summary_dataset.json"))
        print(f"[S11 Join] Costo = |R| + |S| = {len(edges)} + {len(nodes)} = {len(edges)+len(nodes)}")
    except Exception as e:
        print(f"[S11 Join] No se pudo leer: {e}")
    print("\n" + pd.DataFrame(rows).to_string(index=False))

if __name__ == "__main__":
    workshop4_task3()