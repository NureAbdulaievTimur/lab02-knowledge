import argparse
import json
from pathlib import Path

from kb.config import load_config
from kb.embedder import GeminiEmbedder
from kb.store import KnowledgeStore


def evaluate_retrieval(top_k: int = 4) -> dict:
    """Evaluate retrieval quality (hit@k, MRR, out-of-scope false accepts) on retrieval_set.json."""
    cfg = load_config()
    eval_path = Path(__file__).resolve().parent / "retrieval_set.json"
    dataset = json.loads(eval_path.read_text(encoding="utf-8"))

    embedder = GeminiEmbedder(model=cfg.embed_model, dim=cfg.embed_dim)
    store = KnowledgeStore(
        chroma_path=cfg.chroma_path,
        collection_name=cfg.collection_name,
        embedder=embedder,
    )

    in_scope_hits = 0
    in_scope_total = 0
    mrr_sum = 0.0
    in_scope_top_distances: list[float] = []

    oos_total = 0
    oos_accepted = 0
    oos_min_distances: list[float] = []

    details: list[dict] = []

    for item in dataset:
        query = item["query"]
        expected = set(item["expected"])
        hits = store.search(query=query, top_k=top_k)
        accepted = [h for h in hits if h.distance <= cfg.max_distance]
        top_dist = hits[0].distance if hits else 1.0

        if expected:
            in_scope_total += 1
            in_scope_top_distances.append(top_dist)
            rank = None
            for idx, h in enumerate(accepted, start=1):
                if h.note_path in expected:
                    rank = idx
                    break
            if rank is not None:
                in_scope_hits += 1
                mrr_sum += 1.0 / rank
            details.append(
                {
                    "type": "in_scope",
                    "query": query,
                    "expected": sorted(expected),
                    "hit": rank is not None,
                    "rank": rank,
                    "top_distance": round(top_dist, 4),
                    "top_path": hits[0].note_path if hits else None,
                }
            )
        else:
            oos_total += 1
            oos_min_distances.append(top_dist)
            false_accept = len(accepted) > 0
            if false_accept:
                oos_accepted += 1
            details.append(
                {
                    "type": "out_of_scope",
                    "query": query,
                    "false_accept": false_accept,
                    "top_distance": round(top_dist, 4),
                    "top_path": hits[0].note_path if hits else None,
                }
            )

    hit_rate = in_scope_hits / in_scope_total if in_scope_total else 0.0
    mrr = mrr_sum / in_scope_total if in_scope_total else 0.0

    results = {
        "top_k": top_k,
        "max_distance": cfg.max_distance,
        "hit_at_k": round(hit_rate, 4),
        "mrr": round(mrr, 4),
        "in_scope_hits": in_scope_hits,
        "in_scope_total": in_scope_total,
        "in_scope_max_top_distance": round(max(in_scope_top_distances), 4) if in_scope_top_distances else None,
        "out_of_scope_accepted": oos_accepted,
        "out_of_scope_total": oos_total,
        "out_of_scope_min_top_distance": round(min(oos_min_distances), 4) if oos_min_distances else None,
        "details": details,
    }

    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate KB retrieval quality")
    parser.add_argument("-k", "--top-k", type=int, default=4, help="Top-k cutoff (default: 4)")
    args = parser.parse_args()

    res = evaluate_retrieval(top_k=args.top_k)

    print(f"\n=== RETRIEVAL EVAL (k={res['top_k']}, max_distance={res['max_distance']}) ===")
    for idx, d in enumerate(res["details"], start=1):
        if d["type"] == "in_scope":
            status = f"HIT@{d['rank']}" if d["hit"] else "MISS"
        else:
            status = "FALSE_ACCEPT" if d["false_accept"] else "REJECTED"
        print(f"[{idx:02d}] {status:12s} | dist={d['top_distance']:.4f} | {d['top_path']} | {d['query'][:55]}")

    print("\n=== SUMMARY ===")
    print(f"hit@{res['top_k']}: {res['hit_at_k']:.2%} ({res['in_scope_hits']}/{res['in_scope_total']})")
    print(f"MRR: {res['mrr']:.4f}")
    print(f"out_of_scope_accepted: {res['out_of_scope_accepted']}/{res['out_of_scope_total']}")
    print(f"in_scope max top distance: {res['in_scope_max_top_distance']}")
    print(f"out_of_scope min top distance: {res['out_of_scope_min_top_distance']}")


if __name__ == "__main__":
    main()
