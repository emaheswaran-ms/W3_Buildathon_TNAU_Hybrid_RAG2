"""Phase 9 - Combine FAISS and Neo4j retrieval using reciprocal rank fusion.

Examples:
  python hybrid_retriever.py "What subsidies are available for paddy?" --mode hybrid
  python hybrid_retriever.py "List Central schemes" --mode vector
  python hybrid_retriever.py "List Central schemes" --mode graph --no-llm
  python hybrid_retriever.py "What are paddy scheme benefits?" --mode compare

This module performs retrieval only. It does not generate a final answer.
"""

import argparse
from contextlib import nullcontext, redirect_stdout
import json
import math
import re
import sys
import time


# STEP 1 - Configuration. Both retrievers remain independently selectable.
DEFAULT_VECTOR_TOP_K = 5       # Number of FAISS chunks
DEFAULT_GRAPH_TOP_K = 8        # Number of graph facts (not chunks)
DEFAULT_CONTEXT_TOP_K = 10     # Maximum unique final context chunks
DEFAULT_RRF_K = 60
MODES = ("vector", "graph", "hybrid", "compare")
REGION_NAMES = {
    "all": "all",
    "tn": "Tamil Nadu",
    "central": "Central Schemes",
}
REGIONS = {
    "all": {"Tamil Nadu", "Central Schemes"},
    "tn": {"Tamil Nadu"},
    "central": {"Central Schemes"},
}


def resolve_region(question, region):
    """Use one shared scope for both branches, without an extra LLM call."""
    if region != "auto":
        if region not in REGION_NAMES:
            raise ValueError("region must be auto, all, tn or central.")
        return region
    q = question.casefold()
    central = bool(re.search(r"\bcentral\b|\bcentrally sponsored\b|மத்திய", q))
    state = bool(re.search(
        r"\bstate (?:government )?schemes?\b|\btamil nadu government schemes?\b"
        r"|மாநில", q
    ))
    both = bool(re.search(
        r"tamil nadu\s+(?:and|or|vs|versus)\s+central|central\s+(?:and|or|vs|versus)\s+tamil nadu"
        r"|both\s+(?:the\s+)?(?:central|state)", q
    ))
    if both or (central and state):
        return "all"
    if central:
        return "central"
    if state:
        return "tn"
    # "Schemes in Tamil Nadu" can include Central schemes.
    return "all"


def validate_options(question, mode, vector_top_k, graph_top_k,
                     context_top_k, rrf_k, vector_weight, graph_weight,
                     min_score):
    if not isinstance(question, str) or not question.strip() or len(question.strip()) > 2000:
        raise ValueError("Question must contain 1 to 2000 characters.")
    if mode not in MODES:
        raise ValueError("mode must be vector, graph, hybrid or compare.")
    for name, value in (
        ("vector_top_k", vector_top_k), ("graph_top_k", graph_top_k),
        ("context_top_k", context_top_k)
    ):
        if not isinstance(value, int) or not 1 <= value <= 100:
            raise ValueError(f"{name} must be an integer from 1 to 100.")
    if not isinstance(rrf_k, int) or rrf_k <= 0:
        raise ValueError("RRF k must be a positive integer.")
    for weight in (vector_weight, graph_weight):
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError("Fusion weights must be positive and finite.")
    if min_score is not None and (
        not math.isfinite(min_score) or not -1 <= min_score <= 1
    ):
        raise ValueError("Minimum cosine similarity must be between -1 and 1.")


# STEP 2 - Rank graph-derived source chunks, using ranked facts.
def graph_chunk_candidates(graph_result):
    if graph_result is None:
        return []
    sources = {}
    for chunk in graph_result["source_chunks"]:
        cid = chunk["chunk_id"]
        if cid in sources:
            if sources[cid] != chunk:
                raise ValueError(f"Inconsistent graph chunk: {cid}")
            continue
        sources[cid] = chunk

    ordered_ids = []
    fact_ids = {cid: [] for cid in sources}
    for fact in graph_result["facts"]:
        for cid in fact["chunk_ids"]:
            if cid not in sources:
                raise ValueError(f"Missing graph evidence chunk: {cid}. Recheck Phase 7.")
            if cid not in ordered_ids:
                ordered_ids.append(cid)
            if fact["fact_id"] not in fact_ids[cid]:
                fact_ids[cid].append(fact["fact_id"])

    # Scheme-list queries may also return supporting chunks not attached
    # to the top-ranked facts. Put those after chunks associated with facts.
    ordered_ids.extend(cid for cid in sources if cid not in ordered_ids)
    return [
        {**sources[cid], "graph_rank": rank, "graph_fact_ids": fact_ids[cid]}
        for rank, cid in enumerate(ordered_ids, 1)
    ]


# STEP 3 - Check that FAISS and Neo4j describe the same source version.
def verify_same_corpus(vector_store, graph_result):
    manifest = vector_store.manifest
    for field in ("chunks_sha256", "source_sha256"):
        if manifest.get(field) is None or manifest[field] != graph_result.get(field):
            raise ValueError(
                "FAISS and Neo4j contain different source versions. "
                "Rebuild from the same Phase 3 chunks (Phases 4-7) before using Hybrid RAG."
            )
    records = {record["chunk_id"]: record for record in vector_store.records}
    for chunk in graph_result["source_chunks"]:
        expected = records.get(chunk["chunk_id"])
        if (
            expected is None
            or expected["text"] != chunk["text"]
            or expected["metadata"] != chunk["metadata"]
        ):
            raise ValueError(
                f"Graph source chunk {chunk['chunk_id']} differs from the FAISS corpus."
            )


# STEP 4 - Deduplicate by common chunk ID, preserve original native scores,
# and use reciprocal rank fusion only when both retrievers are enabled.
def fuse_chunks(vector_result, graph_result, mode, region,
                context_top_k=DEFAULT_CONTEXT_TOP_K,
                rrf_k=DEFAULT_RRF_K, vector_weight=1.0, graph_weight=1.0):
    if mode not in ("vector", "graph", "hybrid"):
        raise ValueError("Fusion requires one concrete retrieval mode.")
    if (mode in ("vector", "hybrid")) != (vector_result is not None):
        raise ValueError("Vector result does not match selected mode.")
    if (mode in ("graph", "hybrid")) != (graph_result is not None):
        raise ValueError("Graph result does not match selected mode.")
    vector_hits = vector_result["hits"] if vector_result is not None else []
    graph_hits = graph_chunk_candidates(graph_result)
    merged = {}

    def insert(chunk, branch, rank):
        cid = chunk["chunk_id"]
        if chunk["metadata"]["region"] not in REGIONS[region]:
            raise ValueError(f"Chunk {cid} is outside the selected region.")
        if cid in merged:
            existing = merged[cid]
            if existing["text"] != chunk["text"] or existing["metadata"] != chunk["metadata"]:
                raise ValueError(f"Conflicting text or metadata for chunk {cid}.")
        else:
            existing = {
                "chunk_id": cid, "text": chunk["text"], "metadata": chunk["metadata"],
                "token_count": chunk.get("token_count"), "retrieved_by": [],
                "vector_rank": None, "graph_rank": None, "similarity_score": None,
                "graph_fact_ids": [], "rrf_score": None,
            }
            merged[cid] = existing
        if branch not in existing["retrieved_by"]:
            existing["retrieved_by"].append(branch)
        # Do not count the same chunk more than once within either branch.
        key = branch + "_rank"
        best_rank = existing[key] is None or rank < existing[key]
        if best_rank:
            existing[key] = rank
        if branch == "vector":
            if best_rank:
                existing["similarity_score"] = chunk["similarity_score"]
                existing["token_count"] = chunk.get("token_count")
        else:
            existing["graph_fact_ids"] = list(dict.fromkeys(
                existing["graph_fact_ids"] + chunk["graph_fact_ids"]
            ))

    for rank, chunk in enumerate(vector_hits, 1):
        insert(chunk, "vector", rank)
    for chunk in graph_hits:
        insert(chunk, "graph", chunk["graph_rank"])

    for item in merged.values():
        if mode == "hybrid":
            score = 0.0
            if item["vector_rank"] is not None:
                score += vector_weight / (rrf_k + item["vector_rank"])
            if item["graph_rank"] is not None:
                score += graph_weight / (rrf_k + item["graph_rank"])
            item["rrf_score"] = score

    def order(item):
        if mode == "hybrid":
            return (-item["rrf_score"], item["chunk_id"])
        return (item["vector_rank"] if mode == "vector" else item["graph_rank"],
                item["chunk_id"])

    ranked = sorted(merged.values(), key=order)
    for rank, item in enumerate(ranked, 1):
        item["rank"] = rank

    context = ranked[:context_top_k]
    selected_ids = {item["chunk_id"] for item in context}
    all_facts = graph_result["facts"] if graph_result is not None else []
    # Only supply graph facts to the answer-generation stage when every
    # chunk cited by that fact is included in the selected source context.
    context_facts = [
        fact for fact in all_facts
        if fact["chunk_ids"] and set(fact["chunk_ids"]) <= selected_ids
    ]
    overlap = sorted(cid for cid, item in merged.items() if len(item["retrieved_by"]) == 2)
    stats = {
        "vector_retrieved_chunks": sum("vector" in item["retrieved_by"] for item in ranked),
        "graph_retrieved_chunks": sum("graph" in item["retrieved_by"] for item in ranked),
        "graph_retrieved_facts": len(all_facts),
        "overlap_chunks": len(overlap),
        "overlap_chunk_ids": overlap,
        "unique_candidates": len(ranked),
        "context_chunks": len(context),
        "context_graph_facts": len(context_facts),
        "graph_facts_outside_context": len(all_facts) - len(context_facts),
    }
    return ranked, context, context_facts, stats


# STEP 5 - Reusable retriever for answer generation and the Streamlit UI.
# Lazy initialization means vector-only mode never connects to Neo4j,
# and graph-only mode never opens FAISS or generates query embeddings.
class HybridRetriever:
    def __init__(self, vector_store=None, graph_retriever=None, client=None):
        self.vector_store = vector_store
        self.graph_retriever = graph_retriever
        self.owns_graph = graph_retriever is None
        self.client = client

    def close(self):
        if self.owns_graph and self.graph_retriever is not None:
            self.graph_retriever.close()
            self.graph_retriever = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _vector(self):
        if self.vector_store is None:
            from vector_store import VectorStore
            self.vector_store = VectorStore()
        return self.vector_store

    def _graph(self):
        if self.graph_retriever is None:
            from graph_retriever import GraphRetriever
            self.graph_retriever = GraphRetriever(client=self.client)
        return self.graph_retriever

    def search(self, question, mode="hybrid",
               vector_top_k=DEFAULT_VECTOR_TOP_K,
               graph_top_k=DEFAULT_GRAPH_TOP_K,
               context_top_k=DEFAULT_CONTEXT_TOP_K,
               region="auto", use_llm=True, min_score=None,
               rrf_k=DEFAULT_RRF_K, vector_weight=1.0, graph_weight=1.0):
        validate_options(question, mode, vector_top_k, graph_top_k,
                         context_top_k, rrf_k, vector_weight, graph_weight, min_score)
        question = question.strip()
        scope = resolve_region(question, region)

        vector_result, graph_result = None, None
        vector_ms, graph_ms, consistency_ms = None, None, 0.0
        if mode in ("vector", "hybrid", "compare"):
            start = time.perf_counter()
            store = self._vector()
            vector_result = store.search(
                question, top_k=vector_top_k, region=REGION_NAMES[scope],
                min_score=min_score, client=self.client,
            )
            vector_ms = (time.perf_counter() - start) * 1000
        if mode in ("graph", "hybrid", "compare"):
            start = time.perf_counter()
            graph_result = self._graph().search(
                question, top_k=graph_top_k, use_llm=use_llm, region=scope
            )
            graph_ms = (time.perf_counter() - start) * 1000
            if set(graph_result["regions"]) != REGIONS[scope]:
                raise ValueError("Graph result uses a different region from the requested scope.")
        if vector_result is not None and graph_result is not None:
            start = time.perf_counter()
            verify_same_corpus(self.vector_store, graph_result)
            consistency_ms = (time.perf_counter() - start) * 1000

        def make_result(selected_mode):
            use_vector = selected_mode in ("vector", "hybrid")
            use_graph = selected_mode in ("graph", "hybrid")
            v = vector_result if use_vector else None
            g = graph_result if use_graph else None
            start = time.perf_counter()
            ranked, context, facts, stats = fuse_chunks(
                v, g, selected_mode, scope, context_top_k, rrf_k,
                vector_weight, graph_weight,
            )
            fusion_ms = (time.perf_counter() - start) * 1000

            notes = list(g["notes"]) if g is not None else []
            if use_vector and not v["hits"]:
                notes.append("FAISS returned no chunks at the chosen similarity threshold.")
            if not context:
                notes.append("No source context retrieved. Do not generate unsupported answers.")
            if stats["graph_facts_outside_context"]:
                notes.append("Some graph facts were omitted from final context because their source chunks were outside the context cap.")
            if len(ranked) > len(context):
                notes.append(f"Final context capped at {context_top_k} unique chunks.")

            v_metrics = v["metrics"] if v is not None else {}
            g_times = g["timings_ms"] if g is not None else {}
            g_usage = g["planner_usage"] if g is not None else {}
            measured_vector = vector_ms if use_vector else None
            measured_graph = graph_ms if use_graph else None
            measured_check = consistency_ms if selected_mode == "hybrid" else 0.0
            # Only engine/fusion time: answer generation belongs to Phase 10.
            total = sum(t or 0.0 for t in (
                measured_vector, measured_graph, measured_check, fusion_ms
            ))
            if v is not None:
                manifest = self.vector_store.manifest
                source_hash = manifest["source_sha256"]
                chunks_hash = manifest["chunks_sha256"]
            else:
                source_hash = g["source_sha256"]
                chunks_hash = g["chunks_sha256"]

            return {
                "question": question, "mode": selected_mode,
                "region": scope, "regions": sorted(REGIONS[scope]),
                "source_sha256": source_hash, "chunks_sha256": chunks_hash,
                "snapshot_id": g["snapshot_id"] if g is not None else None,
                "settings": {
                    "vector_top_k": vector_top_k, "graph_top_k": graph_top_k,
                    "context_top_k": context_top_k, "rrf_k": rrf_k,
                    "vector_weight": vector_weight, "graph_weight": graph_weight,
                    "graph_planner_llm": use_llm if use_graph else None,
                    "min_vector_score": min_score,
                    "retrieval_execution": "sequential",
                },
                "metrics": {
                    **stats,
                    "vector_retrieval_ms": round(measured_vector, 2) if measured_vector is not None else None,
                    "graph_retrieval_ms": round(measured_graph, 2) if measured_graph is not None else None,
                    "query_embedding_ms": v_metrics.get("query_embedding_ms"),
                    "faiss_search_ms": v_metrics.get("faiss_search_ms"),
                    "graph_planning_ms": g_times.get("query_planning"),
                    "graph_database_ms": g_times.get("graph_retrieval"),
                    "consistency_check_ms": round(measured_check, 2),
                    "fusion_ms": round(fusion_ms, 2),
                    "total_retrieval_ms": round(total, 2),
                    "embedding_input_tokens": v_metrics.get("query_embedding_tokens", 0),
                    "graph_planner_input_tokens": g_usage.get("input_tokens", 0),
                    "graph_planner_output_tokens": g_usage.get("output_tokens", 0),
                },
                # Full branch results for debugging and retrieval comparison.
                "vector_result": v, "graph_result": g,
                "ranked_candidates": ranked,
                # Only these two fields should be passed to Phase 10.
                "context_chunks": context, "context_facts": facts,
                "notes": notes,
            }

        if mode != "compare":
            return make_result(mode)

        # Run each backend just once. Reuse its independent results to
        # create three comparable contexts without redundant API calls.
        results = {name: make_result(name) for name in ("vector", "graph", "hybrid")}
        return {
            "mode": "compare", "question": question, "region": scope,
            "shared_backend_calls": True,
            "results": results,
            "comparison": [
                {"mode": name, **result["metrics"]}
                for name, result in results.items()
            ],
            "notes": [
                "Each backend was run once. Per-mode retrieval timings reuse measured branch timings.",
                "Counts and latency are retrieval diagnostics, not answer accuracy metrics.",
            ],
        }


# STEP 6 - Command-line testing and inspection.
def print_result(result, show_full=False):
    print(f"\n=== {result['mode'].upper()} RAG ===")
    print("Question:", result["question"])
    print("Regions:", ", ".join(result["regions"]))
    print("Metrics:", json.dumps(result["metrics"], ensure_ascii=False, indent=2))
    print("Ranked final source chunks:")
    for item in result["context_chunks"]:
        evidence = "+".join(item["retrieved_by"])
        print(f"  {item['rank']}. {item['chunk_id']} [{evidence}] "
              f"vector_rank={item['vector_rank']} graph_rank={item['graph_rank']}")
        if item["rrf_score"] is not None:
            print(f"     RRF: {item['rrf_score']:.6f}")
        if item["similarity_score"] is not None:
            print(f"     FAISS cosine: {item['similarity_score']:.4f}")
        print("     Source:", item["metadata"].get("source", ""))
        print("     Text:", item["text"] if show_full else item["text"][:180].replace("\n", " "))
    if result["context_facts"]:
        print("Graph facts supported by selected chunks:")
        for fact in result["context_facts"]:
            subject = fact["scheme_name"]
            if fact["component_name"]:
                subject += " / " + fact["component_name"]
            print(f"  {subject} --{fact['relationship']}--> {fact['object_name']}")
            print("  Evidence chunks:", ", ".join(fact["chunk_ids"]))
    for note in result["notes"]:
        print("Note:", note)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--mode", choices=MODES, default="hybrid")
    parser.add_argument("--vector-top-k", type=int, default=DEFAULT_VECTOR_TOP_K)
    parser.add_argument("--graph-top-k", type=int, default=DEFAULT_GRAPH_TOP_K)
    parser.add_argument("--context-top-k", type=int, default=DEFAULT_CONTEXT_TOP_K)
    parser.add_argument("--region", choices=["auto", *REGION_NAMES], default="auto")
    parser.add_argument("--rrf-k", type=int, default=DEFAULT_RRF_K)
    parser.add_argument("--vector-weight", type=float, default=1.0)
    parser.add_argument("--graph-weight", type=float, default=1.0)
    parser.add_argument("--min-score", type=float)
    parser.add_argument("--no-llm", action="store_true",
                        help="Disable the graph query-planning LLM (not FAISS embeddings).")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--show-full", action="store_true")
    args = parser.parse_args()

    # Phase 4 may print embedding progress; keep JSON stdout parseable.
    output_context = redirect_stdout(sys.stderr) if args.json else nullcontext()
    with output_context:
        with HybridRetriever() as retriever:
            result = retriever.search(
                args.question, mode=args.mode,
                vector_top_k=args.vector_top_k, graph_top_k=args.graph_top_k,
                context_top_k=args.context_top_k, region=args.region,
                use_llm=not args.no_llm, min_score=args.min_score,
                rrf_k=args.rrf_k, vector_weight=args.vector_weight,
                graph_weight=args.graph_weight,
            )
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    elif args.mode == "compare":
        for name in ("vector", "graph", "hybrid"):
            print_result(result["results"][name], args.show_full)
        print("\nComparison (source chunks / facts / measured retrieval time):")
        for row in result["comparison"]:
            print(f"  {row['mode']:7} {row['context_chunks']:2} chunks, "
                  f"{row['context_graph_facts']:2} graph facts, "
                  f"{row['total_retrieval_ms']:.2f} ms")
        for note in result["notes"]:
            print("Note:", note)
    else:
        print_result(result, args.show_full)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"Hybrid retrieval stopped: {exc}") from None
