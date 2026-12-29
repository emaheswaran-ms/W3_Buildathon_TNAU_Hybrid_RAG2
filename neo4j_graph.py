"""Phase 7: Validate and import the Phase 6 graph into Neo4j AuraDB.

Commands:
    python neo4j_graph.py --validate-only
    python neo4j_graph.py --test-connection
    python neo4j_graph.py

No OpenAI API calls. No deletion of existing graphs.
"""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from neo4j import GraphDatabase

# Reuse the modules from the previous phases.
from embeddings import load_target_chunks, TARGET_REGIONS
from graph_extractor import RELATION_TYPES, source_body

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
GRAPH_FILE = DATA_DIR / "graph_data.json"
CHECKPOINT_FILE = DATA_DIR / "graph_extraction_checkpoint.json"

# This namespace distinguishes our graph from other projects in the same DB.
DATASET_ID = "tnau-agritech-paddy-schemes-v1"
NODE_LABELS = {"Scheme", *RELATION_TYPES.values()}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def hash_json(value):
    canonical = json.dumps(value, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def unique_map(items, field):
    result = {}
    for item in items:
        key = item[field]
        require(isinstance(key, str) and bool(key.strip()), f"Invalid {field}")
        require(key not in result, f"Duplicate {field}: {key}")
        result[key] = item
    return result


def string_list(value):
    return isinstance(value, list) and all(isinstance(v, str) for v in value)


# STEP 1 - Validate the Phase 6 graph BEFORE connecting to Aura.
def load_graph():
    graph = json.loads(GRAPH_FILE.read_text(encoding="utf-8-sig"))
    require(graph["schema_version"] == 1 and graph["complete"] is True,
            "Run Phase 6 fully before importing.")

    # Make sure the graph is built from exactly the same chunks as vector RAG.
    current, chunks_hash, source_hash = load_target_chunks()
    require(graph["chunks_sha256"] == chunks_hash and
            graph["source_sha256"] == source_hash,
            "Graph data is outdated. Re-run Phase 6 after changing the source.")
    chunks = unique_map(graph["chunks"], "chunk_id")
    require(chunks == unique_map(current, "chunk_id"),
            "Graph chunks do not match the current Phase 3 chunks.")
    require(set(graph["target_regions"]) == TARGET_REGIONS,
            "Expected both Tamil Nadu and Central Schemes.")

    # If a new extraction has been started, do not import an older graph.
    if CHECKPOINT_FILE.exists():
        checkpoint = json.loads(CHECKPOINT_FILE.read_text(encoding="utf-8"))
        require(checkpoint["fingerprint"] == graph["fingerprint"] and
                set(checkpoint["records"]) == set(chunks),
                "Phase 6 checkpoint is incomplete or changed. Finish Phase 6.")

    nodes = unique_map(graph["nodes"], "id")
    edges = unique_map(graph["relationships"], "id")
    require(bool(nodes) and bool(edges), "Empty graph.")
    require(graph["stats"]["nodes"] == len(nodes) and
            graph["stats"]["relationships"] == len(edges) and
            graph["stats"]["target_chunks"] == len(chunks),
            "Graph statistics do not match its records.")

    for node in nodes.values():
        require(node["label"] in NODE_LABELS, "Unknown entity label.")
        require(isinstance(node["name"], str) and node["name"].strip(),
                "Empty entity name.")
        require(string_list(node["aliases"]) and
                string_list(node["regions"]) and node["regions"] and
                set(node["regions"]) <= TARGET_REGIONS,
                "Invalid aliases or regions.")
        require(string_list(node["chunk_ids"]) and node["chunk_ids"] and
                set(node["chunk_ids"]) <= set(chunks),
                "Invalid entity source chunks.")
        require(all(chunks[c]["metadata"]["region"] in node["regions"]
                    for c in node["chunk_ids"]), "Entity region mismatch.")

    for edge in edges.values():
        kind = edge["type"]
        require(kind in RELATION_TYPES, "Unknown relationship type.")
        require(edge["source_id"] in nodes and edge["target_id"] in nodes,
                "Relationship has a missing endpoint.")
        source, target = nodes[edge["source_id"]], nodes[edge["target_id"]]
        require(source["label"] in {"Scheme", "Component"} and
                target["label"] == RELATION_TYPES[kind],
                "Relationship endpoint labels do not match the schema.")
        if kind == "HAS_COMPONENT":
            require(source["label"] == "Scheme", "Component must belong to a scheme.")
        require(edge["region"] in source["regions"] and
                edge["region"] in target["regions"], "Relationship region mismatch.")
        require(string_list(edge["chunk_ids"]) and edge["chunk_ids"] and
                set(edge["chunk_ids"]) <= set(chunks), "Invalid relationship chunks.")
        require(set(edge["chunk_ids"]) <= set(source["chunk_ids"]) and
                set(edge["chunk_ids"]) <= set(target["chunk_ids"]),
                "Relationship chunk is missing from an endpoint.")
        require(edge["evidence"] and
                {e["chunk_id"] for e in edge["evidence"]} == set(edge["chunk_ids"]),
                "Relationship evidence is incomplete.")

        # Check the exact evidence quotes again before writing to Neo4j.
        for ev in edge["evidence"]:
            chunk = chunks[ev["chunk_id"]]
            meta = chunk["metadata"]
            require(meta["region"] == edge["region"], "Cross-region evidence.")
            require(ev["source"] == meta["source"] and
                    ev["source_file"] == meta.get("source_file", "tnau_schemes.md"),
                    "Evidence source metadata mismatch.")
            quote = ev["quote"]
            require(isinstance(quote, str) and quote.strip(), "Empty evidence.")
            body = source_body(chunk)
            position = body.find(quote)
            require(position >= 0, "Evidence is not in source text.")
            line = meta["source_line_start"] + body[:position].count("\n")
            end_line = line + quote.count("\n")
            require(ev["source_line_start"] == line and
                    ev["source_line_end"] == end_line and
                    end_line <= meta["source_line_end"],
                    "Evidence line numbers do not match source metadata.")

    scheme_regions = {
        region for n in nodes.values() if n["label"] == "Scheme"
        for region in n["regions"]
    }
    require(scheme_regions == TARGET_REGIONS,
            "No scheme extracted for one target region. Review Phase 6.")

    return graph


# STEP 2 - Secure Neo4j connection (local .env or parent Projects/.env).
def get_driver():
    load_dotenv(BASE_DIR / ".env", override=False)
    keys = ("NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD")
    if not any(os.getenv(k) for k in keys):
        load_dotenv(BASE_DIR.parent / ".env", override=False)
    values = [os.getenv(k) for k in keys]
    require(all(values), "Set NEO4J_URI, NEO4J_USERNAME and NEO4J_PASSWORD in .env.")
    uri, username, password = values
    require(uri.startswith("neo4j+s://"),
            "Use your encrypted AuraDB neo4j+s:// connection URI.")
    driver = GraphDatabase.driver(uri, auth=(username, password))
    return driver, os.getenv("NEO4J_DATABASE", "neo4j")


# STEP 3 - Prepare uniqueness constraints in separate schema transactions.
CONSTRAINTS = [
    "CREATE CONSTRAINT tnau_graph_id IF NOT EXISTS "
    "FOR (g:TNAUGraph) REQUIRE g.id IS UNIQUE",
    "CREATE CONSTRAINT tnau_entity_key IF NOT EXISTS "
    "FOR (e:TNAUEntity) REQUIRE e.key IS UNIQUE",
    "CREATE CONSTRAINT tnau_chunk_key IF NOT EXISTS "
    "FOR (c:TNAUChunk) REQUIRE c.key IS UNIQUE",
]


def create_constraints(session):
    for query in CONSTRAINTS:
        session.run(query).consume()


# STEP 4 - Convert the JSON graph to Neo4j-compatible rows.
def prepare_rows(graph):
    # Ignore the creation timestamp: re-running an unchanged graph is idempotent.
    content = {k: graph[k] for k in (
        "schema_version", "fingerprint", "chunks_sha256", "source_sha256",
        "nodes", "relationships", "chunks",
    )}
    snapshot = hash_json([DATASET_ID, content])

    def key(original_id):
        return f"{DATASET_ID}:{snapshot}:{original_id}"

    common = {"dataset": DATASET_ID, "snapshot_id": snapshot}
    node_groups = defaultdict(list)
    edge_groups = defaultdict(list)
    chunk_rows, source_links = [], []

    for n in graph["nodes"]:
        properties = {
            **common, "key": key(n["id"]), "entity_id": n["id"],
            "label": n["label"], "name": n["name"], "scope": n["scope"],
            "aliases": n["aliases"], "regions": n["regions"],
            "chunk_ids": n["chunk_ids"],
        }
        node_groups[n["label"]].append({"key": properties["key"], "props": properties})
        for cid in set(n["chunk_ids"]):
            source_links.append({"entity_key": key(n["id"]), "chunk_key": key(cid)})

    for c in graph["chunks"]:
        m = c["metadata"]
        properties = {
            **common, "key": key(c["chunk_id"]), "chunk_id": c["chunk_id"],
            "text": c["text"], "region": m["region"], "source": m["source"],
            "source_file": m.get("source_file", "tnau_schemes.md"),
            "document_id": m.get("document_id", ""),
            "source_line_start": m["source_line_start"],
            "source_line_end": m["source_line_end"],
            # Store all original metadata losslessly as JSON text.
            "metadata_json": json.dumps(m, ensure_ascii=False),
        }
        chunk_rows.append({"key": properties["key"], "props": properties})

    for r in graph["relationships"]:
        properties = {
            **common, "key": key(r["id"]), "fact_id": r["id"],
            "region": r["region"], "chunk_ids": r["chunk_ids"],
            # Neo4j properties cannot directly store nested dictionaries.
            "evidence_json": json.dumps(r["evidence"], ensure_ascii=False),
        }
        edge_groups[r["type"]].append({
            "key": properties["key"], "source_key": key(r["source_id"]),
            "target_key": key(r["target_id"]), "props": properties,
        })

    return snapshot, node_groups, chunk_rows, edge_groups, source_links


# STEP 5 - Batch insert with UNWIND, parameters and MERGE.
def count_rows(tx, query, rows):
    result = tx.run(query, rows=rows).single(strict=True)
    require(result["total"] == len(rows), "Not all import rows were processed.")


def read_counts(tx, snapshot):
    params = {"dataset": DATASET_ID, "snapshot": snapshot}
    queries = {
        "nodes": """
            MATCH (n:TNAUEntity {dataset:$dataset, snapshot_id:$snapshot})
            RETURN count(n) AS total
        """,
        "relationships": """
            MATCH (a:TNAUEntity {dataset:$dataset, snapshot_id:$snapshot})
                  -[r]->(b:TNAUEntity {dataset:$dataset, snapshot_id:$snapshot})
            WHERE r.dataset = $dataset AND r.snapshot_id = $snapshot
            RETURN count(r) AS total
        """,
        "chunks": """
            MATCH (c:TNAUChunk {dataset:$dataset, snapshot_id:$snapshot})
            RETURN count(c) AS total
        """,
        "source_links": """
            MATCH (a:TNAUEntity {dataset:$dataset, snapshot_id:$snapshot})
                  -[r:SUPPORTED_BY]->(c:TNAUChunk {dataset:$dataset, snapshot_id:$snapshot})
            RETURN count(r) AS total
        """,
    }
    return {name: tx.run(query, **params).single(strict=True)["total"]
            for name, query in queries.items()}


def import_transaction(tx, graph, prepared):
    snapshot, node_groups, chunk_rows, edge_groups, source_links = prepared
    now = datetime.now(timezone.utc).isoformat()

    # Lock the dataset marker while importing, serializing imports for this project.
    # The active snapshot is only changed after all rows and counts pass.
    tx.run("""
        MERGE (g:TNAUGraph {id:$dataset})
        SET g.last_import_utc = $now
    """, dataset=DATASET_ID, now=now).consume()

    for label, rows in node_groups.items():
        # Dynamic Cypher identifiers must come from our fixed schema allowlist.
        require(label in NODE_LABELS, "Disallowed node label.")
        count_rows(tx, f"""
            UNWIND $rows AS row
            MERGE (n:TNAUEntity {{key:row.key}})
            SET n:TNAU{label}
            SET n = row.props
            RETURN count(n) AS total
        """, rows)

    count_rows(tx, """
        UNWIND $rows AS row
        MERGE (c:TNAUChunk {key:row.key})
        SET c = row.props
        RETURN count(c) AS total
    """, chunk_rows)

    for relationship, rows in edge_groups.items():
        require(relationship in RELATION_TYPES, "Disallowed relationship type.")
        count_rows(tx, f"""
            UNWIND $rows AS row
            MATCH (a:TNAUEntity {{key:row.source_key}})
            MATCH (b:TNAUEntity {{key:row.target_key}})
            MERGE (a)-[r:{relationship} {{key:row.key}}]->(b)
            SET r = row.props
            RETURN count(r) AS total
        """, rows)

    count_rows(tx, """
        UNWIND $rows AS row
        MATCH (a:TNAUEntity {key:row.entity_key})
        MATCH (c:TNAUChunk {key:row.chunk_key})
        MERGE (a)-[r:SUPPORTED_BY]->(c)
        RETURN count(r) AS total
    """, source_links)

    # Abort the entire data transaction if any record is missing or duplicated.
    expected = {
        "nodes": len(graph["nodes"]), "relationships": len(graph["relationships"]),
        "chunks": len(graph["chunks"]), "source_links": len(source_links),
    }
    actual = read_counts(tx, snapshot)
    require(actual == expected, f"Graph count verification failed: {actual} != {expected}")

    tx.run("""
        MATCH (g:TNAUGraph {id:$dataset})
        SET g.active_snapshot_id = $snapshot,
            g.chunks_sha256 = $chunks_hash,
            g.source_sha256 = $source_hash,
            g.extraction_model = $model,
            g.entity_count = $nodes,
            g.relationship_count = $relationships,
            g.chunk_count = $chunks
    """, dataset=DATASET_ID, snapshot=snapshot,
        chunks_hash=graph["chunks_sha256"], source_hash=graph["source_sha256"],
        model=graph["extraction_model"], nodes=actual["nodes"],
        relationships=actual["relationships"], chunks=actual["chunks"]).consume()
    return actual


# STEP 6 - Command-line workflow.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validate-only", action="store_true",
                      help="Validate local graph JSON without connecting to Neo4j.")
    mode.add_argument("--test-connection", action="store_true",
                      help="Connect and run a simple read-only query.")
    args = parser.parse_args()

    if not args.test_connection:
        graph = load_graph()
        prepared = prepare_rows(graph)
        print("Phase 6 graph validation successful.")
        print("Target regions:", ", ".join(graph["target_regions"]))
        print("Entities:", len(graph["nodes"]))
        print("Relationships:", len(graph["relationships"]))
        print("Chunks:", len(graph["chunks"]))
        print("Node types:", dict(Counter(n["label"] for n in graph["nodes"])))
        print("Relationship types:", dict(Counter(r["type"] for r in graph["relationships"])))
        print("Phase 6 rejected candidate facts:", graph["stats"]["rejected_facts"])
        print("Snapshot ID:", prepared[0])
        if args.validate_only:
            return

    driver, database = get_driver()
    with driver:
        driver.verify_connectivity()
        with driver.session(database=database) as session:
            result = session.run("RETURN 1 AS connected").single(strict=True)
            require(result["connected"] == 1, "Connection query failed.")
            print(f"Neo4j connection successful. Database: {database}")
            if args.test_connection:
                return

            create_constraints(session)
            print("Uniqueness constraints ready.")
            # A managed transaction commits only when the import and checks succeed.
            actual = session.execute_write(import_transaction, graph, prepared)
            verified = session.execute_read(read_counts, prepared[0])
            require(verified == actual, "Post-commit source counts changed.")
            print("Knowledge graph import successful.")
            print("Active dataset counts:")
            for name, total in verified.items():
                print(f"  {name}: {total}")
            print("No existing graphs were deleted.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"Phase 7 stopped: {exc}") from None
