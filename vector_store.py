
import argparse
import hashlib
import json
import math
import sys
import time

import faiss
import numpy as np

from openai import OpenAIError


# Import existing Phase 4 functions

from embeddings import (
    DATA_DIR,
    OUTPUT_FILE as EMBEDDINGS_FILE,
    EMBEDDING_MODEL,
    EMBEDDING_DIMENSIONS,
    TARGET_REGIONS,
    load_target_chunks,
    load_valid_cache,
    normalize_vector,
    embed_texts
)


# ==========================================
# STEP 1: Project configuration
# ==========================================

INDEX_DIR = DATA_DIR / "faiss_index"

INDEX_FILE = INDEX_DIR / "index.faiss"

METADATA_FILE = INDEX_DIR / "index_metadata.json"

DEFAULT_TOP_K = 5

INDEX_TYPE = "IndexFlatIP"


# ==========================================
# STEP 2: Load existing embeddings
# ==========================================

def load_embedding_records():

    target_chunks, chunks_hash, source_hash = (
        load_target_chunks()
    )

    payload = load_valid_cache(

        target_chunks,

        chunks_hash,

        source_hash
    )

    if payload is None:

        raise ValueError(
            "Valid Phase 4 embeddings are missing or outdated. "
            "Run embeddings.py first."
        )

    # Convert embeddings into a NumPy matrix

    vectors = np.ascontiguousarray(

        [
            record["embedding"]
            for record in payload["records"]
        ],

        dtype=np.float32
    )

    # Preserve chunk metadata without duplicating vectors

    records = [

        {
            key: value
            for key, value in record.items()
            if key != "embedding"
        }

        for record in payload["records"]
    ]

    fingerprint = hashlib.sha256(
        EMBEDDINGS_FILE.read_bytes()
    ).hexdigest()

    manifest = {

        "index_type": INDEX_TYPE,

        "metric": "cosine_similarity",

        "embedding_model": EMBEDDING_MODEL,

        "dimensions": EMBEDDING_DIMENSIONS,

        "normalized": True,

        "scope_regions": sorted(TARGET_REGIONS),

        "vector_count": len(records),

        "source_sha256": source_hash,

        "chunks_sha256": chunks_hash,

        "embeddings_sha256": fingerprint,

        "records": records
    }

    return vectors, manifest


# ==========================================
# STEP 3: Build FAISS index
# ==========================================

def build_index(vectors, manifest):

    if vectors.shape != (

        manifest["vector_count"],

        EMBEDDING_DIMENSIONS
    ):

        raise ValueError(
            "Embedding matrix has incorrect dimensions."
        )

    # Create exact inner-product index

    index = faiss.IndexFlatIP(
        EMBEDDING_DIMENSIONS
    )

    # Add existing document embeddings

    index.add(vectors)

    if index.ntotal != len(manifest["records"]):

        raise ValueError(
            "FAISS row count and metadata count do not match."
        )

    INDEX_DIR.mkdir(

        parents=True,

        exist_ok=True
    )

    # Save the FAISS index

    index_temp = INDEX_FILE.with_suffix(".tmp")

    metadata_temp = METADATA_FILE.with_suffix(".tmp")

    faiss.write_index(
        index,
        str(index_temp)
    )

    saved = {

        **manifest,

        "index_sha256": hashlib.sha256(
            index_temp.read_bytes()
        ).hexdigest()
    }

    metadata_temp.write_text(

        json.dumps(
            saved,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        ),

        encoding="utf-8"
    )

    index_temp.replace(INDEX_FILE)

    metadata_temp.replace(METADATA_FILE)

    return index


# ==========================================
# STEP 4: Load existing FAISS index
# ==========================================

def load_saved_index(manifest):

    if (
        not INDEX_FILE.is_file()
        or not METADATA_FILE.is_file()
    ):

        return None

    try:

        saved = json.loads(

            METADATA_FILE.read_text(
                encoding="utf-8"
            )
        )

        # Check that metadata matches original embeddings

        if any(

            saved.get(key) != value

            for key, value in manifest.items()
        ):

            return None

        if saved.get("index_sha256") != hashlib.sha256(

            INDEX_FILE.read_bytes()

        ).hexdigest():

            return None

        # Load only the locally generated index

        index = faiss.read_index(
            str(INDEX_FILE)
        )

        if (

            not isinstance(index, faiss.IndexFlatIP)

            or index.d != EMBEDDING_DIMENSIONS

            or index.ntotal != manifest["vector_count"]

            or index.metric_type != faiss.METRIC_INNER_PRODUCT
        ):

            return None

        return index

    except (
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        OSError
    ):

        return None


# ==========================================
# STEP 5: Vector Store Class
# ==========================================

class VectorStore:

    def __init__(self, rebuild=False):

        vectors, manifest = (
            load_embedding_records()
        )

        self.records = manifest["records"]

        self.manifest = manifest

        self.index = (

            None if rebuild

            else load_saved_index(manifest)
        )

        self.cache_reused = (
            self.index is not None
        )

        if self.index is None:

            self.index = build_index(
                vectors,
                manifest
            )


    # --------------------------------------
    # Search by numerical vector
    # --------------------------------------

    def search_by_vector(

        self,

        query_vector,

        top_k=DEFAULT_TOP_K,

        region="all",

        min_score=None
    ):

        if not isinstance(top_k, int) or top_k <= 0:

            raise ValueError(
                "Top-K must be a positive integer."
            )

        if region != "all" and region not in TARGET_REGIONS:

            raise ValueError(
                "Select all, Tamil Nadu, or Central Schemes."
            )

        if min_score is not None and (

            not math.isfinite(min_score)

            or not -1 <= min_score <= 1
        ):

            raise ValueError(
                "Minimum score must be between -1 and 1."
            )

        # Convert question embedding to float32

        query = np.ascontiguousarray(

            [normalize_vector(query_vector)],

            dtype=np.float32
        )

        # Search all candidates when filtering by region

        search_k = (

            self.index.ntotal

            if region != "all"

            else min(top_k, self.index.ntotal)
        )

        # Perform semantic similarity search

        scores, positions = self.index.search(
            query,
            search_k
        )

        hits = []

        for score, position in zip(
            scores[0],
            positions[0]
        ):

            if position < 0:

                continue

            record = self.records[
                int(position)
            ]

            # Apply optional regional filtering

            if (

                region != "all"

                and record["metadata"]["region"] != region
            ):

                continue

            similarity = max(
                -1.0,
                min(1.0, float(score))
            )

            # Apply optional minimum similarity threshold

            if (
                min_score is not None
                and similarity < min_score
            ):

                continue

            hits.append({

                **record,

                "rank": len(hits) + 1,

                "similarity_score": similarity
            })

            if len(hits) >= top_k:

                break

        return hits


    # ======================================
    # STEP 6: Natural-language semantic search
    # ======================================

    def search(

        self,

        question,

        top_k=DEFAULT_TOP_K,

        region="all",

        min_score=None,

        client=None
    ):

        question = question.strip()

        if not question:

            raise ValueError(
                "Question cannot be empty."
            )

        started = time.perf_counter()

        # Generate only the question embedding

        vectors, query_tokens = embed_texts(

            [question],

            client=client,

            batch_size=1
        )

        embedding_finished = time.perf_counter()

        # Retrieve matching chunks from FAISS

        hits = self.search_by_vector(

            vectors[0],

            top_k=top_k,

            region=region,

            min_score=min_score
        )

        finished = time.perf_counter()

        # Return results and performance metrics

        return {

            "mode": "vector",

            "question": question,

            "region": region,

            "hits": hits,

            "metrics": {

                "retrieved_count": len(hits),

                "query_embedding_tokens": query_tokens,

                "query_embedding_ms": (
                    embedding_finished - started
                ) * 1000,

                "faiss_search_ms": (
                    finished - embedding_finished
                ) * 1000,

                "retrieval_ms": (
                    finished - started
                ) * 1000
            }
        }


# ==========================================
# STEP 7: Main execution
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description="Build and test the FAISS vector store."
    )

    parser.add_argument(
        "--question",
        default=None
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K
    )

    parser.add_argument(

        "--region",

        choices=["all", *sorted(TARGET_REGIONS)],

        default="all"
    )

    parser.add_argument(
        "--min-score",
        type=float,
        default=None
    )

    parser.add_argument(
        "--rebuild",
        action="store_true"
    )

    parser.add_argument(
        "--show-full",
        action="store_true"
    )

    args = parser.parse_args()

    if args.top_k <= 0:

        parser.error(
            "--top-k must be positive."
        )

    if args.min_score is not None and (

        not math.isfinite(args.min_score)

        or not -1 <= args.min_score <= 1
    ):

        parser.error(
            "--min-score must be between -1 and 1."
        )

    try:

        store = VectorStore(
            rebuild=args.rebuild
        )

        print("\n===== PHASE 5 - FAISS VECTOR STORE =====")

        print(
            f"Index type:        {INDEX_TYPE}"
        )

        print(
            f"Embedding model:   {EMBEDDING_MODEL}"
        )

        print(
            f"Dimensions:        {store.index.d}"
        )

        print(
            f"Vectors indexed:   {store.index.ntotal}"
        )

        print(
            f"Index loaded:      {store.cache_reused}"
        )

        print(
            f"Index path:        {INDEX_FILE}"
        )

        print(
            f"Metadata path:     {METADATA_FILE}"
        )

        # Perform semantic search if question is provided

        if args.question is not None:

            result = store.search(

                args.question,

                top_k=args.top_k,

                region=args.region,

                min_score=args.min_score
            )

            print(
                f"\nQuestion: {result['question']}"
            )

            print(
                f"Region:   {result['region']}"
            )

            if not result["hits"]:

                print(
                    "No chunks matched the selected filter."
                )

            for hit in result["hits"]:

                meta = hit["metadata"]

                print("\n" + "-" * 56)

                print(
                    f"Rank:       {hit['rank']}"
                )

                print(
                    f"Chunk ID:   {hit['chunk_id']}"
                )

                print(
                    f"Similarity: {hit['similarity_score']:.4f}"
                )

                print(
                    f"Region:     {meta['region']}"
                )

                print(
                    f"Source:     {meta['source']}"
                )

                print(
                    f"Lines:      {meta['source_line_start']}-"
                    f"{meta['source_line_end']}"
                )

                print(
                    f"Tokens:     {hit['token_count']}"
                )

                text = hit["text"]

                print(

                    text

                    if args.show_full or len(text) <= 600

                    else text[:600] + "..."
                )

            print("\nRetrieval metrics:")

            for key, value in result["metrics"].items():

                print(

                    f"{key}: {value:.2f}"

                    if isinstance(value, float)

                    else f"{key}: {value}"
                )

        print(
            "\nPhase 5 completed successfully."
        )

    except OpenAIError as exc:

        parser.exit(

            1,

            f"Query embedding API error "
            f"({type(exc).__name__}). "
            "Check key, quota or connection.\n"
        )

    except (
        ValueError,
        KeyError,
        TypeError,
        OSError,
        RuntimeError
    ) as exc:

        parser.exit(
            1,
            f"Phase 5 error: {exc}\n"
        )


if __name__ == "__main__":

    if hasattr(sys.stdout, "reconfigure"):

        sys.stdout.reconfigure(
            encoding="utf-8",
            errors="replace"
        )

    main()
