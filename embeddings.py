
import argparse
import hashlib
import json
import os
import time

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import tiktoken

from dotenv import load_dotenv

from openai import (
    OpenAI,
    OpenAIError,
    AuthenticationError,
    RateLimitError,
    APIConnectionError,
    APITimeoutError
)


# ==========================================
# STEP 1: Project configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"

CHUNKS_FILE = DATA_DIR / "chunks.json"

MARKDOWN_FILE = DATA_DIR / "tnau_schemes.md"

OUTPUT_FILE = DATA_DIR / "embeddings.json"

EMBEDDING_MODEL = "text-embedding-3-small"

EMBEDDING_DIMENSIONS = 1536

ENCODING_NAME = "cl100k_base"

BATCH_SIZE = 32

MAX_INPUT_TOKENS = 8192

TARGET_REGIONS = {
    "Tamil Nadu",
    "Central Schemes"
}


# ==========================================
# STEP 2: Configure OpenAI client
# ==========================================

def get_client():

    load_dotenv(
        BASE_DIR / ".env",
        override=False
    )

    # Reuse parent folder .env if required

    if not os.getenv("OPENAI_API_KEY"):

        load_dotenv(
            BASE_DIR.parent / ".env",
            override=False
        )

    if not os.getenv("OPENAI_API_KEY"):

        raise ValueError(
            "Set OPENAI_API_KEY in your .env or environment."
        )

    return OpenAI(
        timeout=60.0,
        max_retries=3
    )


# ==========================================
# STEP 3: Load target text chunks
# ==========================================

def load_target_chunks():

    if (
        not CHUNKS_FILE.is_file()
        or not MARKDOWN_FILE.is_file()
    ):

        raise FileNotFoundError(
            "Complete Phase 2 and token-based Phase 3 first."
        )

    raw = CHUNKS_FILE.read_bytes()

    chunks_hash = hashlib.sha256(
        raw
    ).hexdigest()

    source_hash = hashlib.sha256(
        MARKDOWN_FILE.read_bytes()
    ).hexdigest()

    chunks = json.loads(
        raw.decode("utf-8-sig")
    )

    if not isinstance(chunks, list) or not chunks:

        raise ValueError(
            "chunks.json must contain a nonempty list."
        )

    ids = [
        c["chunk_id"]
        for c in chunks
    ]

    if len(set(ids)) != len(ids):

        raise ValueError(
            "Duplicate chunk IDs in chunks.json."
        )

    for chunk in chunks:

        metadata = chunk["metadata"]

        # Validate the finalized splitting method

        if metadata.get("splitter") != "recursive_token":

            raise ValueError(
                "Run token_text_splitter.py, not the old character splitter."
            )

        # Verify the source has not changed

        if metadata.get("source_sha256") != source_hash:

            raise ValueError(
                "Markdown has changed. Run token_text_splitter.py again."
            )

        if metadata.get("in_default_scope") is not (
            metadata.get("region") in TARGET_REGIONS
        ):

            raise ValueError(
                "Chunk scope metadata is inconsistent."
            )

    # Select Tamil Nadu and Central Schemes

    target = [

        c for c in chunks

        if c["metadata"]["in_default_scope"]
    ]

    if {

        c["metadata"]["region"]

        for c in target

    } != TARGET_REGIONS:

        raise ValueError(
            "Expected both Tamil Nadu and Central Schemes chunks."
        )

    if any(

        not isinstance(c["text"], str)

        or not c["text"].strip()

        for c in target
    ):

        raise ValueError(
            "Empty or invalid target chunk."
        )

    return target, chunks_hash, source_hash


# ==========================================
# STEP 4: L2 normalization
# ==========================================

def normalize_vector(values):

    vector = np.asarray(
        values,
        dtype=np.float32
    )

    # Validate embedding dimensions

    if vector.shape != (EMBEDDING_DIMENSIONS,):

        raise ValueError(
            f"Wrong embedding dimensions: {vector.shape}"
        )

    if not np.isfinite(vector).all():

        raise ValueError(
            "Embedding contains non-finite values."
        )

    norm = float(
        np.linalg.norm(vector)
    )

    if not np.isfinite(norm) or norm <= 0:

        raise ValueError(
            "Embedding magnitude must be finite and nonzero."
        )

    return (vector / norm).tolist()


# ==========================================
# STEP 5: Generate embeddings in batches
# ==========================================

def embed_texts(
    texts,
    client=None,
    batch_size=BATCH_SIZE
):

    if not texts or batch_size <= 0:

        raise ValueError(
            "Provide nonempty texts and positive batch size."
        )

    encoding = tiktoken.get_encoding(
        ENCODING_NAME
    )

    for text in texts:

        if not isinstance(text, str) or not text.strip():

            raise ValueError(
                "Embedding input cannot be empty."
            )

        tokens = len(
            encoding.encode(
                text,
                disallowed_special=()
            )
        )

        if tokens > MAX_INPUT_TOKENS:

            raise ValueError(
                f"Embedding input exceeds {MAX_INPUT_TOKENS} tokens."
            )

    if client is None:

        client = get_client()

    vectors = []

    api_input_tokens = 0

    # Process multiple chunks in a single request

    for start in range(
        0, len(texts), batch_size
    ):

        batch = texts[
            start:start + batch_size
        ]

        response = client.embeddings.create(

            model=EMBEDDING_MODEL,

            input=batch,

            dimensions=EMBEDDING_DIMENSIONS,

            encoding_format="float"
        )

        # Match embeddings to original input order

        items = sorted(

            response.data,

            key=lambda item: item.index
        )

        if [

            item.index for item in items

        ] != list(range(len(batch))):

            raise ValueError(
                "OpenAI response has missing or duplicate indices."
            )

        vectors.extend(

            normalize_vector(item.embedding)

            for item in items
        )

        api_input_tokens += (
            response.usage.prompt_tokens
        )

        print(
            f"Embedded {len(vectors)}/{len(texts)} texts."
        )

    return vectors, api_input_tokens


# Query embedding function for Phase 5

def embed_query(question, client=None):

    vectors, _ = embed_texts(

        [question],

        client=client,

        batch_size=1
    )

    return vectors[0]


# ==========================================
# STEP 6: Validate previously saved embeddings
# ==========================================

def load_valid_cache(
    chunks,
    chunks_hash,
    source_hash
):

    if not OUTPUT_FILE.is_file():

        return None

    try:

        saved = json.loads(
            OUTPUT_FILE.read_text(
                encoding="utf-8"
            )
        )

        # Check whether existing vectors remain valid

        if (

            saved["embedding_model"] != EMBEDDING_MODEL

            or saved["dimensions"] != EMBEDDING_DIMENSIONS

            or saved["normalized"] is not True

            or saved["chunks_sha256"] != chunks_hash

            or saved["source_sha256"] != source_hash

            or saved["embedding_count"] != len(chunks)
        ):

            return None

        records = saved["records"]

        if len(records) != len(chunks):

            return None

        for record, chunk in zip(
            records, chunks
        ):

            if any(

                record.get(k) != v

                for k, v in chunk.items()
            ):

                return None

            vector = np.asarray(

                record["embedding"],

                dtype=np.float32
            )

            if (

                vector.shape != (EMBEDDING_DIMENSIONS,)

                or not np.isfinite(vector).all()

                or not np.isclose(
                    np.linalg.norm(vector),
                    1.0,
                    atol=1e-5
                )
            ):

                return None

        return saved

    except (
        ValueError,
        KeyError,
        TypeError,
        OSError,
        OverflowError
    ):

        return None


# ==========================================
# STEP 7: Generate and save embeddings
# ==========================================

def generate_embeddings(
    force=False,
    client=None
):

    chunks, chunks_hash, source_hash = (
        load_target_chunks()
    )

    # Reuse existing embeddings if unchanged

    if not force:

        cached = load_valid_cache(

            chunks,

            chunks_hash,

            source_hash
        )

        if cached is not None:

            print(
                "Valid embeddings already exist. "
                "Reusing them without an API call."
            )

            return cached, True

    # Generate numerical vectors

    vectors, api_tokens = embed_texts(

        [chunk["text"] for chunk in chunks],

        client=client
    )

    # Preserve original chunk metadata

    records = [

        {
            **chunk,
            "embedding": vector
        }

        for chunk, vector in zip(

            chunks,

            vectors,

            strict=True
        )
    ]

    output = {

        "embedding_model": EMBEDDING_MODEL,

        "dimensions": EMBEDDING_DIMENSIONS,

        "normalized": True,

        "scope_regions": sorted(TARGET_REGIONS),

        "chunks_sha256": chunks_hash,

        "source_sha256": source_hash,

        "embedding_count": len(records),

        "local_chunk_tokens": sum(
            c["token_count"] for c in chunks
        ),

        "api_input_tokens": api_tokens,

        "generated_utc": (
            datetime.now(timezone.utc).isoformat()
        ),

        "records": records
    }

    # Save only fully generated results

    DATA_DIR.mkdir(

        parents=True,

        exist_ok=True
    )

    temp = OUTPUT_FILE.with_suffix(".tmp")

    temp.write_text(

        json.dumps(

            output,

            ensure_ascii=False,

            indent=2,

            allow_nan=False
        ),

        encoding="utf-8"
    )

    temp.replace(OUTPUT_FILE)

    return output, False


# ==========================================
# STEP 8: Main execution
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--force",

        action="store_true",

        help="Regenerate all vectors."
    )

    args = parser.parse_args()

    started = time.perf_counter()

    try:

        output, reused = generate_embeddings(
            force=args.force
        )

    except AuthenticationError:

        parser.exit(
            1,
            "OpenAI authentication failed. Check OPENAI_API_KEY.\n"
        )

    except RateLimitError:

        parser.exit(
            1,
            "OpenAI rate limit or quota exceeded. Check API usage and billing.\n"
        )

    except (
        APIConnectionError,
        APITimeoutError
    ):

        parser.exit(
            1,
            "OpenAI connection or timeout error. Check internet and try again.\n"
        )

    except OpenAIError as exc:

        parser.exit(
            1,
            f"OpenAI API request failed ({type(exc).__name__}).\n"
        )

    except (
        ValueError,
        KeyError,
        TypeError,
        OSError
    ) as exc:

        parser.exit(
            1,
            f"Phase 4 error: {exc}\n"
        )

    first = output["records"][0]

    print("\n===== PHASE 4 - EMBEDDING GENERATION =====")

    print(
        f"Model:              {output['embedding_model']}"
    )

    print(
        f"Dimensions:         {output['dimensions']}"
    )

    print(
        f"Embeddings:         {output['embedding_count']}"
    )

    print(
        f"Local chunk tokens: {output['local_chunk_tokens']:,}"
    )

    print(
        f"API input tokens:   {output['api_input_tokens']:,} (stored generation)"
    )

    print(
        f"Cache reused:       {reused}"
    )

    print(
        f"Normalized:         {output['normalized']}"
    )

    print(
        f"First chunk ID:     {first['chunk_id']}"
    )

    print(
        f"First vector:       {first['embedding'][:5]} ..."
    )

    print(
        f"First vector norm:  {np.linalg.norm(first['embedding']):.6f}"
    )

    print(
        f"Elapsed:            {time.perf_counter() - started:.2f} seconds"
    )

    print(
        f"Saved:              {OUTPUT_FILE}"
    )

    print("Phase 4 completed successfully.")


if __name__ == "__main__":

    main()
