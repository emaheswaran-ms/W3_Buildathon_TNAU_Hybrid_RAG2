
import hashlib
import json
import re

from collections import Counter
from pathlib import Path

import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ==========================================
# STEP 1: Project configuration
# ==========================================

DATA_DIR = Path(__file__).resolve().parent / "data"

INPUT_FILE = DATA_DIR / "tnau_schemes.md"

DOCUMENTS_FILE = DATA_DIR / "documents.json"

CHUNKS_FILE = DATA_DIR / "chunks.json"

ENCODING_NAME = "cl100k_base"

CHUNK_SIZE = 500

CHUNK_OVERLAP = 100

REGION_CODES = {

    "Tamil Nadu": "TN",
    "Kerala": "KL",
    "Karnataka": "KA",
    "Central Schemes": "CS"
}

TARGET_REGIONS = {

    "Tamil Nadu",
    "Central Schemes"
}


# ==========================================
# STEP 2: Load Markdown documents
# ==========================================

def load_documents():

    if not INPUT_FILE.is_file():

        raise FileNotFoundError(
            f"Run the Phase 2 scraper first: {INPUT_FILE}"
        )

    markdown = INPUT_FILE.read_text(
        encoding="utf-8-sig"
    )

    # Identify the exact source file version

    source_hash = hashlib.sha256(
        INPUT_FILE.read_bytes()
    ).hexdigest()

    # Identify regional headings

    headers = list(re.finditer(

        r"^##[ \t]+(Tamil Nadu|Kerala|Karnataka|Central Schemes)[ \t]*$",

        markdown,

        flags=re.MULTILINE
    ))

    regions = [
        match.group(1)
        for match in headers
    ]

    # Validate the four expected regions

    if len(regions) != 4 or set(regions) != set(REGION_CODES):

        raise ValueError(
            "Check that the Markdown contains all four region headings."
        )

    # Extract original website URL and timestamp

    preamble = markdown[:headers[0].start()]

    source_match = re.search(
        r"^Source:[ \t]*(.+)$",
        preamble,
        re.MULTILINE
    )

    date_match = re.search(
        r"^Retrieved UTC:[ \t]*(.+)$",
        preamble,
        re.MULTILINE
    )

    if not source_match:

        raise ValueError(
            "Source URL is missing from the Markdown."
        )

    documents = []

    for i, header in enumerate(headers):

        region = header.group(1)

        end = (

            headers[i + 1].start()

            if i + 1 < len(headers)

            else len(markdown)
        )

        raw_body = markdown[header.end():end]

        body = raw_body.strip()

        if not body:

            raise ValueError(
                f"Empty region: {region}"
            )

        body_start = (

            header.end()

            + len(raw_body)

            - len(raw_body.lstrip())
        )

        start_line = markdown.count(
            "\n", 0, body_start
        ) + 1

        documents.append({

            "document_id": (
                f"TNAU-{REGION_CODES[region]}"
            ),

            "text": body,

            "metadata": {

                "region": region,

                "scheme_level": (
                    "central"
                    if region == "Central Schemes"
                    else "state"
                ),

                "in_default_scope": (
                    region in TARGET_REGIONS
                ),

                "source": (
                    source_match.group(1).strip()
                ),

                "source_file": INPUT_FILE.name,

                "retrieved_utc": (
                    date_match.group(1).strip()
                    if date_match else None
                ),

                "source_sha256": source_hash,

                "source_line_start": start_line
            }
        })

    return documents


# ==========================================
# STEP 3: Token counting using Tiktoken
# ==========================================

def count_tokens(text, encoding):

    return len(
        encoding.encode(
            text,
            disallowed_special=()
        )
    )


# ==========================================
# STEP 4: Recursive token-based splitting
# ==========================================

def create_chunks(documents):

    encoding = tiktoken.get_encoding(
        ENCODING_NAME
    )

    all_chunks = []

    for document in documents:

        source_text = document["text"]

        region = document["metadata"]["region"]

        # Include region information in every chunk

        prefix = f"## {region}\n\n"

        # Reserve space for the region heading

        body_budget = (
            CHUNK_SIZE
            - count_tokens(prefix, encoding)
            - 4
        )

        # Recursive text splitting measured in tokens

        splitter = (
            RecursiveCharacterTextSplitter
            .from_tiktoken_encoder(

                encoding_name=ENCODING_NAME,

                chunk_size=body_budget,

                chunk_overlap=CHUNK_OVERLAP,

                separators=["\n", " ", ""],

                disallowed_special=()
            )
        )

        bodies = splitter.split_text(
            source_text
        )

        region_chunks = []

        previous_start = -1

        previous_end = 0

        coverage = [False] * len(source_text)

        for number, body in enumerate(
            bodies, start=1
        ):

            content = prefix + body

            tokens = count_tokens(
                content, encoding
            )

            # Validate chunk token limit

            if not 0 < tokens <= CHUNK_SIZE:

                raise ValueError(
                    f"Chunk exceeds token budget in {region}: {tokens}"
                )

            # Locate the source position

            start = source_text.find(
                body, previous_start + 1
            )

            if start == -1:

                raise ValueError(
                    f"Could not locate chunk {region}-{number} in source."
                )

            end = start + len(body)

            coverage[start:end] = (
                [True] * len(body)
            )

            first_line = (

                document["metadata"]["source_line_start"]

                + source_text.count(
                    "\n", 0, start
                )
            )

            last_line = (
                first_line + body.count("\n")
            )

            # Calculate actual overlap

            overlap_text = (

                source_text[
                    start:min(end, previous_end)
                ]

                if start < previous_end

                else ""
            )

            chunk_id = (
                f"{REGION_CODES[region]}-{number:04d}"
            )

            region_chunks.append({

                "chunk_id": chunk_id,

                "text": content,

                "character_count": len(content),

                "token_count": tokens,

                "metadata": {

                    **document["metadata"],

                    "document_id": (
                        document["document_id"]
                    ),

                    "source_line_start": first_line,

                    "source_line_end": last_line,

                    "start_index_in_document": start,

                    "end_index_in_document": end,

                    "splitter": "recursive_token",

                    "token_encoding": ENCODING_NAME,

                    "chunk_size_tokens": CHUNK_SIZE,

                    "chunk_overlap_tokens": CHUNK_OVERLAP,

                    "actual_overlap_tokens": (
                        count_tokens(overlap_text, encoding)
                    )
                }
            })

            previous_start = start

            previous_end = end

        # Validate source content coverage

        if not all(

            covered or ch.isspace()

            for covered, ch in zip(
                coverage, source_text
            )
        ):

            raise ValueError(
                f"Source coverage validation failed for {region}."
            )

        # Link neighbouring chunks for KG extraction

        for i, chunk in enumerate(region_chunks):

            chunk["metadata"]["previous_chunk_id"] = (

                region_chunks[i - 1]["chunk_id"]

                if i > 0 else None
            )

            chunk["metadata"]["next_chunk_id"] = (

                region_chunks[i + 1]["chunk_id"]

                if i + 1 < len(region_chunks)

                else None
            )

        all_chunks.extend(region_chunks)

    # Validate unique chunk IDs

    if not all_chunks or len({

        c["chunk_id"] for c in all_chunks

    }) != len(all_chunks):

        raise ValueError(
            "No chunks found, or duplicate chunk IDs."
        )

    return all_chunks


# ==========================================
# STEP 5: Save JSON output
# ==========================================

def save_json(path, data):

    path.write_text(

        json.dumps(
            data,
            indent=2,
            ensure_ascii=False
        ),

        encoding="utf-8"
    )


# ==========================================
# STEP 6: Main execution
# ==========================================

def main():

    documents = load_documents()

    chunks = create_chunks(documents)

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    save_json(DOCUMENTS_FILE, documents)

    save_json(CHUNKS_FILE, chunks)

    targets = [

        c for c in chunks

        if c["metadata"]["in_default_scope"]
    ]

    counts = Counter(

        c["metadata"]["region"]

        for c in chunks
    )

    total_tokens = sum(

        c["token_count"]

        for c in chunks
    )

    print("\n===== PHASE 3 - TOKEN-BASED TEXT SPLITTING =====")

    print(f"Documents loaded:   {len(documents)}")

    print(f"Tokenizer:          {ENCODING_NAME}")

    print(f"Maximum chunk size: {CHUNK_SIZE} tokens")

    print(f"Target overlap:     {CHUNK_OVERLAP} tokens")

    print(f"Total chunks:       {len(chunks)}")

    print(f"Total tokens:       {total_tokens:,}")

    print(f"Target chunks:      {len(targets)}")

    print(
        f"Target tokens:      "
        f"{sum(c['token_count'] for c in targets):,}"
    )

    print(
        f"Average tokens:     "
        f"{total_tokens / len(chunks):.1f}"
    )

    print(
        f"Max chunk tokens:   "
        f"{max(c['token_count'] for c in chunks)}"
    )

    print("\nRegion-wise chunk count:")

    for region, count in counts.items():

        print(f"  {region:<17} {count:>3}")

    # Preview first chunk

    first = targets[0]

    print("\nFirst target chunk:")

    print(f"Chunk ID: {first['chunk_id']}")

    print(f"Tokens:   {first['token_count']}")

    print(
        f"Source lines: "
        f"{first['metadata']['source_line_start']}-"
        f"{first['metadata']['source_line_end']}"
    )

    print(first["text"][:200])

    print("\nValidation: token limits, unique IDs and source coverage passed.")

    print(f"Saved: {DOCUMENTS_FILE}")

    print(f"Saved: {CHUNKS_FILE}")

    print("Phase 3 completed successfully.")


if __name__ == "__main__":

    main()
