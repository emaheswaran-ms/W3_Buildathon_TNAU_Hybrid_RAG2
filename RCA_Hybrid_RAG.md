1. Problem statement
Initially, our Hybrid RAG chatbot was frequently returning:
    • Insufficient evidence.
    • Partial answers.
    • Zero Knowledge Graph facts.
    • Rejection of generated answers due to citation verification failures.
Even though the relevant information was available in the scraped TNAU Markdown content, the chatbot was unable to provide complete answers.
Example question used for RCA:
    Whom should farmers contact for scheme benefits?
2. RCA methodology followed
Instead of rebuilding the entire application, we followed a systematic, layer-by-layer investigation.
RCA step	Component investigated	Method used	Finding
1	Web scraping	Inspect Markdown content	Required information was available
2	Recursive Text Splitting	Inspect retrieved chunks	Relevant contact information was preserved
3	FAISS Vector DB	Independent vector retrieval test	Relevant chunks were retrieved
4	Neo4j Knowledge Graph	Independent graph retrieval test	Zero graph facts initially returned
5	Query Planning	Inspect LLM-generated query plan	Incorrect broad-search classification
6	Entity Extraction	Analyze graph_data.json	Missing contact relationships
7	Extraction Validation	Analyze graph_extraction_review.json	Excessive rejection of candidate facts
8	Answer Generation	Analyze Streamlit session JSON	Generated citations failed exact quote matching
3. Root causes identified and corrections implemented
Root Cause 1 — Overly restrictive Knowledge Graph extraction
Our original extraction process generated 117 candidate facts but accepted only 52.
Accepted
52 — 44.4%
Rejected
65 — 55.6%
Missing focal-chunk evidence
46
Invalid component structure
10
Evidence quote mismatch
9
Correction — graph_extractor_v2.py
    • Recovered valid facts using adjacent-chunk evidence.
    • Corrected unambiguous component-structure errors.
    • Introduced targeted relationship enrichment.
    • Implemented source-line-based evidence extraction.
    • Preserved and deduplicated existing valid relationships.
Techniques used: Knowledge Graph Enrichment, Evidence Recovery, Entity Deduplication and Relationship Validation.
Root Cause 2 — Incorrect query intent classification
The LLM interpreted a general contact-related question as a specific scheme search.
Parameter	Incorrect plan	Corrected plan
Broad Search	False	True
Matched schemes	0	15 in the diagnostic test
Retrieval intent	Specific entity search	General contact search
We also discovered that keyword-based planning retrieved seven benefit-related facts but only one contact-related fact.
Correction — graph_retriever_v2.py
Implemented deterministic query-planning corrections and relationship prioritization.
For example:
Question:
Whom should farmers contact for scheme benefits?
Old relationships:
PROVIDES_BENEFIT + CONTACT_OFFICIAL
Corrected relationship:
CONTACT_OFFICIAL
Techniques used: Query Intent Classification, Deterministic Query Planning, Entity Linking and Relationship Prioritization.
Root Cause 3 — Exact quotation verification failures
The LLM generated relevant statements, but some statements were rejected because their evidence quotations did not exactly match the original Markdown.
In one actual session, two out of three generated claims were rejected.
Correction — answer_generator_v2.py
We replaced LLM-generated quotations with source-line-based referencing.
V1 — Original method
Retrieve source chunks
LLM reproduces exact quotations
Quotation mismatch may reject answer
V2 — Improved method
Retrieve numbered source chunks
LLM selects source line references
Python extracts the original evidence
Techniques used: Source-Line Referencing, Structured LLM Output, Evidence Grounding and Citation Validation.
4. Performance improvement achieved
For the original failing question:
Metric	Before RCA correction	After RCA correction
Answer status	Partial answer	Answer available
Context chunks	5	6
Cited sources	1	2
Answer completeness	Limited	Improved
Response time	7.86 s	10.34 s
The primary improvement was answer completeness and source grounding. Response time increased in this particular test, so latency optimization remains a separate activity.
In our subsequent comparison test:
RAG mode	Status	Response time	Cited sources
Vector RAG	Answered	4.758 s	3
Knowledge Graph RAG	Answered	8.882 s	3
Hybrid RAG	Answered	8.791 s	3
These results demonstrate successful answer generation, although formal accuracy evaluation is still required.
5. Technical keywords for your assessment
    • Root Cause Analysis (RCA)
    • Hybrid RAG Diagnostics
    • Knowledge Graph Enrichment
    • Query Intent Classification
    • Deterministic Query Planning
    • Entity and Relationship Extraction
    • Relationship Prioritization
    • Adjacent-Chunk Evidence Recovery
    • Source-Line-Based Citation Verification
    • Grounded Answer Generation
    • Retrieval Precision and Coverage
    • Comparative RAG Performance Analysis
6. Short explanation for assignment submission
Root Cause Analysis and Optimization of Hybrid RAG
During the initial implementation of our TNAU agricultural scheme chatbot, we experienced insufficient evidence, partial answers and incomplete Knowledge Graph retrieval.
We performed a systematic RCA by independently validating the scraped Markdown content, recursive text chunks, FAISS retrieval, Neo4j relationships, LLM query planning and answer verification.
Our investigation identified three major issues:
    1. Overly restrictive evidence validation resulted in the rejection of 65 out of 117 extracted candidate facts.
    2. Incorrect query intent classification and relationship prioritization affected Knowledge Graph retrieval.
    3. Exact quotation matching caused generated answers to be rejected during citation validation.
We resolved these issues by introducing adjacent-chunk evidence recovery, targeted Knowledge Graph enrichment, deterministic query planning, intent-based relationship retrieval and source-line-based citation verification.
Following these corrections, Vector RAG, Knowledge Graph RAG and Hybrid RAG successfully generated source-grounded answers in our comparison test.
This optimization was achieved without rebuilding the entire application or regenerating the existing FAISS embeddings, demonstrating a systematic debugging and improvement approach to GenAI application development.

