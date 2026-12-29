# Semantic search

Semantic search finds project passages related to the meaning of a natural-language query, even when they do not use exactly the same words.

## Scope

Models embeds the query with multilingual E5 Base. Backend uses pgvector to rank passages from the requested project by cosine similarity. The same ranking implementation serves Ask and semantic indexed-file jobs. Indexed-file jobs use an assistant or agent scope and group passages by file. The folder text lookup remains a separate lexical search.

## Single and batched queries

`POST /model/semantic-search` accepts a string or an ordered array of 1–20
non-blank strings in `query` (up to 10,000 characters each). Use a string to
receive a flat `results` array. Use an array to receive one array of hits per
query, in input order. A query with no matches keeps its empty array, even
when the batch contains only one query.

The batch shares one execution and one E5 encoding call. Backend applies the
same project, limit and optional score threshold independently to each vector.
Each retrieval has its own trace span. The final result and the
`searchResponse` event contain the grouped hits without the vectors.

When the worker explicitly preloads `search` on CUDA, it also encodes a
small batch with unequal text lengths. This initializes padding and batched
inference before the first measured request, without publishing any results.

## Result

Each result includes:

- the matching text passage;
- a relevance score;
- source information and its position within the indexed content.

Results are ordered by descending similarity. Equal scores use a stable ordering, so the same query over the same candidates gives a consistent result order.

POST /model/semantic-search accepts limit (1–20, default 10) and an optional scoreThreshold (−1 to 1). Without a threshold the API applies no minimum. Empty text and duplicate passages are removed after ranking. Clients can apply additional selection criteria.
