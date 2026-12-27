# Semantic search

Semantic search finds project passages related to the meaning of a natural-language query, even when they do not use exactly the same words.

## Scope

Models embeds the query with multilingual E5 Base. Backend uses pgvector to rank passages from the requested project by cosine similarity. The same ranking implementation serves Ask and semantic indexed-file jobs. Indexed-file jobs use an assistant or agent scope and group passages by file. The folder text lookup remains a separate lexical search.

## Result

Each result includes:

- the matching text passage;
- a relevance score;
- source information and its position within the indexed content.

Results are ordered by descending similarity. Equal scores use a stable ordering, so the same query over the same candidates gives a consistent result order.

POST /model/semantic-search accepts limit (1–20, default 10) and an optional scoreThreshold (−1 to 1). Without a threshold the API applies no minimum. Empty text and duplicate passages are removed after ranking. Clients can apply additional selection criteria.
