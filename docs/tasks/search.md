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

## Search options

Both `POST /model/semantic-search` and `POST /model/ask` accept an optional
`searchOptions` object. The project is still selected by `projectId`.
For example, to find the five best matches for a question, send

```json
{
  "query": "When does the lease expire?",
  "projectId": 7,
  "limit": 5,
  "searchOptions": {
    "priority": "quality",
    "relevance": "medium",
    "diversity": "low",
    "context": "standard"
  }
}
```

| Option | Choices | Behavior |
| --- | --- | --- |
| `priority` | `speed` (default), `quality` | Speed uses cosine order. Quality reranks at least ten candidates when available. |
| `relevance` | `low`, `medium`, `high` | Initial cosine floors of −1, 0.80 and 0.86 respectively. Omit to keep the endpoint default. An explicit `scoreThreshold` takes precedence. |
| `diversity` | `low` (default), `medium`, `high` | Low preserves ranking. The other levels use maximal marginal relevance with weights 0.85 and 0.70, respectively. |
| `context` | `minimal` (default), `standard`, `extended` | Include zero, one or two available adjacent chunks on either side from the same project and source. |

Semantic search accepts `limit` from 1 to 20 (default 10) and an optional
`scoreThreshold` from −1 to 1. Its default has no similarity cutoff.
Empty and duplicate text is removed before the final limit. The configured
similarity floors are tuning choices, not calibrated evidence probabilities.

Each hit retains the original `text`, cosine `score` and source metadata.
Quality adds `rankingScore`. The ranker receives the document name
(`sourceName`) and passage text on separate lines, or just the passage text
if the name is missing or blank. The title is used only for ranking.
Preserve the returned order in clients. Expanded
hits have `context.before` and `context.after` arrays in reading order.
Neighbors are separate from the ranked hits and do not consume result slots.

## Execution

Backend resolves the policy, scopes the query and runs selection. Quality
adds one dependent `search-rank` step. Its input is a frozen
`search_candidates` artifact. Models returns scores in candidate order.
Backend checks the count and range before matching them to the frozen hits.
A retry never needs a second vector search for that step.

Deploy a worker advertising `search-rank` before using quality. Configure
the model and revision through the task catalog. Include both `search` and
`search-rank` in `MODELS_PRELOAD_TASKS` to warm both models for measurements.
With limited GPU memory, inactive weights may temporarily move to host RAM.
