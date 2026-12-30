# Ask a question

Ask answers a natural-language question from content already indexed in the current project.

## What happens

Models embeds the question once. Backend ranks up to 5,000 project passages with the same pgvector cosine search used by semantic search. It saves the selected passages in a retrieved_passages artifact before dispatching the answer step. Retries reuse that selection. Models removes duplicates, adds the supplied context and project relationships, and generates an answer.

Ask accepts the same [search options](search.md#search-options) as direct search. Use
`question` in place of `query`. The top-level `context` remains user-supplied text.
Models preserves Backend's final passage order and includes overlapping
neighbors only once when building the prompt.

POST /model/ask accepts optional limit (1–100) and scoreThreshold (−1 to 1). Omitted values come from the ask task configuration and then the shared RAG configuration (defaults 5 and 0.35).

The processing service cannot search another project, the application database, or the web.

## Result

The result is a natural-language response in the language of the question. If the selected content does not contain relevant information, the response states that no relevant information was found.

There is no heuristic fallback when the language model is unavailable; the action fails explicitly.

## Good use

Ask focused questions whose answer is likely to appear in the imported material, such as “What conclusions does the 2023 annual report reach?” Review important answers against their source documents.
