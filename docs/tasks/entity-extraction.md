# Extract entities

Entity extraction finds named people, organizations and locations in document content using the multilingual `Davlan/xlm-roberta-base-ner-hrl` token classifier. The model revision is pinned in the task configuration.

## Large documents

Documents divides long content into sections of at most 1,500 words by default. Each section is analyzed, then accepted results are combined in the original order.

Duplicate names are merged without regard to capitalization while preserving the first appearance.

## Result

Each candidate includes the original text that was found and its proposed category:

- person (`PERSON`);
- organization (`ORG`);
- location (`LOC`).

Results appear as pending candidates so a user can correct, discard, merge, or confirm them before they become confirmed project entities.
