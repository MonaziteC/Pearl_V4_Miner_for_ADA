# Research archive

**521 commits · 309 Actions runs · 470 jobs · 123 listed artifacts**

Use this index to trace what changed and what was verified. Each commit has one entry, an exact Git diff link, and CI runs only when the full checkout SHA matches.

## Browse by commit

[COMMITS-01.md](COMMITS-01.md) · [COMMITS-02.md](COMMITS-02.md) · [COMMITS-03.md](COMMITS-03.md) · [COMMITS-04.md](COMMITS-04.md) · [COMMITS-05.md](COMMITS-05.md) · [COMMITS-06.md](COMMITS-06.md) · [COMMITS-07.md](COMMITS-07.md) · [COMMITS-08.md](COMMITS-08.md)

[Selected validation records](VERIFICATION.md) cover the original 319 components, the 709 reconstruction, and several later candidates. Build success, offline checks, and hardware measurements are distinct.

## Downloadable tables

| Table | Files |
| --- | --- |
| Commit SHA, all parents, change counts, results and URLs | [commits-01.tsv](commits-01.tsv) · [commits-02.tsv](commits-02.tsv) · [commits-03.tsv](commits-03.tsv) · [commits-04.tsv](commits-04.tsv) |
| Changed paths and status by commit | [changed-paths-01.tsv](changed-paths-01.tsv) · [changed-paths-02.tsv](changed-paths-02.tsv) · [changed-paths-03.tsv](changed-paths-03.tsv) · [changed-paths-04.tsv](changed-paths-04.tsv) · [changed-paths-05.tsv](changed-paths-05.tsv) |
| Branch, archive-tag and pull-request ref snapshots | [refs-01.tsv](refs-01.tsv) |
| Workflows and exact head SHAs | [actions-runs-01.tsv](actions-runs-01.tsv) · [actions-runs-02.tsv](actions-runs-02.tsv) |
| CI jobs and conclusions | [actions-jobs-01.tsv](actions-jobs-01.tsv) · [actions-jobs-02.tsv](actions-jobs-02.tsv) |
| Artifact metadata, ZIP digest and known expiry | [actions-artifacts-01.tsv](actions-artifacts-01.tsv) |

Each table is UTF‑8 TSV, with headers in every shard. [snapshot.json](snapshot.json) enumerates all files and records the capture time and branch pins. For another AI, provide this index and the tables rather than assuming it can open private chat history.

## Scope

The snapshot walks all parents from three active branches, 115 archive tags, two PR heads, the 16 [former branch rows](../BRANCH_ARCHIVE.md), and public CI heads. It captures 520 commits from those Git refs plus one recovered from its public CI head. Commits inherited from the pinned [upstream default branch](https://github.com/pushsoftnow/blackwell_pearl_miner/commit/fd42725368988a4674278f2d8bfb3ea4f3cb4eb3) are excluded by exact ancestry, not by author. External dependencies are not traversed.

Path status compares with the first parent (or the empty tree for a root). Renames are recorded as deletions and additions. All parent IDs are listed for merge commits; open the GitHub commit link for the full diff against the relevant parent. A successful parent run is not assigned to the merge.

The Actions API lists retained artifacts only; its ZIP digests do not identify files inside a package. “No public CI run located” means no matching run in this snapshot, not that no check was ever run. Unsubmitted work, unavailable artifacts, and results kept only in private chats or local logs are not assumed complete or republished here.
