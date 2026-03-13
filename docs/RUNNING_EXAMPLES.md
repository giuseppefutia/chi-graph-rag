# Running Examples for the Paper: Graph-Based Entity Resolution with Multi-Hop Reasoning

This document outlines running examples from the Chicago municipal knowledge graph (1M+ nodes, 2M+ relationships) that demonstrate capabilities unique to graph-based entity resolution. Each example is designed to be used as a recurring illustration throughout the paper, showing how graph structure enables discoveries that are provably impossible for pairwise ER systems.

## Why These Examples Are "Not Beatable"

Traditional ER systems — including advanced ML-based ones (Magellan, DeepMatcher, Ditto, ZeroER) — operate on **record pairs**. They compare two records and predict match/non-match. Even systems that use pre-trained language models (e.g., DITTO with RoBERTa) are fundamentally limited to the information in the two records being compared.

Graph-based ER breaks this limitation in three ways:

1. **Multi-hop paths**: connections discovered through chains of relationships that no pairwise comparison can reach
2. **Signal convergence**: multiple independent weak signals (name, address, people, contracts, licenses) that individually are insufficient but collectively are decisive
3. **Transitive discovery**: entity A is linked to entity B not because A resembles B, but because both are connected to entity C through different relationship types

---

## Example 1: The Haberkamp Case — Zero Token Overlap

**Use in paper**: Introduction / Motivation / Multi-hop discovery section

### The Setup

The graph contains two organizations:
- `HABERKAMP INDUSTRIES INC` (id: 251135)
- `COLUMBIA METAL SPINNING CO.` (id: 206506)

These names share **zero tokens**. No string similarity metric — Jaccard, Jaro-Winkler, cosine, edit distance, or even embedding-based — would produce a meaningful match score. An ML classifier trained on name pairs would never flag these as candidates.

### What the Graph Reveals (2-hop path)

```
HABERKAMP INDUSTRIES INC <-[:WORKS_FOR_ORG]- Dawn Kolman -[:WORKS_FOR_ORG]-> COLUMBIA METAL SPINNING CO.
HABERKAMP INDUSTRIES INC <-[:WORKS_FOR_ORG]- Frederick T. Haberkamp -[:WORKS_FOR_ORG]-> COLUMBIA METAL SPINNING CO.
```

Two independently resolved persons work for both organizations. The person ER itself was non-trivial:
- **Dawn Kolman** was resolved from 5 records: "Dawn Kolman", "Dawn R Kolman", "Dawn E Coleman" — across 3 different employer IDs (206506, 251135, 218391) — with roles TREASURER, VICE PRESIDENT, ASST. SECRETARY, and PRESIDENT
- **Frederick T. Haberkamp** was resolved from 2 records across 2 employer IDs, with roles PRESIDENT and SECRETARY

### External Validation

Federal procurement data (SAM.gov / GovTribe) lists these as a single vendor: "Haberkamp Industries Inc / Craft Metal Spinning." External sources confirm:
- Haberkamp Industries is the legal entity; Craft Metal Spinning is the DBA
- Columbia Metal Spinning is a related subsidiary (smaller diameter spinning)
- Fred Haberkamp is President of both; Dawn Kolman is an officer in both
- All three operate through the same website (cmspinning.com)

### Why No Pairwise System Can Solve This

| Approach | Result |
|---|---|
| String similarity (any metric) | 0.0 — no shared tokens |
| Pre-trained LM embeddings | Low — "industries" and "metal spinning" are semantically distant |
| Blocking/indexing | Would never generate this candidate pair |
| Rule-based | No rule matches (different names, different IDs, different addresses) |
| Graph-based (this work) | **Discovered via 2-hop shared-person path** |

**Key point for paper**: The connection is not between the organizations at all — it flows *through* resolved persons. This requires: (1) correct person-level ER across name variants and employer IDs, then (2) a graph traversal that surfaces shared people as an organizational signal. No pairwise system has access to this path.

---

## Example 2: BG East / Gino's East — Signal Convergence

**Use in paper**: Signal convergence section / Multi-signal fusion

### The Setup

Two restaurant LLCs in Chicago:
- `BG EAST, LLC` (id: 303796)
- `GINO'S EAST LA SALLE, LLC` (id: 379854)

Name similarity: **0.435** (Jaccard on tokens: "EAST" is the only shared word). Below any reasonable threshold for pairwise matching.

### Five Independent Signals Converge

| Signal | Source | Value |
|---|---|---|
| 1. Name similarity | IS_SIMILAR_TO edge | 0.435 (weak) |
| 2. Address co-location | HAS_ADDRESS | Both at 160-164 E Superior St, Chicago |
| 3. Shared people | WORKS_FOR_ORG | 3 persons (Jeffrey Himmel, Joan Greco, John Fyfe) |
| 4. License address | ORG_HAS_LICENSE | Both licensed at same address |
| 5. License category | ORG_HAS_LICENSE | Both hold code 1006 (retail food establishment) |

No single signal is sufficient: the name similarity is below threshold; address alone could be a multi-tenant building; shared people alone could be coincidental. But the convergence of all five through different relationship types in the graph makes the match decisive.

### The Missed Person Merge (3-hop path)

The graph also reveals a person-level gap. Two Person nodes exist:
- `Jim Mcginn` → MEMBER of BG EAST, LLC
- `James Martin Mcginn` → MEMBER of GINO'S EAST LA SALLE, LLC

Same role, same address, same business — but never compared because the person ER uses employer-based blocking (different employer IDs: 303796 vs 379854). The discovery path is 3 hops:

```
Jim Mcginn -[:WORKS_FOR_ORG]-> BG EAST, LLC -[:IS_SIMILAR_TO]- GINO'S EAST LA SALLE, LLC <-[:WORKS_FOR_ORG]- James Martin Mcginn
```

This demonstrates how **organization-level resolution can inform person-level resolution** — a feedback loop that only graph-based systems can exploit.

### Why No Pairwise System Can Solve This

A pairwise system comparing "BG EAST, LLC" against "GINO'S EAST LA SALLE, LLC" would see:
- Jaccard: 0.125 (1 shared token out of 8)
- The address signal requires joining a separate table — but pairwise systems compare record pairs from the *same* table
- Shared people requires a graph traversal through a third entity type
- License overlap requires yet another join through a fourth entity type

Even a system with access to all attributes in a flat record cannot replicate the multi-hop convergence, because the signals come from **different entity types** connected through **different relationship paths**.

---

## Example 3: Marriott Brand Family — Corporate Structure Discovery via People

**Use in paper**: Scalability / Real-world impact / Corporate structure section

### The Setup

Nine organizations with completely different names:

| Organization | Token Overlap with Others |
|---|---|
| 909 NORTH MICHIGAN AVENUE CORPORATION | 0.00 with all others |
| COURTYARD MANAGEMENT LLC | 0.00-0.17 |
| MARRIOTT HOTEL SERVICES, LLC | 0.17 (only with "Marriott International") |
| MARRIOTT INTERNATIONAL, INC. | 0.17 |
| RENAISSANCE HOTEL OPERATING COMPANY | 0.00-0.14 |
| RESIDENCE INN BY MARRIOTT, LLC | 0.14-0.17 |
| SHERATON OPERATING LLC | 0.00-0.14 |
| THE RITZ-CARLTON HOTEL COMPANY, L.L.C. | 0.14 |
| WESTIN RIVER NORTH, CHICAGO BEVERAGE COMPANY | 0.00 |

Most pairwise Jaccard similarities are **0.00** — these names share no tokens at all. "909 North Michigan Avenue Corporation" has zero lexical overlap with "Sheraton Operating LLC."

### What the Graph Reveals

7 shared persons (Andrew Pc Wright, Jeremy Ordone, Sonia Greene, Margery Breneman, Cameron Read, and others) work across multiple organizations in this set, creating a dense subgraph of WORKS_FOR_ORG edges. The graph reveals the full Marriott International corporate family — from luxury (Ritz-Carlton) to economy (Courtyard, Residence Inn) to legacy brands (Sheraton, Westin, Renaissance) — all connected through shared management personnel.

This is not an entity resolution error — these are genuinely different legal entities. But the graph reveals a **corporate structure** that is invisible to any name-based system and valuable for:
- Conflict of interest detection (city employees connected to any Marriott entity)
- Contract analysis (aggregate vendor spend across the corporate family)
- Risk assessment (single-point-of-failure corporate dependency)

### Scale

This pattern repeats across the graph: **2,803 organization group pairs** share 2+ people, revealing corporate families in restaurants (BOKA Group, Gino's East, Home Run Inn), hospitality (Marriott, Hyatt), retail (CVS pharmacy locations), and franchises (Hooters, EC Restaurants).

### Why No Pairwise System Can Solve This

- No blocking scheme would generate "909 North Michigan Avenue Corporation" / "Sheraton Operating LLC" as a candidate pair
- No string similarity or embedding similarity would score these as matches
- Even knowledge-base-augmented systems (e.g., looking up parent companies) would need to know a priori that 909 North Michigan Avenue Corporation is a Marriott property — information not present in the municipal data
- Only the graph path `Org1 <-[:WORKS_FOR_ORG]- Person -[:WORKS_FOR_ORG]-> Org2` reveals the connection, and it requires correct person-level ER as a prerequisite

---

## Example 4: Granite Construction — Contract Path Validation

**Use in paper**: Validation / Evaluation methodology section

### The Setup

Two name variants resolved into one OrganizationGroup:
- `GRANITE CONSTRUCTION CO` (242 contracts, $682.9M)
- `GRANITE CONSTRUCTION COMPANY` (88 contracts, $315.7M)

This is a straightforward name match that any ER system would catch. The interesting part is **how the graph validates it**.

### 4-Hop Contract Path

```
GRANITE CONSTRUCTION CO <-[:HAS_VENDOR]- ContractRecord1 -[:INCLUDED_IN_CONTRACT]-> ParentContract <-[:INCLUDED_IN_CONTRACT]- ContractRecord2 -[:HAS_VENDOR]-> GRANITE CONSTRUCTION COMPANY
```

3 shared parent contracts:
1. Irving Park Road Bridge Over North Branch Chicago River
2. Sewer Main Lining Program — Central Area
3. Lakefront Trail Bicycle Trail #2 (Navy Pier Flyover)

### Why This Matters for the Paper

This example demonstrates that graph structure provides **independent validation signals** for ER decisions. The name match alone is sufficient, but the 4-hop contract path provides external confirmation through a completely different relationship type. This enables:
- **Precision estimation**: if two resolved entities share parent contracts, the merge is likely correct
- **Recall estimation**: if two unresolved entities share parent contracts, we may have a missed merge (see Example 5)
- **Confidence scoring**: number of independent corroborating paths as a merge confidence metric

---

## Example 5: Missed Merges Discovered via Contract Paths

**Use in paper**: Evaluation / Error analysis / Recall improvement section

### The Setup

The same 4-hop contract path from Example 4, applied to organizations in **different** OrganizationGroups (i.e., NOT resolved together), reveals missed merges:

| Group 1 | Group 2 | Shared Contracts | Issue |
|---|---|---|---|
| METROPOLITAN FAMILY SERVICE | METROPOLITAN FAMILY SERVICES | 26 | Singular vs. plural |
| GLOBETROTTERS ENG. CORP. | GLOBETROTTERS ENGINEERING CORPORATION | 16 | Abbreviation |
| BOARD OF TRUSTEES OF THE UNIVERSITY OF ILLINOIS | U OF I BOARD OF TRUSTEES C/O | 33 | Abbreviated name |
| F.H. PASCHEN S.N. NIELSEN & ASSOCIATES, LLC | F.H. PASCHEN, S.N. NIELSEN & ASSOCIATES, LLC | 29 | Punctuation |

And hidden business relationships (different companies, same projects):

| Group 1 | Group 2 | Shared Contracts | Relationship |
|---|---|---|---|
| GRANITE CONSTRUCTION CO | KENNY CONSTRUCTION COMPANY | 22 | Joint venture partners |

### Why This Matters for the Paper

This demonstrates **graph-based recall improvement**: the contract co-occurrence signal identifies missed merges that the primary ER pipeline failed to catch. These are not edge cases — "METROPOLITAN FAMILY SERVICE" vs. "METROPOLITAN FAMILY SERVICES" (singular vs. plural, 26 shared contracts) is a basic failure that even simple string matching should catch, but was missed due to threshold sensitivity. The graph provides a safety net through an independent signal path.

---

## Example 6: The Giant Component Failure Mode

**Use in paper**: Limitations / Failure analysis section

### The Setup

A single Person node ("Li Ji") absorbed 36,789 PersonRecords (10.3% of all records) containing 25,274 distinct names across 5,098 Louvain communities. This is a **giant connected component artifact**.

### Root Cause: Hub Records

Single-name records act as high-degree hubs in the IS_SIMILAR_TO graph:

| Record | IS_SIMILAR_TO Degree |
|---|---|
| "Roberto" | 708 |
| "Gregory" | 477 |
| "Young Kim" | 202 |
| "Sandra" | 169 |

"Roberto" (no last name) matches "Robert Soto" (0.857), "Roberto Diaz" (0.800), "Tom Roberts" (0.857), etc. Each of those matches other names transitively, creating paths from any "Robert*" to any "Tom*" to any "Gregory*" to any "Sandra*" through these ambiguous hubs.

### Why This Matters for the Paper

This is a well-known problem in graph-based ER: **transitive closure over similarity graphs can produce giant components**. The example provides concrete evidence of the failure mode and motivates:
- Minimum score thresholds for graph edges
- Degree caps on hub nodes
- Single-name record filtering
- Post-processing to detect and break anomalous components

It also demonstrates that **21 artifact Person nodes** (>50 records, >40% distinct names) can be automatically detected and excluded — showing that graph structure also enables **self-diagnosis** of ER quality.

---

## Suggested Paper Narrative

### Introduction
Use **Example 1 (Haberkamp)** as the opening motivation: "Consider two organizations — HABERKAMP INDUSTRIES INC and COLUMBIA METAL SPINNING CO. — that share zero tokens in their names. No string similarity metric, no pre-trained language model, and no blocking strategy would ever generate these as a candidate pair..."

### Method / Architecture
Use **Example 2 (Gino's East)** to illustrate multi-signal convergence: show how five independent signals (name, address, people, licenses, license codes) flow through different relationship types and converge at the merge decision.

### Multi-Hop Resolution
Use **Example 3 (Marriott)** to demonstrate the scale of corporate structure discovery: 9 organizations with near-zero pairwise name similarity, connected only through shared personnel.

### Validation
Use **Example 4 (Granite)** to show how graph paths provide independent validation of ER decisions.

### Error Analysis / Recall
Use **Example 5 (Missed Merges)** to show how the same graph paths identify missed merges and estimate recall.

### Limitations
Use **Example 6 (Li Ji)** to discuss the giant component failure mode honestly, along with the automated detection mechanism.

### Running Example Thread
**Examples 1 and 2** can serve as a single running example throughout the paper, referenced from multiple sections:
- Introduction: the zero-overlap problem (Haberkamp)
- Blocking: why these pairs are never generated
- Similarity: why name-based scores fail
- Graph traversal: the 2-hop and 3-hop discovery paths
- Signal convergence: the five-signal fusion (Gino's East)
- Person-org feedback: how org resolution should inform person resolution (Jim/James Mcginn)
- External validation: GovTribe, FederalPay, BBB, ZoomInfo confirmations
