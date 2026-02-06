# Architecture Document
## Knowledge Graph Entity Resolution — MLOps Evaluation Framework

---

## 1. System Overview

This framework is an end-to-end MLOps evaluation pipeline for entity resolution in Knowledge Graphs. Its purpose is to answer three questions that any production KG maintenance team faces:

1. **Do graph-structure signals improve entity resolution?** (and by how much?)
2. **When and how should the resolution be updated?** (skip, incremental, or full rebuild?)
3. **Which clustering algorithm should be used, and when?** (Louvain vs WCC?)

The system answers these questions through controlled experiments on synthetic data that preserves the statistical properties of a real production Knowledge Graph.

### 1.1 Why This System Exists

The production Knowledge Graph (a Chicago municipal database with 358,511 person records and 50,585 organizations) has no ground truth — nobody has manually labeled which records refer to the same person or the same business. Without ground truth, it's impossible to measure resolution quality, compare algorithms, or know whether a code change made things better or worse.

The framework solves this by extracting statistical patterns from the production graph and using them to generate synthetic data where the correct answers are known by construction. Every synthetic record has a `trueEntityId` field that says exactly which real-world entity it represents. This makes precise measurement possible.

### 1.2 What the System Produces

A single experiment run produces:

**Inputs:**
- CSV files containing synthetic person records, organization records, contracts, departments, and cross-entity assignments
- JSON files containing ground truth mappings (true entity ID → list of record IDs)

**Outputs:**
- Daily quality metrics: precision, recall, and F1 for both persons and organizations
- Decision engine logs: what algorithm was chosen each day, why, and with what confidence
- Learned correlations: which graph dimensions predict which algorithm's success
- A final JSON report containing all of the above

### 1.3 High-Level Architecture

The system consists of six functional layers, each implemented by one or more Python modules:

```
┌─────────────────────────────────────────────────────────────────────────┐
│                     EXPERIMENT RUNNER (orchestrator)                     │
│                   experiment_runner_integrated.py                        │
├────────────┬────────────┬────────────┬────────────┬─────────────────────┤
│ DIAGNOSTICS│ GENERATION │  IMPORT    │ DECISION   │    EVALUATION       │
│            │            │            │            │                     │
│ graph_     │ integrated_│ synthetic_ │ adaptive_  │ evaluation_         │
│ diagnostics│ synthetic_ │ importer   │ decision_  │ metrics             │
│            │ generator  │            │ engine     │                     │
│            │            │ batch_     │ update_    │                     │
│            │            │ people     │ decision_  │                     │
│            │            │            │ engine     │                     │
│            │            │ batch_     │            │                     │
│            │            │ orgs       │ gim_       │                     │
│            │            │            │ decision_  │                     │
│            │            │            │ adapter    │                     │
├────────────┴────────────┴────────────┴────────────┴─────────────────────┤
│                        INFRASTRUCTURE                                    │
│  base.py · entity_tracking.py · pipeline_profiler.py                     │
│  system_profiler.py · neo4j_profiler.py · metrics_store.py               │
└─────────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
                    ┌──────────────────┐
                    │    Neo4j + GDS   │
                    │  Graph Database  │
                    └──────────────────┘
```

The data flows left to right: diagnostics are extracted from production, used to generate synthetic data, which is imported into Neo4j, where the decision engine controls the resolution process, and the evaluator measures the results.

---

## 2. Component 1: Production Diagnostics

**Module:** `graph_diagnostics.py` (1,310 lines)
**Purpose:** Extract the statistical fingerprint of the production Knowledge Graph so that synthetic data can replicate its characteristics.
**When it runs:** Once, before any experiments. Its output (a JSON file) is consumed by the generator.

### 2.1 What It Does

The diagnostics collector connects to the production Neo4j database and runs Cypher queries that extract:

- **Scalar parameters:** rates and ratios that control generation (e.g., 54.3% of persons have no middle name, 91.0% of persons have an employer link, 33.9% of organizations have DBA name variations)
- **Cluster size distributions:** how many records belong to each true entity, stored as compact histograms with percentiles (not raw arrays — a 50,000-element array is summarized as count/mean/median/percentiles/buckets)
- **Name frequency distributions:** weighted pools of first names and last names reflecting Chicago's demographics (MICHAEL at 3.2%, PATEL at 1.8%, etc.)

### 2.2 How It Works

The collector issues ~30 Cypher queries against the production graph. Each query targets a specific statistic. Here's a concrete example — extracting the person cluster size distribution:

```cypher
MATCH (pr:PersonRecord)-[:RECORD_RESOLVED_TO]->(p:Person)
WITH p, count(pr) as cluster_size
RETURN cluster_size, count(*) as frequency
ORDER BY cluster_size
```

This returns rows like `{cluster_size: 1, frequency: 153042}`, `{cluster_size: 2, frequency: 34828}`, etc. The collector then computes percentiles, histogram buckets, and descriptive statistics, storing a compact summary rather than raw data.

### 2.3 Concrete Input-Output Example

**Input:** A live Neo4j connection to the `chicago` database.

**Output:** A JSON file (`graph_diagnostics.json`) containing, for example:

```json
{
  "people": {
    "total_records": 358511,
    "total_entities": 204893,
    "cluster_size_stats": {
      "count": 204893,
      "mean": 1.75,
      "median": 1,
      "max": 1247,
      "percentiles": { "p50": 1, "p75": 1, "p90": 2, "p95": 3, "p99": 7 },
      "singleton_rate": 0.746
    }
  },
  "name_pools": {
    "first_names": [["MICHAEL", 3.2], ["JOHN", 2.8], ["JAMES", 2.5], ...],
    "last_names": [["PATEL", 1.8], ["JOHNSON", 1.6], ["WILLIAMS", 1.5], ...]
  },
  "cross_entity": {
    "employer_coverage_rate": 0.91,
    "cross_source_ratio": 0.026
  }
}
```

Each value in this file directly parameterizes the synthetic generator. The `singleton_rate` of 0.746 means 74.6% of real persons have exactly one record — the generator will produce a similar distribution.

### 2.4 Code Reference

| Class / Function | File | Line | Role |
|---|---|---|---|
| `GraphDiagnosticsCollector` | `graph_diagnostics.py` | 62 | Main collector class |
| `EntityTypeStats` | `graph_diagnostics.py` | 37 | Dataclass for per-entity-type statistics |
| `_summarize_distribution()` | `graph_diagnostics.py` | ~500 | Converts raw size arrays to compact summaries |
| `_run_sanity_checks()` | `graph_diagnostics.py` | ~700 | Flags data quality issues (e.g., WCC large clusters) |

---

## 3. Component 2: Synthetic Data Generation

**Module:** `integrated_synthetic_generator.py` (1,751 lines)
**Purpose:** Generate synthetic records with known ground truth that statistically match the production graph.
**When it runs:** Once, after diagnostics. Its output (CSV + JSON files) is consumed by the importer.

### 3.1 What It Does

The generator creates five entity types in a strict dependency chain:

```
Departments → Organizations → Contracts → People → Assignments
```

Each step depends on the previous one. Organizations must exist before contracts can reference them as vendors. People must exist before they can be assigned to departments. This mirrors the production data model.

For each entity type, the generator creates:
1. **True entities** — the real-world things (a person named Michael Johnson, a business called Acme Construction)
2. **Records** — the data source entries that refer to those entities (possibly with name variations, missing fields, etc.)
3. **Ground truth** — a JSON mapping from each true entity ID to the list of record IDs that belong to it

### 3.2 How It Works — Step by Step

#### Step 1: Generate Departments

Creates 20 department entities (e.g., "POLICE", "FIRE", "FINANCE", "TRANSPORTATION"). These are simple nodes used later for person-department assignments. Each department gets a category and abbreviation.

#### Step 2: Generate Organizations

This is where the complexity begins. The generator creates ~1,000 true organization entities and ~1,555 organization records (some entities have multiple records from different sources).

**Organization name generation** uses combinatorial patterns:

```
[Business Word] + [Industry Word] + [Suffix]
Example: "PREMIER" + "CONSTRUCTION" + "INC" → "PREMIER CONSTRUCTION INC"
```

Business words (CHICAGO, PREMIER, UNITED, METRO, ...) and industry words (CONSTRUCTION, SERVICES, CONSULTING, ...) are drawn from weighted pools. Suffixes (INC, LLC, CORP, CO) are also weighted.

**Name variation** introduces realistic noise. For a true organization "PREMIER CONSTRUCTION INC", its records might include:
- `PREMIER CONSTRUCTION INC` (exact)
- `PREMIER CONSTRUCTION INC.` (suffix variation — 15% rate)
- `PREMIRE CONSTRUCTION INC` (typo — 5% rate)
- `PREMIER CONSTRUCTION INCORPORATED` (full expansion)

**Commercial co-location** models the phenomenon where multiple businesses share a physical address (office buildings, strip malls). 40% of organizations are grouped into multi-tenant buildings of 3–8 tenants each, all sharing the same street address. This creates false positive candidates for address-based matching.

**Industry clustering** makes co-located businesses share industry words (60% rate), producing near-identical name pairs like "PREMIER CONSTRUCTION INC" and "PREMIER CONSTRUCTION LLC" at the same address — different real businesses that look like duplicates.

**Concrete example:**

```
True Entity: ORG_ENTITY_042
  Canonical Name: "PREMIER CONSTRUCTION INC"
  Address: "1200 N STATE ST"
  Industry: CONSTRUCTION

Record 1: ORG_REC_042_L
  Name: "PREMIER CONSTRUCTION INC"          (exact)
  Address: "1200 N STATE ST"                (exact)
  Source: LICENSES, Batch Day: 0

Record 2: ORG_REC_042_C
  Name: "PREMIER CONSTRUCTION INCORPORATED" (suffix variation)
  Address: "1200 N STATE ST STE 200"        (address variation)
  Source: CONTRACTS, Batch Day: 3

Co-located neighbor (DIFFERENT entity):
  ORG_ENTITY_043 → "PREMIER CONSTRUCTION LLC" at "1200 N STATE ST"
```

The ground truth knows that ORG_REC_042_L and ORG_REC_042_C belong to the same entity. The resolution system must discover this. The co-located neighbor (ORG_ENTITY_043) is a different entity that the resolution system must not merge.

#### Step 3: Generate Contracts

Creates ~500 contracts, each with ~2 contract records. Contract records link to organizations as vendors. This is the data that powers the contract co-occurrence signal: if two organization records appear as vendors on the same contract, they're likely related.

#### Step 4: Generate People

Creates ~5,000 true person entities and ~6,743 person records (some entities have 2–5 records from different sources).

**Person name generation** uses weighted pools drawn from production frequency distributions. Names are generated with realistic Chicago demographics (MICHAEL, JOHN, JAMES most common for first names; PATEL, JOHNSON, WILLIAMS for last names). Middle names are null 54.3% of the time, matching production.

**Name variation** introduces three types of noise:

| Variation | Rate | Example |
|---|---|---|
| Typo (transpose, substitute, double, drop) | 5% | MICHAEL → MICHEAL |
| Abbreviation (middle name → initial) | 5% | ROBERT → R. |
| Middle name omission | 54.3% | JOHN MICHAEL SMITH → JOHN SMITH |

**Employer assignment** is critical. Each person record references an organization record by ID (not the true organization entity). This means two records of the same person may reference different organization records of the same business — exactly the scenario that cascading resolution addresses.

**Employer-aware name assignment** prevents trivially easy cases: when two different true persons share the same canonical name (e.g., two "MICHAEL JOHNSON" entities), they are assigned to different organizations. This ensures that employer ID serves as a disambiguation signal.

**Concrete example:**

```
True Entity: PERSON_ENTITY_1001
  Canonical Name: "MICHAEL JAMES JOHNSON"
  Employer: ORG_ENTITY_042 (PREMIER CONSTRUCTION INC)

Record 1: PR_1001_O
  Name: "Michael James Johnson"        (exact)
  EmployerId: "ORG_REC_042_L"          (license record of employer)
  Source: OWNERS, Batch Day: 0

Record 2: PR_1001_E
  Name: "Michael J Johnson"            (middle name abbreviated)
  EmployerId: "ORG_REC_042_C"          (contract record of same employer)
  Source: EMPLOYEES, Batch Day: 7

Same-name different person:
  PERSON_ENTITY_2050 → "MICHAEL JOHNSON" at ORG_ENTITY_099 (different employer)
```

The system must merge PR_1001_O and PR_1001_E (same person) while keeping PERSON_ENTITY_2050's records separate (different person, same name).

Without cascading resolution, PR_1001_O references `ORG_REC_042_L` and PR_1001_E references `ORG_REC_042_C` — these look like different employers, so the same-employer bonus threshold (0.60) won't apply. "Michael James Johnson" vs "Michael J Johnson" has a Sørensen-Dice similarity of ~0.73, which is below the 0.90 threshold, so these records won't be linked.

With cascading resolution, both org records are resolved to the same OrganizationGroup, so both person records get `resolvedEmployerGroup = "org_group_42"` — now the 0.60 threshold applies, and the match is found.

#### Step 5: Assign Batch Days

All records are assigned a `batch_day` attribute: 70% arrive on day 0 (bulk load), the remaining 30% are uniformly distributed across days 1 through N−1. This models realistic production data arrival.

### 3.3 Output Files

The generator produces the following files in the output directory:

| File | Contents | Used By |
|---|---|---|
| `synthetic_person_records.csv` | Person records with RECORD_ID, FULL_NAME, EMPLOYER_ID, TRUE_ENTITY_ID, BATCH_DAY | Importer |
| `synthetic_org_records.csv` | Organization records with RECORD_ID, ORG_NAME, ADDRESS, TRUE_ENTITY_ID, BATCH_DAY | Importer |
| `synthetic_departments.csv` | Department entities | Importer |
| `synthetic_contracts.csv` | Contract entities | Importer |
| `synthetic_contract_records.csv` | Contract records linking to contracts and orgs | Importer |
| `person_department_assignments.csv` | Person-department links | Importer |
| `person_ground_truth.json` | `{"ENTITY_001": ["REC_001", "REC_002"], ...}` | Evaluator |
| `org_ground_truth.json` | `{"ORG_ENTITY_001": ["ORG_REC_001", ...], ...}` | Evaluator |

### 3.4 Code Reference

| Class / Function | File | Line | Role |
|---|---|---|---|
| `IntegratedSyntheticGenerator` | `integrated_synthetic_generator.py` | ~200 | Main generator class |
| `TruePerson` / `SyntheticPersonRecord` | `integrated_synthetic_generator.py` | 100–130 | Person data classes |
| `TrueOrganization` / `SyntheticOrgRecord` | `integrated_synthetic_generator.py` | 71–97 | Organization data classes |
| `NameVariationGenerator` | `integrated_synthetic_generator.py` | ~350 | Applies typos, abbreviations, omissions |
| `OrgNameVariationGenerator` | `integrated_synthetic_generator.py` | ~450 | Suffix and typo variation for org names |
| `_generate_organizations()` | `integrated_synthetic_generator.py` | ~600 | Org generation with co-location + industry clustering |
| `_assign_batch_days()` | `integrated_synthetic_generator.py` | ~1100 | 70/30 temporal split |

---

## 4. Component 3: Import Orchestration

**Modules:** `synthetic_importer.py` (1,072 lines), `batch_people.py` (808 lines), `batch_orgs.py` (1,072 lines)
**Purpose:** Load synthetic data into Neo4j, create similarity edges, run clustering, and produce resolved entities.
**When it runs:** Every simulated day during an experiment.

### 4.1 Architecture

The import layer has three modules arranged in a delegation pattern:

```
synthetic_importer.py  (orchestrator)
    ├── batch_orgs.py   (organization import + resolution)
    └── batch_people.py (person import + resolution)
```

`synthetic_importer.py` coordinates the import order and manages cross-entity operations (departments, contracts, cross-entity links). It delegates the actual entity resolution work to the two batch importers, which contain the similarity computation and clustering logic.

### 4.2 Import Modes

The importer supports two modes:

**Basic mode** (`import_integrated_data`): Imports persons and organizations only. Used for ablation experiments where contracts are disabled.

**Extended mode** (`import_extended_data`): Imports all entity types including departments, contracts, and contract records. Required for the contract co-occurrence signal.

### 4.3 Extended Mode — Step by Step

Here is the complete execution sequence for a single day's import in extended mode, with code references:

```
Step 1: Set extended constraints (indexes on Department, Contract, ContractRecord)
        → synthetic_importer.py, _set_extended_constraints(), line 157

Step 2a: Pre-create Address nodes from organization CSV
         → synthetic_importer.py, _create_address_nodes_from_csv(), line ~870

Step 2b: Import Organization records → create similarity edges → cluster into OrganizationGroups
         → batch_orgs.py, import_data() → import_initial_load() or import_incremental()

Step 2c: Link Organizations to Address nodes
         → synthetic_importer.py, _link_orgs_to_addresses(), line ~900

Step 3: Import Contract entities
        → synthetic_importer.py, _import_contracts(), line 224

Step 4: Import ContractRecord entities + create vendor links
        → synthetic_importer.py, _import_contract_records(), line 264
        → synthetic_importer.py, _create_contract_vendor_links(), line 348

Step 4b: Contract co-occurrence signal (if enabled)
         → batch_orgs.py, create_contract_cooccurrence_similarity()
         → batch_orgs.py, recluster()  (re-cluster orgs with augmented edge set)

Step 5: Import PersonRecords
        → batch_people.py, import_data() → import_initial_load() or import_incremental()
        [Cascading resolution runs automatically inside batch_people.py
         between record import and similarity computation]

Step 6: Create Person-Department links
        → synthetic_importer.py, _import_person_dept_assignments(), line 374

Step 7: Create cross-entity links (Person→Organization via WORKS_FOR_ORG)
        → synthetic_importer.py, _create_cross_entity_links(), line 416
```

### 4.4 Organization Resolution (batch_orgs.py)

Organization resolution uses address-based similarity matching. Two organizations are candidates for merging if they share a physical address AND their names are similar enough.

**Similarity logic:**

```
IF both organizations share the same address:
    threshold = 0.3 (low — address confirms relatedness)
    similarity = Sørensen-Dice(normalizedName_A, normalizedName_B)
    IF similarity > 0.3 → create SIMILARITY edge

IF no address match:
    threshold = 0.70 (high — name alone must be very similar)
    similarity = Sørensen-Dice(normalizedName_A, normalizedName_B)
    IF similarity > 0.70 → create SIMILARITY edge
```

After similarity edges are created, the clustering algorithm (Louvain or WCC) groups connected organizations into OrganizationGroups.

**Name normalization** includes suffix standardization: INCORPORATED → INC, CORPORATION → CORP, COMPANY → CO, etc. This is done before similarity computation.

**Concrete example:**

```
Organization A: "PREMIER CONSTRUCTION INC" at "1200 N STATE ST"
Organization B: "PREMIER CONSTRUCTION INCORPORATED" at "1200 N STATE ST"
→ Same address, Sørensen-Dice("PREMIER CONSTRUCTION INC", "PREMIER CONSTRUCTION INC") = 1.0
  (after suffix normalization)
→ 1.0 > 0.3 ✓ → SIMILARITY edge created → clustered into same OrganizationGroup

Organization C: "PREMIER CONSTRUCTION LLC" at "1200 N STATE ST"
→ Same address, Sørensen-Dice("PREMIER CONSTRUCTION INC", "PREMIER CONSTRUCTION LLC") ≈ 0.85
→ 0.85 > 0.3 ✓ → SIMILARITY edge created
→ BUT this is a different true entity (false positive candidate)
→ Whether it gets merged depends on clustering algorithm behavior
```

### 4.5 Person Resolution (batch_people.py)

Person resolution uses employer-aware dual-signal matching. The similarity logic has three cases:

```
FOR each pair of PersonRecords (A, B) where names are similar enough per full-text search:
    
    emp_A = COALESCE(A.resolvedEmployerGroup, A.employerId)
    emp_B = COALESCE(B.resolvedEmployerGroup, B.employerId)
    similarity = Sørensen-Dice(A.fullName, B.fullName)
    
    CASE 1: emp_A = emp_B (confirmed same employer)
        → threshold = 0.60 (low — employer confirms relatedness)
        → IF similarity > 0.60 → create IS_SIMILAR_TO edge
    
    CASE 2: emp_A IS NULL OR emp_B IS NULL (unknown employer)
        → threshold = 0.90 (high — name alone must be very similar)
        → IF similarity > 0.90 → create IS_SIMILAR_TO edge
    
    CASE 3: emp_A ≠ emp_B (different employers)
        → threshold = 999.0 (impossible — different employers block matching)
        → No edge created (employer disambiguates)
```

This three-way logic is the core of the person resolution system. Case 1 is what makes cascading resolution powerful: once organization resolution discovers that two org records belong to the same business, person records that reference those org records become "same employer" candidates, unlocking the 0.60 threshold.

**Candidate generation** uses Neo4j's full-text search index with fuzzy matching (tolerance `~0.65`) to avoid comparing all O(n²) pairs:

```cypher
WITH p, name, [x IN split(name, ' ') WHERE trim(x) <> '' | trim(x) + '~0.65'] as words
CALL db.index.fulltext.queryNodes('person_record_fullName', apoc.text.join(words, ' AND '))
```

This generates fuzzy search terms for each word in the name (e.g., "Michael~0.65 AND Johnson~0.65") and uses the full-text index to find candidates, reducing the comparison space from millions to thousands.

### 4.6 Cascading Resolution

Cascading resolution is the mechanism that connects organization resolution to person resolution. It runs inside `batch_people.py` between record import and similarity computation.

**What it does:** For each PersonRecord, it looks up the employer's OrganizationGroup (the resolved entity) and stores the group ID on the PersonRecord:

```cypher
MATCH (pr:PersonRecord)
WHERE pr.employerId IS NOT NULL
MATCH (o:Organization) WHERE o.id = pr.employerId OR o.trueEntityId = pr.employerId
OPTIONAL MATCH (o)-[:BELONGS_TO_ORG_GROUP]->(og:OrganizationGroup)
SET pr.resolvedEmployerGroup = COALESCE(og.clusterId, o.id)
```

**Before cascading:**
```
PersonRecord A → employerId = "ORG_REC_042_L"
PersonRecord B → employerId = "ORG_REC_042_C"
→ Different strings → CASE 3 (different employers) → blocked
```

**After cascading:**
```
ORG_REC_042_L → Organization → OrganizationGroup "org_group_42"
ORG_REC_042_C → Organization → OrganizationGroup "org_group_42"

PersonRecord A → resolvedEmployerGroup = "org_group_42"
PersonRecord B → resolvedEmployerGroup = "org_group_42"
→ Same string → CASE 1 (same employer) → threshold = 0.60
```

This is why organizations must be resolved before persons, and why the signal is called "cascading" — resolution quality flows from one entity type to another through the graph structure.

### 4.7 Contract Co-occurrence

The contract co-occurrence signal creates additional similarity edges between organizations that appear as vendors on the same government contract:

```cypher
MATCH (o1:Organization)<-[:HAS_VENDOR]-(cr1:ContractRecord)
      -[:INCLUDED_IN_CONTRACT]->(c:Contract)
MATCH (o2:Organization)<-[:HAS_VENDOR]-(cr2:ContractRecord)
      -[:INCLUDED_IN_CONTRACT]->(c)
WHERE id(o1) < id(o2)
WITH o1, o2, count(DISTINCT c) as shared_contracts,
     apoc.text.sorensenDiceSimilarity(o1.normalizedName, o2.normalizedName) as name_sim
WHERE name_sim > 0.3
MERGE (o1)-[s:SIMILARITY]->(o2)
SET s.score = name_sim, s.contract_confirmed = true
```

The 0.3 name similarity floor prevents spurious matches between completely unrelated organizations that happen to share a contract. After these edges are added, organizations are re-clustered, incorporating the new topological evidence.

### 4.8 Incremental Updates

On days after day 0, the importer runs in incremental mode. The process for persons (batch_people.py, `import_incremental()`) is:

1. **Import new records** — load only records with `batch_day = current_day`, tagged with a `NewRecord` label
2. **Cascading resolution** — resolve employer groups for all PersonRecords (including new ones)
3. **Find affected records** — identify existing records that might need re-clustering because a new record is similar to them (uses the same full-text fuzzy search + employer-aware thresholds)
4. **Expand affected set** — any existing records in the same cluster as an affected record are also marked as affected (to re-evaluate the entire cluster)
5. **Disconnect affected** — remove `RECORD_RESOLVED_TO` edges from affected records and delete orphaned Person nodes
6. **Create similarity edges** — for the affected subgraph only
7. **Run clustering** — on the affected subgraph only
8. **Create new Person entities** — from the re-clustered records
9. **Cleanup** — remove temporary labels

**A single new record can affect records from multiple clusters.** In step 3, the full-text fuzzy search finds *all* existing records across the entire graph that exceed the employer-aware similarity threshold — regardless of which cluster they belong to. If a single new record is similar to records in several different clusters, all of those clusters are pulled into the affected subgraph. Step 4 then expands further by including every member of each touched cluster. All affected records are disconnected from their original Person entities (step 5) and re-clustered together as a single pool (steps 6–8).

This is an important design property: a single new record can serve as a bridge that causes previously separate clusters to merge. Consider this example:

```
Before day 7:
  Cluster A: ["Michael Johnson" (PR_100)]
  Cluster B: ["Michael J. Johnson" (PR_200)]
  Both at employer X, but each was a singleton — no similarity edge between them
  because "Michael Johnson" vs "Michael J. Johnson" = 0.73 (below 0.90)
  and neither had a resolvedEmployerGroup match at the time of initial clustering.

Day 7: New record arrives:
  "Michael A. Johnson" (PR_300), employer X

Step 3 — Find affected:
  PR_300 is similar to PR_100 (same employer, sim=0.81 > 0.60) → PR_100 tagged
  PR_300 is similar to PR_200 (same employer, sim=0.78 > 0.60) → PR_200 tagged
  → Two different clusters touched by a single new record

Step 4 — Expand:
  Cluster A members (just PR_100) and Cluster B members (just PR_200) are included
  PR_300 is also marked

Step 5 — Disconnect:
  PR_100 detached from Person A, PR_200 detached from Person B
  Person A and Person B deleted (orphaned)

Steps 6-8 — Re-cluster:
  Affected subgraph: {PR_100, PR_200, PR_300}
  Similarity edges: PR_100↔PR_300 (0.81), PR_200↔PR_300 (0.78), PR_100↔PR_200 (0.73)
  All three exceed 0.60 (same employer) → single cluster
  → New Person entity C: [PR_100, PR_200, PR_300]
```

The arrival of PR_300 bridged two previously separate singletons into a single 3-record cluster. Without the incremental affected-record mechanism, this merge would only happen during a full rebuild.

This incremental approach avoids re-processing the entire graph on every day. Only records that are directly or transitively affected by new arrivals are re-evaluated.

### 4.9 Clustering Algorithms

Two algorithms are available, both from the Neo4j Graph Data Science (GDS) library:

**Louvain** (modularity-optimizing community detection):
```cypher
CALL gds.louvain.stream('peopleGraph', { relationshipWeightProperty: 'score' })
YIELD nodeId, communityId
```
Uses edge weights (similarity scores) to find optimal community structure. Better at respecting cluster boundaries, but slower.

**WCC** (Weakly Connected Components):
```cypher
CALL gds.wcc.stream('peopleGraph')
YIELD nodeId, componentId
```
Merges all transitively connected nodes into a single cluster. Faster, but prone to over-merging when similarity edges form long transitive chains (A is similar to B, B is similar to C, so A, B, and C are all merged — even if A and C are not similar).

The choice between these algorithms is one of the key decisions the decision engines make.

### 4.10 Code Reference

| Class / Function | File | Line | Role |
|---|---|---|---|
| `synthetic_importer_factory()` | `synthetic_importer.py` | 51 | Factory that creates the SyntheticImporter class |
| `import_extended_data()` | `synthetic_importer.py` | 543 | Extended mode orchestration |
| `import_integrated_data()` | `synthetic_importer.py` | 448 | Basic mode orchestration |
| `chi_batch_people_importer_factory_profiled()` | `batch_people.py` | 23 | Factory for person importer |
| `resolve_employer_groups()` | `batch_people.py` | 606 | Cascading resolution |
| `_create_all_similarity()` | `batch_people.py` | 645 | Full similarity creation (employer-aware) |
| `_create_affected_similarity()` | `batch_people.py` | 485 | Incremental similarity for affected subgraph |
| `_find_affected_records()` | `batch_people.py` | 401 | Affected record detection |
| `chi_batch_orgs_importer_factory_profiled()` | `batch_orgs.py` | 32 | Factory for org importer |
| `create_contract_cooccurrence_similarity()` | `batch_orgs.py` | ~600 | Contract co-occurrence signal |

---

## 5. Component 4: Decision Engines

**Modules:** `adaptive_decision_engine.py` (1,417 lines), `update_decision_engine.py`, `gim_decision_adapter.py`, `graph_impact_analyzer.py`
**Purpose:** Decide each day whether to process, which algorithm to use, and whether a full rebuild is needed.
**When it runs:** Once per simulated day, before import.

### 5.1 Interface

All three engines share a common interface. Each day, the experiment runner asks the engine for a decision:

**Input:** Current graph state (record counts, quality metrics, graph dimensions)
**Output:** A decision containing:
- `action`: skip, incremental, or full_rebuild
- `algorithm`: "louvain" or "wcc"
- `reason`: human-readable explanation
- `confidence`: 0.0 to 1.0

### 5.2 Rule-Based Engine (`update_decision_engine.py`)

The simplest engine. Uses static threshold rules:

```
IF record_delta < 100 → SKIP (trivial change)
IF staleness > 72 hours → FULL_REBUILD (time-based refresh)
IF precision > 80% → use WCC (assumes "clean data")
ELSE → use Louvain (conservative default)
```

The precision → WCC heuristic is the engine's fatal flaw. In this dataset, precision is always >80% because the conservative 0.90 threshold produces few false positives — not because the data is "clean." Switching to WCC causes over-merging, degrading recall without justification. The staleness trigger causes 26 unnecessary full rebuilds over 30 days.

### 5.3 GIM Engine (`gim_decision_adapter.py` + `graph_impact_analyzer.py`)

Uses graph structure analysis for evidence-based decisions, but with hardcoded preferences:

```
IF F1 < 15% → FULL_REBUILD (catastrophic quality degradation)
DEFAULT → INCREMENTAL with Louvain (Pareto-optimal for quality)
```

GIM avoids the rule-based engine's mistakes by never switching to WCC and only triggering rebuilds on catastrophic quality drops. But it cannot adapt to changing conditions or discover that WCC might be appropriate for different data distributions.

### 5.4 Adaptive Engine (`adaptive_decision_engine.py`)

The most sophisticated engine. Learns from both outcomes and graph structure through three progressive levels:

**Level 1 — Exploration (Days 0–4):** Alternates algorithms (two Louvain, one WCC) to gather baseline data. Stores `(graph_dimensions, algorithm, f1)` triples for each day. Confidence is fixed at 50%.

**Level 2 — Outcome-Based (Days 5–14):** Selects the algorithm with better historical performance using: `score = mean(recent_F1) − 0.3 × stdev(recent_F1)`. A 10% exploration rate ensures continued data collection. Confidence scales with the performance gap, capped at 85%.

**Level 3 — Context-Aware (Days 15+):** Predicts F1 for each algorithm based on graph dimensions using Pearson correlations. Blends empirical averages with dimensional predictions. A 5% exploration rate enables self-correction.

**Graph dimensions tracked (7 features):**

| Dimension | Source | Predictive role |
|---|---|---|
| `modularity` | 1 − 2 × cross_cluster_ratio | High → limited room for improvement |
| `singleton_ratio` | Single-record clusters / total | High → WCC fails (strongest predictor, ρ = −0.997) |
| `edge_weight_std` | Std dev of similarity scores | High variance → Louvain exploits weight differences |
| `cross_cluster_edge_ratio` | Cross-cluster edges / total | More boundary edges → more optimization opportunity |
| `giant_component_ratio` | Largest cluster / total nodes | Large → over-merging risk |
| `edge_density` | Actual edges / possible edges | Sparse → WCC safe; dense → Louvain needed |
| `modularity_delta` | Change from previous day | Negative → structure degrading |

These dimensions are captured by the `DimensionTracker` via Cypher queries against the live graph each day.

**Rebuild detection** uses a multi-factor severity scoring system. Six conditions are checked, each adding 1 to a severity score. A score ≥ 3 triggers a full rebuild. Historical rebuild outcomes are tracked to avoid repeating ineffective rebuilds.

### 5.5 How the Adaptive Engine Interacts with the Experiment Runner

The experiment runner's daily cycle for the adaptive engine (`experiment_runner_integrated.py`, lines 704–773):

```
1. runner calls engine.decide()
2. engine increments day_count, captures graph dimensions from Neo4j
3. engine determines level based on day_count
4. engine selects algorithm and action based on level-specific logic
5. engine returns AdaptiveDecisionResult(action, algorithm, reason, confidence, ...)
6. runner converts skip → incremental (always processes in experiments)
7. runner creates importer with use_louvain=(algorithm == "louvain")
8. runner runs import + resolution
9. runner evaluates quality against ground truth
10. runner calls engine.record_outcome({'precision': ..., 'recall': ..., 'f1': ...})
11. engine stores the outcome alongside the day's graph dimensions
12. next day: repeat from step 1
```

### 5.6 Code Reference

| Class / Function | File | Line | Role |
|---|---|---|---|
| `AdaptiveDecisionEngine` | `adaptive_decision_engine.py` | ~200 | Main adaptive engine class |
| `DimensionTracker` | `adaptive_decision_engine.py` | ~150 | Captures graph dimensions from Neo4j |
| `GraphDimensions` | `adaptive_decision_engine.py` | 76 | Dataclass for captured dimensions |
| `decide()` | `adaptive_decision_engine.py` | ~400 | Main decision method |
| `_exploration_decision()` | `adaptive_decision_engine.py` | ~500 | Level 1 logic |
| `_outcome_based_decision()` | `adaptive_decision_engine.py` | ~550 | Level 2 logic |
| `_context_aware_decision()` | `adaptive_decision_engine.py` | ~650 | Level 3 logic |
| `_update_correlations()` | `adaptive_decision_engine.py` | ~750 | Pearson correlation computation |
| `_predict_f1()` | `adaptive_decision_engine.py` | ~800 | Blended F1 prediction |
| `record_outcome()` | `adaptive_decision_engine.py` | ~900 | Stores performance feedback |
| `UpdateDecisionEngine` | `update_decision_engine.py` | ~100 | Rule-based engine |
| `GIMDecisionAdapter` | `gim_decision_adapter.py` | ~50 | GIM engine wrapper |

---

## 6. Component 5: Evaluation

**Module:** `evaluation_metrics.py` (718 lines)
**Purpose:** Compare predicted clusters against ground truth to compute precision, recall, F1, ARI, and NMI.
**When it runs:** After every day's import, for both persons and organizations.

### 6.1 What It Measures

Entity resolution evaluation is fundamentally about pairs. The evaluator computes:

**Pairwise metrics:**
- **True Positive (TP):** Two records that belong to the same true entity AND were placed in the same predicted cluster
- **False Positive (FP):** Two records that belong to different true entities BUT were placed in the same predicted cluster (over-merging)
- **False Negative (FN):** Two records that belong to the same true entity BUT were placed in different predicted clusters (under-merging)

From these: Precision = TP / (TP + FP), Recall = TP / (TP + FN), F1 = harmonic mean.

**Cluster-level metrics:**
- **Adjusted Rand Index (ARI):** Measures agreement between predicted and true clusterings, adjusted for chance. Range [−1, 1], where 1 = perfect agreement, 0 = random.
- **Normalized Mutual Information (NMI):** Information-theoretic measure of shared information between predicted and true clusterings. Range [0, 1].

### 6.2 How It Works

The evaluator loads ground truth from a JSON file:

```json
{
  "PERSON_ENTITY_1001": ["PR_1001_O", "PR_1001_E"],
  "PERSON_ENTITY_1002": ["PR_1002_O"],
  ...
}
```

It then queries Neo4j for the predicted clusters:

```cypher
MATCH (pr:PersonRecord)-[:RECORD_RESOLVED_TO]->(p:Person)
RETURN p.clusterId as cluster_id, collect(pr.id) as record_ids
```

For each ground truth cluster, it generates all pairs and checks whether each pair appears in the same predicted cluster.

### 6.3 Concrete Example

**Ground truth:**
```
Entity A: [R1, R2, R3]  → 3 pairs: (R1,R2), (R1,R3), (R2,R3)
Entity B: [R4, R5]      → 1 pair: (R4,R5)
Entity C: [R6]           → 0 pairs (singleton)
```

**Predicted clusters:**
```
Cluster X: [R1, R2, R4]  → 3 pairs: (R1,R2), (R1,R4), (R2,R4)
Cluster Y: [R3, R5]      → 1 pair: (R3,R5)
Cluster Z: [R6]           → 0 pairs
```

**Evaluation:**
```
(R1,R2): same truth (A), same predicted (X) → TP ✓
(R1,R3): same truth (A), different predicted → FN ✗
(R2,R3): same truth (A), different predicted → FN ✗
(R4,R5): same truth (B), different predicted → FN ✗
(R1,R4): different truth, same predicted (X) → FP ✗
(R2,R4): different truth, same predicted (X) → FP ✗
(R3,R5): different truth, same predicted (Y) → FP ✗

TP = 1, FP = 3, FN = 3
Precision = 1/4 = 0.25
Recall = 1/4 = 0.25
F1 = 0.25
```

This example shows how a single misplaced record (R4 in Cluster X instead of with R5) cascades into multiple errors: one FN for (R4,R5) and two FPs for (R1,R4) and (R2,R4).

### 6.4 Code Reference

| Class / Function | File | Line | Role |
|---|---|---|---|
| `EntityResolutionEvaluator` | `evaluation_metrics.py` | ~90 | Main evaluator class |
| `evaluate_clusters()` | `evaluation_metrics.py` | ~120 | Computes pairwise P/R/F1 |
| `_compute_pairwise_metrics()` | `evaluation_metrics.py` | ~200 | Pair generation and counting |
| `compute_ari()` | `evaluation_metrics.py` | ~350 | Adjusted Rand Index via contingency table |
| `ClusteringMetrics` | `evaluation_metrics.py` | 34 | Result dataclass |
| `FullTextSearchEvaluator` | `evaluation_metrics.py` | ~450 | Compares full-text search vs brute-force |

---

## 7. Component 6: Experiment Runner (Orchestrator)

**Module:** `experiment_runner_integrated.py` (1,301 lines)
**Purpose:** Orchestrate the complete experimental workflow: load data, run the daily simulation loop, evaluate quality, and produce reports.
**When it runs:** Once per experiment (invoked from the command line).

### 7.1 What It Does

The experiment runner is the entry point and top-level coordinator. It:

1. Parses command-line arguments into an `IntegratedExperimentConfig`
2. Connects to Neo4j and initializes the chosen decision engine
3. Loads ground truth for evaluation
4. Runs the daily simulation loop (N days, typically 30)
5. After each day: evaluates quality, feeds back to the decision engine
6. After all days: computes final metrics, saves the report

### 7.2 The Daily Simulation Loop

For each simulated day (0 through N−1):

```
┌─────────────────────────────────────────────────┐
│                    Day N                         │
├─────────────────────────────────────────────────┤
│ 1. Get decision from engine                      │
│    → algorithm, action, reason, confidence       │
│                                                  │
│ 2. Create importer with chosen algorithm         │
│    (Louvain or WCC)                              │
│                                                  │
│ 3. Import records for this day                   │
│    (extended or basic mode depending on config)  │
│    → orgs → contracts → persons → cross-links    │
│                                                  │
│ 4. Evaluate person resolution vs ground truth    │
│    → precision, recall, F1                       │
│                                                  │
│ 5. Evaluate org resolution vs ground truth       │
│    → precision, recall, F1                       │
│                                                  │
│ 6. Feed quality back to decision engine          │
│    engine.record_outcome({f1, precision, recall})│
│                                                  │
│ 7. Store daily result in report                  │
└─────────────────────────────────────────────────┘
```

### 7.3 Configuration

The experiment runner accepts ~25 configuration parameters. The most important ones:

| Parameter | Default | Effect |
|---|---|---|
| `--decision-engine` | `rule` | Which decision engine: `rule`, `gim`, or `adaptive` |
| `--num-days` | 30 | Number of simulated days |
| `--person-threshold` | 0.90 | Sørensen-Dice threshold for person similarity edges |
| `--clustering` | `louvain` | Fixed algorithm (if not using adaptive engine) |
| `--no-cascading` | OFF | Disables cascading resolution |
| `--no-contract-signal` | OFF | Disables contract co-occurrence |
| `--seed` | None | Random seed for reproducibility |
| `--clear` | OFF | Wipes the database before starting |

### 7.4 Output

The runner produces a JSON report containing:

```json
{
  "config": { ... },
  "summary": {
    "total_duration_sec": 342.5,
    "days_processed": 30,
    "days_skipped": 0
  },
  "person_quality": {
    "precision": 0.8767,
    "recall": 0.6647,
    "f1": 0.7561
  },
  "org_quality": {
    "precision": 0.9069,
    "recall": 0.8219,
    "f1": 0.8623
  },
  "daily_results": [
    { "day": 0, "person_f1": 0.72, "org_f1": 0.86, "algorithm": "louvain", ... },
    { "day": 1, "person_f1": 0.74, "org_f1": 0.86, "algorithm": "louvain", ... },
    ...
  ]
}
```

For adaptive engine runs, an additional analysis export file is produced containing the learned correlations, dimension history, and algorithm performance history.

### 7.5 Code Reference

| Class / Function | File | Line | Role |
|---|---|---|---|
| `IntegratedExperimentConfig` | `experiment_runner_integrated.py` | 195 | Configuration dataclass |
| `IntegratedExperimentRunner` | `experiment_runner_integrated.py` | 333 | Main runner class |
| `setup()` | `experiment_runner_integrated.py` | 353 | Initializes Neo4j, decision engine, evaluators |
| `run()` | `experiment_runner_integrated.py` | 1040 | Main simulation loop |
| `_process_day()` | `experiment_runner_integrated.py` | ~550 | Single day processing |
| `_get_adaptive_decision()` | `experiment_runner_integrated.py` | 704 | Calls adaptive engine |
| `_get_rule_based_decision()` | `experiment_runner_integrated.py` | 879 | Calls rule-based engine |
| `_compute_final_metrics()` | `experiment_runner_integrated.py` | 1092 | Post-experiment aggregation |
| `save_report()` | `experiment_runner_integrated.py` | 1119 | JSON report output |

---

## 8. Component Interactions

### 8.1 Data Flow Diagram

```
graph_diagnostics.json
        │
        ▼
integrated_synthetic_generator.py
        │
        ├── synthetic_person_records.csv
        ├── synthetic_org_records.csv
        ├── synthetic_contracts.csv
        ├── synthetic_contract_records.csv
        ├── synthetic_departments.csv
        ├── person_department_assignments.csv
        ├── person_ground_truth.json
        └── org_ground_truth.json
                │                              │
                ▼                              ▼
    synthetic_importer.py              evaluation_metrics.py
    ┌─── batch_orgs.py                 (loads ground truth)
    └─── batch_people.py                       │
                │                              │
                ▼                              │
          ┌──────────┐                         │
          │  Neo4j   │◄──── Cypher queries ────┘
          │   + GDS  │
          └──────────┘
                ▲
                │ (graph dimensions)
                │
    adaptive_decision_engine.py
        │
        ▼
    decision: {algorithm, action, confidence}
```

### 8.2 Feedback Loop

The adaptive engine creates a feedback loop that makes the system self-improving:

```
Day N:
  engine.decide() → algorithm = "louvain"
  importer runs with Louvain
  evaluator measures F1 = 0.76
  engine.record_outcome(f1=0.76)
  engine stores: (dimensions_day_N, "louvain", 0.76)

Day N+1:
  engine captures new dimensions from Neo4j
  engine uses stored (dimensions, algorithm, f1) triples to predict
  engine.decide() → algorithm based on prediction

After 15+ days:
  engine has enough data to compute correlations
  discovers: singleton_ratio × WCC → ρ = -0.997
  conclusion: WCC fails when singletons are high
  → settles on Louvain with high confidence
```

### 8.3 Cross-Entity Signal Propagation

The most architecturally significant interaction is how organization resolution quality propagates to person resolution:

```
1. batch_orgs resolves: ORG_REC_042_L + ORG_REC_042_C → OrganizationGroup "og_42"

2. batch_people runs cascading resolution:
   PersonRecord A (employerId = ORG_REC_042_L) → resolvedEmployerGroup = "og_42"
   PersonRecord B (employerId = ORG_REC_042_C) → resolvedEmployerGroup = "og_42"

3. batch_people creates similarity edges:
   A and B now qualify for Case 1 (same employer, threshold 0.60)
   Sørensen-Dice("Michael James Johnson", "Michael J Johnson") ≈ 0.73
   0.73 > 0.60 → edge created

4. Clustering merges A and B → same Person entity
```

Without step 2, A and B would be in Case 3 (different employers, blocked). This is the cascading resolution signal in action.

---

## 9. Infrastructure Layer

### 9.1 Profiling (`base.py`, `pipeline_profiler.py`, `system_profiler.py`, `neo4j_profiler.py`, `entity_tracking.py`)

The profiling infrastructure tracks CPU time, memory usage, I/O, and Neo4j heap utilization during import. The `ProfiledImporterMixin` is mixed into both batch importers, adding `_track_step_start()` and `_track_step_end()` methods that time each import step.

### 9.2 Metrics Persistence (`metrics_store.py`)

The `MetricsStore` class provides a file-based persistence layer for experiment metrics. It stores daily results as JSON files in a configurable directory, enabling cross-experiment comparison.

### 9.3 Neo4j + GDS

The system requires:
- **Neo4j** (tested with 5.x): Graph database for storing and querying the Knowledge Graph
- **Neo4j Graph Data Science (GDS)** plugin: Provides the Louvain and WCC clustering algorithms via `gds.louvain.stream()` and `gds.wcc.stream()`
- **APOC** plugin: Provides `apoc.text.sorensenDiceSimilarity()` for string similarity computation

---

## 10. End-to-End Example

Here is a complete trace of what happens when you run a 2-day experiment with the adaptive engine:

```bash
python -m mlops_evaluation.experiment_runner_integrated \
    --person-data data/synthetic/synthetic_person_records.csv \
    --org-data data/synthetic/synthetic_org_records.csv \
    --person-ground-truth data/synthetic/person_ground_truth.json \
    --org-ground-truth data/synthetic/org_ground_truth.json \
    --department-data data/synthetic/synthetic_departments.csv \
    --contract-data data/synthetic/synthetic_contracts.csv \
    --contract-records-data data/synthetic/synthetic_contract_records.csv \
    --person-dept-data data/synthetic/person_department_assignments.csv \
    --output-dir results/example \
    --password password --database synthetic \
    --num-days 2 --clear \
    --decision-engine adaptive \
    --seed 42 \
    --experiment-name "example_2day"
```

**What happens:**

```
1. Setup:
   - Connect to Neo4j, clear database
   - Initialize AdaptiveDecisionEngine(driver, database, seed=42)
   - Load person_ground_truth.json and org_ground_truth.json

2. Day 0:
   - Adaptive engine: day_count=1, Level 1 (Exploration)
     → algorithm = "louvain" (first exploration day)
   - Import ~70% of all records (bulk load):
     - 20 departments
     - ~1,088 org records → address similarity → Louvain → ~700 OrganizationGroups
     - ~500 contracts, ~700 contract records → vendor links
     - Contract co-occurrence → re-cluster orgs
     - ~4,720 person records → cascading resolution → employer-aware similarity → Louvain → ~5,100 Person entities
     - Cross-entity links: ~4,500 WORKS_FOR_ORG edges
   - Evaluate: Person F1 ≈ 0.72, Org F1 = 0.86
   - Feed back: engine.record_outcome(f1=0.72)

3. Day 1:
   - Adaptive engine: day_count=2, Level 1 (Exploration)
     → algorithm = "louvain" (second exploration day)
   - Import ~2.3% more records (incremental):
     - ~35 new org records → find affected → re-cluster affected
     - ~155 new person records → cascading → find affected → re-cluster
   - Evaluate: Person F1 ≈ 0.74, Org F1 = 0.86
   - Feed back: engine.record_outcome(f1=0.74)

4. Final:
   - Save report JSON with daily results, quality metrics, decision log
   - Save adaptive analysis export (dimension history, algorithm performance)
```

The experiment completes in ~30–60 seconds for 2 days. A full 30-day run takes ~5–10 minutes.