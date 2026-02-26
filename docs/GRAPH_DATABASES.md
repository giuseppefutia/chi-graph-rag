# Multi-Database Graph Import System: Comparison & Benchmarks

A comprehensive comparison of graph database backends for the Chicago Business Data import system, covering Neo4j, Memgraph, FalkorDB, and TuringDB.

---

## Table of Contents

1. [System Overview](#system-overview)
2. [Database Setup](#database-setup)
3. [Feature Comparison Matrix](#feature-comparison-matrix)
4. [Import Pipeline Scripts](#import-pipeline-scripts)
5. [Performance Benchmarks](#performance-benchmarks)
6. [Entity Resolution Pipeline](#entity-resolution-pipeline)
7. [Backend-Specific Quirks & Workarounds](#backend-specific-quirks--workarounds)
8. [Recommendations](#recommendations)

---

## System Overview

This system imports Chicago business data (owners, employees, contracts, licenses) into graph databases and performs entity resolution to cluster PersonRecord nodes into Person entities and Organization nodes into OrganizationGroup entities.

**Architecture:**
```
CSV Data Sources          Graph Databases         Entity Resolution
┌──────────────┐         ┌──────────────┐        ┌──────────────────┐
│ owners.csv   │───┬────▶│ Neo4j        │───────▶│ PersonRecord     │
│ employees.csv│   │     │ Memgraph     │        │    ↓             │
│ contracts.csv│   │     │ FalkorDB     │        │ IS_SIMILAR_TO    │
│ licenses.csv │   │     │ TuringDB     │        │    ↓             │
└──────────────┘   │     └──────────────┘        │ WCC Clustering   │
                   │                             │    ↓             │
                   │                             │ Person / OrgGroup│
                   └────────────────────────────▶└──────────────────┘
```

**Dataset sizes:**

| CSV File | Records | Description |
|----------|---------|-------------|
| owners.csv | 326,111 | Business owner PersonRecords |
| employees.csv | 32,400 | Employee PersonRecords + Departments |
| contracts.csv | 182,990 | ContractRecords, Vendors, Departments |
| licenses.csv | 53,686 | LicenseRecords, Organizations, Addresses |

**Total records imported:** ~595,187 across 4 datasets, each processed in multiple passes.

---

## Database Setup

### Docker Compose Configuration

```yaml
services:
# =============================================================================
  # NEO4J - Community Edition (Graph Database)
  # =============================================================================
  neo4j:
    image: neo4j:latest
    container_name: neo_research
    volumes:
      - neo4j-logs:/logs
      - neo4j-config:/config
      - neo4j-data:/data
      - neo4j-plugins:/plugins
    environment:
      - NEO4J_AUTH=neo4j/neo4j2025!
      - NEO4J_apoc_export_file_enabled=true
      - NEO4J_apoc_import_file_enabled=true
      - NEO4J_apoc_import_file_use__neo4j__config=true
      - NEO4J_PLUGINS=["apoc", "graph-data-science"]
      - NEO4J_server_bolt_advertised__address=:7690
      - NEO4J_server_http_advertised__address=:7475
      - NEO4J_server_memory_heap_initial__size=1G
      - NEO4J_server_memory_heap_max__size=2G
      - NEO4J_dbms_memory_transaction_total_max=2G
    ports:
      - "7475:7474"   # HTTP (Browser UI)
      - "7690:7687"   # Bolt
    restart: unless-stopped
    
  # =============================================================================
  # MEMGRAPH - In-Memory Graph Database
  # =============================================================================
  memgraph:
    image: memgraph/memgraph-mage:latest
    container_name: memgraph-mage
    volumes:
      - memgraph-lib:/var/lib/memgraph
      - memgraph-log:/var/log/memgraph
    ports:
      - "7688:7687"   # Bolt (remapped to avoid Neo4j conflict)
      - "7444:7444"   # Monitoring
    command:
      - "--log-level=TRACE"
      - "--storage-properties-on-edges=true"
    restart: unless-stopped

  memgraph-lab:
    image: memgraph/lab:latest
    container_name: memgraph-lab
    ports:
      - "3001:3000"   # Web UI
    depends_on:
      - memgraph
    environment:
      - QUICK_CONNECT_MG_HOST=memgraph
      - QUICK_CONNECT_MG_PORT=7687
    restart: unless-stopped

  # =============================================================================
  # TURINGDB - Column-Oriented Graph Database
  # =============================================================================
  turingdb:
    image: turingdbai/turingdb:nightly
    platform: linux/amd64
    container_name: turingdb
    ports:
      - "6666:6666"
    volumes:
      - turingdb-data:/root/.turing
      - turingdb-history:/root/.turing_history
    command: ["turingdb", "-i", "0.0.0.0", "-p", "6666", "-turing-dir", "/root/.turing"]
    tty: true
    stdin_open: true
    restart: unless-stopped

  # =============================================================================
  # FALKORDB - Redis-based Graph Database
  # =============================================================================
  falkordb:
    image: falkordb/falkordb:latest
    container_name: falkordb
    ports:
      - "6379:6379"   # Redis
      - "7689:7687"   # Bolt (remapped to avoid conflicts)
      - "3002:3000"   # Web UI
    environment:
      - FALKORDB_ARGS=BOLT_PORT 7687
    volumes:
      - falkordb-data:/data
    restart: unless-stopped

volumes:
  neo4j-logs:
  neo4j-config:
  neo4j-data:
  neo4j-plugins:
  memgraph-lib:
  memgraph-log:
  turingdb-data:
  turingdb-history:
  falkordb-data:
```

### Starting the Databases

```bash
docker-compose up -d neo4j memgraph memgraph-lab turingdb falkordb
```

### Verification Script

```python
# test.py - Verify connectivity to all backends
from graph_db import Neo4jGraphDB, MemgraphDB, TuringDB, FalkorDB

def test_neo4j():
    with Neo4jGraphDB() as db:
        db.query("CREATE (n:Test {name: 'ping'}) RETURN n.name AS name")
        result = db.query("MATCH (n:Test) RETURN n.name AS name")
        print(f"Neo4j: {result}")
        db.query("MATCH (n:Test) DELETE n")

def test_memgraph():
    with MemgraphDB() as db:
        db.query("CREATE (n:Test {name: 'ping'}) RETURN n.name AS name")
        result = db.query("MATCH (n:Test) RETURN n.name AS name")
        print(f"Memgraph: {result}")
        db.query("MATCH (n:Test) DELETE n")

def test_turingdb():
    with TuringDB() as db:
        db.create_graph("test_graph")
        change = db.new_change()
        db.checkout(change=change)
        db.query("CREATE (:Test {name: 'ping'})")
        db.query("COMMIT")
        db.query("CHANGE SUBMIT")
        db.checkout()
        result = db.query("MATCH (n:Test) RETURN n.name AS name")
        print(f"TuringDB: {result.to_dict('records')}")

def test_falkordb():
    with FalkorDB() as db:
        db.query("CREATE (n:Test {name: 'ping'})")
        result = db.query("MATCH (n:Test) RETURN n.name AS name")
        print(f"FalkorDB: {result}")
        db.query("MATCH (n:Test) DELETE n")
```

**Results:**
```
Neo4j:    [{'name': 'ping'}]
Memgraph: [{'name': 'ping'}]
TuringDB: [{'name': 'ping'}]
FalkorDB: [['ping']]
```

---

## Feature Comparison Matrix

| Feature | Neo4j | Memgraph | FalkorDB | TuringDB |
|---------|:-----:|:--------:|:--------:|:--------:|
| **Query Language** | Cypher | openCypher | openCypher | Cypher-subset |
| **Protocol** | Bolt | Bolt | Redis + Bolt | REST API |
| **UNWIND Support** | ✅ | ✅ | ✅ (inline only) | ❌ |
| **MERGE Support** | ✅ | ✅ | ✅ | ❌ |
| **CASE Expressions** | ✅ | ✅ | ✅ | ❌ |
| **Parameterized Queries** | ✅ | ✅ | ❌ | ❌ |
| **Fulltext Index** | ✅ | ✅ | ✅ | ❌ |
| **APOC Functions** | ✅ | ❌ | ❌ | ❌ |
| **Graph Algorithms** | GDS Library | MAGE Library | Built-in `algo.*` | ❌ |
| **WCC Algorithm** | ✅ `gds.wcc` | ✅ `weakly_connected_components.get` | ✅ `algo.wcc` | ❌ |
| **Community Detection** | ✅ `gds.louvain` | ✅ `community_detection.get` | ✅ `algo.labelPropagation` | ❌ |
| **Text Similarity** | ✅ `apoc.text.sorensenDiceSimilarity` | ❌ | ✅ `text.jaroWinkler` (FLEX) | ❌ |
| **In-Memory Mode** | ❌ | ✅ `ANALYTICAL` | ✅ | ✅ |
| **Versioning** | ❌ | ❌ | ❌ | ✅ (change/commit) |

---

## Import Pipeline Scripts

### 1. Owners Import (326,111 records)

#### Script: `factory_multidb/owners.py`

```python
def chi_people_importer_factory(base_importer_cls, backend: str):
    adapter = get_adapter(backend)

    class ChicagoPeopleImporter(TimingProfilerMixin, base_importer_cls):
        def __init__(self):
            super().__init__()
            self.backend = backend
            self.adapter = adapter
            self._init_timing_profiler("ChicagoPeopleImporter")

        def _get_person_record_query(self) -> str:
            upsert = "MERGE" if self.adapter.supports_merge() else "CREATE"
            
            if self.adapter.supports_apoc():
                # Neo4j with APOC text processing
                return f"""
                UNWIND $batch as item
                {upsert} (n:PersonRecord {{id: item.RECORD_ID}})
                SET n.fullName = apoc.text.capitalizeAll(toLower(trim(
                    coalesce(item.`Owner First Name`, '') + ' ' +
                    coalesce(item.`Owner Last Name`, ''))))
                SET n.source = item.DATA_SOURCE
                """
            elif not self.adapter.supports_case():
                # TuringDB: no CASE, limited expressions
                return f"""
                UNWIND $batch as item
                {upsert} (n:PersonRecord {{id: item.RECORD_ID}})
                SET n.firstName = item.`Owner First Name`
                SET n.lastName = item.`Owner Last Name`
                SET n.source = item.DATA_SOURCE
                """
            else:
                # Memgraph / FalkorDB
                return f"""
                UNWIND $batch as item
                {upsert} (n:PersonRecord {{id: item.RECORD_ID}})
                SET n.fullName = CASE
                    WHEN trim(coalesce(item.`Owner First Name`, '') + ' ' +
                              coalesce(item.`Owner Last Name`, '')) = '' 
                    THEN NULL
                    ELSE toLower(trim(coalesce(item.`Owner First Name`, '') + ' ' +
                                      coalesce(item.`Owner Last Name`, '')))
                END
                SET n.source = item.DATA_SOURCE
                """

        def import_data(self, owners_file: str) -> None:
            record_count = self.get_csv_size(owners_file)
            
            if self.backend == "memgraph":
                with self._track_step("Switch to ANALYTICAL mode"):
                    with self._driver.session() as session:
                        session.run("STORAGE MODE IN_MEMORY_ANALYTICAL;")

            with self._track_step("Set constraints and indexes"):
                self.set_constraints()
            
            with self._track_step("Import PersonRecords", record_count=record_count):
                self.import_people_records(owners_file)
            
            if self.backend == "memgraph":
                with self._track_step("Switch to TRANSACTIONAL mode"):
                    with self._driver.session() as session:
                        session.run("STORAGE MODE IN_MEMORY_TRANSACTIONAL;")

            self._print_timing_summary()

    return ChicagoPeopleImporter
```

#### Execution Commands

```bash
python -m factory_multidb.owners --backend neo4j --file owners.csv --batch-size 5000
python -m factory_multidb.owners --backend memgraph --file owners.csv --batch-size 5000
python -m factory_multidb.owners --backend falkordb --file owners.csv --batch-size 5000
python -m factory_multidb.owners --backend turingdb --file owners.csv  # row-by-row
```

---

### 2. Employees Import (32,400 records)

#### Script: `factory_multidb/employees.py`

```python
def chi_employees_importer_factory(base_importer_cls, backend: str):
    adapter = get_adapter(backend)

    class ChicagoEmployeesImporter(TimingProfilerMixin, base_importer_cls):
        
        @staticmethod
        def get_rows(employees_file: str) -> Iterator[Dict[str, Any]]:
            employees = pd.read_csv(employees_file, low_memory=False)
            employees['DATA_SOURCE'] = "EMPLOYEES"
            
            # Parse "Last, First Middle" format
            def split_name(name):
                parts = name.split(',')
                last = parts[0].strip()
                rest = parts[1].strip().split(' ') if len(parts) > 1 else []
                first = rest[0] if len(rest) > 0 else None
                middle = rest[1] if len(rest) > 1 else None
                return pd.Series([first, middle, last])

            employees[['Owner First Name', 'Owner Middle Initial', 'Owner Last Name']] = \
                employees['Name'].apply(split_name)
            
            for _, row in employees.iterrows():
                yield row.to_dict()

    return ChicagoEmployeesImporter
```

---

### 3. Contracts Import (182,990 records)

#### Script: `factory_multidb/contracts.py`

Three-pass import: ContractRecords → Vendors & Orders → Departments & ContractTypes.

---

### 4. Licenses Import (53,686 records)

#### Script: `factory_multidb/licenses.py`

Six-pass import: LicenseRecords → LicenseTypes → Connect Licenses to Types → Organizations + Addresses → Connect Orgs to Licenses → Connect People to Orgs.

---

## Performance Benchmarks

All benchmarks run with `batch_size=5000` on the same machine. Neo4j 5 Community Edition with GDS + APOC plugins, Memgraph MAGE (latest), FalkorDB (latest). All entity resolution uses WCC (Weakly Connected Components) for fair comparison.

### 1. Owners Import (326,111 records)

| Step | Memgraph | FalkorDB | Neo4j |
|------|:--------:|:--------:|:-----:|
| Import PersonRecords | 33.02s (9,875/s) | **25.69s** (12,693/s) | 31.89s (10,225/s) |
| **Total** | 41.92s | **34.49s** | 40.51s |

**Winner: FalkorDB** — 28% faster than Memgraph on raw node creation. Neo4j close behind.

### 2. Employees Import (32,400 records)

| Step | Memgraph | FalkorDB | Neo4j |
|------|:--------:|:--------:|:-----:|
| Import PersonRecords + Departments | 6.68s (4,850/s) | **5.89s** (5,501/s) | 6.50s (4,986/s) |
| **Total** | 9.03s | **8.27s** | 8.79s |

**Winner: FalkorDB** — all three very close on this smaller dataset.

### 3. Contracts Import (182,990 records × 3 passes)

| Step | Memgraph | FalkorDB | Neo4j |
|------|:--------:|:--------:|:-----:|
| Import ContractRecords | 29.62s (6,178/s) | **17.19s** (10,644/s) | 27.05s (6,764/s) |
| Merge Vendors & Orders | **35.67s** (5,130/s) | 64.62s (2,832/s) | 51.27s (3,569/s) |
| Merge Depts & ContractTypes | 29.07s (6,294/s) | **18.26s** (10,022/s) | 27.10s (6,752/s) |
| **Total** | **101.00s** (5,435/s) | 106.53s (5,153/s) | 111.66s (4,916/s) |

**Winner: Memgraph** — the Vendors & Orders merge (heaviest step with multiple MERGEs + relationships) is where Memgraph dominates at nearly 2× FalkorDB's speed. FalkorDB fastest on simpler single-entity passes.

### 4. Licenses Import (53,686 records × 6 passes)

| Step | Memgraph | FalkorDB | Neo4j |
|------|:--------:|:--------:|:-----:|
| Import LicenseRecords | 12.98s (4,137/s) | **6.73s** (7,975/s) | 11.96s (4,488/s) |
| Import LicenseTypes | 12.84s (4,181/s) | **5.13s** (10,458/s) | 11.63s (4,617/s) |
| Connect Licenses to Types | 12.83s (4,184/s) | **5.85s** (9,178/s) | 11.77s (4,561/s) |
| Import Orgs + Addresses | 12.86s (4,174/s) | **8.08s** (6,642/s) | 12.38s (4,337/s) |
| Connect Orgs to Licenses | 12.85s (4,177/s) | **6.72s** (7,983/s) | 11.85s (4,529/s) |
| Connect People to Orgs | 12.82s (4,188/s) | **7.31s** (7,344/s) | 11.98s (4,483/s) |
| **Total** | 79.53s (4,050/s) | **42.23s** (7,627/s) | 73.88s (4,360/s) |

**Winner: FalkorDB** — nearly 2× faster than both competitors. Memgraph shows remarkably consistent ~12.8s per step regardless of query complexity.

### Import Summary

| Import Task | Records | Memgraph | FalkorDB | Neo4j |
|-------------|---------|:--------:|:--------:|:-----:|
| **Owners** | 326,111 | 33.02s (9,875/s) | **25.69s** (12,693/s) | 31.89s (10,225/s) |
| **Employees** | 32,400 | 6.68s (4,850/s) | **5.89s** (5,501/s) | 6.50s (4,986/s) |
| **Contracts** | 548,970 | **101.00s** (5,435/s) | 106.53s (5,153/s) | 111.66s (4,916/s) |
| **Licenses** | 322,116 | 79.53s (4,050/s) | **42.23s** (7,627/s) | 73.88s (4,360/s) |
| **Import Total** | 1,229,597 | 220.23s | **180.34s** | 223.93s |

**Overall import winner: FalkorDB** — fastest total import time at 180s vs Memgraph's 220s and Neo4j's 224s. FalkorDB excels at simple node/relationship creation but struggles with complex multi-MERGE queries (Vendors & Orders).

---

## Entity Resolution Pipeline

Entity resolution runs on existing graph data after all imports complete. It clusters PersonRecords into Person entities (and Organizations into OrganizationGroups) based on name similarity.

### Algorithm Standardization

All backends use **Weakly Connected Components (WCC)** for fair benchmarking. WCC is the correct choice for exact name matching because all similarity edges have score=1.0 — there are no weights to differentiate, so Louvain and WCC produce identical clusters on this data.

| Backend | WCC Implementation |
|---------|-------------------|
| Neo4j | `gds.wcc.stream()` via GDS library |
| Memgraph | `weakly_connected_components.get()` via MAGE |
| FalkorDB | `algo.wcc()` built-in |

### Similarity Edge Creation

All three backends use exact `fullName` match:

```cypher
MATCH (p1:PersonRecord), (p2:PersonRecord)
WHERE p1.fullName IS NOT NULL 
  AND p2.fullName IS NOT NULL
  AND id(p1) < id(p2)
  AND p1.fullName = p2.fullName
MERGE (p1)-[r:IS_SIMILAR_TO]-(p2)
SET r.score = 1.0
RETURN count(r) as created
```

### OOM-Safe Cluster Creation

Neo4j's GDS projects ALL nodes (including isolated ones), assigning every node a `componentId`. Creating 300K+ Person nodes in one transaction exceeded Neo4j's 716 MiB default transaction memory limit. The fix splits cluster creation into two phases:

**Phase 1 — Multi-record clusters only** (bounded, fits in memory):
```cypher
MATCH (pr:PersonRecord) WHERE pr.componentId IS NOT NULL
WITH pr.componentId as cid, collect(pr) as records
WHERE size(records) > 1
MERGE (p:Person {clusterId: cid})
SET p.recordCount = size(records)
...
```

**Phase 2 — Singletons in batches** (LIMIT 5000 loop):
```cypher
MATCH (pr:PersonRecord)
WHERE NOT (pr)-[:RECORD_RESOLVED_TO]->()
WITH pr LIMIT 5000
CREATE (p:Person {clusterId: 'singleton_' + toString(pr.id), recordCount: 1})
CREATE (pr)-[:RECORD_RESOLVED_TO]->(p)
RETURN count(p) as batch_count
```

This pattern works uniformly across all backends. GDS and FalkorDB's `algo.wcc` assign componentId to every node (singletons caught in Phase 2 via `NOT (pr)-[:RECORD_RESOLVED_TO]->()`), while Memgraph's `project(p)` only includes nodes with edges (unmatched nodes caught via the same check).

### Script: `factory_multidb/batch_people.py`

```python
def batch_people_factory(base_importer_cls, backend: str):
    adapter = get_adapter(backend)

    class BatchPeopleProcessor(TimingProfilerMixin, base_importer_cls):
        
        def create_similarity_edges(self) -> None:
            # All backends: exact fullName match (Cartesian product)
            ...

        def run_clustering(self) -> None:
            if self.backend == "neo4j":
                # gds.graph.project → gds.wcc.stream → gds.graph.drop
                ...
            elif self.backend == "memgraph":
                # project(p) → weakly_connected_components.get
                ...
            elif self.backend == "falkordb":
                # algo.wcc with nodeLabels/relationshipTypes
                ...

        def create_person_clusters(self) -> Tuple[int, int]:
            # Phase 1: Multi-record clusters (size > 1)
            # Phase 2: Batched singletons (LIMIT 5000 loop)
            ...

    return BatchPeopleProcessor
```

### batch_people Results (358,511 PersonRecords)

| Step | Memgraph | FalkorDB | Neo4j |
|------|:--------:|:--------:|:-----:|
| Cleanup | 0.63s | 2.09s | 1.88s |
| Create similarity edges | **0.67s** (533,685/s) | 2.54s (141,099/s) | 1.37s (262,386/s) |
| Run WCC clustering | **0.76s** | 2.08s | 1.65s |
| Create Person clusters | **2.08s** | 2.69s | 3.75s |
| **Total** | **4.21s** | 9.42s | 8.66s |

### batch_people Entity Metrics

| Metric | Memgraph | FalkorDB | Neo4j |
|--------|:--------:|:--------:|:-----:|
| Records in graph | 358,511 | 358,511 | 358,511 |
| Similarity edges | 176,532 | 177,343 | 177,403 |
| Multi-record clusters | 50,996 | 51,117 | 51,134 |
| Singletons | 226,093 | 225,661 | 225,615 |
| **Total entities** | **277,089** | **276,778** | **276,749** |

Edge counts and cluster totals are nearly identical. Small differences (~800 edges, ~300 entities) are from case sensitivity in name normalization: Neo4j uses `apoc.text.capitalizeAll(toLower(...))` while Memgraph/FalkorDB use `toLower(trim(...))`.

**Winner: Memgraph** — 2× faster overall, dominating every step. Similarity edge creation is 4× faster than FalkorDB and 2× faster than Neo4j.

### batch_orgs Results (50,585 Organizations)

| Step | Memgraph | FalkorDB | Neo4j |
|------|:--------:|:--------:|:-----:|
| Cleanup | 0.23s | 0.52s | 1.00s |
| Normalize names | **0.07s** (714,910/s) | 0.26s (195,735/s) | 0.67s (75,662/s) |
| Create similarity edges | **0.08s** (620,224/s) | 0.09s (546,811/s) | 0.12s (419,863/s) |
| Run WCC clustering | **0.07s** | 0.67s | 0.36s |
| Create OrgGroup clusters | 0.57s | **0.48s** | 0.61s |
| **Total** | **1.40s** | 2.07s | 2.79s |

### batch_orgs Entity Metrics

| Metric | Memgraph | FalkorDB | Neo4j |
|--------|:--------:|:--------:|:-----:|
| Records in graph | 50,585 | 50,585 | 50,585 |
| Similarity edges | 1,018 | 1,023 | 1,018 |
| Multi-record clusters | 889 | 892 | 889 |
| Singletons | 48,744 | 48,737 | 48,744 |

Neo4j and Memgraph produce identical results. FalkorDB has 5 extra edges and 3 extra clusters — likely from subtle name normalization differences.

**Winner: Memgraph** — 2× faster than Neo4j, with WCC clustering completing in 70ms.

### Entity Resolution Summary

| Task | Memgraph | FalkorDB | Neo4j |
|------|:--------:|:--------:|:-----:|
| **batch_people** (358K records) | **4.21s** | 9.42s | 8.66s |
| **batch_orgs** (50K records) | **1.40s** | 2.07s | 2.79s |
| **Clustering Total** | **5.61s** | 11.49s | 11.45s |

**Overall clustering winner: Memgraph** — 2× faster than both Neo4j and FalkorDB across all entity resolution tasks.

---

## Full Pipeline Summary

| Phase | Memgraph | FalkorDB | Neo4j |
|-------|:--------:|:--------:|:-----:|
| **Import (4 datasets)** | 220.23s | **180.34s** | 223.93s |
| **Entity Resolution (2 tasks)** | **5.61s** | 11.49s | 11.45s |
| **Grand Total** | 225.84s | **191.83s** | 235.38s |

FalkorDB wins on total pipeline time thanks to its import speed advantage, despite being 2× slower on clustering. Memgraph dominates entity resolution. Neo4j is consistent across both phases but doesn't lead either.

---

## Backend-Specific Quirks & Workarounds

### Neo4j

**1. GDS Graph Projection Includes All Nodes**
```
# gds.graph.project projects ALL nodes with the given label, including isolated ones
# This means GDS WCC assigns every node a componentId (even singletons)
# Solution: Split cluster creation into multi-record + batched singletons
```

**2. Transaction Memory Limit**
```
# Default: 716.8 MiB per transaction
# Creating 300K+ nodes in one transaction → OOM
# Solution: Batch singletons with LIMIT 5000 loop
```

**3. Deprecated `id()` Function**
```
# Neo4j 5.x deprecates id() in favor of elementId()
# Still works but emits warnings in logs
```

### Memgraph

**1. Constraints ≠ Indexes**
```python
# WRONG: Constraint alone doesn't create index
self.adapter.unique_constraint("PersonRecord", "id", "person_record_id")

# CORRECT: Must create both
queries = [
    self.adapter.unique_constraint("PersonRecord", "id", "person_record_id"),
    self.adapter.index("PersonRecord", "id"),  # Explicit index required!
]
```

**2. ANALYTICAL Mode for Bulk Imports**
```cypher
-- Switch to analytical mode (no ACID, but faster)
STORAGE MODE IN_MEMORY_ANALYTICAL;

-- ... bulk imports ...

-- Switch back to transactional mode
STORAGE MODE IN_MEMORY_TRANSACTIONAL;
```

**3. MAGE Procedure Syntax**
```cypher
-- CORRECT: Use project(p) with path variable
MATCH p = (a:PersonRecord)-[e:IS_SIMILAR_TO]-(b:PersonRecord)
WITH project(p) AS subgraph
CALL weakly_connected_components.get(subgraph)
YIELD node, component_id

-- IMPORTANT: project(p) only includes nodes WITH edges
-- Isolated nodes are excluded → must handle singletons separately
```

### FalkorDB

**1. No Parameterized UNWIND**
```python
# FalkorDB doesn't support $batch parameter
# Must inline data into query string

def _build_inline_query(self, query: str, batch: list) -> str:
    batch_literal = self._to_cypher_list(batch)
    return query.replace("$batch", batch_literal)
```

**2. FLEX Library Required for Text Functions**
```bash
# text.jaroWinkler requires FLEX extension
# Falls back to exact match if not installed
docker exec falkordb redis-cli GRAPH.CONFIG SET FLEX_ENABLED true
```

**3. algo.wcc Projects All Nodes**
```
# Similar to Neo4j GDS: assigns componentId to every node
# Single-member "clusters" are caught by the batched singleton Phase 2
```

### TuringDB

**1. No UNWIND Support**
```python
# TuringDB executes row-by-row
# The importer strips UNWIND and inlines values per row
```

**2. No CASE Expressions**
```python
# Compute fullName in Python instead of Cypher
```

**3. Type Strictness**
```
# Cannot mix Int64 and String for same property
Error: types 'Int64' and 'String' are incompatible
Solution: Ensure consistent types OR clean database before import
```

**4. Change/Commit Workflow**
```python
# All mutations require change/commit cycle
change = self.new_change()
self.checkout(change=change)
self._client.query("CREATE INDEX ON :PersonRecord(id)")
self._client.query("COMMIT")
self._client.query("CHANGE SUBMIT")
self.checkout()  # Back to main
```

**5. No Graph Algorithms**
```python
# Must use NetworkX fallback for clustering
import networkx as nx
from networkx.algorithms.community import louvain_communities
```

---

## Recommendations

### When to Use Each Database

| Use Case | Recommended | Reason |
|----------|-------------|--------|
| **Fastest total pipeline** | FalkorDB | Best import speed, adequate clustering |
| **Entity resolution / algorithms** | Memgraph | 2× faster clustering, MAGE library |
| **Complex multi-MERGE imports** | Memgraph | Strongest on relationship-heavy queries |
| **Simple bulk node creation** | FalkorDB | 12K+ rec/s on simple imports |
| **Production workloads** | Neo4j | Mature, enterprise features, GDS |
| **Data versioning** | TuringDB | Built-in change/commit |
| **Rapid prototyping** | Memgraph | Fast, in-memory, easy setup |

### Performance Optimization Tips

1. **Neo4j:**
   - Increase transaction memory limit for large cluster creation operations
   - Use batched operations (LIMIT loop) for 100K+ node creation
   - GDS graph projection is expensive — drop projections after use

2. **Memgraph:**
   - Use `STORAGE MODE IN_MEMORY_ANALYTICAL` for bulk imports
   - Create explicit indexes (constraints don't auto-create them)
   - Batch size 5000+ for best throughput

3. **FalkorDB:**
   - Fastest on simple node/relationship creation
   - Performance degrades on complex multi-MERGE queries (Vendors & Orders: 2,832/s vs Memgraph's 5,130/s)
   - Install FLEX extension for text similarity functions

4. **TuringDB:**
   - Only use for small datasets or when versioning is critical
   - Pre-compute derived fields in Python
   - Be very careful about type consistency

### Entity Resolution Strategy

For production entity resolution with WCC:

1. **Memgraph:** MAGE WCC — fastest option (4.21s for 358K records)
2. **Neo4j:** GDS WCC + batched cluster creation (8.66s for 358K records)
3. **FalkorDB:** Built-in algo.wcc (9.42s for 358K records)
4. **TuringDB:** Export to NetworkX, cluster externally, import results

With fuzzy matching (Jaro-Winkler, Sorensen-Dice), the similarity graph would be denser and Louvain would produce different (potentially better) clusters than WCC. For exact name matching, WCC and Louvain converge to identical results.

---

## Appendix: Raw Benchmark Numbers

```
=== OWNERS IMPORT (326,111 records, batch_size=5000) ===
Memgraph:  33.02s |  9,875 rec/s
FalkorDB:  25.69s | 12,693 rec/s  ← fastest
Neo4j:     31.89s | 10,225 rec/s

=== EMPLOYEES IMPORT (32,400 records, batch_size=5000) ===
Memgraph:   6.68s |  4,850 rec/s
FalkorDB:   5.89s |  5,501 rec/s  ← fastest
Neo4j:      6.50s |  4,986 rec/s

=== CONTRACTS IMPORT (182,990 records × 3 passes, batch_size=5000) ===
                    Total    ContractRecords   Vendors/Orders    Depts/Types
Memgraph:           101.00s  29.62s (6,178/s)  35.67s (5,130/s)  29.07s (6,294/s)  ← fastest total
FalkorDB:           106.53s  17.19s (10,644/s) 64.62s (2,832/s)  18.26s (10,022/s)
Neo4j:              111.66s  27.05s (6,764/s)  51.27s (3,569/s)  27.10s (6,752/s)

=== LICENSES IMPORT (53,686 records × 6 passes, batch_size=5000) ===
Memgraph:   79.53s |  4,050 rec/s
FalkorDB:   42.23s |  7,627 rec/s  ← fastest
Neo4j:      73.88s |  4,360 rec/s

=== ENTITY RESOLUTION - PEOPLE (358,511 PersonRecords, WCC) ===
                    Edges        Clustering   Clusters     Total
Memgraph:           0.67s        0.76s        2.08s        4.21s   ← fastest
FalkorDB:           2.54s        2.08s        2.69s        9.42s
Neo4j:              1.37s        1.65s        3.75s        8.66s

=== ENTITY RESOLUTION - ORGS (50,585 Organizations, WCC) ===
                    Normalize    Edges        Clustering   Clusters   Total
Memgraph:           0.07s        0.08s        0.07s        0.57s      1.40s  ← fastest
FalkorDB:           0.26s        0.09s        0.67s        0.48s      2.07s
Neo4j:              0.67s        0.12s        0.36s        0.61s      2.79s

=== CLUSTER COUNTS (consistent across backends) ===
People:  ~51,000 multi-record clusters + ~226,000 singletons = ~277,000 total entities
Orgs:    ~889 multi-record clusters + ~48,744 singletons = ~49,633 total entities

=== GRAND TOTAL ===
Memgraph:  225.84s (import: 220.23s + clustering: 5.61s)
FalkorDB:  191.83s (import: 180.34s + clustering: 11.49s)  ← fastest overall
Neo4j:     235.38s (import: 223.93s + clustering: 11.45s)
```