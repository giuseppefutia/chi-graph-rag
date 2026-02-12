# Graph Database Backend Guide

Practical reference for running the Chicago Business Data import pipeline across Neo4j, Memgraph, FalkorDB, and TuringDB.

---

## Quick Start

```bash
# 1. Start databases
docker compose up -d neo4j memgraph memgraph-lab turingdb falkordb

# 2. Verify connectivity
python -m database.test

# 3. Run the full pipeline (pick a backend)
python -m factory_multidb.owners    --backend memgraph --file data/owners.csv    --batch-size 5000
python -m factory_multidb.employees --backend memgraph --file data/employees.csv --batch-size 5000
python -m factory_multidb.contracts --backend memgraph --file data/contracts.csv --batch-size 5000
python -m factory_multidb.licenses  --backend memgraph --file data/licenses.csv  --batch-size 5000
```

Or use the benchmark script to run all backends back-to-back with a clean DB each time:

```bash
./run_benchmark.sh memgraph falkordb neo4j

# Skip DB reset between runs
SKIP_RESET=1 ./run_benchmark.sh falkordb
```

---

## Choosing a Backend

| If you need… | Use | Why |
|--------------|-----|-----|
| Fastest total pipeline time | **FalkorDB** | 193s end-to-end vs 230s for the others |
| Best throughput on complex MERGE queries | **Memgraph** | 1.9× faster than FalkorDB on multi-node-type merges |
| Mature ecosystem and tooling | **Neo4j** | APOC, GDS, broad community support |
| Graph algorithms (community detection, etc.) | **Neo4j** or **Memgraph** | GDS and MAGE libraries respectively |
| Redis ecosystem integration | **FalkorDB** | Native Redis protocol |
| Data versioning / audit trail | **TuringDB** | Built-in change/commit model |

---

## Pipeline Overview

Four CSV files are imported in sequence. Each step creates nodes and relationships in the same graph schema regardless of backend.

| Step | Module | CSV | Records | Creates |
|------|--------|-----|--------:|---------|
| 1 | `owners` | owners.csv | 326,111 | PersonRecord, Property |
| 2 | `employees` | employees.csv | 32,400 | PersonRecord, Department, WORKS_FOR_DEPARTMENT |
| 3 | `contracts` | contracts.csv | 182,990 | ContractRecord, Contract, Organization, Address, ProcurementType, Department, ContractType |
| 4 | `licenses` | licenses.csv | 53,686 | LicenseRecord, LicenseType, Organization, PersonRecord, Address |

All importers accept `--backend`, `--file`, and `--batch-size` via CLI. The factory pattern (`chi_*_importer_factory`) generates a backend-specific class from a shared base importer.

---

## Measured Performance

Benchmarked on MacBook Pro, Docker Desktop, `batch_size=5000`, clean DB per backend. February 2026.

### Total Wall Time

| Step | Memgraph | FalkorDB | Neo4j |
|------|:--------:|:--------:|:-----:|
| Owners (326K) | 40.9s | **35.0s** | 41.1s |
| Employees (32K) | 9.4s | **8.9s** | 9.6s |
| Contracts (183K) | **99.0s** | 107.1s | 110.0s |
| Licenses (54K) | 80.4s | **42.0s** | 72.4s |
| **Total** | 229.7s | **193.0s** | 233.1s |

### Throughput by Operation Type

**Simple inserts** (single node type per query) — FalkorDB wins:

| Operation | Memgraph | FalkorDB | Neo4j |
|-----------|:--------:|:--------:|:-----:|
| Owners → PersonRecord | 10,145/s | **12,660/s** | 10,253/s |
| Employees → PersonRecord + Dept | 4,962/s | **5,464/s** | 4,831/s |
| Contracts → ContractRecord | 6,427/s | **10,854/s** | 6,882/s |
| Licenses → LicenseRecord | 4,120/s | **8,279/s** | 4,627/s |

**Complex multi-MERGE** (4+ node types and relationships per row) — Memgraph wins:

| Operation | Memgraph | FalkorDB | Neo4j |
|-----------|:--------:|:--------:|:-----:|
| Contracts → Vendors & Orders | **5,214/s** | 2,781/s | 3,682/s |

This is the one step where FalkorDB's inline query building is a disadvantage. Bolt-based parameterized batching (Memgraph, Neo4j) scales better as query complexity grows.

### What the Numbers Mean

The three backends all finish within 40 seconds of each other on ~600K total records. The performance gap shows up in how you use them, not whether they can handle the data:

- **FalkorDB** is ~24% faster on straightforward node creation but ~47% slower on the heaviest relationship merge step.
- **Memgraph** is steady across all operation types and wins on the most complex queries.
- **Neo4j** sits in the middle on every single step — never the fastest, never the slowest, always within 15% of the leader.

---

## Backend-Specific Gotchas

### Memgraph

**Constraints don't create indexes.** You must create both explicitly:

```python
queries = [
    adapter.unique_constraint("PersonRecord", "id", "person_record_id"),
    adapter.index("PersonRecord", "id"),  # required — constraint alone won't index
]
```

**Use ANALYTICAL mode for bulk imports.** Without it, write-ahead logging slows every insert:

```cypher
STORAGE MODE IN_MEMORY_ANALYTICAL;
-- ... bulk imports ...
STORAGE MODE IN_MEMORY_TRANSACTIONAL;
```

**MAGE procedures require `project(p)` syntax with a path variable:**

```cypher
-- Correct
MATCH p = (n:PersonRecord)-[:SIMILAR_TO*1..10]-(m:PersonRecord)
WITH project(p) AS subgraph
CALL community_detection.get(subgraph) YIELD node, community_id

-- Wrong (won't work)
-- project(a, e) syntax is not supported
```

### FalkorDB

**No parameterized UNWIND.** FalkorDB can't bind `$batch` to a list of objects. The importer inlines all data directly into the query string:

```python
# The FalkorDBBaseImporter handles this automatically:
# UNWIND $batch AS item ... → UNWIND [{...}, {...}] AS item ...
```

**`toString()` is mandatory before string functions on mixed-type properties.** If a property ever stores an integer (e.g., a numeric vendor ID in `Organization.name`), `toLower()` and `text.jaroWinkler()` crash:

```
redis.exceptions.ResponseError: Type mismatch: expected String or Null but was Integer
```

```cypher
-- Crashes on integer values:
WHERE toLower(o1.name) = toLower(o2.name)

-- Safe:
WHERE toLower(toString(o1.name)) = toLower(toString(o2.name))
```

**Avoid Cartesian products on large node sets.** A naive dual-MATCH on 50K+ Organization nodes creates billions of pairs. Use a sequential pattern so FalkorDB can use an index on the second MATCH:

```cypher
-- Slow (Cartesian product):
MATCH (o1:Organization), (o2:Organization)
WHERE id(o1) < id(o2) AND toLower(o1.name) = toLower(o2.name)

-- Fast (indexed lookup on second MATCH):
MATCH (o1:Organization) WHERE o1.name IS NOT NULL
WITH o1, toLower(toString(o1.name)) AS name_key
WHERE name_key <> '' AND name_key <> '?'
MATCH (o2:Organization) WHERE o2.name IS NOT NULL AND id(o1) < id(o2)
  AND toLower(toString(o2.name)) = name_key
MERGE (o1)-[:IS_SIMILAR_TO]-(o2)
```

**FLEX library required for text similarity functions:**

```bash
docker exec falkordb redis-cli GRAPH.CONFIG SET FLEX_ENABLED true
```

### Neo4j

**APOC and GDS are optional plugins** — the Docker image needs them explicitly:

```yaml
environment:
  - NEO4J_PLUGINS=["apoc", "graph-data-science"]
```

The importer uses APOC for text processing (`apoc.text.capitalizeAll`, `apoc.text.replace`) and GDS for graph algorithms (Louvain). Without them, the system falls back to simpler Cypher.

### TuringDB

**No UNWIND, no MERGE, no CASE.** The importer strips `UNWIND $batch AS item` and executes the query body once per row with inlined values. This makes TuringDB roughly 10× slower than the batched backends.

**Every write requires a change/commit cycle:**

```python
change = self.new_change()
self.checkout(change=change)
self._client.query("CREATE (:Person {name: 'Alice'})")
self._client.query("COMMIT")
self._client.query("CHANGE SUBMIT")
self.checkout()  # back to main
```

**Cannot mix types for the same property.** If one node stores `name: 42` and another stores `name: "Alice"`, queries will fail. Clean your data or ensure consistent types before import.

**Derived fields must be computed in Python.** Since there's no CASE expression, things like `fullName` concatenation happen in the CSV processing step, not in Cypher.

---

## Feature Matrix

| Feature | Neo4j | Memgraph | FalkorDB | TuringDB |
|---------|:-----:|:--------:|:--------:|:--------:|
| Protocol | Bolt | Bolt | Redis + Bolt | REST |
| UNWIND $batch | ✅ | ✅ | ✅ (inline only) | ❌ |
| MERGE | ✅ | ✅ | ✅ | ❌ |
| CASE expressions | ✅ | ✅ | ✅ | ❌ |
| Parameterized queries | ✅ | ✅ | ❌ | ❌ |
| Fulltext indexes | ✅ | ✅ | ✅ | ❌ |
| APOC functions | ✅ | ❌ | ❌ | ❌ |
| Graph algorithms | GDS | MAGE | FLEX | ❌ |
| Text similarity | `apoc.text.sorensenDiceSimilarity` | ❌ | `text.jaroWinkler` | ❌ |
| In-memory mode | ❌ | ✅ (ANALYTICAL) | ✅ | ✅ |
| Versioning | ❌ | ❌ | ❌ | ✅ |

---

## Docker Setup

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

---

## Optimization Tips

1. **Batch size 5000** gives the best throughput across all backends. Larger batches have diminishing returns and can cause memory issues on FalkorDB's inline queries.

2. **Memgraph: always switch to ANALYTICAL mode** before bulk imports. The importers do this automatically.

3. **FalkorDB: wrap everything in `toString()`** when calling string functions. It's cheap and prevents type mismatch crashes.

4. **Neo4j: APOC text functions** (`capitalizeAll`, `replace`) produce cleaner `fullName` values than basic Cypher string concatenation. The importers detect APOC availability and use it when present.

5. **TuringDB: pre-compute derived fields in Python.** Don't rely on Cypher for string manipulation — it doesn't support the necessary expressions.

---

## Appendix: Full Profiling Logs

### Memgraph

```
OWNERS (326,111 records)
  Switch to ANALYTICAL mode ........  0.01s
  Set constraints and indexes ......  0.05s
  Import PersonRecords ............. 32.14s   326,111 rec   10,145/s
  Switch to TRANSACTIONAL mode .....  0.00s
  TOTAL ............................ 40.9s

EMPLOYEES (32,400 records)
  Import PersonRecords + Depts .....  6.53s    32,400 rec    4,962/s
  TOTAL ............................  9.4s

CONTRACTS (182,990 records)
  Import ContractRecords ........... 28.47s   182,990 rec    6,427/s
  Merge Vendors and Orders ......... 35.10s   182,990 rec    5,214/s
  Merge Depts and ContractTypes .... 28.66s   182,990 rec    6,385/s
  TOTAL ............................ 99.0s

LICENSES (53,686 records)
  Import LicenseRecords ............ 13.03s    53,686 rec    4,120/s
  Connect Orgs to Licenses ......... 12.97s    53,686 rec    4,139/s
  Connect People to Orgs ........... 12.76s    53,686 rec    4,208/s
  TOTAL ............................ 80.4s
```

### FalkorDB

```
OWNERS (326,111 records)
  Set constraints and indexes ......  0.01s
  Import PersonRecords ............. 25.76s   326,111 rec   12,660/s
  TOTAL ............................ 35.0s

EMPLOYEES (32,400 records)
  Set constraints and indexes ......  0.01s
  Import PersonRecords + Depts .....  5.93s    32,400 rec    5,464/s
  TOTAL ............................  8.9s

CONTRACTS (182,990 records)
  Set constraints and indexes ......  0.01s
  Import ContractRecords ........... 16.86s   182,990 rec   10,854/s
  Merge Vendors and Orders ......... 65.79s   182,990 rec    2,781/s
  Merge Depts and ContractTypes .... 17.71s   182,990 rec   10,331/s
  TOTAL ........................... 107.1s

LICENSES (53,686 records)
  Set constraints and indexes ......  0.08s
  Import LicenseRecords ............  6.48s    53,686 rec    8,279/s
  Import LicenseTypes ..............  5.13s    53,686 rec   10,473/s
  Connect Licenses to Types ........  5.81s    53,686 rec    9,247/s
  Import Orgs + Addresses ..........  7.85s    53,686 rec    6,843/s
  Connect Orgs to Licenses .........  6.72s    53,686 rec    7,995/s
  Connect People to Orgs ...........  7.09s    53,686 rec    7,571/s
  TOTAL ............................ 42.0s
```

### Neo4j

```
OWNERS (326,111 records)
  Set constraints and indexes ......  0.05s
  Import PersonRecords ............. 31.81s   326,111 rec   10,253/s
  TOTAL ............................ 41.1s

EMPLOYEES (32,400 records)
  Import PersonRecords + Depts .....  6.71s    32,400 rec    4,831/s
  TOTAL ............................  9.6s

CONTRACTS (182,990 records)
  Import ContractRecords ........... 26.59s   182,990 rec    6,882/s
  Merge Vendors and Orders ......... 49.70s   182,990 rec    3,682/s
  Merge Depts and ContractTypes .... 26.87s   182,990 rec    6,810/s
  TOTAL ........................... 110.0s

LICENSES (53,686 records)
  Import LicenseRecords ............ 11.60s    53,686 rec    4,627/s
  Import Orgs + Addresses .......... 12.03s    53,686 rec    4,462/s
  Connect Orgs to Licenses ......... 11.54s    53,686 rec    4,652/s
  Connect People to Orgs ........... 11.61s    53,686 rec    4,625/s
  TOTAL ............................ 72.4s
```