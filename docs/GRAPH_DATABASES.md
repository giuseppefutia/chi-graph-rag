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

This system imports Chicago business data (owners, employees, contracts) into graph databases and performs entity resolution to cluster PersonRecord nodes into Person entities.

**Architecture:**
```
CSV Data Sources          Graph Databases         Entity Resolution
┌──────────────┐         ┌──────────────┐        ┌──────────────────┐
│ owners.csv   │───┬────▶│ Neo4j        │───────▶│ PersonRecord     │
│ employees.csv│   │     │ Memgraph     │        │    ↓             │
│ contracts.csv│   │     │ FalkorDB     │        │ SIMILAR_TO edges │
└──────────────┘   │     │ TuringDB     │        │    ↓             │
                   │     └──────────────┘        │ Clustering       │
                   │                             │    ↓             │
                   │                             │ Person entities  │
                   └────────────────────────────▶└──────────────────┘
```

---

## Database Setup

### Docker Compose Configuration

```yaml
services:
  # Memgraph - In-Memory Graph Database with MAGE algorithms
  memgraph:
    image: memgraph/memgraph-mage:latest
    container_name: memgraph-mage
    ports:
      - "7688:7687"   # Bolt protocol
      - "7444:7444"   # Monitoring
    command:
      - "--log-level=TRACE"
      - "--storage-properties-on-edges=true"

  memgraph-lab:
    image: memgraph/lab:latest
    ports:
      - "3001:3000"   # Web UI

  # TuringDB - Column-Oriented Graph with Versioning
  turingdb:
    image: turingdbai/turingdb:nightly
    platform: linux/amd64
    ports:
      - "6666:6666"
    command: ["turingdb", "-i", "0.0.0.0", "-p", "6666"]

  # FalkorDB - Redis-based Graph Database
  falkordb:
    image: falkordb/falkordb:latest
    ports:
      - "6379:6379"   # Redis
      - "7689:7687"   # Bolt
      - "3002:3000"   # Web UI
```

### Starting the Databases

```bash
docker-compose up -d memgraph memgraph-lab turingdb falkordb
```

### Verification Script

```python
# test.py - Verify connectivity to all backends
from graph_db import MemgraphDB, TuringDB, FalkorDB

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
| **Graph Algorithms** | GDS Library | MAGE Library | FLEX Library | ❌ |
| **WCC Algorithm** | ✅ `gds.wcc` | ✅ `wcc.get_components` | ✅ `algo.wcc` | ❌ |
| **Community Detection** | ✅ `gds.louvain` | ✅ `community_detection.get` | ✅ `algo.labelPropagation` | ❌ |
| **Text Similarity** | ✅ `apoc.text.sorensenDiceSimilarity` | ❌ | ✅ `text.jaroWinkler` | ❌ |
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
            
            # Memgraph optimization: switch to analytical mode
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
# Memgraph
python -m factory_multidb.owners --backend memgraph --file owners.csv --batch-size 5000

# FalkorDB
python -m factory_multidb.owners --backend falkordb --file owners.csv --batch-size 5000

# TuringDB (row-by-row, slow)
python -m factory_multidb.owners --backend turingdb --file owners.csv
```

#### Results: Owners Import

**Memgraph (batch_size=5000):**
```
======================================================================
IMPORT PROFILING SUMMARY - MEMGRAPH
Importer: ChicagoPeopleImporter
======================================================================
Step                                Duration    Records     Rec/sec
----------------------------------------------------------------------
Switch to ANALYTICAL mode              0.01s          -           -
Set constraints and indexes            0.05s          -           -
Import PersonRecords                  32.15s    326,111      10,145
Switch to TRANSACTIONAL mode           0.01s          -           -
----------------------------------------------------------------------
TOTAL                                 32.22s    326,111      10,124
======================================================================
```

**FalkorDB (batch_size=5000):**
```
======================================================================
IMPORT PROFILING SUMMARY - FALKORDB
Importer: ChicagoPeopleImporter
======================================================================
Step                                Duration    Records     Rec/sec
----------------------------------------------------------------------
Set constraints and indexes            0.03s          -           -
Import PersonRecords                  40.25s    326,111       8,102
----------------------------------------------------------------------
TOTAL                                 40.28s    326,111       8,099
======================================================================
```

**TuringDB (row-by-row):**
```
Estimated: 5-10 minutes for 326K records (~1,000 rec/s)
Note: No UNWIND support - executes individual queries per row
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

        def _get_employee_record_query(self) -> str:
            upsert = "MERGE" if self.adapter.supports_merge() else "CREATE"
            
            return f"""
            UNWIND $batch as item
            {upsert} (n:PersonRecord {{id: item.RECORD_ID}})
            SET n.firstName = item.`Owner First Name`
            SET n.lastName = item.`Owner Last Name`
            SET n.title = item.`Job Titles`
            SET n.source = item.DATA_SOURCE

            {upsert} (d:Department {{id: item.Department}})
            SET d.source = item.DATA_SOURCE

            {upsert} (n)-[r:WORKS_FOR_DEPARTMENT]->(d)
            SET r.annualSalary = item.`Annual Salary`
            """

    return ChicagoEmployeesImporter
```

#### Results: Employees Import

| Backend | Records | Duration | Rec/sec |
|---------|---------|----------|---------|
| **Memgraph** | 32,400 | ~6.5s | ~5,000 |
| **FalkorDB** | 32,400 | ~7.7s | ~4,200 |
| **TuringDB** | 32,400 | Failed* | - |

*TuringDB failed with type conflict: `Department.id` expected Int64 but received String. TuringDB is type-strict and requires consistent types across all nodes of the same label.

---

### 3. Contracts Import (182,990 records)

#### Script: `factory_multidb/contracts.py`

This importer was specifically designed without APOC dependencies to work across all backends.

```python
def chi_contracts_importer_factory(base_importer_cls, backend: str):
    adapter = get_adapter(backend)

    class ChicagoContractsImporter(TimingProfilerMixin, base_importer_cls):
        
        def _get_contract_record_query(self) -> str:
            upsert = "MERGE" if self.adapter.supports_merge() else "CREATE"
            return f"""
            UNWIND $batch as item
            {upsert} (c:ContractRecord {{id: item.RECORD_ID}})
            SET c.description = item.`Contract Description`
            SET c.amount = item.`Award Amount`
            SET c.startDate = item.`Start Date`
            SET c.endDate = item.`End Date`
            SET c.source = item.DATA_SOURCE
            """

        def _get_vendor_order_query(self) -> str:
            upsert = "MERGE" if self.adapter.supports_merge() else "CREATE"
            return f"""
            UNWIND $batch as item
            {upsert} (v:Vendor {{id: item.`Vendor ID`}})
            SET v.name = item.`Vendor Name`
            
            {upsert} (o:PurchaseOrder {{id: item.`Purchase Order ID`}})
            SET o.description = item.`Purchase Order Description`
            
            MATCH (c:ContractRecord {{id: item.RECORD_ID}})
            {upsert} (c)-[:HAS_VENDOR]->(v)
            {upsert} (c)-[:HAS_PURCHASE_ORDER]->(o)
            """

        def import_data(self, contracts_file: str) -> None:
            record_count = self.get_csv_size(contracts_file)
            
            if self.backend == "memgraph":
                with self._track_step("Switch to ANALYTICAL mode"):
                    with self._driver.session() as session:
                        session.run("STORAGE MODE IN_MEMORY_ANALYTICAL;")

            with self._track_step("Set constraints and indexes"):
                self.set_constraints()
            
            with self._track_step("Import ContractRecords", record_count=record_count):
                self.import_contract_records(contracts_file)
            
            with self._track_step("Merge Vendors and Orders", record_count=record_count):
                self.merge_vendors_and_orders(contracts_file)
            
            with self._track_step("Merge Departments and Types", record_count=record_count):
                self.merge_departments_and_types(contracts_file)

            if self.backend == "memgraph":
                with self._track_step("Switch to TRANSACTIONAL mode"):
                    with self._driver.session() as session:
                        session.run("STORAGE MODE IN_MEMORY_TRANSACTIONAL;")

            self._print_timing_summary()

    return ChicagoContractsImporter
```

#### Results: Contracts Import

**Memgraph:**
```
======================================================================
IMPORT PROFILING SUMMARY - MEMGRAPH
Importer: ChicagoContractsImporter
======================================================================
Step                                Duration    Records     Rec/sec
----------------------------------------------------------------------
Switch to ANALYTICAL mode              0.01s          -           -
Set constraints and indexes            0.06s          -           -
Import ContractRecords                29.80s    182,990       6,144
Merge Vendors and Orders              34.80s    182,990       5,255
Merge Departments and Types           29.20s    182,990       6,277
Switch to TRANSACTIONAL mode           0.01s          -           -
----------------------------------------------------------------------
TOTAL                                101.00s    548,970       5,435
======================================================================
```

**FalkorDB:**
```
======================================================================
IMPORT PROFILING SUMMARY - FALKORDB
Importer: ChicagoContractsImporter
======================================================================
Step                                Duration    Records     Rec/sec
----------------------------------------------------------------------
Set constraints and indexes            0.04s          -           -
Import ContractRecords                39.90s    182,990       4,583
Merge Vendors and Orders              68.50s    182,990       2,673
Merge Departments and Types           41.00s    182,990       4,462
----------------------------------------------------------------------
TOTAL                                156.00s    548,970       3,523
======================================================================
```

---

## Performance Benchmarks

### Summary Table: All Imports

| Import Task | Records | Memgraph | FalkorDB | TuringDB |
|------------|---------|----------|----------|----------|
| **Owners** | 326,111 | 32.15s (10,145 rec/s) | 40.25s (8,102 rec/s) | ~5-10 min (est.) |
| **Employees** | 32,400 | ~6.5s | ~7.7s | Failed (type conflict) |
| **Contracts** | 182,990 | 101s (5,435 rec/s) | 156s (3,523 rec/s) | Not tested |
| **Entity Resolution** | 358,511 | 2.1s | 10.8s+ (incomplete) | Not supported |

### Batch Size Impact

Testing with different batch sizes on the Owners import:

| Backend | Batch Size | Duration | Rec/sec | Improvement |
|---------|------------|----------|---------|-------------|
| Memgraph | 1,000 | ~45s | ~7,200 | baseline |
| Memgraph | 5,000 | 32.15s | 10,145 | +40% |
| FalkorDB | 1,000 | 41.02s | 7,951 | baseline |
| FalkorDB | 5,000 | 40.25s | 8,102 | +2% |

**Finding:** Batch size significantly impacts Memgraph but has minimal effect on FalkorDB (due to inline query building).

---

## Entity Resolution Pipeline

### Script: `factory_multidb/batch_people.py`

Entity resolution clusters PersonRecord nodes into Person entities based on name similarity.

```python
def batch_people_factory(base_importer_cls, backend: str):
    adapter = get_adapter(backend)

    class BatchPeopleProcessor(TimingProfilerMixin, base_importer_cls):
        
        def create_similarity_edges(self) -> None:
            """Create SIMILAR_TO edges between PersonRecords with matching names."""
            
            if self.adapter.supports_apoc():
                # Neo4j: Sorensen-Dice similarity with fulltext search
                query = """
                CALL db.index.fulltext.queryNodes("person_record_fullName", $name)
                YIELD node, score
                WHERE score > 0.8
                WITH n, node WHERE n <> node
                MERGE (n)-[r:SIMILAR_TO]-(node)
                SET r.score = score
                """
            elif self.backend == "falkordb":
                # FalkorDB: Jaro-Winkler similarity
                query = """
                MATCH (a:PersonRecord), (b:PersonRecord)
                WHERE a.id < b.id AND a.fullName IS NOT NULL AND b.fullName IS NOT NULL
                WITH a, b, text.jaroWinkler(a.fullName, b.fullName) AS sim
                WHERE sim > 0.85
                MERGE (a)-[r:SIMILAR_TO]-(b)
                SET r.score = sim
                """
            else:
                # Memgraph / TuringDB: Exact match fallback
                query = """
                MATCH (a:PersonRecord), (b:PersonRecord)
                WHERE a.id < b.id 
                  AND a.fullName IS NOT NULL 
                  AND b.fullName IS NOT NULL
                  AND a.fullName = b.fullName
                MERGE (a)-[:SIMILAR_TO]-(b)
                """
            
            self._execute_query(query)

        def run_clustering(self) -> Dict[str, Any]:
            """Run community detection to cluster similar PersonRecords."""
            
            if self.backend == "memgraph":
                # Try Louvain first, fall back to WCC
                if not self.use_wcc:
                    query = """
                    MATCH p = (n:PersonRecord)-[:SIMILAR_TO*1..10]-(m:PersonRecord)
                    WITH project(p) AS subgraph
                    CALL community_detection.get(subgraph)
                    YIELD node, community_id
                    SET node.componentId = community_id
                    RETURN count(DISTINCT community_id) as cluster_count
                    """
                else:
                    query = """
                    MATCH p = (n:PersonRecord)-[:SIMILAR_TO*1..10]-(m:PersonRecord)
                    WITH project(p) AS subgraph
                    CALL weakly_connected_components.get(subgraph)
                    YIELD node, component_id
                    SET node.componentId = component_id
                    RETURN count(DISTINCT component_id) as cluster_count
                    """
                    
            elif self.backend == "falkordb":
                if not self.use_wcc:
                    # Label Propagation
                    query = """
                    MATCH (n:PersonRecord)
                    CALL algo.labelPropagation(n, 'SIMILAR_TO', {direction: 'both'})
                    YIELD node, community
                    SET node.componentId = community
                    RETURN count(DISTINCT community) as cluster_count
                    """
                else:
                    # WCC
                    query = """
                    MATCH (n:PersonRecord)
                    CALL algo.wcc(n, 'SIMILAR_TO', {direction: 'both'})
                    YIELD node, component
                    SET node.componentId = component
                    RETURN count(DISTINCT component) as cluster_count
                    """
                    
            elif self.backend == "turingdb":
                # No graph algorithms - use NetworkX fallback
                return self._networkx_clustering()
            
            return self._execute_query(query)

    return BatchPeopleProcessor
```

### Entity Resolution Results

**Memgraph - Louvain Community Detection:**
```
======================================================================
IMPORT PROFILING SUMMARY - MEMGRAPH
Importer: BatchPeopleProcessor
======================================================================
Step                                Duration    Records     Rec/sec
----------------------------------------------------------------------
Create similarity edges               45.23s    358,511       7,928
Run Louvain clustering                 2.11s          -           -
Create Person clusters                 8.45s     50,996       6,035
----------------------------------------------------------------------
TOTAL                                 55.79s    358,511       6,426
======================================================================

Clusters: 50,996 multi-record clusters + 226,093 singletons
```

**Memgraph - WCC (Weakly Connected Components):**
```
Step                                Duration
----------------------------------------------------------------------
Run WCC clustering                     2.88s
----------------------------------------------------------------------
Clusters: 50,996 (identical to Louvain)
```

**FalkorDB - Label Propagation:**
```
======================================================================
IMPORT PROFILING SUMMARY - FALKORDB
Importer: BatchPeopleProcessor
======================================================================
Step                                Duration    Records     Rec/sec
----------------------------------------------------------------------
Create similarity edges               52.18s    358,511       6,871
Run Label Propagation                 10.84s          -           -
Create Person clusters                13.66s    312,577      22,880
----------------------------------------------------------------------
TOTAL                                 76.68s    358,511       4,676
======================================================================

Clusters: 312,577 (assigns ALL nodes including singletons)
```

**FalkorDB - WCC:**
```
Status: Never completed
Bottleneck: "Create Person clusters" step - individual node creation too slow
```

### Why Louvain = WCC on Memgraph?

The exact name matching creates a **sparse graph**:
- 358,511 PersonRecord nodes
- 176,532 SIMILAR_TO edges (~0.5 edges per node)
- 226,093 nodes have NO matches (singletons)
- Remaining form small, isolated clusters

In sparse graphs with isolated components, Louvain and WCC converge to identical results. With fuzzy matching (Jaro-Winkler, Sorensen-Dice), the graph would be denser and algorithms would diverge.

---

## Backend-Specific Quirks & Workarounds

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
MATCH p = (n:PersonRecord)-[:SIMILAR_TO*1..10]-(m:PersonRecord)
WITH project(p) AS subgraph
CALL community_detection.get(subgraph)
YIELD node, community_id

-- WRONG: project(a, e) syntax doesn't work
MATCH (a)-[e]-(b)
WITH project(a, e) AS subgraph  -- ERROR!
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
docker exec falkordb redis-cli GRAPH.CONFIG SET FLEX_ENABLED true
```

**3. Label Propagation Assigns ALL Nodes**
```
# Unlike WCC, Label Propagation assigns every node to a community
# Result: 312,577 clusters (including singletons) vs 50,996 actual groups
```

### TuringDB

**1. No UNWIND Support**
```python
# TuringDB executes row-by-row
# This importer strips UNWIND and inlines values

def _inline_row(self, query_body: str, row: dict, row_var: str) -> str:
    # Replace row.property with actual value
    for key in row.keys():
        pattern = rf'{row_var}\.{key}\b'
        replacement = self._to_cypher_value(row[key])
        result = re.sub(pattern, replacement, result)
    return result
```

**2. No CASE Expressions**
```python
# Compute fullName in Python instead of Cypher
def get_rows(file_path):
    for _, row in df.iterrows():
        data = row.to_dict()
        # Pre-compute fullName since TuringDB doesn't support CASE
        data['fullName'] = f"{data.get('firstName', '')} {data.get('lastName', '')}".strip()
        yield data
```

**3. Type Strictness**
```
# TuringDB is strict about property types
# Cannot mix Int64 and String for same property

Error: Cannot evaluate node property: types 'Int64' and 'String' are incompatible
Solution: Ensure consistent types OR clean database before import
```

**4. Change/Commit Workflow for Schema**
```python
# Schema changes require change/commit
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

G = nx.Graph()
# Build graph from query results...
communities = louvain_communities(G)
```

---

## Recommendations

### When to Use Each Database

| Use Case | Recommended | Reason |
|----------|-------------|--------|
| **High-throughput imports** | Memgraph | 10K+ rec/s with ANALYTICAL mode |
| **Graph algorithms** | Memgraph or Neo4j | MAGE/GDS libraries |
| **Redis ecosystem** | FalkorDB | Native Redis integration |
| **Data versioning** | TuringDB | Built-in change/commit |
| **Production workloads** | Neo4j | Mature, enterprise features |
| **Rapid prototyping** | Memgraph | Fast, in-memory, easy setup |

### Performance Optimization Tips

1. **Memgraph:**
   - Use `STORAGE MODE IN_MEMORY_ANALYTICAL` for bulk imports
   - Create explicit indexes (constraints don't auto-create them)
   - Batch size 5000+ for best throughput

2. **FalkorDB:**
   - Batch size has minimal impact (inline query building is bottleneck)
   - Avoid complex cluster creation in single queries
   - Consider Redis pipelining for bulk operations

3. **TuringDB:**
   - Only use for small datasets or when versioning is critical
   - Pre-compute derived fields in Python
   - Be very careful about type consistency

### Entity Resolution Strategy

For production entity resolution:

1. **Neo4j:** Use GDS Louvain with APOC text similarity
2. **Memgraph:** Use MAGE Louvain (or WCC for sparse graphs)
3. **FalkorDB:** Use WCC (Label Propagation over-clusters)
4. **TuringDB:** Export to NetworkX, cluster externally, import results

---

## Appendix: Full Performance Data

### Raw Benchmark Numbers

```
=== OWNERS IMPORT (326,111 records) ===
Memgraph (batch=5000):  32.15s | 10,145 rec/s
FalkorDB (batch=5000):  40.25s |  8,102 rec/s
FalkorDB (batch=1000):  41.02s |  7,951 rec/s
TuringDB:               ~5-10 min (estimated)

=== CONTRACTS IMPORT (182,990 records) ===
                        Total    ContractRecords  Vendors/Orders  Depts/Types
Memgraph:               101s     29.8s (6,144/s)  34.8s (5,255/s) 29.2s (6,277/s)
FalkorDB:               156s     39.9s (4,583/s)  68.5s (2,673/s) 41.0s (4,462/s)

=== ENTITY RESOLUTION (358,511 PersonRecords) ===
                        Create Edges  Clustering  Create Clusters  Total
Memgraph Louvain:       45.2s         2.1s        8.5s            55.8s
Memgraph WCC:           45.2s         2.9s        8.5s            56.6s
FalkorDB LabelProp:     52.2s         10.8s       13.7s           76.7s
FalkorDB WCC:           52.2s         ?           DNF             DNF

=== CLUSTER COUNTS ===
Memgraph (Louvain/WCC): 50,996 clusters + 226,093 singletons = 277,089 total
FalkorDB (LabelProp):   312,577 clusters (no singletons concept)
```