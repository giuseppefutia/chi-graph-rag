"""
Example: Batch importing data into all graph databases.
"""

from importer.graph_importer import (
    Neo4jBaseImporter,
    MemgraphBaseImporter,
    TuringDBBaseImporter,
    FalkorDBBaseImporter,
    get_importer
)


def format_result(result, columns=None):
    """Normalize query results from any backend into a list of dicts."""
    if hasattr(result, 'to_dict'):
        return result.to_dict(orient='records')
    if result and isinstance(result, list) and isinstance(result[0], list):
        if columns:
            return [dict(zip(columns, row)) for row in result]
        return [dict(enumerate(row)) for row in result]
    return result


# Sample data generators
def generate_people(count: int):
    """Generate sample person data."""
    for i in range(count):
        yield {
            "id": i,
            "name": f"Person_{i}",
            "age": 20 + (i % 50),
            "city": ["New York", "London", "Tokyo", "Paris", "Berlin"][i % 5]
        }


def generate_relationships(count: int):
    """Generate sample KNOWS relationships."""
    import random
    random.seed(42)  # Reproducible results
    for i in range(count):
        yield {
            "from_id": i,
            "to_id": random.randint(0, count - 1),
            "since": 2000 + (i % 24)
        }


# =============================================================================
# Verification Helpers
# =============================================================================

def verify_bolt(db, label="Neo4j"):
    """Verify imported data for Bolt-based backends (Neo4j, Memgraph)."""
    print(f"\n  --- {label} Verification ---")

    result = db.query("MATCH (p:Person) RETURN count(p) AS count")
    node_count = result[0]['count']
    print(f"  Person nodes:  {node_count}")

    result = db.query("MATCH ()-[r:KNOWS]->() RETURN count(r) AS count")
    edge_count = result[0]['count']
    print(f"  KNOWS edges:   {edge_count}")

    result = db.query(
        "MATCH (p:Person) RETURN p.id AS id, p.name AS name, p.city AS city "
        "ORDER BY p.id LIMIT 3"
    )
    print(f"  Sample nodes:  {result}")

    result = db.query(
        "MATCH (a:Person)-[r:KNOWS]->(b:Person) "
        "RETURN a.name AS from_name, b.name AS to_name, r.since AS since LIMIT 3"
    )
    print(f"  Sample edges:  {result}")

    status = "PASS" if node_count > 0 and edge_count > 0 else "FAIL"
    print(f"  Status:        {status} ✅" if status == "PASS" else f"  Status:        {status} ❌")
    return status == "PASS"


def verify_turingdb(db):
    """Verify imported data for TuringDB."""
    print("\n  --- TuringDB Verification ---")

    result = db.query("MATCH (p:Person) RETURN count(p) AS count")
    rows = format_result(result)
    node_count = rows[0]['count'] if rows else 0
    print(f"  Person nodes:  {node_count}")

    result = db.query("MATCH ()-[r:KNOWS]->() RETURN count(r) AS count")
    rows = format_result(result)
    edge_count = rows[0]['count'] if rows else 0
    print(f"  KNOWS edges:   {edge_count}")

    result = db.query(
        "MATCH (p:Person) RETURN p.id AS id, p.name AS name, p.city AS city LIMIT 3"
    )
    print(f"  Sample nodes:  {format_result(result)}")

    result = db.query(
        "MATCH (a:Person)-[r:KNOWS]->(b:Person) "
        "RETURN a.name AS from_name, b.name AS to_name, r.since AS since LIMIT 3"
    )
    print(f"  Sample edges:  {format_result(result)}")

    status = "PASS" if node_count > 0 and edge_count > 0 else "FAIL"
    print(f"  Status:        {status} ✅" if status == "PASS" else f"  Status:        {status} ❌")
    return status == "PASS"


def verify_falkordb(db):
    """Verify imported data for FalkorDB."""
    print("\n  --- FalkorDB Verification ---")

    result = db.query("MATCH (p:Person) RETURN count(p) AS count")
    rows = format_result(result, columns=['count'])
    node_count = rows[0]['count'] if rows else 0
    print(f"  Person nodes:  {node_count}")

    result = db.query("MATCH ()-[r:KNOWS]->() RETURN count(r) AS count")
    rows = format_result(result, columns=['count'])
    edge_count = rows[0]['count'] if rows else 0
    print(f"  KNOWS edges:   {edge_count}")

    result = db.query(
        "MATCH (p:Person) RETURN p.id AS id, p.name AS name, p.city AS city "
        "ORDER BY p.id LIMIT 3"
    )
    print(f"  Sample nodes:  {format_result(result, columns=['id', 'name', 'city'])}")

    result = db.query(
        "MATCH (a:Person)-[r:KNOWS]->(b:Person) "
        "RETURN a.name AS from_name, b.name AS to_name, r.since AS since LIMIT 3"
    )
    print(f"  Sample edges:  {format_result(result, columns=['from_name', 'to_name', 'since'])}")

    status = "PASS" if node_count > 0 and edge_count > 0 else "FAIL"
    print(f"  Status:        {status} ✅" if status == "PASS" else f"  Status:        {status} ❌")
    return status == "PASS"


# =============================================================================
# Cleanup Helpers
# =============================================================================

def cleanup_bolt(db, label="Neo4j"):
    """Remove test data from Bolt-based backends."""
    db.query("MATCH (p:Person)-[r:KNOWS]->() DELETE r")
    db.query("MATCH (p:Person) DELETE p")
    result = db.query("MATCH (p:Person) RETURN count(p) AS count")
    print(f"  {label} cleanup: {result[0]['count']} nodes remaining")


def cleanup_turingdb(db):
    """Remove test data from TuringDB."""
    change = db.new_change()
    db.checkout(change=change)
    db.query("MATCH (p:Person)-[r:KNOWS]->() DELETE r")
    db.query("MATCH (p:Person) DELETE p")
    db.query("COMMIT")
    db.query("CHANGE SUBMIT")
    db.checkout()
    result = db.query("MATCH (p:Person) RETURN count(p) AS count")
    rows = format_result(result)
    print(f"  TuringDB cleanup: {rows[0]['count'] if rows else 0} nodes remaining")


def cleanup_falkordb(db):
    """Remove test data from FalkorDB."""
    db.query("MATCH (p:Person)-[r:KNOWS]->() DELETE r")
    db.query("MATCH (p:Person) DELETE p")
    result = db.query("MATCH (p:Person) RETURN count(p) AS count")
    rows = format_result(result, columns=['count'])
    print(f"  FalkorDB cleanup: {rows[0]['count'] if rows else 0} nodes remaining")


# =============================================================================
# Import + Verify Functions
# =============================================================================

def import_to_neo4j(num_people: int = 100):
    """Import data into Neo4j and verify."""
    print("\n" + "=" * 50)
    print("NEO4J")
    print("=" * 50)
    
    importer = Neo4jBaseImporter()
    importer.batch_size = 500

    indices = [
        "CREATE INDEX person_id IF NOT EXISTS FOR (p:Person) ON (p.id)",
        "CREATE INDEX person_name IF NOT EXISTS FOR (p:Person) ON (p.name)",
    ]
    importer.create_indices(indices)

    node_query = """
    UNWIND $batch AS row
    MERGE (p:Person {id: row.id})
    SET p.name = row.name, p.age = row.age, p.city = row.city
    """
    importer.batch_store(node_query, generate_people(num_people), size=num_people)

    rel_query = """
    UNWIND $batch AS row
    MATCH (a:Person {id: row.from_id}), (b:Person {id: row.to_id})
    MERGE (a)-[:KNOWS {since: row.since}]->(b)
    """
    importer.batch_store(rel_query, generate_relationships(num_people), size=num_people)

    # Verify
    from database.graph_db import Neo4jGraphDB
    with Neo4jGraphDB() as db:
        passed = verify_bolt(db, "Neo4j")
        cleanup_bolt(db, "Neo4j")

    importer.close()
    return passed


def import_to_memgraph(num_people: int = 100):
    """Import data into Memgraph and verify."""
    print("\n" + "=" * 50)
    print("MEMGRAPH")
    print("=" * 50)
    
    importer = MemgraphBaseImporter()
    importer.batch_size = 500

    indices = [
        "CREATE INDEX ON :Person(id)",
        "CREATE INDEX ON :Person(name)",
    ]
    importer.create_indices(indices)

    node_query = """
    UNWIND $batch AS row
    MERGE (p:Person {id: row.id})
    SET p.name = row.name, p.age = row.age, p.city = row.city
    """
    importer.batch_store(node_query, generate_people(num_people), size=num_people)

    rel_query = """
    UNWIND $batch AS row
    MATCH (a:Person {id: row.from_id}), (b:Person {id: row.to_id})
    MERGE (a)-[:KNOWS {since: row.since}]->(b)
    """
    importer.batch_store(rel_query, generate_relationships(num_people), size=num_people)

    # Verify
    from database.graph_db import MemgraphDB
    with MemgraphDB() as db:
        passed = verify_bolt(db, "Memgraph")
        cleanup_bolt(db, "Memgraph")

    importer.close()
    return passed


def import_to_turingdb(num_people: int = 100):
    """Import data into TuringDB and verify."""
    print("\n" + "=" * 50)
    print("TURINGDB")
    print("=" * 50)
    
    importer = TuringDBBaseImporter()
    importer.batch_size = 500

    try:
        importer.create_graph("import_test")
    except Exception:
        importer.set_graph("import_test")

    # Pre-import cleanup (TuringDB doesn't support MERGE, so we clean first)
    print("  Cleaning previous test data...")
    try:
        change = importer.new_change()
        importer.checkout(change=change)
        importer._client.query("MATCH (p:Person)-[r:KNOWS]->() DELETE r")
        importer._client.query("MATCH (p:Person) DELETE p")
        importer._client.query("COMMIT")
        importer._client.query("CHANGE SUBMIT")
        importer.checkout()
    except Exception as e:
        print(f"  Pre-cleanup skipped (probably empty): {e}")

    node_query = """
    UNWIND $batch AS row
    CREATE (p:Person {id: row.id, name: row.name, age: row.age, city: row.city})
    """
    importer.batch_store(node_query, generate_people(num_people), size=num_people, auto_commit=True)

    rel_query = """
    UNWIND $batch AS row
    MATCH (a:Person {id: row.from_id}), (b:Person {id: row.to_id})
    CREATE (a)-[:KNOWS {since: row.since}]->(b)
    """
    importer.batch_store(rel_query, generate_relationships(num_people), size=num_people, auto_commit=True)

    # Verify
    from database.graph_db import TuringDB
    with TuringDB() as db:
        db.set_graph("import_test")
        passed = verify_turingdb(db)
        cleanup_turingdb(db)

    importer.close()
    return passed


def import_to_falkordb(num_people: int = 100):
    """Import data into FalkorDB and verify."""
    print("\n" + "=" * 50)
    print("FALKORDB")
    print("=" * 50)
    
    importer = FalkorDBBaseImporter()
    importer.batch_size = 500
    importer.select_graph("import_test")

    indices = [
        "CREATE INDEX FOR (p:Person) ON (p.id)",
        "CREATE INDEX FOR (p:Person) ON (p.name)",
    ]
    importer.create_indices(indices)

    node_query = """
    UNWIND $batch AS row
    MERGE (p:Person {id: row.id})
    SET p.name = row.name, p.age = row.age, p.city = row.city
    """
    importer.batch_store(node_query, generate_people(num_people), size=num_people)

    rel_query = """
    UNWIND $batch AS row
    MATCH (a:Person {id: row.from_id}), (b:Person {id: row.to_id})
    MERGE (a)-[:KNOWS {since: row.since}]->(b)
    """
    importer.batch_store(rel_query, generate_relationships(num_people), size=num_people)

    # Verify
    from database.graph_db import FalkorDB
    with FalkorDB() as db:
        db.select_graph("import_test")
        passed = verify_falkordb(db)
        cleanup_falkordb(db)

    importer.close()
    return passed


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    import sys

    num_records = 100
    results = {}

    if len(sys.argv) > 1:
        db = sys.argv[1].lower()
        targets = {
            'neo4j': import_to_neo4j,
            'memgraph': import_to_memgraph,
            'turingdb': import_to_turingdb,
            'falkordb': import_to_falkordb,
        }

        if db == 'all':
            for name, func in targets.items():
                if name == 'neo4j':
                    continue  # Uncomment to include Neo4j
                try:
                    results[name] = func(num_records)
                except Exception as e:
                    print(f"\n{name} error: {e}")
                    results[name] = False
        elif db in targets:
            try:
                results[db] = targets[db](num_records)
            except Exception as e:
                print(f"\n{db} error: {e}")
                results[db] = False
        else:
            print(f"Unknown database: {db}")
            print("Usage: python -m importer.test [neo4j|memgraph|turingdb|falkordb|all]")
            sys.exit(1)

        # Summary
        print("\n" + "=" * 50)
        print("SUMMARY")
        print("=" * 50)
        for name, passed in results.items():
            icon = "✅" if passed else "❌"
            print(f"  {name:<12} {icon}")

    else:
        print("Usage: python -m importer.test [neo4j|memgraph|turingdb|falkordb|all]")
        print("Example: python -m importer.test all")