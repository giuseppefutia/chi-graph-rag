"""
Connectivity test for all graph databases.
"""

from graph_db import Neo4jGraphDB, MemgraphDB, TuringDB, FalkorDB, get_graph_db


def format_result(result, columns=None):
    """
    Normalize query results from any backend into a list of dicts.

    - Neo4j / Memgraph (Bolt): already list[dict]
    - FalkorDB: list[list] — needs column names
    - TuringDB: pandas DataFrame
    """
    # pandas DataFrame (TuringDB)
    if hasattr(result, 'to_dict'):
        return result.to_dict(orient='records')

    # list[list] (FalkorDB)
    if result and isinstance(result, list) and isinstance(result[0], list):
        if columns:
            return [dict(zip(columns, row)) for row in result]
        return [dict(enumerate(row)) for row in result]

    # list[dict] (Neo4j / Memgraph) — already correct
    return result


def test_neo4j():
    """Test Neo4j connection and basic query."""
    print("\n=== Neo4j ===")
    with Neo4jGraphDB() as db:
        db.query("CREATE (n:Person {name: 'Alice'}) RETURN n")
        result = db.query("MATCH (n:Person {name:'Alice'}) RETURN n.name AS name")
        print(f"  Result: {format_result(result)}")
        db.query("MATCH (n:Person {name: 'Alice'}) DELETE n")
        print("  Cleanup: OK")


def test_memgraph():
    """Test Memgraph connection and basic query."""
    print("\n=== Memgraph ===")
    with MemgraphDB() as db:
        db.query("CREATE (n:Person {name: 'Bob'}) RETURN n")
        result = db.query("MATCH (n:Person {name:'Bob'}) RETURN n.name AS name")
        print(f"  Result: {format_result(result)}")
        db.query("MATCH (n:Person {name: 'Bob'}) DELETE n")
        print("  Cleanup: OK")


def test_turingdb():
    """Test TuringDB connection and basic query."""
    print("\n=== TuringDB ===")
    with TuringDB() as db:
        graph_name = "test_graph"
        try:
            db.create_graph(graph_name)
            print(f"  Created graph '{graph_name}'")
        except Exception:
            db.set_graph(graph_name)
            print(f"  Using existing graph '{graph_name}'")

        change = db.new_change()
        print(f"  Created change: {change}")
        db.checkout(change=change)
        db.query("CREATE (:Person {name: 'Charlie'})")
        db.query("COMMIT")
        db.query("CHANGE SUBMIT")
        db.checkout()
        print("  Data committed")

        result = db.query("MATCH (n:Person {name:'Charlie'}) RETURN n.name AS name")
        print(f"  Result: {format_result(result)}")

        change = db.new_change()
        db.checkout(change=change)
        db.query("MATCH (n:Person {name: 'Charlie'}) DELETE n")
        db.query("COMMIT")
        db.query("CHANGE SUBMIT")
        db.checkout()
        print("  Cleanup: OK")


def test_falkordb():
    """Test FalkorDB connection and basic query."""
    print("\n=== FalkorDB ===")
    with FalkorDB() as db:
        db.query("CREATE (n:Person {name: 'Diana'})")
        result = db.query("MATCH (n:Person {name:'Diana'}) RETURN n.name AS name")
        print(f"  Result: {format_result(result, columns=['name'])}")
        db.query("MATCH (n:Person {name: 'Diana'}) DELETE n")
        print("  Cleanup: OK")


def test_factory():
    """Test the factory function."""
    print("\n=== Factory Pattern ===")

    # Memgraph
    db = get_graph_db("memgraph")
    result = db.query("RETURN 'Hello from Memgraph' AS message")
    print(f"  Memgraph:  {format_result(result)}")
    db.close()

    # TuringDB
    db = get_graph_db("turingdb")
    try:
        db.create_graph("factory_test")
    except Exception:
        db.set_graph("factory_test")
    change = db.new_change()
    db.checkout(change=change)
    db.query("CREATE (:Ping {val: 1})")
    db.query("COMMIT")
    db.query("CHANGE SUBMIT")
    db.checkout()
    result = db.query("MATCH (n:Ping) RETURN n.val AS val")
    print(f"  TuringDB:  {format_result(result)}")
    change = db.new_change()
    db.checkout(change=change)
    db.query("MATCH (n:Ping) DELETE n")
    db.query("COMMIT")
    db.query("CHANGE SUBMIT")
    db.checkout()
    db.close()

    # FalkorDB
    db = get_graph_db("falkordb")
    db.query("CREATE (n:Ping {val: 1})")
    result = db.query("MATCH (n:Ping) RETURN n.val AS val")
    print(f"  FalkorDB:  {format_result(result, columns=['val'])}")
    db.query("MATCH (n:Ping) DELETE n")
    db.close()


if __name__ == "__main__":
    print("Testing Graph Database Connections")
    print("=" * 40)

    # Neo4j: uncomment only if you have Neo4j running on bolt://localhost:7687
    # try:
    #     test_neo4j()
    # except Exception as e:
    #     print(f"Neo4j error: {e}")

    try:
        test_memgraph()
    except Exception as e:
        print(f"Memgraph error: {e}")

    try:
        test_turingdb()
    except Exception as e:
        print(f"TuringDB error: {e}")

    try:
        test_falkordb()
    except Exception as e:
        print(f"FalkorDB error: {e}")

    try:
        test_factory()
    except Exception as e:
        print(f"Factory error: {e}")