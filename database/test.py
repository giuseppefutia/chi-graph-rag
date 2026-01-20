"""
Example usage for all graph databases.
Make sure docker-compose is running and dependencies are installed.
"""

from graph_db import Neo4jGraphDB, MemgraphDB, TuringDB, FalkorDB, get_graph_db


def test_neo4j():
    """Test Neo4j connection and basic query."""
    print("\n=== Neo4j ===")
    with Neo4jGraphDB() as db:
        # Create a node
        db.query("CREATE (n:Person {name: 'Alice'}) RETURN n")
        
        # Query nodes
        result = db.query("MATCH (n:Person) RETURN n.name AS name")
        print(f"Neo4j result: {result}")
        
        # Cleanup
        db.query("MATCH (n:Person {name: 'Alice'}) DELETE n")


def test_memgraph():
    """Test Memgraph connection and basic query."""
    print("\n=== Memgraph ===")
    with MemgraphDB() as db:
        # Create a node
        db.query("CREATE (n:Person {name: 'Bob'}) RETURN n")
        
        # Query nodes
        result = db.query("MATCH (n:Person) RETURN n.name AS name")
        print(f"Memgraph result: {result}")
        
        # Cleanup
        db.query("MATCH (n:Person {name: 'Bob'}) DELETE n")


def test_turingdb():
    """Test TuringDB connection and basic query."""
    print("\n=== TuringDB ===")
    with TuringDB() as db:
        # Create graph if needed
        try:
            db.create_graph("test_graph")
        except Exception:
            db.set_graph("test_graph")
        
        # Create a change, add data, commit
        change = db.new_change()
        db.checkout(change=change)
        db.query("CREATE (n:Person {name: 'Charlie'})")
        db.query("COMMIT")
        db.query("CHANGE SUBMIT")
        
        # Checkout to main and query
        db.checkout()
        result = db.query("MATCH (n:Person) RETURN n")
        print(f"TuringDB result: {result}")


def test_falkordb():
    """Test FalkorDB connection and basic query."""
    print("\n=== FalkorDB ===")
    with FalkorDB() as db:
        # Create a node
        db.query("CREATE (n:Person {name: 'Diana'})")
        
        # Query nodes
        result = db.query("MATCH (n:Person) RETURN n")
        print(f"FalkorDB result: {result}")
        
        # Cleanup
        db.query("MATCH (n:Person {name: 'Diana'}) DELETE n")


def test_factory():
    """Test the factory function."""
    print("\n=== Factory Pattern ===")
    
    # Get Neo4j via factory
    db = get_graph_db('neo4j')
    result = db.query("RETURN 'Hello from Neo4j' AS message")
    print(f"Factory (neo4j): {result}")
    db.close()
    
    # Get Memgraph via factory
    db = get_graph_db('memgraph')
    result = db.query("RETURN 'Hello from Memgraph' AS message")
    print(f"Factory (memgraph): {result}")
    db.close()


if __name__ == "__main__":
    print("Testing Graph Database Connections")
    print("=" * 40)
    
    # Uncomment the tests you want to run
    # (make sure the corresponding service is running)
    
    try:
        test_neo4j()
    except Exception as e:
        print(f"Neo4j error: {e}")
    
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