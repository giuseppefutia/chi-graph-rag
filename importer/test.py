"""
Example: Batch importing data into all graph databases.
Demonstrates using the same data pipeline with different backends.
"""

from importer.graph_importer import (
    Neo4jBaseImporter,
    MemgraphBaseImporter,
    TuringDBBaseImporter,
    FalkorDBBaseImporter,
    get_importer
)


# Sample data generator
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
    for i in range(count):
        yield {
            "from_id": i,
            "to_id": random.randint(0, count - 1),
            "since": 2000 + (i % 24)
        }


# =============================================================================
# Neo4j Import Example
# =============================================================================
def import_to_neo4j(num_people: int = 1000):
    """Import data into Neo4j."""
    importer = Neo4jBaseImporter()
    importer.batch_size = 500
    
    # Create indices first
    indices = [
        "CREATE INDEX person_id IF NOT EXISTS FOR (p:Person) ON (p.id)",
        "CREATE INDEX person_name IF NOT EXISTS FOR (p:Person) ON (p.name)",
    ]
    importer.create_indices(indices)
    
    # Import nodes
    node_query = """
    UNWIND $batch AS row
    CREATE (p:Person {id: row.id, name: row.name, age: row.age, city: row.city})
    """
    importer.batch_store(node_query, generate_people(num_people), size=num_people)
    
    # Import relationships
    rel_query = """
    UNWIND $batch AS row
    MATCH (a:Person {id: row.from_id}), (b:Person {id: row.to_id})
    CREATE (a)-[:KNOWS {since: row.since}]->(b)
    """
    importer.batch_store(rel_query, generate_relationships(num_people), size=num_people)
    
    importer.close()
    print("Neo4j import complete!")


# =============================================================================
# Memgraph Import Example
# =============================================================================
def import_to_memgraph(num_people: int = 1000):
    """Import data into Memgraph."""
    importer = MemgraphBaseImporter()
    importer.batch_size = 500
    
    # Create indices (Memgraph syntax)
    indices = [
        "CREATE INDEX ON :Person(id)",
        "CREATE INDEX ON :Person(name)",
    ]
    importer.create_indices(indices)
    
    # Import nodes
    node_query = """
    UNWIND $batch AS row
    CREATE (p:Person {id: row.id, name: row.name, age: row.age, city: row.city})
    """
    importer.batch_store(node_query, generate_people(num_people), size=num_people)
    
    # Import relationships
    rel_query = """
    UNWIND $batch AS row
    MATCH (a:Person {id: row.from_id}), (b:Person {id: row.to_id})
    CREATE (a)-[:KNOWS {since: row.since}]->(b)
    """
    importer.batch_store(rel_query, generate_relationships(num_people), size=num_people)
    
    importer.close()
    print("Memgraph import complete!")


# =============================================================================
# TuringDB Import Example
# =============================================================================
def import_to_turingdb(num_people: int = 1000):
    """
    Import data into TuringDB.
    Note: TuringDB uses a versioning system - data is loaded within a change context.
    """
    importer = TuringDBBaseImporter()
    importer.batch_size = 500
    
    # Ensure graph exists
    try:
        importer.create_graph("import_test")
    except:
        importer.set_graph("import_test")
    
    # Import nodes (auto_commit=True handles the change/commit cycle)
    node_query = """
    UNWIND $batch AS row
    CREATE (p:Person {id: row.id, name: row.name, age: row.age, city: row.city})
    """
    importer.batch_store(node_query, generate_people(num_people), size=num_people, auto_commit=True)
    
    # Import relationships in a separate change
    rel_query = """
    UNWIND $batch AS row
    MATCH (a:Person {id: row.from_id}), (b:Person {id: row.to_id})
    CREATE (a)-[:KNOWS {since: row.since}]->(b)
    """
    importer.batch_store(rel_query, generate_relationships(num_people), size=num_people, auto_commit=True)
    
    importer.close()
    print("TuringDB import complete!")


# =============================================================================
# FalkorDB Import Example
# =============================================================================
def import_to_falkordb(num_people: int = 1000):
    """Import data into FalkorDB."""
    importer = FalkorDBBaseImporter()
    importer.batch_size = 500
    
    # Select/create graph
    importer.select_graph("import_test")
    
    # Create indices (FalkorDB syntax)
    indices = [
        "CREATE INDEX FOR (p:Person) ON (p.id)",
        "CREATE INDEX FOR (p:Person) ON (p.name)",
    ]
    importer.create_indices(indices)
    
    # Import nodes
    node_query = """
    UNWIND $batch AS row
    CREATE (p:Person {id: row.id, name: row.name, age: row.age, city: row.city})
    """
    importer.batch_store(node_query, generate_people(num_people), size=num_people)
    
    # Import relationships
    rel_query = """
    UNWIND $batch AS row
    MATCH (a:Person {id: row.from_id}), (b:Person {id: row.to_id})
    CREATE (a)-[:KNOWS {since: row.since}]->(b)
    """
    importer.batch_store(rel_query, generate_relationships(num_people), size=num_people)
    
    importer.close()
    print("FalkorDB import complete!")


# =============================================================================
# Using the Factory Pattern
# =============================================================================
def import_using_factory(db_type: str, num_people: int = 1000):
    """
    Generic import using factory pattern.
    Note: Index syntax varies by database, so this is simplified.
    """
    importer = get_importer(db_type)
    importer.batch_size = 500
    
    node_query = """
    UNWIND $batch AS row
    CREATE (p:Person {id: row.id, name: row.name, age: row.age, city: row.city})
    """
    
    kwargs = {}
    if db_type == 'turingdb':
        kwargs['auto_commit'] = True
    
    importer.batch_store(node_query, generate_people(num_people), size=num_people, **kwargs)
    importer.close()
    
    print(f"{db_type} import complete!")


if __name__ == "__main__":
    import sys
    
    # Default to small dataset for testing
    num_records = 100
    
    if len(sys.argv) > 1:
        db = sys.argv[1].lower()
        if db == 'neo4j':
            import_to_neo4j(num_records)
        elif db == 'memgraph':
            import_to_memgraph(num_records)
        elif db == 'turingdb':
            import_to_turingdb(num_records)
        elif db == 'falkordb':
            import_to_falkordb(num_records)
        elif db == 'all':
            import_to_neo4j(num_records)
            import_to_memgraph(num_records)
            import_to_turingdb(num_records)
            import_to_falkordb(num_records)
        else:
            print(f"Unknown database: {db}")
            print("Usage: python example_import.py [neo4j|memgraph|turingdb|falkordb|all]")
    else:
        print("Usage: python example_import.py [neo4j|memgraph|turingdb|falkordb|all]")
        print("\nExample: python example_import.py neo4j")