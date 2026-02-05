"""
Graph Database Importer Classes
Batch import functionality for: Neo4j, Memgraph, TuringDB, FalkorDB
"""

from itertools import islice
from typing import Iterable

from tqdm import tqdm

from database.graph_db import Neo4jGraphDB, MemgraphDB, TuringDB, FalkorDB


class Neo4jBaseImporter(Neo4jGraphDB):
    """Batch importer for Neo4j."""
    
    def __init__(self):
        super().__init__()
        self.batch_size = 1000

    def batch_store(self, query: str, generator: Iterable, size: int = None, **kwargs):
        def batched(iterable, n):
            it = iter(iterable)
            while batch := list(islice(it, n)):
                yield batch

        try:
            with self._driver.session(database=self._database) as session:
                batches = batched(generator, self.batch_size)

                if size:
                    total_batches = (size + self.batch_size - 1) // self.batch_size
                    batches = tqdm(batches, total=total_batches, desc="Loading data into Neo4j...")
                else:
                    batches = tqdm(batches, desc="Loading data into Neo4j...")

                for batch in batches:
                    if not batch:
                        continue
                    session.run(query, {"batch": batch})

        except Exception as e:
            print(f"Batch insert failed: {e}")

    def create_indices(self, indices):
        for index in indices:
            with self._driver.session(database=self._database) as session:
                session.run(index)


class MemgraphBaseImporter(MemgraphDB):
    """
    Batch importer for Memgraph.
    Uses same Bolt protocol as Neo4j, with minor syntax differences.
    """
    
    def __init__(self):
        super().__init__()
        self.batch_size = 1000

    def batch_store(self, query: str, generator: Iterable, size: int = None, **kwargs):
        def batched(iterable, n):
            it = iter(iterable)
            while batch := list(islice(it, n)):
                yield batch

        try:
            with self._driver.session() as session:
                batches = batched(generator, self.batch_size)

                if size:
                    total_batches = (size + self.batch_size - 1) // self.batch_size
                    batches = tqdm(batches, total=total_batches, desc="Loading data into Memgraph...")
                else:
                    batches = tqdm(batches, desc="Loading data into Memgraph...")

                for batch in batches:
                    if not batch:
                        continue
                    session.run(query, {"batch": batch})

        except Exception as e:
            print(f"Batch insert failed: {e}")

    def create_indices(self, indices):
        """
        Create indices in Memgraph.
        Note: Memgraph index syntax differs slightly from Neo4j.
        Example: CREATE INDEX ON :Label(property)
        """
        with self._driver.session() as session:
            for index in indices:
                try:
                    session.run(index)
                except Exception as e:
                    print(f"Index creation failed: {index} - {e}")


class TuringDBBaseImporter(TuringDB):
    """
    Batch importer for TuringDB.
    TuringDB uses a versioning system with changes/commits.
    
    Note: Uses inline data in queries as TuringDB may not support 
    parameterized UNWIND with complex objects.
    """
    
    def __init__(self):
        super().__init__()
        self.batch_size = 500  # Smaller batches for inline queries

    def batch_store(self, query: str, generator: Iterable, size: int = None, 
                    auto_commit: bool = True, **kwargs):
        """
        Batch store data into TuringDB.
        
        Args:
            query: Cypher query with $batch parameter (use UNWIND $batch AS row)
            generator: Iterable of data dictionaries
            size: Total size for progress bar
            auto_commit: If True, creates a change, loads data, and commits automatically
        """
        def batched(iterable, n):
            it = iter(iterable)
            while batch := list(islice(it, n)):
                yield batch

        try:
            # TuringDB requires change/commit workflow
            if auto_commit:
                change = self.new_change()
                self.checkout(change=change)

            batches = batched(generator, self.batch_size)

            if size:
                total_batches = (size + self.batch_size - 1) // self.batch_size
                batches = tqdm(batches, total=total_batches, desc="Loading data into TuringDB...")
            else:
                batches = tqdm(batches, desc="Loading data into TuringDB...")

            for batch in batches:
                if not batch:
                    continue
                # TuringDB query execution
                # Note: Parameter passing may vary - check TuringDB SDK docs
                batch_query = self._build_batch_query(query, batch)
                self._client.query(batch_query)

            if auto_commit:
                self._client.query("COMMIT")
                self._client.query("CHANGE SUBMIT")
                self.checkout()  # Back to main

        except Exception as e:
            print(f"Batch insert failed: {e}")
            if auto_commit:
                try:
                    self.checkout()  # Try to return to main on error
                except:
                    pass

    def _build_batch_query(self, query: str, batch: list) -> str:
        """
        Build a query with inlined batch data.
        TuringDB may not support parameterized batch queries the same way Neo4j does.
        """
        # Convert batch to Cypher literal format
        batch_literal = self._to_cypher_list(batch)
        
        # Replace $batch with literal
        if "$batch" in query or "{batch}" in query:
            modified_query = query.replace("$batch", batch_literal).replace("{batch}", batch_literal)
            return modified_query
        return query

    def _to_cypher_list(self, data: list) -> str:
        """Convert a Python list of dicts to a Cypher list literal."""
        items = [self._to_cypher_map(item) for item in data]
        return "[" + ", ".join(items) + "]"

    def _to_cypher_map(self, data: dict) -> str:
        """Convert a Python dict to a Cypher map literal."""
        pairs = []
        for key, value in data.items():
            if " " in key or "-" in key or not key.isidentifier():
                cypher_key = f"`{key}`"
            else:
                cypher_key = key
            cypher_value = self._to_cypher_value(value)
            pairs.append(f"{cypher_key}: {cypher_value}")
        return "{" + ", ".join(pairs) + "}"

    def _to_cypher_value(self, value) -> str:
        """Convert a Python value to a Cypher literal."""
        if value is None:
            return "null"
        elif isinstance(value, bool):
            return "true" if value else "false"
        elif isinstance(value, (int, float)):
            return str(value)
        elif isinstance(value, str):
            escaped = value.replace("\\", "\\\\").replace("'", "\\'")
            return f"'{escaped}'"
        elif isinstance(value, list):
            return self._to_cypher_list(value)
        elif isinstance(value, dict):
            return self._to_cypher_map(value)
        else:
            escaped = str(value).replace("\\", "\\\\").replace("'", "\\'")
            return f"'{escaped}'"

    def create_indices(self, indices):
        """
        Create indices in TuringDB.
        Note: Index creation in TuringDB may require a change/commit cycle.
        """
        try:
            change = self.new_change()
            self.checkout(change=change)
            
            for index in indices:
                try:
                    self._client.query(index)
                except Exception as e:
                    print(f"Index creation failed: {index} - {e}")
            
            self._client.query("COMMIT")
            self._client.query("CHANGE SUBMIT")
            self.checkout()
            
        except Exception as e:
            print(f"Index creation failed: {e}")


class FalkorDBBaseImporter(FalkorDB):
    """
    Batch importer for FalkorDB.
    FalkorDB is Redis-based and uses openCypher.
    
    Note: FalkorDB doesn't support UNWIND with parameterized arrays of objects.
    This importer builds queries with inline data instead.
    """
    
    def __init__(self):
        super().__init__()
        self.batch_size = 1000  # Smaller batches for inline queries

    def batch_store(self, query: str, generator: Iterable, size: int = None, **kwargs):
        """
        Batch store data into FalkorDB.
        
        Args:
            query: Cypher query with $batch parameter (use UNWIND $batch AS item)
            generator: Iterable of data dictionaries
            size: Total size for progress bar
        
        Note: FalkorDB doesn't support parameterized UNWIND with complex objects.
        This method inlines the batch data directly into the query.
        """
        def batched(iterable, n):
            it = iter(iterable)
            while batch := list(islice(it, n)):
                yield batch

        try:
            batches = batched(generator, self.batch_size)

            if size:
                total_batches = (size + self.batch_size - 1) // self.batch_size
                batches = tqdm(batches, total=total_batches, desc="Loading data into FalkorDB...")
            else:
                batches = tqdm(batches, desc="Loading data into FalkorDB...")

            for batch in batches:
                if not batch:
                    continue
                
                # Build query with inline data (FalkorDB doesn't support $batch param)
                inline_query = self._build_inline_query(query, batch)
                self._graph.query(inline_query)

        except Exception as e:
            print(f"Batch insert failed: {e}")

    def _build_inline_query(self, query: str, batch: list) -> str:
        """
        Build a query with inline batch data for FalkorDB.
        
        Converts:
            UNWIND $batch AS item ...
        To:
            UNWIND [{...}, {...}] AS item ...
        """
        # Convert batch to Cypher literal format
        batch_literal = self._to_cypher_list(batch)
        
        # Replace $batch or {batch} with the literal
        inline_query = query.replace("$batch", batch_literal)
        inline_query = inline_query.replace("{batch}", batch_literal)
        
        return inline_query

    def _to_cypher_list(self, data: list) -> str:
        """
        Convert a Python list of dicts to a Cypher list literal.
        
        Example:
            [{"name": "John", "age": 30}] 
            -> [{name: 'John', age: 30}]
        """
        items = [self._to_cypher_map(item) for item in data]
        return "[" + ", ".join(items) + "]"

    def _to_cypher_map(self, data: dict) -> str:
        """
        Convert a Python dict to a Cypher map literal.
        
        Handles:
            - Strings (escaped)
            - Numbers
            - None -> null
            - Booleans
            - Keys with spaces (backtick-quoted)
        """
        pairs = []
        for key, value in data.items():
            # Quote keys with spaces or special characters
            if " " in key or "-" in key or not key.isidentifier():
                cypher_key = f"`{key}`"
            else:
                cypher_key = key
            
            cypher_value = self._to_cypher_value(value)
            pairs.append(f"{cypher_key}: {cypher_value}")
        
        return "{" + ", ".join(pairs) + "}"

    def _to_cypher_value(self, value) -> str:
        """Convert a Python value to a Cypher literal."""
        if value is None:
            return "null"
        elif isinstance(value, bool):
            return "true" if value else "false"
        elif isinstance(value, (int, float)):
            return str(value)
        elif isinstance(value, str):
            # Escape single quotes and backslashes
            escaped = value.replace("\\", "\\\\").replace("'", "\\'")
            return f"'{escaped}'"
        elif isinstance(value, list):
            return self._to_cypher_list(value)
        elif isinstance(value, dict):
            return self._to_cypher_map(value)
        else:
            # Fallback: convert to string
            escaped = str(value).replace("\\", "\\\\").replace("'", "\\'")
            return f"'{escaped}'"

    def create_indices(self, indices):
        """
        Create indices in FalkorDB.
        Example: CREATE INDEX FOR (n:Label) ON (n.property)
        Or legacy: CREATE INDEX ON :Label(property)
        """
        for index in indices:
            try:
                self._graph.query(index)
            except Exception as e:
                print(f"Index creation failed: {index} - {e}")


# Factory function for importers
def get_importer(db_type: str):
    """
    Factory function to get a graph database importer.
    
    Args:
        db_type: One of 'neo4j', 'memgraph', 'turingdb', 'falkordb'
    
    Returns:
        Importer instance
    """
    importers = {
        'neo4j': Neo4jBaseImporter,
        'memgraph': MemgraphBaseImporter,
        'turingdb': TuringDBBaseImporter,
        'falkordb': FalkorDBBaseImporter,
    }
    
    if db_type.lower() not in importers:
        raise ValueError(f"Unknown database type: {db_type}. Choose from: {list(importers.keys())}")
    
    return importers[db_type.lower()]()