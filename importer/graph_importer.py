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
    
    IMPORTANT: TuringDB does NOT support UNWIND or list literals.
    This importer executes individual queries per row, replacing
    'row.property' references with inlined values.
    
    Accepts the same UNWIND-style queries as other importers for API
    consistency, but strips the UNWIND and executes the body per row.
    """
    
    def __init__(self):
        super().__init__()
        self.batch_size = 500

    def batch_store(self, query: str, generator: Iterable, size: int = None, 
                    auto_commit: bool = True, **kwargs):
        """
        Batch store data into TuringDB.
        
        Accepts UNWIND-style queries for compatibility with other importers,
        but executes them row-by-row with inlined values.
        
        Args:
            query: Cypher query (UNWIND $batch AS row ... or direct per-row query)
            generator: Iterable of data dictionaries
            size: Total size for progress bar
            auto_commit: If True, creates a change, loads data, and commits automatically
        """
        try:
            # TuringDB requires change/commit workflow
            if auto_commit:
                change = self.new_change()
                self.checkout(change=change)

            # Extract the query body after UNWIND ... AS <var>
            query_body, row_var = self._extract_unwind_body(query)

            if size:
                items = tqdm(generator, total=size, desc="Loading data into TuringDB...")
            else:
                items = tqdm(generator, desc="Loading data into TuringDB...")

            for row in items:
                row_query = self._inline_row(query_body, row, row_var)
                self._client.query(row_query)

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

    def _extract_unwind_body(self, query: str):
        """
        Extract the body of an UNWIND query and the row variable name.
        
        Input:  'UNWIND $batch AS row CREATE (p:Person {name: row.name})'
        Output: ('CREATE (p:Person {name: row.name})', 'row')
        
        If no UNWIND is present, returns the query as-is with 'item' as default.
        """
        import re
        
        # Match: UNWIND <anything> AS <variable>
        pattern = r'(?i)\s*UNWIND\s+\S+\s+AS\s+(\w+)\s*'
        match = re.match(pattern, query.strip())
        
        if match:
            row_var = match.group(1)
            body = query.strip()[match.end():]
            return body, row_var
        
        return query, "item"

    def _inline_row(self, query_body: str, row: dict, row_var: str) -> str:
        """
        Replace all 'row_var.key' and 'row_var.`key`' references in the query
        with the actual inlined values from the row dict.
        """
        import re
        result = query_body

        # First handle backtick-quoted keys: row.`Key With Spaces`
        def replace_backtick(match):
            key = match.group(1)
            if key in row:
                return self._to_cypher_value(row[key])
            return match.group(0)  # Leave unchanged if key not found

        result = re.sub(
            rf'{re.escape(row_var)}\.`([^`]+)`',
            replace_backtick,
            result
        )

        # Then handle regular keys: row.name, row.age
        # Sort keys by length (longest first) to avoid partial replacements
        sorted_keys = sorted(row.keys(), key=len, reverse=True)
        for key in sorted_keys:
            if key.isidentifier():
                pattern = rf'{re.escape(row_var)}\.{re.escape(key)}\b'
                replacement = self._to_cypher_value(row[key])
                result = re.sub(pattern, replacement, result)

        # TuringDB: remove SET clauses with null values (not supported)
        result = re.sub(r'\bSET\s+\S+\s*=\s*null\b', '', result, flags=re.IGNORECASE)
        # Clean up extra whitespace left behind
        result = re.sub(r'\n\s*\n', '\n', result)

        return result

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
            items = [self._to_cypher_value(v) for v in value]
            return "[" + ", ".join(items) + "]"
        elif isinstance(value, dict):
            pairs = []
            for k, v in value.items():
                cypher_key = f"`{k}`" if not k.isidentifier() else k
                pairs.append(f"{cypher_key}: {self._to_cypher_value(v)}")
            return "{" + ", ".join(pairs) + "}"
        else:
            escaped = str(value).replace("\\", "\\\\").replace("'", "\\'")
            return f"'{escaped}'"

    def create_indices(self, indices):
        """
        Create indices in TuringDB.
        Note: Index creation in TuringDB requires a change/commit cycle.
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
    Improved batch importer for FalkorDB.
    
    Uses parameterized UNWIND queries with {id, props} data structure
    instead of building inline query strings.
    
    Key improvements over inline approach:
    - Parameterized queries: faster, safer (no injection), less memory
    - SET += operator: bulk property assignment in one operation
    - Batch size 5000: 10x larger batches with parameterized queries
    - Type conversion: numeric strings -> int/float during batch prep
    - None skipping: removed from props dicts (not converted to 'null')
    - Fallback handling: retries items individually if a batch fails
    
    Note: FalkorDB has issues with property names containing spaces when
    using SET += with parameterized queries. Property names are automatically
    sanitized by replacing spaces with underscores in _clean_batch.
    
    Importers using this class should provide pre-structured batch data.
    See owners.py, employees.py, contracts.py for the {id, props} pattern.
    """
    
    def __init__(self):
        super().__init__()
        self.batch_size = 5000  # 10x larger batches with parameterized queries

    def batch_store(self, query: str, generator: Iterable, size: int = None, **kwargs):
        """
        Batch store data into FalkorDB using parameterized UNWIND queries.
        
        Args:
            query: Cypher query with $batch parameter (use UNWIND $batch AS item)
            generator: Iterable of data dictionaries (pre-structured by importer)
            size: Total size for progress bar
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
                
                # Clean batch data (remove Nones from nested dicts, convert types)
                cleaned = self._clean_batch(batch)
                
                try:
                    self._graph.query(query, {'batch': cleaned})
                except Exception as e:
                    print(f"Batch failed: {e}")
                    print("Falling back to individual queries...")
                    self._fallback_individual(query, cleaned)

        except Exception as e:
            print(f"Batch insert failed: {e}")

    def _clean_batch(self, batch: list) -> list:
        """
        Clean batch data for FalkorDB parameterized queries.
        
        - Removes None values from nested 'props' dicts (SET += can't handle nulls)
        - Converts numeric strings to int/float
        - Sanitizes property names in nested dicts (spaces -> underscores)
        - Preserves top-level structure (id fields, nested dict keys)
        """
        cleaned = []
        for item in batch:
            cleaned_item = {}
            for key, value in item.items():
                if isinstance(value, dict):
                    # Nested props dict: remove Nones, convert types, sanitize keys
                    cleaned_item[key] = {
                        self._sanitize_key(k): self._convert_value(v)
                        for k, v in value.items()
                        if v is not None
                    }
                elif value is not None:
                    cleaned_item[key] = self._convert_value(value)
                # Top-level None values are kept as-is (some queries check for them)
            cleaned.append(cleaned_item)
        return cleaned

    @staticmethod
    def _sanitize_key(name: str) -> str:
        """
        Sanitize property name for FalkorDB SET += compatibility.
        FalkorDB has issues with spaces in property names in parameterized maps.
        """
        return name.replace(' ', '_').replace('-', '_')

    @staticmethod
    def _convert_value(value):
        """Convert string numbers to actual numeric types for better performance."""
        if isinstance(value, str):
            # Integer check
            if value.isdigit():
                return int(value)
            # Negative integer check
            if value.startswith('-') and value[1:].isdigit():
                return int(value)
            # Float check
            try:
                if '.' in value:
                    return float(value)
            except (ValueError, TypeError):
                pass
        return value

    def _fallback_individual(self, query: str, batch: list):
        """Insert items individually if a batch fails."""
        succeeded = 0
        failed = 0
        for item in batch:
            try:
                self._graph.query(query, {'batch': [item]})
                succeeded += 1
            except Exception as e:
                failed += 1
                if failed <= 3:  # Only log first few failures
                    print(f"  Individual insert failed: {e}")
        if failed > 3:
            print(f"  ... and {failed - 3} more failures")
        print(f"  Fallback: {succeeded} succeeded, {failed} failed")

    def create_indices(self, indices):
        """
        Create indices in FalkorDB.
        
        IMPORTANT: Create indices BEFORE loading data for better performance.
        """
        for index in indices:
            try:
                self._graph.query(index)
            except Exception as e:
                error_msg = str(e).lower()
                if any(kw in error_msg for kw in ['already exists', 'equivalent', 'already indexed']):
                    pass  # Silently skip existing indices
                else:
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