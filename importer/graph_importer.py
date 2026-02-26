"""
Graph Database Importer Classes
Batch import functionality for: Neo4j, Memgraph, TuringDB, FalkorDB
"""

import re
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


# =============================================================================
# FalkorDB — Parameterized UNWIND with transparent key sanitization
# =============================================================================

class FalkorDBBaseImporter(FalkorDB):
    """
    Batch importer for FalkorDB using parameterized UNWIND queries.
    
    FalkorDB supports parameterized UNWIND ($batch), but property names
    with spaces break in parameterized mode. This importer transparently:
    
    1. Sanitizes dict keys:  'Owner First Name' -> 'Owner_First_Name'
    2. Rewrites query refs:  item.`Owner First Name` -> item.Owner_First_Name
    3. Passes as parameter:  self._graph.query(query, {'batch': data})
    
    No changes needed in caller query strings — sanitization is automatic.
    
    Performance improvement based on recommendation from FalkorDB team.
    Previous approach: inline query string building (~5s for 100K rows)
    Current approach:  parameterized UNWIND (~3s for 100K rows, ~40% faster)
    """
    
    # Precompiled regex for backtick-quoted property references in queries
    # Matches: item.`Owner First Name`, item.`Purchase Order (Contract) Number`
    _BACKTICK_REF_RE = re.compile(r'(\w+)\.`([^`]+)`')
    
    # Regex for sanitizing property names
    _SANITIZE_RE = re.compile(r'[^a-zA-Z0-9_]')
    _MULTI_UNDERSCORE_RE = re.compile(r'_+')
    
    def __init__(self):
        super().__init__()
        self.batch_size = 5000  # 5x larger batches — parameterized queries handle it

    def batch_store(self, query: str, generator: Iterable, size: int = None, **kwargs):
        """
        Batch store data into FalkorDB using parameterized UNWIND queries.
        
        Transparently sanitizes property names so callers can keep using
        backtick-quoted field references (item.`Owner First Name`) — the
        sanitization happens here, not in the query generation code.
        
        Args:
            query: Cypher query with $batch parameter (UNWIND $batch AS item ...)
            generator: Iterable of data dictionaries  
            size: Total size for progress bar
        """
        def batched(iterable, n):
            it = iter(iterable)
            while batch := list(islice(it, n)):
                yield batch

        # Rewrite query once: item.`Owner First Name` -> item.Owner_First_Name
        sanitized_query = self._sanitize_query(query)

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
                
                # Sanitize dict keys to match rewritten query
                sanitized_batch = [self._sanitize_row(row) for row in batch]
                
                # Parameterized query — no inline string building
                self._graph.query(sanitized_query, {'batch': sanitized_batch})

        except Exception as e:
            print(f"Batch insert failed: {e}")

    # -----------------------------------------------------------------
    # Key / query sanitization
    # -----------------------------------------------------------------

    @classmethod
    def _sanitize_key(cls, name: str) -> str:
        """
        Sanitize a property name for FalkorDB parameterized queries.
        
        Replaces spaces, parentheses, and other non-identifier characters
        with underscores, then collapses runs of underscores.
        
        Examples:
            'Owner First Name'                   -> 'Owner_First_Name'
            'Purchase Order (Contract) Number'   -> 'Purchase_Order_Contract_Number'
            'Address 1'                          -> 'Address_1'
            'Full or Part-Time'                  -> 'Full_or_Part_Time'
            'RECORD_ID'                          -> 'RECORD_ID' (unchanged)
        """
        sanitized = cls._SANITIZE_RE.sub('_', name)
        sanitized = cls._MULTI_UNDERSCORE_RE.sub('_', sanitized)
        return sanitized.strip('_')

    def _sanitize_row(self, row: dict) -> dict:
        """
        Sanitize all keys in a data row dict.
        
        Keys that are already clean identifiers pass through unchanged.
        Keys with spaces/special chars get sanitized to match the rewritten query.
        None values are preserved (queries use coalesce() to handle them).
        """
        sanitized = {}
        for key, value in row.items():
            clean_key = self._sanitize_key(key) if not key.isidentifier() else key
            sanitized[clean_key] = value
        return sanitized

    @classmethod
    def _sanitize_query(cls, query: str) -> str:
        """
        Rewrite backtick-quoted property references in a query to use
        sanitized (underscored) names, matching what _sanitize_row produces.
        
        Transforms:
            item.`Owner First Name`                  -> item.Owner_First_Name
            item.`Purchase Order (Contract) Number`  -> item.Purchase_Order_Contract_Number  
            coalesce(item.`Address 1`, 'Unknown')    -> coalesce(item.Address_1, 'Unknown')
        
        Non-backticked references (item.RECORD_ID, item.DATA_SOURCE) are
        left unchanged — they're already valid identifiers.
        """
        def replace_match(match):
            var_name = match.group(1)    # e.g. 'item'
            field_name = match.group(2)  # e.g. 'Owner First Name'
            sanitized = cls._sanitize_key(field_name)
            return f'{var_name}.{sanitized}'
        
        return cls._BACKTICK_REF_RE.sub(replace_match, query)

    # -----------------------------------------------------------------
    # Index creation
    # -----------------------------------------------------------------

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


# =============================================================================
# Factory
# =============================================================================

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