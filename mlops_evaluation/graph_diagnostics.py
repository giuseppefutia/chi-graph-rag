"""
Enhanced Graph Diagnostics for Full Knowledge Graph

Collects statistics from ALL entity types in the Chicago Knowledge Graph:
- People (PersonRecord -> Person)
- Organizations (Organization -> OrganizationGroup)
- Contracts (ContractRecord -> Contract, ContractRecord -> Organization via HAS_VENDOR)
- Licenses (LicenseRecord -> Organization via ORG_HAS_LICENSE)
- Cross-entity relationships (Person -> Organization, Organization cross-source overlap)

These statistics drive realistic synthetic data generation.

Usage:
    from mlops_evaluation.graph_diagnostics import GraphDiagnosticsCollector
    
    collector = GraphDiagnosticsCollector(driver, database)
    diagnostics = collector.collect_all()
    collector.save_to_json("diagnostics/graph_diagnostics.json")

Or from command line:
    python -m mlops_evaluation.graph_diagnostics \\
        --password YOUR_PASSWORD \\
        --database chicago \\
        --output diagnostics/graph_diagnostics.json
"""

import json
import logging
from typing import Dict, List, Any, Tuple, Optional
from collections import defaultdict
from dataclasses import dataclass, asdict
from datetime import datetime

logging.basicConfig(level=logging.INFO)


@dataclass
class EntityTypeStats:
    """Statistics for a single entity type."""
    entity_type: str
    total_records: int
    total_entities: int
    cluster_size_stats: Dict[str, Any]  # Summarized: count, mean, median, max, percentiles, histogram
    singleton_count: int
    singleton_rate: float
    avg_cluster_size: float
    max_cluster_size: int
    null_rates: Dict[str, float]
    common_values: Dict[str, List[Tuple[str, int]]]


@dataclass 
class CrossEntityStats:
    """Statistics for cross-entity relationships."""
    relationship_type: str
    total_relationships: int
    coverage_rate: float  # % of source entities with this relationship
    avg_per_source: float
    max_per_source: int


class GraphDiagnosticsCollector:
    """
    Collects comprehensive diagnostics from the full Knowledge Graph.
    
    Designed to extract statistics needed for realistic synthetic data generation
    across all entity types.
    """
    
    def __init__(self, driver, database: str = "neo4j"):
        """
        Initialize with Neo4j connection.
        
        Args:
            driver: Neo4j driver instance
            database: Database name
        """
        self.driver = driver
        self.database = database
        self.diagnostics: Dict[str, Any] = {}
        
        logging.info(f"GraphDiagnosticsCollector initialized for database: {database}")
    
    # =========================================================================
    # MAIN COLLECTION METHOD
    # =========================================================================
    
    def collect_all(self) -> Dict[str, Any]:
        """
        Collect diagnostics from all entity types.
        
        Returns:
            Complete diagnostics dictionary for synthetic generation
        """
        logging.info("=" * 60)
        logging.info("COLLECTING GRAPH DIAGNOSTICS")
        logging.info("=" * 60)
        
        # Step 1: Collect all primary statistics
        self.diagnostics = {
            'metadata': {
                'collected_at': datetime.now().isoformat(),
                'database': self.database,
            },
            
            # Entity-specific statistics
            'people': self._collect_people_stats(),
            'organizations': self._collect_organization_stats(),
            'contracts': self._collect_contract_stats(),
            'licenses': self._collect_license_stats(),
            
            # Cross-entity relationships
            'cross_entity': self._collect_cross_entity_stats(),
            
            # Graph-wide statistics
            'graph_structure': self._collect_graph_structure(),
            
            # Data quality sanity checks
            'sanity_checks': self._run_sanity_checks(),
        }
        
        # Step 2: Build legacy format AFTER self.diagnostics is populated
        # (these methods reference self.diagnostics.get('people', {}))
        self.diagnostics['entity_resolution'] = self._build_legacy_format()
        self.diagnostics['data_quality'] = self._build_legacy_data_quality()
        
        logging.info("=" * 60)
        logging.info("DIAGNOSTICS COLLECTION COMPLETE")
        logging.info("=" * 60)
        
        return self.diagnostics
    
    # =========================================================================
    # PEOPLE STATISTICS (PersonRecord -> Person)
    # =========================================================================
    
    def _collect_people_stats(self) -> Dict[str, Any]:
        """Collect statistics for PersonRecord -> Person entity resolution."""
        logging.info("\n--- Collecting PEOPLE statistics ---")
        
        stats = {
            'records': {},
            'entities': {},
            'clustering': {},
            'names': {},
            'cross_source': {},
        }
        
        # Record counts by source
        query = """
        MATCH (pr:PersonRecord)
        RETURN pr.source as source, count(*) as count
        """
        with self.driver.session(database=self.database) as session:
            result = session.run(query)
            stats['records']['by_source'] = {r['source']: r['count'] for r in result}
            stats['records']['total'] = sum(stats['records']['by_source'].values())
        
        logging.info(f"  PersonRecords: {stats['records']['total']:,} total")
        for source, count in stats['records']['by_source'].items():
            logging.info(f"    {source}: {count:,}")
        
        # Entity count and cluster sizes
        query = """
        MATCH (pr:PersonRecord)-[:RECORD_RESOLVED_TO]->(p:Person)
        WITH p, count(pr) as cluster_size
        RETURN collect(cluster_size) as sizes, count(p) as entity_count
        """
        with self.driver.session(database=self.database) as session:
            result = session.run(query).single()
            if result and result['sizes']:
                sizes = result['sizes']
                stats['entities']['total'] = result['entity_count']
                stats['clustering'] = self._summarize_sizes(sizes)
        
        logging.info(f"  Person entities: {stats['entities'].get('total', 0):,}")
        logging.info(f"  Singleton rate: {stats['clustering'].get('singleton_rate', 0):.1%}")
        
        # WCC vs Louvain clustering comparison
        # PersonRecords have componentId (WCC) and louvain properties
        stats['algorithm_comparison'] = self._collect_clustering_comparison(
            record_label='PersonRecord',
            entity_label='Person',
            resolution_rel='RECORD_RESOLVED_TO'
        )
        
        # Name frequencies
        stats['names']['first_names'] = self._get_top_values('PersonRecord', 'firstName', 50)
        stats['names']['last_names'] = self._get_top_values('PersonRecord', 'lastName', 50)
        stats['names']['middle_names'] = self._get_top_values('PersonRecord', 'middleName', 30)
        
        logging.info(f"  Top first name: {stats['names']['first_names'][0] if stats['names']['first_names'] else 'N/A'}")
        logging.info(f"  Top last name: {stats['names']['last_names'][0] if stats['names']['last_names'] else 'N/A'}")
        
        # Null rates
        stats['null_rates'] = self._get_null_rates('PersonRecord', [
            'firstName', 'middleName', 'lastName', 'fullName', 'employerId', 'title', 'source'
        ])
        
        logging.info(f"  Middle name null rate: {stats['null_rates'].get('middleName', 0):.1%}")
        
        # Cross-source entities
        query = """
        MATCH (pr:PersonRecord)-[:RECORD_RESOLVED_TO]->(p:Person)
        WITH p, collect(DISTINCT pr.source) as sources
        RETURN 
            sum(CASE WHEN size(sources) > 1 THEN 1 ELSE 0 END) as cross_source,
            sum(CASE WHEN size(sources) = 1 THEN 1 ELSE 0 END) as single_source,
            count(p) as total
        """
        with self.driver.session(database=self.database) as session:
            result = session.run(query).single()
            if result:
                total = result['total'] or 1
                stats['cross_source'] = {
                    'cross_source_entities': result['cross_source'] or 0,
                    'single_source_entities': result['single_source'] or 0,
                    'cross_source_ratio': (result['cross_source'] or 0) / total,
                }
        
        logging.info(f"  Cross-source ratio: {stats['cross_source'].get('cross_source_ratio', 0):.1%}")
        
        # Title distribution (for owners)
        stats['titles'] = self._get_top_values('PersonRecord', 'title', 30)
        
        return stats
    
    # =========================================================================
    # ORGANIZATION STATISTICS
    # =========================================================================
    
    def _collect_organization_stats(self) -> Dict[str, Any]:
        """Collect statistics for Organization entities."""
        logging.info("\n--- Collecting ORGANIZATION statistics ---")
        
        stats = {
            'records': {},
            'entities': {},
            'clustering': {},
            'names': {},
        }
        
        # Organization is the record layer, OrganizationGroup is the resolved entity
        org_labels = ['Organization', 'OrganizationGroup']
        
        for label in org_labels:
            query = f"MATCH (n:{label}) RETURN count(n) as count"
            with self.driver.session(database=self.database) as session:
                result = session.run(query).single()
                count = result['count'] if result else 0
                if count > 0:
                    stats['records'][label] = count
                    logging.info(f"  {label}: {count:,}")
        
        # If we have Organization entities with resolved groups
        if 'Organization' in stats['records'] or 'OrganizationGroup' in stats['records']:
            # Get cluster sizes from Organization -> OrganizationGroup
            query = """
            MATCH (o:Organization)-[:BELONGS_TO_ORG_GROUP]->(og:OrganizationGroup)
            WITH og, count(o) as cluster_size
            RETURN collect(cluster_size) as sizes, count(og) as entity_count
            """
            with self.driver.session(database=self.database) as session:
                try:
                    result = session.run(query).single()
                    if result and result['sizes']:
                        sizes = result['sizes']
                        stats['entities']['total'] = result['entity_count']
                        stats['clustering'] = self._summarize_sizes(sizes)
                except Exception as e:
                    logging.warning(f"  Could not collect Organization clustering: {e}")
            
            # WCC vs Louvain clustering comparison (if properties exist)
            stats['algorithm_comparison'] = self._collect_clustering_comparison(
                record_label='Organization',
                entity_label='OrganizationGroup',
                resolution_rel='BELONGS_TO_ORG_GROUP'
            )
        
        # Organization name patterns (property is 'name', not 'orgName')
        for label in ['Organization', 'OrganizationGroup']:
            names = self._get_top_values(label, 'name', 30)
            if names:
                stats['names'][f'{label}_name'] = names
                logging.info(f"  Found {len(names)} {label}.name values")
        
        # Null rates for organization fields (using actual property names)
        null_rates = self._get_null_rates('Organization', [
            'name', 'source', 'componentId', 'addresses', 'addressCities', 'addressStates'
        ])
        if null_rates:
            stats['null_rates'] = null_rates
        
        # Note: Production schema uses 'name' property, no separate legalName/dbaName
        # DBA variation analysis would require those fields in the source data
        
        return stats
    
    # =========================================================================
    # CONTRACT STATISTICS
    # =========================================================================
    
    def _collect_contract_stats(self) -> Dict[str, Any]:
        """Collect statistics for Contract entities."""
        logging.info("\n--- Collecting CONTRACT statistics ---")
        
        stats = {
            'records': {},
            'vendors': {},
            'departments': {},
            'contract_types': {},
        }
        
        # Total contracts and contract records
        for label in ['Contract', 'ContractRecord']:
            query = f"MATCH (c:{label}) RETURN count(c) as count"
            with self.driver.session(database=self.database) as session:
                result = session.run(query).single()
                count = result['count'] if result else 0
                if count > 0:
                    stats['records'][label] = count
                    logging.info(f"  {label}: {count:,}")
        
        if not stats['records']:
            logging.info("  No Contract/ContractRecord nodes found")
            return stats
        
        # Contracts per vendor via ContractRecord-[:HAS_VENDOR]->Organization
        query = """
        MATCH (cr:ContractRecord)-[:HAS_VENDOR]->(o:Organization)
        WITH o, count(cr) as contract_count
        RETURN collect(contract_count) as sizes, count(o) as vendor_count
        """
        with self.driver.session(database=self.database) as session:
            try:
                result = session.run(query).single()
                if result and result['sizes'] and len(result['sizes']) > 0:
                    sizes = result['sizes']
                    stats['vendors']['unique_count'] = result['vendor_count']
                    stats['vendors']['contracts_per_vendor'] = self._summarize_sizes(sizes)
                    logging.info(f"  Unique vendors: {stats['vendors']['unique_count']:,}")
                    logging.info(f"  ContractRecords/vendor: mean={stats['vendors']['contracts_per_vendor']['mean']:.1f}, max={stats['vendors']['contracts_per_vendor']['max']}")
            except Exception as e:
                logging.warning(f"  Could not collect vendor stats: {e}")
        
        # Top vendor names via ContractRecord-[:HAS_VENDOR]->Organization
        query = """
        MATCH (cr:ContractRecord)-[:HAS_VENDOR]->(o:Organization)
        RETURN o.name as name, count(cr) as count
        ORDER BY count DESC LIMIT 30
        """
        with self.driver.session(database=self.database) as session:
            try:
                result = list(session.run(query))
                if result:
                    stats['vendors']['top_names'] = [(r['name'], r['count']) for r in result if r['name']]
            except Exception:
                pass
        
        # Department distribution via ASSIGNS_CONTRACT relationship
        query = """
        MATCH (d:Department)-[:ASSIGNS_CONTRACT]->(c:Contract)
        RETURN d.name as name, count(c) as count
        ORDER BY count DESC LIMIT 50
        """
        with self.driver.session(database=self.database) as session:
            try:
                result = session.run(query)
                stats['departments']['distribution'] = [(r['name'], r['count']) for r in result if r['name']]
                if stats['departments']['distribution']:
                    logging.info(f"  Unique departments: {len(stats['departments']['distribution'])}")
            except Exception:
                pass
        
        # Contract type distribution via HAS_CONTRACT_TYPE relationship
        query = """
        MATCH (c:Contract)-[:HAS_CONTRACT_TYPE]->(ct:ContractType)
        RETURN ct.name as name, count(c) as count
        ORDER BY count DESC LIMIT 30
        """
        with self.driver.session(database=self.database) as session:
            try:
                result = session.run(query)
                stats['contract_types']['distribution'] = [(r['name'], r['count']) for r in result if r['name']]
            except Exception:
                pass
        
        return stats
    
    # =========================================================================
    # LICENSE STATISTICS
    # =========================================================================
    
    def _collect_license_stats(self) -> Dict[str, Any]:
        """Collect statistics for LicenseRecord entities."""
        logging.info("\n--- Collecting LICENSE statistics ---")
        
        stats = {
            'records': {},
            'organizations': {},
            'license_types': {},
        }
        
        # Total license records
        query = "MATCH (l:LicenseRecord) RETURN count(l) as count"
        with self.driver.session(database=self.database) as session:
            result = session.run(query).single()
            stats['records']['total'] = result['count'] if result else 0
        
        if stats['records']['total'] == 0:
            logging.info("  No LicenseRecord nodes found")
            return stats
        
        logging.info(f"  LicenseRecords: {stats['records']['total']:,}")
        
        # Licenses per organization via ORG_HAS_LICENSE relationship
        query = """
        MATCH (o:Organization)-[:ORG_HAS_LICENSE]->(l:LicenseRecord)
        WITH o, count(l) as license_count
        RETURN collect(license_count) as sizes, count(o) as org_count
        """
        with self.driver.session(database=self.database) as session:
            try:
                result = session.run(query).single()
                if result and result['sizes']:
                    sizes = result['sizes']
                    stats['organizations']['unique_count'] = result['org_count']
                    stats['organizations']['licenses_per_org'] = self._summarize_sizes(sizes)
                    logging.info(f"  Unique organizations with licenses: {stats['organizations']['unique_count']:,}")
                    logging.info(f"  Licenses/org: mean={stats['organizations']['licenses_per_org']['mean']:.1f}, max={stats['organizations']['licenses_per_org']['max']}")
            except Exception as e:
                logging.warning(f"  Could not collect org-license stats: {e}")
        
        # License type distribution via HAS_LICENSE_TYPE relationship
        # Note: LicenseType uses 'description' property, not 'name'
        query = """
        MATCH (l:LicenseRecord)-[:HAS_LICENSE_TYPE]->(lt:LicenseType)
        RETURN lt.description as name, count(l) as count
        ORDER BY count DESC LIMIT 50
        """
        with self.driver.session(database=self.database) as session:
            try:
                result = session.run(query)
                stats['license_types']['distribution'] = [(r['name'], r['count']) for r in result if r['name']]
                logging.info(f"  License types: {len(stats['license_types'].get('distribution', []))}")
            except Exception:
                pass
        
        return stats
    
    # =========================================================================
    # CROSS-ENTITY STATISTICS
    # =========================================================================
    
    def _collect_cross_entity_stats(self) -> Dict[str, Any]:
        """Collect statistics about relationships between entity types."""
        logging.info("\n--- Collecting CROSS-ENTITY statistics ---")
        
        stats = {
            'person_to_org': {},
            'contract_to_org': {},
            'license_to_org': {},
        }
        
        # PersonRecord -> Organization (via employerId)
        query = """
        MATCH (pr:PersonRecord)
        WHERE pr.employerId IS NOT NULL
        WITH count(pr) as with_employer, 
             count(DISTINCT pr.employerId) as unique_employers
        MATCH (pr2:PersonRecord)
        WITH with_employer, unique_employers, count(pr2) as total
        RETURN with_employer, unique_employers, total,
               with_employer * 1.0 / total as coverage_rate
        """
        with self.driver.session(database=self.database) as session:
            try:
                result = session.run(query).single()
                if result:
                    stats['person_to_org'] = {
                        'records_with_employer': result['with_employer'],
                        'unique_employers_referenced': result['unique_employers'],
                        'total_person_records': result['total'],
                        'employer_coverage_rate': result['coverage_rate'],
                    }
                    logging.info(f"  Person->Org coverage: {stats['person_to_org']['employer_coverage_rate']:.1%}")
            except Exception as e:
                logging.warning(f"  Could not collect person-org stats: {e}")
        
        # Check for explicit WORKS_FOR_ORG relationships
        query = """
        MATCH (p:Person)-[r:WORKS_FOR_ORG]->(o:Organization)
        RETURN count(r) as rel_count, count(DISTINCT p) as person_count, count(DISTINCT o) as org_count
        """
        with self.driver.session(database=self.database) as session:
            try:
                result = session.run(query).single()
                if result and result['rel_count'] > 0:
                    stats['person_to_org']['explicit_relationships'] = {
                        'total': result['rel_count'],
                        'unique_people': result['person_count'],
                        'unique_orgs': result['org_count'],
                    }
                    logging.info(f"  Explicit WORKS_FOR_ORG relationships: {result['rel_count']:,}")
            except Exception:
                pass
        
        # ContractRecord -> Organization (via HAS_VENDOR)
        query = """
        MATCH (cr:ContractRecord)-[:HAS_VENDOR]->(o:Organization)
        RETURN count(*) as rel_count, count(DISTINCT cr) as contracts, count(DISTINCT o) as orgs
        """
        with self.driver.session(database=self.database) as session:
            try:
                result = session.run(query).single()
                if result and result['rel_count'] > 0:
                    stats['contract_to_org'] = {
                        'total_relationships': result['rel_count'],
                        'contract_records_linked': result['contracts'],
                        'orgs_linked': result['orgs'],
                    }
                    logging.info(f"  ContractRecord->Org relationships: {result['rel_count']:,}")
            except Exception:
                pass
        
        # Organization -> LicenseRecord (via ORG_HAS_LICENSE)
        query = """
        MATCH (o:Organization)-[:ORG_HAS_LICENSE]->(l:LicenseRecord)
        RETURN count(*) as rel_count, count(DISTINCT l) as licenses, count(DISTINCT o) as orgs
        """
        with self.driver.session(database=self.database) as session:
            try:
                result = session.run(query).single()
                if result and result['rel_count'] > 0:
                    stats['license_to_org'] = {
                        'total_relationships': result['rel_count'],
                        'licenses_linked': result['licenses'],
                        'orgs_linked': result['orgs'],
                    }
                    logging.info(f"  Org->License relationships: {result['rel_count']:,}")
            except Exception:
                pass
        
        # Cross-source organization overlap (OrganizationGroups with BOTH contract orgs AND license orgs)
        # Organizations from different sources are linked via OrganizationGroup resolution
        query = """
        MATCH (cr:ContractRecord)-[:HAS_VENDOR]->(o1:Organization)-[:BELONGS_TO_ORG_GROUP]->(og:OrganizationGroup)
        WITH collect(DISTINCT og) as contract_org_groups
        MATCH (o2:Organization)-[:ORG_HAS_LICENSE]->(l:LicenseRecord)
        MATCH (o2)-[:BELONGS_TO_ORG_GROUP]->(og2:OrganizationGroup)
        WITH contract_org_groups, collect(DISTINCT og2) as license_org_groups
        WITH contract_org_groups, license_org_groups,
             [x IN contract_org_groups WHERE x IN license_org_groups] as overlap
        RETURN size(contract_org_groups) as vendor_count,
               size(license_org_groups) as license_org_count,
               size(overlap) as overlap_count
        """
        with self.driver.session(database=self.database) as session:
            try:
                result = session.run(query).single()
                if result and result['vendor_count'] > 0:
                    stats['org_source_overlap'] = {
                        'contract_vendor_groups': result['vendor_count'],
                        'license_org_groups': result['license_org_count'],
                        'org_groups_in_both': result['overlap_count'],
                        'overlap_rate_contracts': result['overlap_count'] / result['vendor_count'] if result['vendor_count'] > 0 else 0,
                        'overlap_rate_licenses': result['overlap_count'] / result['license_org_count'] if result['license_org_count'] > 0 else 0,
                    }
                    logging.info(f"  OrganizationGroup cross-source overlap: {stats['org_source_overlap']['org_groups_in_both']} groups in both")
            except Exception as e:
                logging.warning(f"  Could not compute org overlap: {e}")
        
        return stats
    
    # =========================================================================
    # GRAPH STRUCTURE STATISTICS
    # =========================================================================
    
    def _collect_graph_structure(self) -> Dict[str, Any]:
        """Collect overall graph structure statistics."""
        logging.info("\n--- Collecting GRAPH STRUCTURE statistics ---")
        
        stats = {
            'node_counts': {},
            'relationship_counts': {},
        }
        
        # Node counts by label
        query = """
        CALL db.labels() YIELD label
        CALL apoc.cypher.run('MATCH (n:`' + label + '`) RETURN count(n) as count', {}) YIELD value
        RETURN label, value.count as count
        ORDER BY value.count DESC
        """
        with self.driver.session(database=self.database) as session:
            try:
                result = session.run(query)
                for record in result:
                    stats['node_counts'][record['label']] = record['count']
                logging.info(f"  Node labels: {len(stats['node_counts'])}")
            except Exception:
                # Fallback if APOC not available
                query = "CALL db.labels() YIELD label RETURN label"
                result = session.run(query)
                for record in result:
                    label = record['label']
                    count_query = f"MATCH (n:`{label}`) RETURN count(n) as count"
                    count_result = session.run(count_query).single()
                    stats['node_counts'][label] = count_result['count'] if count_result else 0
        
        # Relationship counts by type
        query = """
        CALL db.relationshipTypes() YIELD relationshipType
        CALL apoc.cypher.run('MATCH ()-[r:`' + relationshipType + '`]->() RETURN count(r) as count', {}) YIELD value
        RETURN relationshipType, value.count as count
        ORDER BY value.count DESC
        """
        with self.driver.session(database=self.database) as session:
            try:
                result = session.run(query)
                for record in result:
                    stats['relationship_counts'][record['relationshipType']] = record['count']
                logging.info(f"  Relationship types: {len(stats['relationship_counts'])}")
            except Exception:
                # Fallback
                query = "CALL db.relationshipTypes() YIELD relationshipType RETURN relationshipType"
                result = session.run(query)
                for record in result:
                    rel_type = record['relationshipType']
                    count_query = f"MATCH ()-[r:`{rel_type}`]->() RETURN count(r) as count"
                    count_result = session.run(count_query).single()
                    stats['relationship_counts'][rel_type] = count_result['count'] if count_result else 0
        
        return stats
    
    # =========================================================================
    # HELPER METHODS
    # =========================================================================
    
    def _get_top_values(self, label: str, property: str, limit: int = 50) -> List[Tuple[str, int]]:
        """Get top values for a property with their frequencies."""
        query = f"""
        MATCH (n:{label})
        WHERE n.{property} IS NOT NULL AND n.{property} <> ''
        RETURN n.{property} as value, count(*) as freq
        ORDER BY freq DESC
        LIMIT $limit
        """
        
        results = []
        with self.driver.session(database=self.database) as session:
            try:
                for record in session.run(query, {'limit': limit}):
                    results.append((record['value'], record['freq']))
            except Exception:
                pass  # Property might not exist
        
        return results
    
    def _get_null_rates(self, label: str, properties: List[str]) -> Dict[str, float]:
        """Get null rates for specified properties."""
        null_rates = {}
        
        # First get total count
        query = f"MATCH (n:{label}) RETURN count(n) as total"
        with self.driver.session(database=self.database) as session:
            try:
                result = session.run(query).single()
                total = result['total'] if result else 0
            except Exception:
                return null_rates
        
        if total == 0:
            return null_rates
        
        for prop in properties:
            query = f"""
            MATCH (n:{label})
            WHERE n.{prop} IS NULL OR n.{prop} = ''
            RETURN count(n) as null_count
            """
            with self.driver.session(database=self.database) as session:
                try:
                    result = session.run(query).single()
                    null_count = result['null_count'] if result else 0
                    null_rates[prop] = null_count / total
                except Exception:
                    pass  # Property might not exist
        
        return null_rates
    
    def _collect_clustering_comparison(
        self,
        record_label: str,
        entity_label: str,
        resolution_rel: str,
    ) -> Dict[str, Any]:
        """
        Compare WCC (componentId) vs Louvain clustering on the same records.
        
        Records may have 'componentId' (WCC cluster index) and 'louvain'
        (Louvain community index) properties. This method:
        1. Computes cluster size distributions for each algorithm
        2. Measures fragmentation: how many Louvain communities per WCC component
        3. Identifies which algorithm aligns with actual resolution
        
        Args:
            record_label: Node label for records (e.g., 'PersonRecord', 'Organization')
            entity_label: Node label for resolved entities (e.g., 'Person', 'OrganizationGroup')
            resolution_rel: Relationship type for resolution (e.g., 'RECORD_RESOLVED_TO')
            
        Returns:
            Comparison statistics dict
        """
        logging.info(f"  Comparing WCC vs Louvain on {record_label}...")
        
        comparison = {}
        
        # --- Check which properties exist ---
        has_wcc = False
        has_louvain = False
        
        for prop, key in [('componentId', 'wcc'), ('louvain', 'louvain')]:
            query = f"""
            MATCH (r:{record_label})
            WHERE r.{prop} IS NOT NULL
            RETURN count(r) as cnt
            LIMIT 1
            """
            with self.driver.session(database=self.database) as session:
                try:
                    result = session.run(query).single()
                    if result and result['cnt'] > 0:
                        if key == 'wcc':
                            has_wcc = True
                        else:
                            has_louvain = True
                except Exception:
                    pass
        
        comparison['properties_found'] = {
            'componentId_wcc': has_wcc,
            'louvain': has_louvain,
        }
        
        if not has_wcc and not has_louvain:
            logging.info(f"    No componentId or louvain properties found on {record_label}")
            return comparison
        
        # --- WCC cluster size distribution ---
        if has_wcc:
            query = f"""
            MATCH (r:{record_label})
            WHERE r.componentId IS NOT NULL
            WITH r.componentId as comp, count(r) as cluster_size
            RETURN collect(cluster_size) as sizes, count(comp) as cluster_count
            """
            with self.driver.session(database=self.database) as session:
                try:
                    result = session.run(query).single()
                    if result and result['sizes']:
                        comparison['wcc'] = self._summarize_sizes(result['sizes'])
                        comparison['wcc']['cluster_count'] = result['cluster_count']
                        logging.info(
                            f"    WCC: {result['cluster_count']:,} clusters, "
                            f"max={comparison['wcc']['max']}, "
                            f"singleton_rate={comparison['wcc']['singleton_rate']:.1%}"
                        )
                except Exception as e:
                    logging.warning(f"    Could not collect WCC stats: {e}")
        
        # --- Louvain cluster size distribution ---
        if has_louvain:
            query = f"""
            MATCH (r:{record_label})
            WHERE r.louvain IS NOT NULL
            WITH r.louvain as comm, count(r) as cluster_size
            RETURN collect(cluster_size) as sizes, count(comm) as cluster_count
            """
            with self.driver.session(database=self.database) as session:
                try:
                    result = session.run(query).single()
                    if result and result['sizes']:
                        comparison['louvain'] = self._summarize_sizes(result['sizes'])
                        comparison['louvain']['cluster_count'] = result['cluster_count']
                        logging.info(
                            f"    Louvain: {result['cluster_count']:,} clusters, "
                            f"max={comparison['louvain']['max']}, "
                            f"singleton_rate={comparison['louvain']['singleton_rate']:.1%}"
                        )
                except Exception as e:
                    logging.warning(f"    Could not collect Louvain stats: {e}")
        
        # --- Fragmentation: Louvain communities per WCC component ---
        if has_wcc and has_louvain:
            query = f"""
            MATCH (r:{record_label})
            WHERE r.componentId IS NOT NULL AND r.louvain IS NOT NULL
            WITH r.componentId as comp, count(DISTINCT r.louvain) as louvain_count,
                 count(r) as comp_size
            RETURN collect(louvain_count) as frag_sizes,
                   count(comp) as total_components,
                   sum(CASE WHEN louvain_count > 1 THEN 1 ELSE 0 END) as fragmented_components
            """
            with self.driver.session(database=self.database) as session:
                try:
                    result = session.run(query).single()
                    if result and result['frag_sizes']:
                        frag_sizes = result['frag_sizes']
                        comparison['fragmentation'] = {
                            'total_wcc_components': result['total_components'],
                            'wcc_components_with_multiple_louvain': result['fragmented_components'],
                            'fragmentation_rate': round(
                                result['fragmented_components'] / max(result['total_components'], 1), 4
                            ),
                            'louvain_per_wcc': self._summarize_sizes(frag_sizes),
                        }
                        logging.info(
                            f"    Fragmentation: {result['fragmented_components']:,}/{result['total_components']:,} "
                            f"WCC components split by Louvain "
                            f"(max {comparison['fragmentation']['louvain_per_wcc']['max']} communities in one WCC)"
                        )
                except Exception as e:
                    logging.warning(f"    Could not collect fragmentation stats: {e}")
            
            # --- Top fragmented WCC components (the most interesting ones) ---
            query = f"""
            MATCH (r:{record_label})
            WHERE r.componentId IS NOT NULL AND r.louvain IS NOT NULL
            WITH r.componentId as comp, 
                 count(DISTINCT r.louvain) as louvain_count,
                 count(r) as comp_size
            WHERE louvain_count > 1
            RETURN comp, comp_size, louvain_count
            ORDER BY comp_size DESC
            LIMIT 10
            """
            with self.driver.session(database=self.database) as session:
                try:
                    result = list(session.run(query))
                    if result:
                        comparison['top_fragmented_components'] = [
                            {
                                'wcc_component': r['comp'],
                                'wcc_size': r['comp_size'],
                                'louvain_communities': r['louvain_count'],
                            }
                            for r in result
                        ]
                except Exception as e:
                    logging.warning(f"    Could not collect top fragmented components: {e}")
        
        # --- Resolution alignment: does actual clustering match WCC or Louvain? ---
        # Per-entity purity: for each resolved entity with >1 record, check if all
        # its records share the same componentId (WCC-pure) or louvain (Louvain-pure).
        # This is O(n) in records, not O(n^2) in pairs.
        query = f"""
        MATCH (r:{record_label})-[:{resolution_rel}]->(e:{entity_label})
        WHERE r.componentId IS NOT NULL AND r.louvain IS NOT NULL
        WITH e,
             collect(DISTINCT r.componentId) as wcc_ids,
             collect(DISTINCT r.louvain) as louvain_ids,
             count(r) as entity_size
        WHERE entity_size > 1
        RETURN count(e) as multi_record_entities,
               sum(CASE WHEN size(wcc_ids) = 1 THEN 1 ELSE 0 END) as wcc_pure,
               sum(CASE WHEN size(louvain_ids) = 1 THEN 1 ELSE 0 END) as louvain_pure,
               sum(CASE WHEN size(wcc_ids) = 1 AND size(louvain_ids) = 1 THEN 1 ELSE 0 END) as both_pure
        """
        with self.driver.session(database=self.database) as session:
            try:
                result = session.run(query).single()
                if result and result['multi_record_entities'] and result['multi_record_entities'] > 0:
                    total = result['multi_record_entities']
                    comparison['resolution_alignment'] = {
                        'multi_record_entities': total,
                        'wcc_pure_rate': round(result['wcc_pure'] / total, 4),
                        'louvain_pure_rate': round(result['louvain_pure'] / total, 4),
                        'both_pure_rate': round(result['both_pure'] / total, 4),
                        'wcc_pure': result['wcc_pure'],
                        'louvain_pure': result['louvain_pure'],
                    }
                    logging.info(
                        f"    Resolution alignment ({total:,} multi-record entities): "
                        f"WCC-pure={result['wcc_pure']/total:.1%}, "
                        f"Louvain-pure={result['louvain_pure']/total:.1%}"
                    )
            except Exception as e:
                logging.warning(f"    Could not compute resolution alignment: {e}")
        
        return comparison
    
    def _summarize_sizes(self, sizes: List[int]) -> Dict[str, Any]:
        """
        Summarize a list of sizes into compact statistics for JSON output.
        
        Replaces storing raw arrays (which can be 50,000+ elements) with a
        compact summary that retains all information needed for synthetic
        data generation: percentiles, histogram buckets, and descriptive stats.
        
        Args:
            sizes: Raw list of integer sizes (e.g., cluster sizes, counts per entity)
            
        Returns:
            Compact dictionary with descriptive stats, percentiles, and distribution
        """
        if not sizes:
            return {}
        
        sorted_sizes = sorted(sizes)
        n = len(sorted_sizes)
        
        def percentile(p):
            """Compute p-th percentile (0-100) using nearest-rank method."""
            idx = max(0, min(n - 1, int(p / 100.0 * n)))
            return sorted_sizes[idx]
        
        summary = {
            # Descriptive statistics
            'count': n,
            'sum': sum(sorted_sizes),
            'mean': round(sum(sorted_sizes) / n, 3),
            'median': sorted_sizes[n // 2],
            'min': sorted_sizes[0],
            'max': sorted_sizes[-1],
            
            # Percentiles (critical for realistic synthetic generation)
            'percentiles': {
                'p10': percentile(10),
                'p25': percentile(25),
                'p50': percentile(50),
                'p75': percentile(75),
                'p90': percentile(90),
                'p95': percentile(95),
                'p99': percentile(99),
            },
            
            # Histogram buckets (for distribution matching)
            'histogram': self._compute_size_distribution(sizes),
        }
        
        # Singleton stats (important for ER)
        singleton_count = sum(1 for s in sorted_sizes if s == 1)
        summary['singleton_count'] = singleton_count
        summary['singleton_rate'] = round(singleton_count / n, 4)
        
        # Top-heavy tail: sizes that appear more than once, sorted desc
        # (useful for generating realistic large clusters)
        from collections import Counter
        size_freq = Counter(sorted_sizes)
        # Only include sizes > 5 to keep compact; these are the "interesting" large clusters
        large_sizes = {str(s): f for s, f in size_freq.items() if s > 5}
        if large_sizes:
            summary['large_cluster_sizes'] = dict(
                sorted(large_sizes.items(), key=lambda x: int(x[0]), reverse=True)[:20]
            )
        
        return summary
    
    def _compute_size_distribution(self, sizes: List[int]) -> Dict[str, Any]:
        """Compute size distribution buckets."""
        if not sizes:
            return {}
        
        distribution = {
            'size_1': sum(1 for s in sizes if s == 1),
            'size_2': sum(1 for s in sizes if s == 2),
            'size_3': sum(1 for s in sizes if s == 3),
            'size_4_5': sum(1 for s in sizes if 4 <= s <= 5),
            'size_6_10': sum(1 for s in sizes if 6 <= s <= 10),
            'size_11_plus': sum(1 for s in sizes if s > 10),
        }
        
        total = len(sizes)
        distribution['percentages'] = {
            k: round(v / total, 4) for k, v in distribution.items() if k != 'percentages'
        }
        
        return distribution
    
    # =========================================================================
    # SANITY CHECKS
    # =========================================================================
    
    def _run_sanity_checks(self) -> Dict[str, Any]:
        """
        Run sanity checks to flag data quality issues and ER characteristics.
        
        These checks help identify properties of the graph that are important
        for understanding ER behavior and for synthetic data generation.
        
        Note: Person resolution uses WCC (Weakly Connected Components), so
        large clusters are an expected characteristic of the algorithm when
        similarity edges form long transitive chains.
        """
        logging.info("\n--- Running SANITY CHECKS ---")
        
        checks = {
            'warnings': [],
            'person_wcc_large_clusters': {},
            'name_case_variations': {},
            'multi_vendor_contracts': {},
        }
        
        # --- Check 1: Person WCC large clusters ---
        # WCC produces large clusters when similarity edges form transitive chains.
        # This is expected behavior, but useful to quantify for synthetic generation.
        query = """
        MATCH (pr:PersonRecord)-[:RECORD_RESOLVED_TO]->(p:Person)
        WITH p, count(pr) as cluster_size
        WHERE cluster_size > 50
        RETURN p.name as name, cluster_size
        ORDER BY cluster_size DESC
        LIMIT 20
        """
        with self.driver.session(database=self.database) as session:
            try:
                result = list(session.run(query))
                if result:
                    total_records = sum(r['cluster_size'] for r in result)
                    checks['person_wcc_large_clusters'] = {
                        'count': len(result),
                        'total_records_absorbed': total_records,
                        'top_clusters': [
                            {'name': r['name'], 'size': r['cluster_size']}
                            for r in result
                        ],
                    }
                    checks['warnings'].append(
                        f"WCC CHARACTERISTIC: {len(result)} Person clusters with >50 records "
                        f"(largest: {result[0]['cluster_size']:,}). "
                        f"Common with high-frequency names in WCC-based resolution."
                    )
                    logging.info(f"  Person large WCC clusters (>50): {len(result)} found")
            except Exception as e:
                logging.warning(f"  Could not check person large clusters: {e}")
        
        # --- Check 2: First name case variations ---
        query = """
        MATCH (pr:PersonRecord)
        WHERE pr.firstName IS NOT NULL
        WITH toUpper(pr.firstName) as normalized, 
             collect(DISTINCT pr.firstName) as variants
        WHERE size(variants) > 1
        RETURN normalized, variants
        ORDER BY size(variants) DESC
        LIMIT 15
        """
        with self.driver.session(database=self.database) as session:
            try:
                result = list(session.run(query))
                if result:
                    checks['name_case_variations'] = {
                        'count': len(result),
                        'examples': [
                            {'normalized': r['normalized'], 'variants': r['variants'][:5]}
                            for r in result[:10]
                        ],
                    }
                    if len(result) > 5:
                        checks['warnings'].append(
                            f"DATA QUALITY: {len(result)}+ first names have case variations "
                            f"(e.g., MICHAEL vs Michael) -- consider normalizing before ER"
                        )
                    logging.info(f"  First name case variations: {len(result)}")
            except Exception as e:
                logging.warning(f"  Could not check name case variations: {e}")
        
        # --- Check 3: ContractRecords with multiple vendors ---
        query = """
        MATCH (cr:ContractRecord)-[:HAS_VENDOR]->(o:Organization)
        WITH cr, count(o) as vendor_count
        WHERE vendor_count > 1
        RETURN count(cr) as multi_vendor_count, max(vendor_count) as max_vendors
        """
        with self.driver.session(database=self.database) as session:
            try:
                result = session.run(query).single()
                if result and result['multi_vendor_count'] and result['multi_vendor_count'] > 0:
                    checks['multi_vendor_contracts'] = {
                        'count': result['multi_vendor_count'],
                        'max_vendors_per_contract': result['max_vendors'],
                    }
                    logging.info(f"  ContractRecords with >1 vendor: {result['multi_vendor_count']:,}")
                else:
                    logging.info(f"  ContractRecords with >1 vendor: 0 (OK)")
            except Exception as e:
                logging.warning(f"  Could not check multi-vendor contracts: {e}")
        
        # --- Summary ---
        logging.info(f"  Total warnings: {len(checks['warnings'])}")
        for w in checks['warnings']:
            logging.warning(f"  [!] {w}")
        
        return checks
    
    # =========================================================================
    # LEGACY FORMAT (backward compatibility with synthetic_data_generator.py)
    # =========================================================================
    
    def _build_legacy_format(self) -> Dict[str, Any]:
        """Build legacy entity_resolution format for backward compatibility."""
        people = self.diagnostics.get('people', {})
        clustering = people.get('clustering', {})
        
        return {
            'cluster_size_stats': {
                'count': clustering.get('count', 0),
                'mean': clustering.get('mean', 0),
                'median': clustering.get('median', 0),
                'max': clustering.get('max', 0),
                'singleton_rate': clustering.get('singleton_rate', 0),
                'percentiles': clustering.get('percentiles', {}),
                'histogram': clustering.get('histogram', {}),
            },
            'common_names': {
                'first_names': people.get('names', {}).get('first_names', []),
                'last_names': people.get('names', {}).get('last_names', []),
            },
            'cross_source_metrics': people.get('cross_source', {}),
        }
    
    def _build_legacy_data_quality(self) -> Dict[str, Any]:
        """Build legacy data_quality format for backward compatibility."""
        people = self.diagnostics.get('people', {})
        null_rates = people.get('null_rates', {})
        
        return {
            'records_with_first_name': 1.0 - null_rates.get('firstName', 0),
            'records_with_last_name': 1.0 - null_rates.get('lastName', 0),
            'records_with_middle_name': 1.0 - null_rates.get('middleName', 0),
            'records_with_employer_id': 1.0 - null_rates.get('employerId', 0),
        }
    
    # =========================================================================
    # OUTPUT METHODS
    # =========================================================================
    
    def save_to_json(self, filepath: str):
        """Save diagnostics to JSON file."""
        if not self.diagnostics:
            self.collect_all()
        
        with open(filepath, 'w') as f:
            json.dump(self.diagnostics, f, indent=2, default=str)
        
        logging.info(f"Diagnostics saved to {filepath}")
    
    def print_summary(self):
        """Print human-readable summary."""
        if not self.diagnostics:
            self.collect_all()
        
        print("\n" + "=" * 70)
        print("GRAPH DIAGNOSTICS SUMMARY")
        print("=" * 70)
        
        # People
        people = self.diagnostics.get('people', {})
        print(f"\nPEOPLE:")
        print(f"  PersonRecords: {people.get('records', {}).get('total', 0):,}")
        print(f"  Person entities: {people.get('entities', {}).get('total', 0):,}")
        print(f"  Singleton rate: {people.get('clustering', {}).get('singleton_rate', 0):.1%}")
        print(f"  Cross-source ratio: {people.get('cross_source', {}).get('cross_source_ratio', 0):.1%}")
        
        algo = people.get('algorithm_comparison', {})
        if algo.get('wcc') or algo.get('louvain'):
            print(f"  Algorithm comparison:")
            if algo.get('wcc'):
                wcc = algo['wcc']
                print(f"    WCC:     {wcc.get('cluster_count', '?'):,} clusters, max={wcc.get('max', '?'):,}, singleton={wcc.get('singleton_rate', 0):.1%}")
            if algo.get('louvain'):
                louv = algo['louvain']
                print(f"    Louvain: {louv.get('cluster_count', '?'):,} clusters, max={louv.get('max', '?'):,}, singleton={louv.get('singleton_rate', 0):.1%}")
            frag = algo.get('fragmentation', {})
            if frag:
                print(f"    Fragmentation: {frag.get('wcc_components_with_multiple_louvain', 0):,} WCC components split by Louvain ({frag.get('fragmentation_rate', 0):.1%})")
                lp = frag.get('louvain_per_wcc', {})
                if lp:
                    print(f"    Louvain/WCC: mean={lp.get('mean', 0):.1f}, max={lp.get('max', 0)}")
            align = algo.get('resolution_alignment', {})
            if align:
                print(f"    Resolution alignment ({align.get('multi_record_entities', 0):,} multi-record entities): "
                      f"WCC-pure={align.get('wcc_pure_rate', 0):.1%}, "
                      f"Louvain-pure={align.get('louvain_pure_rate', 0):.1%}")
        
        names = people.get('names', {})
        if names.get('first_names'):
            print(f"  Top first names: {[n for n,_ in names['first_names'][:5]]}")
        if names.get('last_names'):
            print(f"  Top last names: {[n for n,_ in names['last_names'][:5]]}")
        
        # Organizations
        orgs = self.diagnostics.get('organizations', {})
        print(f"\nORGANIZATIONS:")
        for label, count in orgs.get('records', {}).items():
            print(f"  {label}: {count:,}")
        org_clustering = orgs.get('clustering', {})
        if org_clustering:
            print(f"  Singleton rate: {org_clustering.get('singleton_rate', 0):.1%}")
            print(f"  Avg cluster size: {org_clustering.get('mean', 0):.3f}")
            print(f"  Max cluster size: {org_clustering.get('max', 0)}")
        if orgs.get('dba_variation_rate'):
            print(f"  DBA variation rate: {orgs['dba_variation_rate']:.1%}")
        
        # Contracts
        contracts = self.diagnostics.get('contracts', {})
        contract_count = contracts.get('records', {}).get('Contract', 0) or contracts.get('records', {}).get('ContractRecord', 0)
        if contract_count > 0:
            print(f"\nCONTRACTS:")
            for label, count in contracts.get('records', {}).items():
                print(f"  {label}: {count:,}")
            print(f"  Unique vendors: {contracts.get('vendors', {}).get('unique_count', 0):,}")
            cpv = contracts.get('vendors', {}).get('contracts_per_vendor', {})
            if cpv:
                print(f"  Contracts/vendor: mean={cpv.get('mean', 0):.1f}, max={cpv.get('max', 0)}")
        
        # Licenses
        licenses = self.diagnostics.get('licenses', {})
        if licenses.get('records', {}).get('total', 0) > 0:
            print(f"\nLICENSES:")
            print(f"  Total: {licenses['records']['total']:,}")
            print(f"  Unique orgs: {licenses.get('organizations', {}).get('unique_count', 0):,}")
            lpo = licenses.get('organizations', {}).get('licenses_per_org', {})
            if lpo:
                print(f"  Licenses/org: mean={lpo.get('mean', 0):.1f}, max={lpo.get('max', 0)}")
            if licenses.get('organizations', {}).get('dba_variation_rate'):
                print(f"  DBA variation rate: {licenses['organizations']['dba_variation_rate']:.1%}")
        
        # Cross-entity
        cross = self.diagnostics.get('cross_entity', {})
        print(f"\nCROSS-ENTITY:")
        if cross.get('person_to_org', {}).get('employer_coverage_rate'):
            print(f"  Person->Org coverage: {cross['person_to_org']['employer_coverage_rate']:.1%}")
        if cross.get('person_to_org', {}).get('explicit_relationships', {}).get('total'):
            print(f"  WORKS_FOR_ORG relationships: {cross['person_to_org']['explicit_relationships']['total']:,}")
        if cross.get('contract_to_org', {}).get('total_relationships'):
            print(f"  ContractRecord->Org (HAS_VENDOR): {cross['contract_to_org']['total_relationships']:,}")
        if cross.get('license_to_org', {}).get('total_relationships'):
            print(f"  Org->License relationships: {cross['license_to_org']['total_relationships']:,}")
        if cross.get('org_source_overlap', {}).get('org_groups_in_both'):
            print(f"  Contract/License OrgGroup overlap: {cross['org_source_overlap']['org_groups_in_both']} groups in both")
        
        # Graph structure
        structure = self.diagnostics.get('graph_structure', {})
        print(f"\nGRAPH STRUCTURE:")
        print(f"  Node types: {len(structure.get('node_counts', {}))}")
        print(f"  Relationship types: {len(structure.get('relationship_counts', {}))}")
        
        total_nodes = sum(structure.get('node_counts', {}).values())
        total_rels = sum(structure.get('relationship_counts', {}).values())
        print(f"  Total nodes: {total_nodes:,}")
        print(f"  Total relationships: {total_rels:,}")
        
        # Sanity checks
        checks = self.diagnostics.get('sanity_checks', {})
        warnings = checks.get('warnings', [])
        if warnings:
            print(f"\n[!] NOTES ({len(warnings)}):")
            for w in warnings:
                print(f"  - {w}")
        
        wcc = checks.get('person_wcc_large_clusters', {})
        if wcc.get('top_clusters'):
            print(f"\n  Person WCC large clusters (>50 records):")
            for c in wcc['top_clusters'][:5]:
                print(f"    {c['name']}: {c['size']:,} records")
        
        print("=" * 70)


# =============================================================================
# STANDALONE USAGE
# =============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Collect diagnostics from full Knowledge Graph for synthetic data generation"
    )
    parser.add_argument('--uri', default='bolt://localhost:7687',
                        help='Neo4j URI')
    parser.add_argument('--user', default='neo4j',
                        help='Neo4j username')
    parser.add_argument('--password', required=True,
                        help='Neo4j password')
    parser.add_argument('--database', default='neo4j',
                        help='Database name')
    parser.add_argument('--output', default='diagnostics/graph_diagnostics.json',
                        help='Output JSON file path')
    
    args = parser.parse_args()
    
    from neo4j import GraphDatabase
    import os
    
    # Create output directory if needed
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    
    # Connect and collect
    driver = GraphDatabase.driver(args.uri, auth=(args.user, args.password))
    
    try:
        collector = GraphDiagnosticsCollector(driver, args.database)
        collector.collect_all()
        collector.print_summary()
        collector.save_to_json(args.output)
    finally:
        driver.close()