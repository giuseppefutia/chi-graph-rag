"""
Enhanced Graph Diagnostics for Full Knowledge Graph

Collects statistics from ALL entity types in the Chicago Knowledge Graph:
- People (PersonRecord â†’ Person)
- Organizations (OrgRecord â†’ Organization/OrganizationGroup)
- Contracts (Contract â†’ Vendor)
- Licenses (License â†’ Organization)
- Cross-entity relationships (Person â†” Organization)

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
    cluster_sizes: List[int]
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
            
            # Legacy format for backward compatibility with existing synthetic_data_generator.py
            'entity_resolution': self._build_legacy_format(),
            'data_quality': self._build_legacy_data_quality(),
        }
        
        logging.info("=" * 60)
        logging.info("DIAGNOSTICS COLLECTION COMPLETE")
        logging.info("=" * 60)
        
        return self.diagnostics
    
    # =========================================================================
    # PEOPLE STATISTICS (PersonRecord â†’ Person)
    # =========================================================================
    
    def _collect_people_stats(self) -> Dict[str, Any]:
        """Collect statistics for PersonRecord â†’ Person entity resolution."""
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
            if result:
                sizes = result['sizes']
                stats['entities']['total'] = result['entity_count']
                stats['clustering']['sizes'] = sizes
                stats['clustering']['singleton_count'] = sum(1 for s in sizes if s == 1)
                stats['clustering']['singleton_rate'] = stats['clustering']['singleton_count'] / len(sizes) if sizes else 0
                stats['clustering']['avg_size'] = sum(sizes) / len(sizes) if sizes else 0
                stats['clustering']['max_size'] = max(sizes) if sizes else 0
                stats['clustering']['size_distribution'] = self._compute_size_distribution(sizes)
        
        logging.info(f"  Person entities: {stats['entities'].get('total', 0):,}")
        logging.info(f"  Singleton rate: {stats['clustering'].get('singleton_rate', 0):.1%}")
        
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
            # (Organization is the record layer, OrganizationGroup is the resolved entity) â†’ Organization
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
                        stats['clustering']['sizes'] = sizes
                        stats['clustering']['singleton_rate'] = sum(1 for s in sizes if s == 1) / len(sizes)
                        stats['clustering']['avg_size'] = sum(sizes) / len(sizes)
                        stats['clustering']['max_size'] = max(sizes)
                        stats['clustering']['size_distribution'] = self._compute_size_distribution(sizes)
                except Exception as e:
                    logging.warning(f"  Could not collect Organization clustering: {e}")
        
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
                    stats['vendors']['contracts_per_vendor'] = {
                        'sizes': sizes,
                        'mean': sum(sizes) / len(sizes),
                        'median': sorted(sizes)[len(sizes)//2],
                        'max': max(sizes),
                        'distribution': self._compute_size_distribution(sizes),
                    }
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
                    stats['organizations']['licenses_per_org'] = {
                        'sizes': sizes,
                        'mean': sum(sizes) / len(sizes),
                        'median': sorted(sizes)[len(sizes)//2],
                        'max': max(sizes),
                        'distribution': self._compute_size_distribution(sizes),
                    }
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
        
        # PersonRecord â†’ Organization (via employerId)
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
                    logging.info(f"  Personâ†’Org coverage: {stats['person_to_org']['employer_coverage_rate']:.1%}")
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
            k: v / total for k, v in distribution.items() if k != 'percentages'
        }
        
        return distribution
    
    # =========================================================================
    # LEGACY FORMAT (backward compatibility with synthetic_data_generator.py)
    # =========================================================================
    
    def _build_legacy_format(self) -> Dict[str, Any]:
        """Build legacy entity_resolution format for backward compatibility."""
        people = self.diagnostics.get('people', {})
        
        return {
            'cluster_sizes': people.get('clustering', {}).get('sizes', []),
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