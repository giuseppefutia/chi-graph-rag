"""
Cross-Entity Dependency Handler

Manages cascading updates between entity types in the Knowledge Graph.
When one entity type is updated, this handler determines which other
entity types need re-processing.

Entity Dependency Graph:
    Licenses ───▶ Organization ◀─── Contracts
                      │                  │
                      │ employer         │ vendor/dept
                      ▼                  ▼
                    Person           Department

Cascade Rules:
    1. New PersonRecords with employerId → may need Org re-clustering
    2. New Organizations → may need Person-Org link updates
    3. New Contracts → may create Orgs (vendors) and Departments
    4. Org re-clustering → may affect Person disambiguation (if employer used as signal)

Usage:
    from mlops_evaluation.cross_entity_handler import CrossEntityDependencyHandler
    
    handler = CrossEntityDependencyHandler(driver, database="chicago")
    
    # After importing new person records
    affected = handler.get_affected_entities_after_person_import(new_record_ids)
    
    # Check what needs updating
    if affected['organizations']['needs_update']:
        # Re-run org clustering
        pass
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set
from enum import Enum

logging.basicConfig(level=logging.INFO)


class EntityType(Enum):
    """Entity types in the Knowledge Graph."""
    PERSON = "person"
    ORGANIZATION = "organization"
    DEPARTMENT = "department"
    CONTRACT = "contract"
    LICENSE = "license"


@dataclass
class AffectedEntityReport:
    """Report of entities affected by an update."""
    entity_type: EntityType
    needs_update: bool = False
    affected_count: int = 0
    affected_ids: Set[str] = field(default_factory=set)
    reason: str = ""
    priority: int = 0  # Higher = process first
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'entity_type': self.entity_type.value,
            'needs_update': self.needs_update,
            'affected_count': self.affected_count,
            'affected_ids': list(self.affected_ids)[:100],  # Limit for JSON
            'reason': self.reason,
            'priority': self.priority,
        }


@dataclass
class CascadeAnalysis:
    """Complete analysis of cascade effects from an update."""
    trigger_entity: EntityType
    trigger_count: int
    affected_entities: Dict[EntityType, AffectedEntityReport] = field(default_factory=dict)
    total_affected: int = 0
    recommended_order: List[EntityType] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'trigger_entity': self.trigger_entity.value,
            'trigger_count': self.trigger_count,
            'total_affected': self.total_affected,
            'recommended_order': [e.value for e in self.recommended_order],
            'affected_entities': {
                k.value: v.to_dict() for k, v in self.affected_entities.items()
            },
        }


class CrossEntityDependencyHandler:
    """
    Handles cross-entity dependencies and cascade effects.
    
    Determines which entity types need re-processing when another
    entity type is updated.
    """
    
    def __init__(self, driver, database: str = "neo4j"):
        """
        Initialize handler.
        
        Args:
            driver: Neo4j driver instance
            database: Database name
        """
        self._driver = driver
        self._database = database
        
        # Define dependency graph
        # Key = entity type, Value = list of (dependent_type, relationship_path, threshold)
        self.dependencies = {
            EntityType.PERSON: [
                (EntityType.ORGANIZATION, "employerId", 0.1),  # If >10% of orgs affected
            ],
            EntityType.ORGANIZATION: [
                (EntityType.PERSON, "WORKS_FOR_ORG", 0.05),  # If >5% of persons affected
                (EntityType.DEPARTMENT, "ORG_HAS_DEPT", 0.1),
            ],
            EntityType.CONTRACT: [
                (EntityType.ORGANIZATION, "vendor", 0.1),
                (EntityType.DEPARTMENT, "department", 0.1),
            ],
            EntityType.LICENSE: [
                (EntityType.ORGANIZATION, "ORG_HAS_LICENSE", 0.1),
            ],
            EntityType.DEPARTMENT: [
                (EntityType.ORGANIZATION, "ORG_HAS_DEPT", 0.1),
            ],
        }
    
    def _run_query(self, query: str, params: Dict = None) -> List[Dict]:
        """Run a Cypher query."""
        with self._driver.session(database=self._database) as session:
            result = session.run(query, params or {})
            return [dict(record) for record in result]
    
    def _run_single(self, query: str, params: Dict = None) -> Optional[Dict]:
        """Run a query and return single result."""
        results = self._run_query(query, params)
        return results[0] if results else None
    
    # =========================================================================
    # Person → Organization Dependencies
    # =========================================================================
    
    def analyze_person_to_org_impact(
        self,
        new_person_record_ids: Optional[List[str]] = None
    ) -> AffectedEntityReport:
        """
        Analyze impact of new person records on organizations.
        
        When new PersonRecords arrive with employerId, they may:
        1. Reference new organizations (need to create)
        2. Reference existing organizations (may need re-linking)
        3. Affect organization clustering (if same employer used in clustering)
        
        Args:
            new_person_record_ids: IDs of newly imported records (or None for all NewRecord)
            
        Returns:
            Report of affected organizations
        """
        if new_person_record_ids:
            # Query for specific records
            query = """
            MATCH (pr:PersonRecord)
            WHERE pr.id IN $ids AND pr.employerId IS NOT NULL
            WITH DISTINCT pr.employerId as empId
            OPTIONAL MATCH (o:Organization {id: empId})
            RETURN 
                count(DISTINCT empId) as total_employers,
                count(DISTINCT o) as existing_orgs,
                collect(DISTINCT empId) as employer_ids
            """
            result = self._run_single(query, {'ids': new_person_record_ids})
        else:
            # Query for NewRecord labeled nodes
            query = """
            MATCH (pr:PersonRecord:NewRecord)
            WHERE pr.employerId IS NOT NULL
            WITH DISTINCT pr.employerId as empId
            OPTIONAL MATCH (o:Organization {id: empId})
            RETURN 
                count(DISTINCT empId) as total_employers,
                count(DISTINCT o) as existing_orgs,
                collect(DISTINCT empId) as employer_ids
            """
            result = self._run_single(query)
        
        if not result:
            return AffectedEntityReport(
                entity_type=EntityType.ORGANIZATION,
                needs_update=False,
                reason="No employer references found in new records"
            )
        
        total_employers = result['total_employers']
        existing_orgs = result['existing_orgs']
        new_orgs = total_employers - existing_orgs
        employer_ids = set(result['employer_ids'] or [])
        
        # Get total org count for threshold calculation
        total_query = "MATCH (o:Organization) RETURN count(o) as count"
        total_result = self._run_single(total_query)
        total_orgs = total_result['count'] if total_result else 1
        
        impact_ratio = total_employers / total_orgs if total_orgs > 0 else 0
        
        needs_update = new_orgs > 0 or impact_ratio > 0.1
        
        return AffectedEntityReport(
            entity_type=EntityType.ORGANIZATION,
            needs_update=needs_update,
            affected_count=total_employers,
            affected_ids=employer_ids,
            reason=f"New employers: {new_orgs}, Existing affected: {existing_orgs}, Impact: {impact_ratio:.1%}",
            priority=2 if new_orgs > 0 else 1,
        )
    
    # =========================================================================
    # Organization → Person Dependencies
    # =========================================================================
    
    def analyze_org_to_person_impact(
        self,
        changed_org_ids: Optional[List[str]] = None
    ) -> AffectedEntityReport:
        """
        Analyze impact of organization changes on persons.
        
        When organizations are re-clustered, it may affect:
        1. Person-Org links (WORKS_FOR_ORG relationships)
        2. Person disambiguation (if employer is used as a signal)
        
        Args:
            changed_org_ids: IDs of organizations that changed clusters
            
        Returns:
            Report of affected persons
        """
        if changed_org_ids:
            query = """
            MATCH (p:Person)-[:WORKS_FOR_ORG]->(o:Organization)
            WHERE o.id IN $ids
            RETURN 
                count(DISTINCT p) as affected_persons,
                collect(DISTINCT p.clusterId) as person_cluster_ids
            """
            result = self._run_single(query, {'ids': changed_org_ids})
        else:
            # Check organizations that changed cluster assignment
            query = """
            MATCH (o:Organization)
            WHERE o:AffectedOrg OR o:NewOrg
            MATCH (p:Person)-[:WORKS_FOR_ORG]->(o)
            RETURN 
                count(DISTINCT p) as affected_persons,
                collect(DISTINCT p.clusterId) as person_cluster_ids
            """
            result = self._run_single(query)
        
        if not result:
            return AffectedEntityReport(
                entity_type=EntityType.PERSON,
                needs_update=False,
                reason="No person-org links affected"
            )
        
        affected_persons = result['affected_persons']
        person_clusters = set(result['person_cluster_ids'] or [])
        
        # Get total for threshold
        total_query = "MATCH (p:Person) RETURN count(p) as count"
        total_result = self._run_single(total_query)
        total_persons = total_result['count'] if total_result else 1
        
        impact_ratio = affected_persons / total_persons if total_persons > 0 else 0
        
        # Person re-clustering is expensive, only recommend if significant impact
        needs_update = impact_ratio > 0.05
        
        return AffectedEntityReport(
            entity_type=EntityType.PERSON,
            needs_update=needs_update,
            affected_count=affected_persons,
            affected_ids=person_clusters,
            reason=f"Persons linked to changed orgs: {affected_persons}, Impact: {impact_ratio:.1%}",
            priority=1,  # Lower priority than org updates
        )
    
    # =========================================================================
    # Contract → Organization/Department Dependencies
    # =========================================================================
    
    def analyze_contract_impact(
        self,
        new_contract_ids: Optional[List[str]] = None
    ) -> Dict[EntityType, AffectedEntityReport]:
        """
        Analyze impact of new contracts on organizations and departments.
        
        New contracts may:
        1. Create new vendors (Organization nodes)
        2. Create new departments
        3. Require organization re-clustering
        4. Require department re-clustering
        
        Returns:
            Dict with reports for Organization and Department
        """
        results = {}
        
        # Check vendor (organization) impact
        if new_contract_ids:
            vendor_query = """
            MATCH (c:ContractRecord)
            WHERE c.id IN $ids AND c.vendorId IS NOT NULL
            WITH DISTINCT c.vendorId as vendorId
            OPTIONAL MATCH (o:Organization {id: vendorId})
            RETURN 
                count(DISTINCT vendorId) as total_vendors,
                count(DISTINCT o) as existing_vendors,
                collect(DISTINCT vendorId) as vendor_ids
            """
            vendor_result = self._run_single(vendor_query, {'ids': new_contract_ids})
        else:
            vendor_query = """
            MATCH (c:ContractRecord:NewRecord)
            WHERE c.vendorId IS NOT NULL
            WITH DISTINCT c.vendorId as vendorId
            OPTIONAL MATCH (o:Organization {id: vendorId})
            RETURN 
                count(DISTINCT vendorId) as total_vendors,
                count(DISTINCT o) as existing_vendors,
                collect(DISTINCT vendorId) as vendor_ids
            """
            vendor_result = self._run_single(vendor_query)
        
        if vendor_result:
            new_vendors = vendor_result['total_vendors'] - vendor_result['existing_vendors']
            results[EntityType.ORGANIZATION] = AffectedEntityReport(
                entity_type=EntityType.ORGANIZATION,
                needs_update=new_vendors > 0,
                affected_count=vendor_result['total_vendors'],
                affected_ids=set(vendor_result['vendor_ids'] or []),
                reason=f"New vendors: {new_vendors}, Existing: {vendor_result['existing_vendors']}",
                priority=2,
            )
        
        # Check department impact
        if new_contract_ids:
            dept_query = """
            MATCH (c:ContractRecord)
            WHERE c.id IN $ids AND c.departmentName IS NOT NULL
            WITH DISTINCT c.departmentName as deptName
            OPTIONAL MATCH (d:Department {name: deptName})
            RETURN 
                count(DISTINCT deptName) as total_depts,
                count(DISTINCT d) as existing_depts,
                collect(DISTINCT deptName) as dept_names
            """
            dept_result = self._run_single(dept_query, {'ids': new_contract_ids})
        else:
            dept_query = """
            MATCH (c:ContractRecord:NewRecord)
            WHERE c.departmentName IS NOT NULL
            WITH DISTINCT c.departmentName as deptName
            OPTIONAL MATCH (d:Department {name: deptName})
            RETURN 
                count(DISTINCT deptName) as total_depts,
                count(DISTINCT d) as existing_depts,
                collect(DISTINCT deptName) as dept_names
            """
            dept_result = self._run_single(dept_query)
        
        if dept_result:
            new_depts = dept_result['total_depts'] - dept_result['existing_depts']
            results[EntityType.DEPARTMENT] = AffectedEntityReport(
                entity_type=EntityType.DEPARTMENT,
                needs_update=new_depts > 0,
                affected_count=dept_result['total_depts'],
                affected_ids=set(dept_result['dept_names'] or []),
                reason=f"New departments: {new_depts}, Existing: {dept_result['existing_depts']}",
                priority=2,
            )
        
        return results
    
    # =========================================================================
    # License → Organization Dependencies
    # =========================================================================
    
    def analyze_license_impact(
        self,
        new_license_ids: Optional[List[str]] = None
    ) -> AffectedEntityReport:
        """
        Analyze impact of new licenses on organizations.
        
        New licenses may:
        1. Create new organizations
        2. Add new addresses to existing organizations
        3. Require organization re-clustering
        """
        if new_license_ids:
            query = """
            MATCH (l:LicenseRecord)
            WHERE l.id IN $ids AND l.businessId IS NOT NULL
            WITH DISTINCT l.businessId as bizId
            OPTIONAL MATCH (o:Organization {id: bizId})
            RETURN 
                count(DISTINCT bizId) as total_orgs,
                count(DISTINCT o) as existing_orgs,
                collect(DISTINCT bizId) as org_ids
            """
            result = self._run_single(query, {'ids': new_license_ids})
        else:
            query = """
            MATCH (l:LicenseRecord:NewRecord)
            WHERE l.businessId IS NOT NULL
            WITH DISTINCT l.businessId as bizId
            OPTIONAL MATCH (o:Organization {id: bizId})
            RETURN 
                count(DISTINCT bizId) as total_orgs,
                count(DISTINCT o) as existing_orgs,
                collect(DISTINCT bizId) as org_ids
            """
            result = self._run_single(query)
        
        if not result:
            return AffectedEntityReport(
                entity_type=EntityType.ORGANIZATION,
                needs_update=False,
                reason="No organization references in licenses"
            )
        
        new_orgs = result['total_orgs'] - result['existing_orgs']
        
        return AffectedEntityReport(
            entity_type=EntityType.ORGANIZATION,
            needs_update=new_orgs > 0 or result['existing_orgs'] > 0,
            affected_count=result['total_orgs'],
            affected_ids=set(result['org_ids'] or []),
            reason=f"New orgs: {new_orgs}, Existing affected: {result['existing_orgs']}",
            priority=2,
        )
    
    # =========================================================================
    # Full Cascade Analysis
    # =========================================================================
    
    def analyze_cascade(
        self,
        trigger_entity: EntityType,
        new_record_ids: Optional[List[str]] = None
    ) -> CascadeAnalysis:
        """
        Perform full cascade analysis after an entity update.
        
        Args:
            trigger_entity: The entity type that was updated
            new_record_ids: IDs of new/updated records
            
        Returns:
            Complete cascade analysis with recommended processing order
        """
        analysis = CascadeAnalysis(
            trigger_entity=trigger_entity,
            trigger_count=len(new_record_ids) if new_record_ids else 0,
        )
        
        if trigger_entity == EntityType.PERSON:
            # Person update → check Organization impact
            org_impact = self.analyze_person_to_org_impact(new_record_ids)
            analysis.affected_entities[EntityType.ORGANIZATION] = org_impact
            
            if org_impact.needs_update:
                # If orgs need update, check if that cascades to persons
                # (This creates a loop check - we only do it once)
                pass
        
        elif trigger_entity == EntityType.ORGANIZATION:
            # Org update → check Person impact
            person_impact = self.analyze_org_to_person_impact(new_record_ids)
            analysis.affected_entities[EntityType.PERSON] = person_impact
        
        elif trigger_entity == EntityType.CONTRACT:
            # Contract update → check Org and Dept impact
            impacts = self.analyze_contract_impact(new_record_ids)
            analysis.affected_entities.update(impacts)
        
        elif trigger_entity == EntityType.LICENSE:
            # License update → check Org impact
            org_impact = self.analyze_license_impact(new_record_ids)
            analysis.affected_entities[EntityType.ORGANIZATION] = org_impact
        
        # Calculate totals and recommended order
        analysis.total_affected = sum(
            e.affected_count for e in analysis.affected_entities.values() if e.needs_update
        )
        
        # Sort by priority (higher first)
        affected_needing_update = [
            (e_type, report) for e_type, report in analysis.affected_entities.items()
            if report.needs_update
        ]
        affected_needing_update.sort(key=lambda x: x[1].priority, reverse=True)
        analysis.recommended_order = [e_type for e_type, _ in affected_needing_update]
        
        return analysis
    
    # =========================================================================
    # Utility Methods
    # =========================================================================
    
    def get_entity_counts(self) -> Dict[str, int]:
        """Get current counts of all entity types."""
        counts = {}
        
        queries = {
            'PersonRecord': "MATCH (n:PersonRecord) RETURN count(n) as count",
            'Person': "MATCH (n:Person) RETURN count(n) as count",
            'Organization': "MATCH (n:Organization) RETURN count(n) as count",
            'OrganizationGroup': "MATCH (n:OrganizationGroup) RETURN count(n) as count",
            'Department': "MATCH (n:Department) RETURN count(n) as count",
            'DepartmentGroup': "MATCH (n:DepartmentGroup) RETURN count(n) as count",
            'ContractRecord': "MATCH (n:ContractRecord) RETURN count(n) as count",
            'LicenseRecord': "MATCH (n:LicenseRecord) RETURN count(n) as count",
        }
        
        for label, query in queries.items():
            result = self._run_single(query)
            counts[label] = result['count'] if result else 0
        
        return counts
    
    def get_cross_entity_links(self) -> Dict[str, int]:
        """Get counts of cross-entity relationships."""
        links = {}
        
        queries = {
            'Person-WORKS_FOR_ORG->Organization': """
                MATCH (p:Person)-[r:WORKS_FOR_ORG]->(o:Organization)
                RETURN count(r) as count
            """,
            'PersonRecord.employerId->Organization': """
                MATCH (pr:PersonRecord)
                WHERE pr.employerId IS NOT NULL
                RETURN count(DISTINCT pr.employerId) as count
            """,
            'Organization-BELONGS_TO_ORG_GROUP->OrganizationGroup': """
                MATCH (o:Organization)-[r:BELONGS_TO_ORG_GROUP]->(g:OrganizationGroup)
                RETURN count(r) as count
            """,
        }
        
        for name, query in queries.items():
            result = self._run_single(query)
            links[name] = result['count'] if result else 0
        
        return links


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    import argparse
    from neo4j import GraphDatabase
    
    parser = argparse.ArgumentParser(description="Analyze cross-entity dependencies")
    parser.add_argument('--uri', default='bolt://localhost:7687', help='Neo4j URI')
    parser.add_argument('--user', default='neo4j', help='Neo4j user')
    parser.add_argument('--password', required=True, help='Neo4j password')
    parser.add_argument('--database', default='chicago', help='Database name')
    parser.add_argument('--trigger', choices=['person', 'organization', 'contract', 'license'],
                        default='person', help='Entity type that was updated')
    
    args = parser.parse_args()
    
    driver = GraphDatabase.driver(args.uri, auth=(args.user, args.password))
    
    try:
        handler = CrossEntityDependencyHandler(driver, args.database)
        
        # Get current counts
        counts = handler.get_entity_counts()
        print("\n" + "=" * 60)
        print("CURRENT ENTITY COUNTS")
        print("=" * 60)
        for label, count in counts.items():
            print(f"  {label}: {count:,}")
        
        # Get cross-entity links
        links = handler.get_cross_entity_links()
        print("\n" + "=" * 60)
        print("CROSS-ENTITY LINKS")
        print("=" * 60)
        for name, count in links.items():
            print(f"  {name}: {count:,}")
        
        # Analyze cascade
        trigger = EntityType(args.trigger)
        analysis = handler.analyze_cascade(trigger)
        
        print("\n" + "=" * 60)
        print(f"CASCADE ANALYSIS (Trigger: {trigger.value})")
        print("=" * 60)
        print(f"Total affected entities: {analysis.total_affected}")
        print(f"Recommended update order: {[e.value for e in analysis.recommended_order]}")
        
        for entity_type, report in analysis.affected_entities.items():
            print(f"\n  {entity_type.value}:")
            print(f"    Needs update: {report.needs_update}")
            print(f"    Affected count: {report.affected_count}")
            print(f"    Reason: {report.reason}")
        
        print("=" * 60)
        
    finally:
        driver.close()
