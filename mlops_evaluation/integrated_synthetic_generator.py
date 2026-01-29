"""
Integrated Synthetic Data Generator

Generates synthetic data for ALL entity types with realistic cross-entity
relationships based on statistics from the real Knowledge Graph.

This generator creates:
1. Organizations (from licenses + contracts patterns)
2. People (from owners + employees patterns) 
3. Cross-entity links (Person → Organization via employerId)
4. Expected similarity edges for evaluation

The generation order matters:
- Organizations are generated first
- People are generated second, with some referencing Organizations

Usage:
    from mlops_evaluation.integrated_synthetic_generator import IntegratedSyntheticGenerator
    
    generator = IntegratedSyntheticGenerator(diagnostics)
    generator.generate(num_people=5000, num_orgs=1000)
    generator.export_all('data/synthetic/')
"""

import json
import random
import logging
import os
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple
from collections import defaultdict

logging.basicConfig(level=logging.INFO)


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class TrueOrganization:
    """Ground truth organization entity."""
    entity_id: str
    canonical_name: str
    industry: str
    sources: List[str]  # Which sources this org appears in: ['licenses', 'contracts']


@dataclass
class SyntheticOrgRecord:
    """A single organization record (may be variation of true org)."""
    record_id: str
    true_entity_id: str
    org_name: str
    dba_name: Optional[str]
    address: Optional[str]
    business_id: Optional[str]
    source: str  # 'licenses' or 'contracts'
    batch_day: int
    
    # Source-specific fields
    license_code: Optional[str] = None
    department: Optional[str] = None
    vendor_id: Optional[str] = None


@dataclass
class TruePerson:
    """Ground truth person entity."""
    entity_id: str
    canonical_first: str
    canonical_middle: Optional[str]
    canonical_last: str
    sources: List[str]  # ['OWNERS', 'EMPLOYEES']
    employer_id: Optional[str] = None  # Links to TrueOrganization.entity_id


@dataclass
class SyntheticPersonRecord:
    """A single person record (may be variation of true person)."""
    record_id: str
    true_entity_id: str
    first_name: Optional[str]
    middle_name: Optional[str]
    last_name: Optional[str]
    full_name: Optional[str]
    source: str
    employer_id: Optional[str]  # Links to organization
    title: Optional[str]
    batch_day: int


@dataclass
class ExpectedEdge:
    """Expected similarity edge based on ground truth (from synthetic_data_generator)."""
    source_record_id: str
    target_record_id: str
    similarity_score: float
    same_entity: bool  # True if both records belong to same true entity
    entity_type: str  # 'person' or 'organization'


# =============================================================================
# SIMILARITY COMPUTATION (from synthetic_data_generator.py)
# =============================================================================

def sorensen_dice_similarity(s1: str, s2: str) -> float:
    """
    Compute Sørensen-Dice coefficient between two strings using bigrams.
    
    This matches the similarity function used in people_cluster.py:
    apoc.text.sorensenDiceSimilarity(name, node.fullName)
    
    Args:
        s1: First string
        s2: Second string
        
    Returns:
        Similarity score between 0 and 1
    """
    if not s1 or not s2:
        return 0.0
    
    # Convert to lowercase bigrams
    def bigrams(s):
        s = s.lower()
        return set(s[i:i+2] for i in range(len(s)-1))
    
    b1, b2 = bigrams(s1), bigrams(s2)
    
    if not b1 or not b2:
        return 0.0
    
    intersection = len(b1 & b2)
    return (2.0 * intersection) / (len(b1) + len(b2))


# =============================================================================
# NAME VARIATION GENERATOR (from synthetic_data_generator.py)
# =============================================================================

class NameVariationGenerator:
    """
    Generates realistic name variations that preserve similarity.
    
    Variations include:
    - Typos (character substitution, transposition, doubling, dropping)
    - Abbreviations (typically for middle names only)
    - Missing middle names
    - Case variations
    
    IMPORTANT: Variations are designed to keep Sørensen-Dice similarity > 0.695
    so same-entity records will still be linked.
    """
    
    def __init__(
        self, 
        typo_rate: float = 0.05,
        abbreviation_rate: float = 0.05,
        missing_middle_rate: float = 0.563  # REAL: 56.3% from Chicago data
    ):
        self.typo_rate = typo_rate
        self.abbreviation_rate = abbreviation_rate
        self.missing_middle_rate = missing_middle_rate
    
    def generate_variant(
        self, 
        canonical_name: str, 
        is_middle: bool = False,
        is_first: bool = False
    ) -> Optional[str]:
        """
        Generate a realistic variant of a canonical name.
        
        Args:
            canonical_name: The canonical (correct) name
            is_middle: If True, apply higher drop rate and abbreviation
            is_first: If True, avoid abbreviating first names
            
        Returns:
            Variant name or None if dropped
        """
        if canonical_name is None:
            return None
        
        # Middle names have higher drop rate
        if is_middle and random.random() < self.missing_middle_rate:
            return None
        
        variant = canonical_name
        
        # Apply random variation
        r = random.random()
        if r < self.typo_rate:
            variant = self._introduce_typo(variant)
        elif r < self.typo_rate + self.abbreviation_rate:
            # Only abbreviate middle names, not first/last (they need to stay similar)
            if is_middle:
                variant = self._abbreviate(variant)
        
        return variant
    
    def _introduce_typo(self, name: str) -> str:
        """
        Introduce a single character typo that preserves similarity.
        
        Uses multiple typo types from org_synthetic_generator for more variety:
        - transpose: swap adjacent characters (safest)
        - substitute: replace with similar-looking character
        - double: duplicate a character
        - drop: remove a character
        """
        if len(name) < 3:
            return name  # Too short to typo safely
        
        # Weight towards safer typos that preserve more similarity
        typo_type = random.choices(
            ['transpose', 'substitute', 'double', 'drop'],
            weights=[0.4, 0.3, 0.15, 0.15]
        )[0]
        
        pos = random.randint(1, len(name) - 2)  # Avoid first/last char
        
        if typo_type == 'transpose' and pos < len(name) - 1:
            chars = list(name)
            chars[pos], chars[pos+1] = chars[pos+1], chars[pos]
            return ''.join(chars)
            
        elif typo_type == 'substitute':
            chars = list(name)
            # Substitute with a similar-looking letter
            similar = {
                'a': 'e', 'e': 'a', 'i': 'y', 'o': 'u', 'u': 'o',
                'n': 'm', 'm': 'n', 's': 'z', 'c': 'k', 'k': 'c',
                'A': 'E', 'E': 'A', 'I': 'Y', 'O': 'U', 'U': 'O',
                'N': 'M', 'M': 'N', 'S': 'Z', 'C': 'K', 'K': 'C'
            }
            old_char = chars[pos]
            new_char = similar.get(old_char, old_char)
            chars[pos] = new_char
            return ''.join(chars)
            
        elif typo_type == 'double':
            # Double a character
            return name[:pos] + name[pos] + name[pos:]
            
        elif typo_type == 'drop':
            # Drop a character (only from middle of name)
            return name[:pos] + name[pos+1:]
        
        return name
    
    def _abbreviate(self, name: str) -> str:
        """Abbreviate to initial (only used for middle names)."""
        if name and len(name) > 1:
            return name[0].upper()
        return name


# =============================================================================
# ORGANIZATION NAME VARIATION (enhanced from org_synthetic_generator.py)
# =============================================================================

class OrgNameVariationGenerator:
    """
    Generates realistic organization name variations.
    
    Handles:
    - Suffix variations (INC ↔ INCORPORATED, CORP ↔ CORPORATION)
    - Abbreviations (CONSTRUCTION → CONST)
    - Typos with multiple modes
    - DBA name generation
    """
    
    # Suffix variations
    SUFFIX_EXPANSIONS = {
        'INC': 'INCORPORATED',
        'CORP': 'CORPORATION', 
        'CO': 'COMPANY',
        'LLC': 'L.L.C.',
        'LTD': 'LIMITED',
        'SVCS': 'SERVICES',
        'MGMT': 'MANAGEMENT',
        'INTL': 'INTERNATIONAL',
        'NATL': 'NATIONAL',
    }
    
    # Word abbreviations
    WORD_ABBREVS = {
        'CONSTRUCTION': 'CONST',
        'SERVICES': 'SVCS',
        'MANAGEMENT': 'MGMT',
        'CORPORATION': 'CORP',
        'INTERNATIONAL': 'INTL',
        'NATIONAL': 'NATL',
        'INCORPORATED': 'INC',
        'ASSOCIATES': 'ASSOC',
        'DEVELOPMENT': 'DEV',
    }
    
    def __init__(self, typo_rate: float = 0.05, abbreviation_rate: float = 0.15):
        self.typo_rate = typo_rate
        self.abbreviation_rate = abbreviation_rate
    
    def generate_variant(self, canonical: str) -> str:
        """Generate a variation of an organization name."""
        r = random.random()
        
        if r < 0.4:
            # 40% keep original
            return canonical
        elif r < 0.6:
            # 20% suffix change
            return self._vary_suffix(canonical)
        elif r < 0.75:
            # 15% abbreviation
            return self._abbreviate_word(canonical)
        elif r < 0.85:
            # 10% typo
            return self._add_typo(canonical)
        else:
            # 15% combination
            result = self._vary_suffix(canonical)
            if random.random() < 0.3:
                result = self._add_typo(result)
            return result
    
    def _vary_suffix(self, name: str) -> str:
        """Expand or contract suffixes."""
        for short, long in self.SUFFIX_EXPANSIONS.items():
            if name.endswith(short):
                return name[:-len(short)] + long
            if name.endswith(long):
                return name[:-len(long)] + short
        return name
    
    def _abbreviate_word(self, name: str) -> str:
        """Abbreviate a word in the name."""
        for full, abbr in self.WORD_ABBREVS.items():
            if full in name:
                return name.replace(full, abbr, 1)
            if abbr in name:
                return name.replace(abbr, full, 1)
        return name
    
    def _add_typo(self, name: str) -> str:
        """Add a realistic typo to a name (enhanced version from org_synthetic_generator)."""
        if len(name) < 3:
            return name
        
        typo_type = random.choice(['swap', 'double', 'drop', 'substitute'])
        
        words = name.split()
        if not words:
            return name
        
        # Pick a word to modify (not suffix - avoid last word if possible)
        word_idx = random.randint(0, max(0, len(words) - 2)) if len(words) > 1 else 0
        word = words[word_idx]
        
        if len(word) < 3:
            return name
        
        if typo_type == 'swap' and len(word) > 2:
            # Swap adjacent characters
            pos = random.randint(1, len(word) - 2)
            word = word[:pos] + word[pos+1] + word[pos] + word[pos+2:]
        elif typo_type == 'double':
            # Double a character
            pos = random.randint(0, len(word) - 1)
            word = word[:pos] + word[pos] + word[pos:]
        elif typo_type == 'drop':
            # Drop a character
            pos = random.randint(1, len(word) - 2)
            word = word[:pos] + word[pos+1:]
        elif typo_type == 'substitute':
            # Substitute similar character
            subs = {'O': '0', 'I': '1', 'S': '5', 'E': '3', 'A': '4'}
            for orig, repl in subs.items():
                if orig in word:
                    word = word.replace(orig, repl, 1)
                    break
        
        words[word_idx] = word
        return ' '.join(words)


# =============================================================================
# REAL STATISTICS (defaults from Chicago data analysis)
# =============================================================================

# People statistics (from 326,111 owners)
DEFAULT_FIRST_NAMES = [
    'MICHAEL', 'MICHAEL', 'MICHAEL', 'JOHN', 'JOHN', 'JOHN',
    'ROBERT', 'ROBERT', 'JAMES', 'JAMES', 'DAVID', 'DAVID',
    'MARIA', 'MARIA', 'WILLIAM', 'WILLIAM', 'JOSE', 'JOSE',
    'RICHARD', 'RICHARD', 'THOMAS', 'THOMAS', 'JOSEPH', 'JOSEPH',
    'DANIEL', 'MARK', 'PAUL', 'ANTHONY', 'GEORGE', 'PETER',
    'CHARLES', 'BRIAN', 'STEVEN', 'CHRISTOPHER', 'KEVIN', 'JUAN',
    'MARY', 'ANDREW', 'EDWARD', 'SCOTT', 'JEFFREY', 'MATTHEW',
    'MOHAMMAD', 'KENNETH', 'TIMOTHY', 'FRANK', 'JENNIFER', 'RONALD',
]

DEFAULT_LAST_NAMES = [
    'PATEL', 'PATEL', 'PATEL', 'KIM', 'KIM', 'JOHNSON', 'JOHNSON',
    'SMITH', 'SMITH', 'WILLIAMS', 'WILLIAMS', 'LEE', 'LEE',
    'GARCIA', 'GARCIA', 'HERNANDEZ', 'RODRIGUEZ', 'MARTINEZ',
    'BROWN', 'JONES', 'GONZALEZ', 'PEREZ', 'LOPEZ', 'DAVIS',
    'NGUYEN', 'JACKSON', 'SANCHEZ', 'MILLER', 'KHAN', 'HARRIS',
    'THOMAS', 'RAMIREZ', 'TORRES', 'CHEN', 'DIAZ', 'ALI', 'PARK',
    'WILSON', 'TAYLOR', 'ANDERSON', 'MOORE', 'ROBINSON', 'FLORES',
]

DEFAULT_TITLES = [
    'PRESIDENT', 'PRESIDENT', 'PRESIDENT', 'PRESIDENT',
    'SECRETARY', 'SECRETARY', 'SECRETARY',
    'SOLE PROPRIETOR', 'SOLE PROPRIETOR',
    'MANAGING MEMBER', 'INDIVIDUAL', 'OTHER', 'MEMBER',
    'VICE PRESIDENT', 'SHAREHOLDER', 'PARTNER', 'MANAGER',
]

# Organization statistics (from licenses + contracts)
BUSINESS_WORDS = [
    'CHICAGO', 'COMMUNITY', 'FAMILY', 'UNITED', 'METROPOLITAN',
    'AMERICAN', 'NEIGHBORHOOD', 'MIDWEST', 'CENTRAL', 'PREMIER',
]

INDUSTRY_WORDS = [
    'CONSTRUCTION', 'SERVICES', 'DEMOLITION', 'ENGINEERING',
    'FOOD', 'RESTAURANT', 'CAFE', 'GROCERY', 'MARKET',
    'CONSULTING', 'MANAGEMENT', 'SOLUTIONS', 'GROUP',
    'AUTO', 'REPAIR', 'MEDICAL', 'CLEANING', 'MAINTENANCE',
]

# Suffix distribution (weighted by real frequencies)
SUFFIX_WEIGHTS = [
    ('INC', 0.326),
    ('LLC', 0.043),
    ('CORP', 0.028),
    ('CO', 0.066),
    ('COMPANY', 0.050),
    ('CORPORATION', 0.031),
    ('LIMITED', 0.026),
    ('SERVICES', 0.053),
]

# Real departments from contracts
DEPARTMENTS = [
    'DEPARTMENT OF FAMILY AND SUPPORT SERVICES',
    'CHICAGO DEPARTMENT OF TRANSPORTATION',
    'DEPARTMENT OF HUMAN RESOURCES',
    'CHICAGO DEPARTMENT OF PUBLIC HEALTH',
    'DEPARTMENT OF BUILDINGS',
    'CHICAGO DEPARTMENT OF AVIATION',
    'DEPARTMENT OF WATER MANAGEMENT',
    'DEPARTMENT OF HOUSING',
    'CHICAGO POLICE DEPARTMENT',
    'CHICAGO FIRE DEPARTMENT',
]

# Real license codes
LICENSE_CODES = [
    ('1010', 'Limited Business License'),
    ('1006', 'Retail Food Establishment'),
    ('4404', 'Regulated Business License'),
    ('1475', 'Consumption on Premises'),
    ('1781', 'Tobacco'),
    ('8340', 'Motor Vehicle Services License'),
    ('1470', 'Tavern'),
]


# =============================================================================
# INTEGRATED GENERATOR
# =============================================================================

class IntegratedSyntheticGenerator:
    """
    Generates synthetic data for all entity types with cross-entity relationships.
    
    ENHANCED FEATURES (merged from standalone generators):
    - Full NameVariationGenerator with configurable rates
    - OrgNameVariationGenerator with 4 typo modes
    - Sørensen-Dice similarity computation
    - Expected edges for evaluation
    
    Key features:
    - Organizations generated first (can be referenced by people)
    - People can have employerId linking to organizations
    - Same organization can appear in multiple sources (licenses + contracts)
    - Uses real statistics for all distributions
    """
    
    def __init__(self, diagnostics: Dict[str, Any]):
        """
        Initialize with diagnostics from graph_diagnostics.py.
        
        Args:
            diagnostics: Output from GraphDiagnosticsCollector.collect_all()
        """
        self.diagnostics = diagnostics
        
        # Load statistics from diagnostics
        self._load_statistics()
        
        # Initialize variation generators (NEW)
        self.person_name_generator = NameVariationGenerator(
            typo_rate=0.05,
            abbreviation_rate=0.05,
            missing_middle_rate=self.middle_name_null_rate
        )
        self.org_name_generator = OrgNameVariationGenerator(
            typo_rate=0.05,
            abbreviation_rate=0.15
        )
        
        # Generated data
        self.true_organizations: List[TrueOrganization] = []
        self.org_records: List[SyntheticOrgRecord] = []
        self.true_people: List[TruePerson] = []
        self.person_records: List[SyntheticPersonRecord] = []
        
        # Expected edges (NEW - for evaluation)
        self.expected_person_edges: List[ExpectedEdge] = []
        self.expected_org_edges: List[ExpectedEdge] = []
        
        # Cross-reference maps
        self.org_id_to_entity: Dict[str, TrueOrganization] = {}
        
        # Counters
        self._org_counter = 0
        self._person_counter = 0
        
        # Mode flags
        self.use_dissimilar_names = False  # For algorithm testing
        
        logging.info("IntegratedSyntheticGenerator initialized (ENHANCED VERSION)")
    
    def _load_statistics(self):
        """Load all statistics from diagnostics."""
        # People statistics
        people = self.diagnostics.get('people', {})
        self.people_cluster_sizes = people.get('clustering', {}).get('sizes', [1]*73 + [2]*17 + [3]*5 + [4,5])
        self.people_cross_source_ratio = people.get('cross_source', {}).get('cross_source_ratio', 0.05)
        self.middle_name_null_rate = people.get('null_rates', {}).get('middleName', 0.563)
        
        # Null rates for people
        null_rates = people.get('null_rates', {})
        self.null_first = null_rates.get('firstName', 0.03)
        self.null_last = null_rates.get('lastName', 0.03)
        self.null_employer = null_rates.get('employerId', 0.09)
        self.null_title = null_rates.get('title', 0.0001)
        
        # Organization statistics
        orgs = self.diagnostics.get('organizations', {})
        self.org_dba_variation_rate = orgs.get('dba_variation_rate', 0.339)
        
        # License statistics
        licenses = self.diagnostics.get('licenses', {})
        licenses_per_org = licenses.get('organizations', {}).get('licenses_per_org', {})
        self.license_cluster_sizes = licenses_per_org.get('sizes', [1]*85 + [2]*10 + [3]*3 + [4,5])
        
        # Contract statistics
        contracts = self.diagnostics.get('contracts', {})
        contracts_per_vendor = contracts.get('vendors', {}).get('contracts_per_vendor', {})
        self.contract_cluster_sizes = contracts_per_vendor.get('sizes', [1]*39 + [2]*15 + [3]*8 + [4]*5 + [5,6,7])
        
        # Cross-entity statistics
        cross_entity = self.diagnostics.get('cross_entity', {})
        
        # Employer coverage: what % of PersonRecords have an employerId
        person_to_org = cross_entity.get('person_to_org', {})
        self.employer_coverage_rate = person_to_org.get('employer_coverage_rate', 0.85)
        
        # Org source overlap: what % of orgs appear in BOTH contracts and licenses
        org_overlap = cross_entity.get('org_source_overlap', {})
        self.org_cross_source_rate = org_overlap.get('overlap_rate_contracts', 0.029)
        
        logging.info(f"Loaded statistics:")
        logging.info(f"  People cross-source ratio: {self.people_cross_source_ratio:.1%}")
        logging.info(f"  Employer coverage rate: {self.employer_coverage_rate:.1%}")
        logging.info(f"  Org DBA variation rate: {self.org_dba_variation_rate:.1%}")
        logging.info(f"  Org cross-source rate: {self.org_cross_source_rate:.1%}")
        logging.info(f"  Middle name null rate: {self.middle_name_null_rate:.1%}")
    
    # =========================================================================
    # MAIN GENERATION METHOD
    # =========================================================================
    
    def generate(
        self,
        num_people: int = 5000,
        num_orgs: int = 1000,
        random_seed: Optional[int] = None,
        compute_expected_edges: bool = True
    ):
        """
        Generate all synthetic data with cross-entity relationships.
        
        Args:
            num_people: Number of true person entities
            num_orgs: Number of true organization entities
            random_seed: Random seed for reproducibility
            compute_expected_edges: Whether to compute expected similarity edges
        """
        if random_seed is not None:
            random.seed(random_seed)
            logging.info(f"Random seed: {random_seed}")
        
        logging.info("=" * 60)
        logging.info("GENERATING INTEGRATED SYNTHETIC DATA (ENHANCED)")
        logging.info("=" * 60)
        
        if self.use_dissimilar_names:
            logging.info("⚠️  DISSIMILAR NAMES MODE: Generating unique non-matching names")
        
        # Step 1: Generate organizations FIRST (so people can reference them)
        logging.info(f"\nStep 1: Generating {num_orgs} organizations...")
        self._generate_organizations(num_orgs)
        
        # Step 2: Generate people WITH employer references
        logging.info(f"\nStep 2: Generating {num_people} people...")
        self._generate_people(num_people)
        
        # Step 3: Assign batch days
        logging.info("\nStep 3: Assigning batch days...")
        self._assign_batch_days()
        
        # Step 4: Compute expected edges (NEW)
        if compute_expected_edges:
            logging.info("\nStep 4: Computing expected similarity edges...")
            self._compute_expected_edges()
        
        logging.info("=" * 60)
        logging.info("GENERATION COMPLETE")
        logging.info(f"  Organizations: {len(self.true_organizations)} entities, {len(self.org_records)} records")
        logging.info(f"  People: {len(self.true_people)} entities, {len(self.person_records)} records")
        if compute_expected_edges:
            logging.info(f"  Expected person edges: {len(self.expected_person_edges)}")
            logging.info(f"  Expected org edges: {len(self.expected_org_edges)}")
        logging.info("=" * 60)
    
    # =========================================================================
    # ORGANIZATION GENERATION
    # =========================================================================
    
    def _generate_organizations(self, num_orgs: int):
        """Generate organization entities and records."""
        for i in range(num_orgs):
            entity_id = f"TRUE_ORG_{i:06d}"
            
            # Determine which sources this org appears in
            # ~3% appear in BOTH contracts and licenses (cross-source)
            if random.random() < self.org_cross_source_rate:
                sources = ['licenses', 'contracts']
            else:
                sources = [random.choice(['licenses', 'contracts'])]
            
            # Generate canonical name
            canonical_name, industry = self._generate_org_name()
            
            # Create true entity
            true_org = TrueOrganization(
                entity_id=entity_id,
                canonical_name=canonical_name,
                industry=industry,
                sources=sources,
            )
            self.true_organizations.append(true_org)
            self.org_id_to_entity[entity_id] = true_org
            
            # Generate records for each source
            for source in sources:
                if source == 'licenses':
                    num_records = random.choice(self.license_cluster_sizes)
                else:
                    num_records = random.choice(self.contract_cluster_sizes)
                
                # Cap at reasonable size for synthetic data
                num_records = min(num_records, 10)
                
                for j in range(num_records):
                    record = self._generate_org_record(true_org, source, j)
                    self.org_records.append(record)
    
    def _generate_org_name(self) -> Tuple[str, str]:
        """Generate a realistic organization name."""
        industry = random.choice(INDUSTRY_WORDS)
        word = random.choice(BUSINESS_WORDS)
        
        # Select weighted suffix
        suffixes, weights = zip(*SUFFIX_WEIGHTS)
        suffix = random.choices(suffixes, weights=weights)[0]
        
        pattern = random.choice(['word_industry_suffix', 'industry_suffix', 'word_industry'])
        
        if pattern == 'word_industry_suffix':
            name = f"{word} {industry} {suffix}"
        elif pattern == 'industry_suffix':
            name = f"{industry} {suffix}"
        else:
            name = f"{word} {industry}"
        
        return name, industry
    
    def _generate_org_record(
        self, 
        true_org: TrueOrganization, 
        source: str, 
        variation_idx: int
    ) -> SyntheticOrgRecord:
        """Generate a single org record with variations."""
        self._org_counter += 1
        record_id = f"ORG_REC_{self._org_counter:08d}"
        
        # Generate name variation using OrgNameVariationGenerator
        if variation_idx == 0 or self.use_dissimilar_names:
            org_name = true_org.canonical_name
        else:
            org_name = self.org_name_generator.generate_variant(true_org.canonical_name)
        
        # DBA name (33.9% different from legal name)
        if random.random() < self.org_dba_variation_rate:
            dba_name = self._generate_dba_name(true_org.canonical_name, true_org.industry)
        else:
            dba_name = org_name
        
        # Source-specific fields
        license_code = None
        department = None
        vendor_id = None
        
        if source == 'licenses':
            code, desc = random.choice(LICENSE_CODES)
            license_code = code
        else:
            department = random.choice(DEPARTMENTS)
            vendor_id = self._generate_vendor_id()
        
        return SyntheticOrgRecord(
            record_id=record_id,
            true_entity_id=true_org.entity_id,
            org_name=org_name,
            dba_name=dba_name,
            address=self._generate_address(),
            business_id=f"BUS{random.randint(100000, 999999)}",
            source=source,
            batch_day=0,  # Assigned later
            license_code=license_code,
            department=department,
            vendor_id=vendor_id,
        )
    
    def _generate_dba_name(self, legal_name: str, industry: str) -> str:
        """Generate a different DBA name."""
        patterns = [
            f"THE {industry} PLACE",
            f"{random.choice(BUSINESS_WORDS)} {industry}",
            f"{industry} EXPRESS",
            f"{industry} CENTER",
            f"THE {industry} SHOP",
        ]
        return random.choice(patterns)
    
    def _generate_address(self) -> str:
        """Generate a realistic address."""
        number = random.randint(1, 9999)
        
        street_names = [
            "MAIN", "OAK", "MAPLE", "CEDAR", "PINE", "ELM", "WASHINGTON",
            "LINCOLN", "JACKSON", "MADISON", "CLARK", "STATE", "LAKE",
            "MICHIGAN", "HALSTED", "ASHLAND", "WESTERN", "PULASKI"
        ]
        
        street_types = ["ST", "AVE", "BLVD", "RD", "DR", "LN", "CT", "PL"]
        
        street = random.choice(street_names)
        street_type = random.choice(street_types)
        
        return f"{number} {street} {street_type}"
    
    def _generate_vendor_id(self) -> str:
        """Generate a vendor ID."""
        return f"V{random.randint(100000, 999999)}"
    
    # =========================================================================
    # PEOPLE GENERATION
    # =========================================================================
    
    def _generate_people(self, num_people: int):
        """Generate person entities and records with employer links."""
        # Get list of organization IDs for employer references
        org_entity_ids = [org.entity_id for org in self.true_organizations]
        
        for i in range(num_people):
            entity_id = f"TRUE_PERSON_{i:06d}"
            
            # Determine sources
            if random.random() < self.people_cross_source_ratio:
                sources = ['OWNERS', 'EMPLOYEES']
            else:
                sources = [random.choice(['OWNERS', 'EMPLOYEES'])]
            
            # Determine employer (based on real coverage rate)
            employer_id = None
            if org_entity_ids and random.random() < self.employer_coverage_rate:
                employer_id = random.choice(org_entity_ids)
            
            # Generate canonical name
            first = random.choice(DEFAULT_FIRST_NAMES)
            last = random.choice(DEFAULT_LAST_NAMES)
            middle = None if random.random() < self.middle_name_null_rate else random.choice('ABCDEFGHIJKLMNOPQRSTUVWXYZ')
            
            # Create true entity
            true_person = TruePerson(
                entity_id=entity_id,
                canonical_first=first,
                canonical_middle=middle,
                canonical_last=last,
                sources=sources,
                employer_id=employer_id,
            )
            self.true_people.append(true_person)
            
            # Determine cluster size
            cluster_size = random.choice(self.people_cluster_sizes)
            cluster_size = min(cluster_size, 5)  # Cap for synthetic
            
            # Generate records
            for j in range(cluster_size):
                source = sources[j % len(sources)] if len(sources) > 1 else sources[0]
                record = self._generate_person_record(true_person, source, j)
                self.person_records.append(record)
    
    def _generate_person_record(
        self,
        true_person: TruePerson,
        source: str,
        variation_idx: int
    ) -> SyntheticPersonRecord:
        """Generate a single person record with variations using NameVariationGenerator."""
        self._person_counter += 1
        record_id = f"PERSON_REC_{self._person_counter:08d}"
        
        # Apply variations using NameVariationGenerator
        if variation_idx == 0 or self.use_dissimilar_names:
            # First record or dissimilar mode: use canonical
            first = true_person.canonical_first
            middle = true_person.canonical_middle
            last = true_person.canonical_last
        else:
            # Generate variants with proper flags
            first = self.person_name_generator.generate_variant(
                true_person.canonical_first, is_first=True
            )
            middle = self.person_name_generator.generate_variant(
                true_person.canonical_middle, is_middle=True
            )
            last = self.person_name_generator.generate_variant(
                true_person.canonical_last
            )
        
        # Apply additional null rates
        if random.random() < self.null_first:
            first = None
        if random.random() < self.null_last:
            last = None
        
        # Build full name
        parts = [first, middle, last]
        full_name = ' '.join(p for p in parts if p) or None
        
        # Title (for OWNERS source)
        title = None
        if source == 'OWNERS' and random.random() > self.null_title:
            title = random.choice(DEFAULT_TITLES)
        
        return SyntheticPersonRecord(
            record_id=record_id,
            true_entity_id=true_person.entity_id,
            first_name=first,
            middle_name=middle,
            last_name=last,
            full_name=full_name,
            source=source,
            employer_id=true_person.employer_id,
            title=title,
            batch_day=0,  # Assigned later
        )
    
    # =========================================================================
    # EXPECTED EDGES COMPUTATION (NEW - from synthetic_data_generator.py)
    # =========================================================================
    
    def _compute_expected_edges(self):
        """
        Compute expected similarity edges based on ground truth.
        
        Two types of edges:
        1. True positives: Records from same entity with similarity > 0.695
        2. False positives: Records from different entities with similarity > 0.695
        """
        similarity_threshold = 0.695  # Same threshold as real system
        
        # Person edges
        self._compute_person_edges(similarity_threshold)
        
        # Organization edges
        self._compute_org_edges(similarity_threshold)
    
    def _compute_person_edges(self, threshold: float):
        """Compute expected person similarity edges."""
        # Group records by entity
        entity_to_records = defaultdict(list)
        for rec in self.person_records:
            entity_to_records[rec.true_entity_id].append(rec)
        
        # True positive edges (same entity)
        for entity_id, entity_records in entity_to_records.items():
            for i, rec1 in enumerate(entity_records):
                for rec2 in entity_records[i+1:]:
                    if rec1.full_name and rec2.full_name:
                        score = sorensen_dice_similarity(rec1.full_name, rec2.full_name)
                        if score > threshold:
                            self.expected_person_edges.append(ExpectedEdge(
                                source_record_id=rec1.record_id,
                                target_record_id=rec2.record_id,
                                similarity_score=score,
                                same_entity=True,
                                entity_type='person'
                            ))
        
        # Sample potential false positives
        all_records_with_names = [r for r in self.person_records if r.full_name]
        sample_size = min(500, len(all_records_with_names))
        
        if sample_size > 1:
            sampled = random.sample(all_records_with_names, sample_size)
            for i, rec1 in enumerate(sampled):
                for rec2 in sampled[i+1:]:
                    if rec1.true_entity_id != rec2.true_entity_id:
                        score = sorensen_dice_similarity(rec1.full_name, rec2.full_name)
                        if score > threshold:
                            self.expected_person_edges.append(ExpectedEdge(
                                source_record_id=rec1.record_id,
                                target_record_id=rec2.record_id,
                                similarity_score=score,
                                same_entity=False,
                                entity_type='person'
                            ))
        
        logging.info(f"Person edges: {len([e for e in self.expected_person_edges if e.same_entity])} true positives, "
                     f"{len([e for e in self.expected_person_edges if not e.same_entity])} potential false positives")
    
    def _compute_org_edges(self, threshold: float):
        """Compute expected organization similarity edges."""
        # Group records by entity
        entity_to_records = defaultdict(list)
        for rec in self.org_records:
            entity_to_records[rec.true_entity_id].append(rec)
        
        # True positive edges (same entity)
        for entity_id, entity_records in entity_to_records.items():
            for i, rec1 in enumerate(entity_records):
                for rec2 in entity_records[i+1:]:
                    score = sorensen_dice_similarity(rec1.org_name, rec2.org_name)
                    if score > threshold:
                        self.expected_org_edges.append(ExpectedEdge(
                            source_record_id=rec1.record_id,
                            target_record_id=rec2.record_id,
                            similarity_score=score,
                            same_entity=True,
                            entity_type='organization'
                        ))
        
        # Sample potential false positives
        sample_size = min(500, len(self.org_records))
        
        if sample_size > 1:
            sampled = random.sample(self.org_records, sample_size)
            for i, rec1 in enumerate(sampled):
                for rec2 in sampled[i+1:]:
                    if rec1.true_entity_id != rec2.true_entity_id:
                        score = sorensen_dice_similarity(rec1.org_name, rec2.org_name)
                        if score > threshold:
                            self.expected_org_edges.append(ExpectedEdge(
                                source_record_id=rec1.record_id,
                                target_record_id=rec2.record_id,
                                similarity_score=score,
                                same_entity=False,
                                entity_type='organization'
                            ))
        
        logging.info(f"Org edges: {len([e for e in self.expected_org_edges if e.same_entity])} true positives, "
                     f"{len([e for e in self.expected_org_edges if not e.same_entity])} potential false positives")
    
    # =========================================================================
    # BATCH DAY ASSIGNMENT
    # =========================================================================
    
    def _assign_batch_days(self, initial_fraction: float = 0.8, num_days: int = 30):
        """Assign batch days to all records."""
        # Organizations
        org_indices = list(range(len(self.org_records)))
        random.shuffle(org_indices)
        
        num_initial_orgs = int(len(org_indices) * initial_fraction)
        for i, idx in enumerate(org_indices):
            if i < num_initial_orgs:
                self.org_records[idx].batch_day = 0
            else:
                self.org_records[idx].batch_day = random.randint(1, num_days)
        
        # People
        person_indices = list(range(len(self.person_records)))
        random.shuffle(person_indices)
        
        num_initial_people = int(len(person_indices) * initial_fraction)
        for i, idx in enumerate(person_indices):
            if i < num_initial_people:
                self.person_records[idx].batch_day = 0
            else:
                self.person_records[idx].batch_day = random.randint(1, num_days)
        
        # Sort by batch day
        self.org_records.sort(key=lambda r: r.batch_day)
        self.person_records.sort(key=lambda r: r.batch_day)
        
        logging.info(f"Batch assignment complete: "
                     f"Orgs - {num_initial_orgs} day 0, {len(org_indices) - num_initial_orgs} days 1-{num_days}; "
                     f"People - {num_initial_people} day 0, {len(person_indices) - num_initial_people} days 1-{num_days}")
    
    # =========================================================================
    # EXPORT METHODS
    # =========================================================================
    
    def export_all(self, output_dir: str):
        """Export all generated data to files."""
        import csv
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Export records
        self._export_org_records(os.path.join(output_dir, 'synthetic_org_records.csv'))
        self._export_person_records(os.path.join(output_dir, 'synthetic_person_records.csv'))
        
        # Export ground truth
        self._export_org_ground_truth(os.path.join(output_dir, 'org_ground_truth.json'))
        self._export_person_ground_truth(os.path.join(output_dir, 'person_ground_truth.json'))
        
        # Export cross-references
        self._export_cross_references(os.path.join(output_dir, 'cross_references.json'))
        
        # Export expected edges (NEW)
        self._export_expected_edges(os.path.join(output_dir, 'expected_edges.json'))
        
        logging.info(f"All data exported to {output_dir}")
    
    def _export_org_records(self, filepath: str):
        """Export organization records to CSV."""
        import csv
        
        fieldnames = [
            'RECORD_ID', 'TRUE_ENTITY_ID', 'ORG_NAME', 'DBA_NAME', 
            'ADDRESS', 'BUSINESS_ID', 'DATA_SOURCE', 'BATCH_DAY',
            'LICENSE_CODE', 'DEPARTMENT', 'VENDOR_ID'
        ]
        
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            
            for rec in self.org_records:
                writer.writerow({
                    'RECORD_ID': rec.record_id,
                    'TRUE_ENTITY_ID': rec.true_entity_id,
                    'ORG_NAME': rec.org_name,
                    'DBA_NAME': rec.dba_name,
                    'ADDRESS': rec.address,
                    'BUSINESS_ID': rec.business_id,
                    'DATA_SOURCE': rec.source,
                    'BATCH_DAY': rec.batch_day,
                    'LICENSE_CODE': rec.license_code,
                    'DEPARTMENT': rec.department,
                    'VENDOR_ID': rec.vendor_id,
                })
        
        logging.info(f"Exported {len(self.org_records)} org records to {filepath}")
    
    def _export_org_ground_truth(self, filepath: str):
        """Export organization ground truth."""
        ground_truth = {
            'metadata': {
                'num_entities': len(self.true_organizations),
                'num_records': len(self.org_records),
                'dba_variation_rate': self.org_dba_variation_rate,
                'cross_source_rate': self.org_cross_source_rate,
            },
            'entities': {
                org.entity_id: {
                    'canonical_name': org.canonical_name,
                    'industry': org.industry,
                    'sources': org.sources,
                    'record_ids': [r.record_id for r in self.org_records if r.true_entity_id == org.entity_id],
                }
                for org in self.true_organizations
            }
        }
        
        with open(filepath, 'w') as f:
            json.dump(ground_truth, f, indent=2)
        
        logging.info(f"Exported org ground truth to {filepath}")
    
    def _export_person_records(self, filepath: str):
        """Export person records to CSV."""
        import csv
        
        fieldnames = [
            'RECORD_ID', 'TRUE_ENTITY_ID', 'FIRST_NAME', 'MIDDLE_NAME', 
            'LAST_NAME', 'FULL_NAME', 'DATA_SOURCE', 'EMPLOYER_ID', 
            'TITLE', 'BATCH_DAY'
        ]
        
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            
            for rec in self.person_records:
                writer.writerow({
                    'RECORD_ID': rec.record_id,
                    'TRUE_ENTITY_ID': rec.true_entity_id,
                    'FIRST_NAME': rec.first_name,
                    'MIDDLE_NAME': rec.middle_name,
                    'LAST_NAME': rec.last_name,
                    'FULL_NAME': rec.full_name,
                    'DATA_SOURCE': rec.source,
                    'EMPLOYER_ID': rec.employer_id,
                    'TITLE': rec.title,
                    'BATCH_DAY': rec.batch_day,
                })
        
        logging.info(f"Exported {len(self.person_records)} person records to {filepath}")
    
    def _export_person_ground_truth(self, filepath: str):
        """Export person ground truth."""
        ground_truth = {
            'metadata': {
                'num_entities': len(self.true_people),
                'num_records': len(self.person_records),
                'cross_source_ratio': self.people_cross_source_ratio,
                'employer_coverage_rate': self.employer_coverage_rate,
                'middle_name_null_rate': self.middle_name_null_rate,
            },
            'entities': {
                person.entity_id: {
                    'canonical_name': f"{person.canonical_first} {person.canonical_middle or ''} {person.canonical_last}".strip(),
                    'canonical_first': person.canonical_first,
                    'canonical_middle': person.canonical_middle,
                    'canonical_last': person.canonical_last,
                    'sources': person.sources,
                    'employer_id': person.employer_id,
                    'record_ids': [r.record_id for r in self.person_records if r.true_entity_id == person.entity_id],
                }
                for person in self.true_people
            }
        }
        
        with open(filepath, 'w') as f:
            json.dump(ground_truth, f, indent=2)
        
        logging.info(f"Exported person ground truth to {filepath}")
    
    def _export_cross_references(self, filepath: str):
        """Export cross-entity reference information."""
        # People with employer links
        people_with_employers = [p for p in self.true_people if p.employer_id]
        
        # Organizations in multiple sources
        cross_source_orgs = [o for o in self.true_organizations if len(o.sources) > 1]
        
        cross_refs = {
            'metadata': {
                'people_with_employer': len(people_with_employers),
                'people_employer_rate': len(people_with_employers) / len(self.true_people) if self.true_people else 0,
                'cross_source_orgs': len(cross_source_orgs),
                'cross_source_org_rate': len(cross_source_orgs) / len(self.true_organizations) if self.true_organizations else 0,
            },
            'person_to_org': {
                person.entity_id: person.employer_id
                for person in people_with_employers
            },
            'cross_source_orgs': [
                {
                    'org_id': org.entity_id,
                    'name': org.canonical_name,
                    'sources': org.sources,
                }
                for org in cross_source_orgs
            ]
        }
        
        with open(filepath, 'w') as f:
            json.dump(cross_refs, f, indent=2)
        
        logging.info(f"Exported cross-references to {filepath}")
    
    def _export_expected_edges(self, filepath: str):
        """Export expected similarity edges for evaluation"""
        expected_edges = {
            'metadata': {
                'similarity_threshold': 0.695,
                'person_edges_total': len(self.expected_person_edges),
                'person_edges_true_positive': len([e for e in self.expected_person_edges if e.same_entity]),
                'person_edges_false_positive': len([e for e in self.expected_person_edges if not e.same_entity]),
                'org_edges_total': len(self.expected_org_edges),
                'org_edges_true_positive': len([e for e in self.expected_org_edges if e.same_entity]),
                'org_edges_false_positive': len([e for e in self.expected_org_edges if not e.same_entity]),
            },
            'person_edges': [
                {
                    'source': e.source_record_id,
                    'target': e.target_record_id,
                    'score': round(e.similarity_score, 4),
                    'same_entity': e.same_entity,
                }
                for e in self.expected_person_edges
            ],
            'org_edges': [
                {
                    'source': e.source_record_id,
                    'target': e.target_record_id,
                    'score': round(e.similarity_score, 4),
                    'same_entity': e.same_entity,
                }
                for e in self.expected_org_edges
            ],
        }
        
        with open(filepath, 'w') as f:
            json.dump(expected_edges, f, indent=2)
        
        logging.info(f"Exported expected edges to {filepath}")
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get summary statistics of generated data."""
        # People stats
        people_with_employer = sum(1 for p in self.true_people if p.employer_id)
        people_cross_source = sum(1 for p in self.true_people if len(p.sources) > 1)
        
        # Org stats
        orgs_cross_source = sum(1 for o in self.true_organizations if len(o.sources) > 1)
        
        # Edge stats
        person_tp = len([e for e in self.expected_person_edges if e.same_entity])
        person_fp = len([e for e in self.expected_person_edges if not e.same_entity])
        org_tp = len([e for e in self.expected_org_edges if e.same_entity])
        org_fp = len([e for e in self.expected_org_edges if not e.same_entity])
        
        return {
            'organizations': {
                'num_entities': len(self.true_organizations),
                'num_records': len(self.org_records),
                'cross_source_count': orgs_cross_source,
                'cross_source_rate': orgs_cross_source / len(self.true_organizations) if self.true_organizations else 0,
            },
            'people': {
                'num_entities': len(self.true_people),
                'num_records': len(self.person_records),
                'with_employer_count': people_with_employer,
                'employer_coverage_rate': people_with_employer / len(self.true_people) if self.true_people else 0,
                'cross_source_count': people_cross_source,
                'cross_source_rate': people_cross_source / len(self.true_people) if self.true_people else 0,
            },
            'cross_entity': {
                'person_org_links': people_with_employer,
            },
            'expected_edges': {
                'person_true_positives': person_tp,
                'person_false_positives': person_fp,
                'org_true_positives': org_tp,
                'org_false_positives': org_fp,
            },
            'mode': 'dissimilar' if self.use_dissimilar_names else 'realistic',
        }


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Generate integrated synthetic data with cross-entity relationships (ENHANCED)"
    )
    parser.add_argument('--diagnostics', required=True,
                        help='Path to graph_diagnostics.json')
    parser.add_argument('--output-dir', default='./synthetic_data',
                        help='Output directory')
    parser.add_argument('--num-people', type=int, default=5000,
                        help='Number of person entities')
    parser.add_argument('--num-orgs', type=int, default=1000,
                        help='Number of organization entities')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--dissimilar', action='store_true',
                        help='Generate dissimilar names (for algorithm testing)')
    parser.add_argument('--no-edges', action='store_true',
                        help='Skip expected edge computation (faster)')
    
    args = parser.parse_args()
    
    # Load diagnostics
    with open(args.diagnostics) as f:
        diagnostics = json.load(f)
    
    # Generate
    generator = IntegratedSyntheticGenerator(diagnostics)
    generator.use_dissimilar_names = args.dissimilar
    
    generator.generate(
        num_people=args.num_people,
        num_orgs=args.num_orgs,
        random_seed=args.seed,
        compute_expected_edges=not args.no_edges
    )
    
    # Export
    generator.export_all(args.output_dir)
    
    # Print statistics
    stats = generator.get_statistics()
    print("\n" + "=" * 60)
    print("GENERATION STATISTICS (ENHANCED VERSION)")
    print("=" * 60)
    print(f"\nOrganizations:")
    print(f"  Entities: {stats['organizations']['num_entities']:,}")
    print(f"  Records: {stats['organizations']['num_records']:,}")
    print(f"  Cross-source: {stats['organizations']['cross_source_rate']:.1%}")
    
    print(f"\nPeople:")
    print(f"  Entities: {stats['people']['num_entities']:,}")
    print(f"  Records: {stats['people']['num_records']:,}")
    print(f"  With employer: {stats['people']['employer_coverage_rate']:.1%}")
    print(f"  Cross-source: {stats['people']['cross_source_rate']:.1%}")
    
    print(f"\nCross-Entity Links:")
    print(f"  Person → Org: {stats['cross_entity']['person_org_links']:,}")
    
    print(f"\nExpected Edges:")
    print(f"  Person TP: {stats['expected_edges']['person_true_positives']:,}")
    print(f"  Person FP: {stats['expected_edges']['person_false_positives']:,}")
    print(f"  Org TP: {stats['expected_edges']['org_true_positives']:,}")
    print(f"  Org FP: {stats['expected_edges']['org_false_positives']:,}")
    
    print(f"\nMode: {stats['mode']}")
    print("=" * 60)