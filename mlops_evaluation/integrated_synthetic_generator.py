"""
Integrated Synthetic Data Generator

Generates synthetic data for ALL entity types with realistic cross-entity
relationships based on statistics from the real Knowledge Graph (graph_diagnostics.py).

Entity types generated:
1. Departments      — for blocking signal in person resolution
2. Organizations    — from licenses + contracts patterns
3. Contracts        — ContractRecords for organization validation signal
4. People           — from owners + employees patterns
5. Cross-entity links:
   - Person → Organization   (via employerId)
   - Person → Department     (WORKS_FOR_DEPARTMENT, blocking signal)
   - Contract → Organization (HAS_VENDOR, validation signal)
   - Contract → Department   (ASSIGNS_CONTRACT)

Production Data Model Alignment:
    PersonRecord -[:WORKS_FOR_DEPARTMENT]→ Department
    ContractRecord -[:INCLUDED_IN_CONTRACT]→ Contract
    ContractRecord -[:HAS_VENDOR]→ Organization
    Department -[:ASSIGNS_CONTRACT]→ Contract

Generation order (dependency chain):
    Departments → Organizations → Contracts → People → Assignments → Batch Days → Edges

Usage:
    from integrated_synthetic_generator import IntegratedSyntheticGenerator

    generator = IntegratedSyntheticGenerator(diagnostics)

    # Base only (persons + orgs)
    generator.generate(num_people=5000, num_orgs=1000)

    # Full generation (all entity types)
    generator.generate(
        num_people=5000,
        num_orgs=1000,
        num_departments=20,
        num_contracts=500,
        person_dept_rate=0.3,
        random_seed=42
    )

    generator.export_all('data/synthetic/')

CLI:
    python integrated_synthetic_generator.py \\
        --diagnostics diagnostics.json \\
        --num-people 5000 --num-orgs 1000 \\
        --num-departments 20 --num-contracts 500 \\
        --person-dept-rate 0.3 --seed 42
"""

import json
import random
import logging
import os
import csv
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple
from collections import defaultdict

logging.basicConfig(level=logging.INFO)


# =============================================================================
# DATA CLASSES - Base Entities
# =============================================================================

@dataclass
class TrueOrganization:
    """Ground truth organization entity."""
    entity_id: str
    canonical_name: str
    industry: str
    sources: List[str]  # Which sources this org appears in: ['licenses', 'contracts']
    canonical_address: str = ""  # Shared address for all records of this entity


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
    """Expected similarity edge based on ground truth."""
    source_record_id: str
    target_record_id: str
    similarity_score: float
    same_entity: bool  # True if both records belong to same true entity
    entity_type: str  # 'person' or 'organization'


# =============================================================================
# DATA CLASSES - Extended Entities (Departments & Contracts)
# =============================================================================

@dataclass
class SyntheticDepartment:
    """Department entity (matches production Department.id = name pattern)."""
    entity_id: str
    department_name: str  # This becomes Department.id in Neo4j
    abbreviation: str
    category: str
    source: str = "SYNTHETIC"


@dataclass
class SyntheticContract:
    """Contract entity (aggregates ContractRecords)."""
    contract_id: str
    names: List[str]
    department_id: str
    contract_type: str
    start_date: Optional[str]
    end_date: Optional[str]


@dataclass
class SyntheticContractRecord:
    """ContractRecord (record layer) - matches production schema."""
    record_id: str
    contract_id: str
    vendor_org_id: str
    name: str
    amount: float
    start_date: Optional[str]
    end_date: Optional[str]
    procurement_type: str
    source: str = "SYNTHETIC"
    batch_day: int = 0


@dataclass
class PersonDepartmentAssignment:
    """PersonRecord -[:WORKS_FOR_DEPARTMENT]-> Department relationship."""
    person_record_id: str
    department_id: str  # Department name (Department.id in Neo4j)
    employment_type: str = "F"
    salary_type: str = "Salary"
    typical_hours: Optional[int] = 40
    annual_salary: Optional[float] = None
    hourly_rate: Optional[float] = None


# =============================================================================
# SIMILARITY COMPUTATION
# =============================================================================

def sorensen_dice_similarity(s1: str, s2: str) -> float:
    """
    Compute Sørensen-Dice coefficient between two strings using bigrams.
    Matches the similarity function used in people_cluster.py.
    """
    if not s1 or not s2:
        return 0.0
    
    def bigrams(s):
        s = s.lower()
        return set(s[i:i+2] for i in range(len(s)-1))
    
    b1, b2 = bigrams(s1), bigrams(s2)
    
    if not b1 or not b2:
        return 0.0
    
    intersection = len(b1 & b2)
    return (2.0 * intersection) / (len(b1) + len(b2))


# =============================================================================
# NAME VARIATION GENERATORS
# =============================================================================

class NameVariationGenerator:
    """Generates realistic name variations that preserve similarity."""
    
    def __init__(
        self, 
        typo_rate: float = 0.05,
        abbreviation_rate: float = 0.05,
        missing_middle_rate: float = 0.563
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
        """Generate a realistic variant of a canonical name."""
        if canonical_name is None:
            return None
        
        if is_middle and random.random() < self.missing_middle_rate:
            return None
        
        variant = canonical_name
        
        r = random.random()
        if r < self.typo_rate:
            variant = self._introduce_typo(variant)
        elif r < self.typo_rate + self.abbreviation_rate:
            if is_middle:
                variant = self._abbreviate(variant)
        
        return variant
    
    def _introduce_typo(self, name: str) -> str:
        """Introduce a single character typo that preserves similarity."""
        if len(name) < 3:
            return name
        
        typo_type = random.choices(
            ['transpose', 'substitute', 'double', 'drop'],
            weights=[0.4, 0.3, 0.15, 0.15]
        )[0]
        
        pos = random.randint(1, len(name) - 2)
        
        if typo_type == 'transpose' and pos < len(name) - 1:
            chars = list(name)
            chars[pos], chars[pos+1] = chars[pos+1], chars[pos]
            return ''.join(chars)
        elif typo_type == 'substitute':
            chars = list(name)
            similar = {
                'a': 'e', 'e': 'a', 'i': 'y', 'o': 'u', 'u': 'o',
                'n': 'm', 'm': 'n', 's': 'z', 'c': 'k', 'k': 'c',
            }
            old_char = chars[pos].lower()
            new_char = similar.get(old_char, old_char)
            chars[pos] = new_char if chars[pos].islower() else new_char.upper()
            return ''.join(chars)
        elif typo_type == 'double':
            return name[:pos] + name[pos] + name[pos:]
        elif typo_type == 'drop':
            return name[:pos] + name[pos+1:]
        
        return name
    
    def _abbreviate(self, name: str) -> str:
        """Abbreviate a name to first letter + period."""
        if name and len(name) > 1:
            return name[0] + '.'
        return name


class OrgNameVariationGenerator:
    """Generates realistic organization name variations."""
    
    SUFFIX_VARIATIONS = {
        'INC': ['INC.', 'INC', 'INCORPORATED', 'INC,'],
        'LLC': ['LLC', 'L.L.C.', 'L L C', 'LIMITED LIABILITY'],
        'CORP': ['CORP', 'CORP.', 'CORPORATION'],
        'CO': ['CO', 'CO.', 'COMPANY'],
    }
    
    def __init__(self, typo_rate: float = 0.05, abbreviation_rate: float = 0.15):
        self.typo_rate = typo_rate
        self.abbreviation_rate = abbreviation_rate
    
    def generate_variant(self, canonical_name: str) -> str:
        """Generate a realistic variant of an organization name."""
        if not canonical_name:
            return canonical_name
        
        variant = canonical_name
        
        r = random.random()
        if r < self.typo_rate:
            variant = self._introduce_typo(variant)
        elif r < self.typo_rate + self.abbreviation_rate:
            variant = self._vary_suffix(variant)
        
        return variant
    
    def _introduce_typo(self, name: str) -> str:
        """Introduce a typo in org name."""
        if len(name) < 5:
            return name
        
        pos = random.randint(1, len(name) - 2)
        chars = list(name)
        
        if pos < len(name) - 1:
            chars[pos], chars[pos+1] = chars[pos+1], chars[pos]
        
        return ''.join(chars)
    
    def _vary_suffix(self, name: str) -> str:
        """Vary the business suffix."""
        for canonical, variations in self.SUFFIX_VARIATIONS.items():
            if canonical in name.upper():
                new_suffix = random.choice(variations)
                import re
                pattern = re.compile(re.escape(canonical), re.IGNORECASE)
                return pattern.sub(new_suffix, name, count=1)
        return name


class DepartmentNameVariationGenerator:
    """
    Generates realistic department name variations.
    
    Variations include:
    - Abbreviation vs full name (e.g. "CPD" vs "CHICAGO POLICE DEPARTMENT")
    - Missing "DEPARTMENT OF" prefix
    - "CITY OF CHICAGO" prefix additions
    - Full canonical name
    """
    
    def generate_variant(self, dept: Dict[str, str]) -> Tuple[str, str]:
        """
        Generate a variant of department name.
        
        Args:
            dept: Dict with 'name' and 'abbrev' keys
            
        Returns:
            Tuple of (name_variant, abbreviation)
        """
        name = dept['name']
        abbrev = dept['abbrev']
        
        r = random.random()
        
        if r < 0.3:
            # Use abbreviation only
            return abbrev, abbrev
        elif r < 0.5:
            # Remove "DEPARTMENT OF" prefix
            name = name.replace('DEPARTMENT OF ', '')
            name = name.replace('CHICAGO ', '')
            return name, abbrev
        elif r < 0.7:
            # Add "CITY OF CHICAGO" prefix
            if not name.startswith('CHICAGO'):
                name = f"CITY OF CHICAGO {name}"
            return name, abbrev
        else:
            # Full canonical name
            return name, abbrev


# =============================================================================
# REFERENCE DATA
# =============================================================================

# Person names — Production-weighted pools
# Top names appear with higher frequency (matching Chicago KG demographics),
# long tail provides realistic uniqueness for a 5K entity sample.
# ~200 first names × ~200 last names = 40K combinations >> 5K entities
DEFAULT_FIRST_NAMES = [
    # Tier 1: High frequency (Chicago top names, ~3% each)
    'MICHAEL', 'JOHN', 'DAVID', 'JAMES', 'ROBERT',
    # Tier 2: Common (~2% each)
    'WILLIAM', 'RICHARD', 'JOSEPH', 'THOMAS', 'CHARLES',
    'CHRISTOPHER', 'DANIEL', 'MATTHEW', 'ANTHONY', 'MARK',
    'DONALD', 'STEVEN', 'PAUL', 'ANDREW', 'JOSHUA',
    'KENNETH', 'KEVIN', 'BRIAN', 'GEORGE', 'TIMOTHY',
    'RONALD', 'EDWARD', 'JASON', 'JEFFREY', 'RYAN',
    # Tier 3: Moderate female (~1.5% each)
    'MARY', 'PATRICIA', 'JENNIFER', 'LINDA', 'ELIZABETH',
    'BARBARA', 'SUSAN', 'JESSICA', 'SARAH', 'KAREN',
    'NANCY', 'LISA', 'MARGARET', 'BETTY', 'SANDRA',
    'ASHLEY', 'DOROTHY', 'KIMBERLY', 'EMILY', 'DONNA',
    'MICHELLE', 'CAROL', 'AMANDA', 'MELISSA', 'DEBORAH',
    'STEPHANIE', 'REBECCA', 'SHARON', 'LAURA', 'CYNTHIA',
    # Tier 4: Less common (~0.5% each)
    'RAYMOND', 'DENNIS', 'JERRY', 'LARRY', 'CARL',
    'SCOTT', 'FRANK', 'JOSE', 'GREGORY', 'ROGER',
    'HENRY', 'PETER', 'RALPH', 'SAMUEL', 'EUGENE',
    'WAYNE', 'ROY', 'LOUIS', 'RUSSELL', 'VINCENT',
    'PHILIP', 'BOBBY', 'HARRY', 'ALBERT', 'JOHNNY',
    'BRUCE', 'BILLY', 'GERALD', 'KEITH', 'TERRY',
    'ARTHUR', 'LAWRENCE', 'JESSE', 'DYLAN', 'BRYAN',
    'JOE', 'JORDAN', 'BILLY', 'ALBERT', 'WILLIE',
    'GABRIEL', 'LOGAN', 'ALAN', 'JUAN', 'WAYNE',
    'ELIJAH', 'RANDY', 'HOWARD', 'VINCENT', 'LIAM',
    'VICTOR', 'MARTIN', 'ERNEST', 'PHILLIP', 'TODD',
    'CRAIG', 'ALAN', 'SHAWN', 'CLARENCE', 'SEAN',
    'DALE', 'CURTIS', 'ANTONIO', 'PEDRO', 'MIGUEL',
    'ALEJANDRO', 'CARLOS', 'RICARDO', 'RAFAEL', 'FERNANDO',
    'OSCAR', 'MARIO', 'LUIS', 'EDUARDO', 'ROBERTO',
    'JAIME', 'FRANCISCO', 'JORGE', 'ARTURO', 'MARCO',
    'TERESA', 'ANN', 'JANET', 'CATHERINE', 'FRANCES',
    'DIANE', 'RUTH', 'CHERYL', 'MARTHA', 'JOYCE',
    'VIRGINIA', 'VICTORIA', 'KELLY', 'CHRISTINA', 'JOAN',
    'EVELYN', 'JUDITH', 'MEGAN', 'ANDREA', 'HEATHER',
    'TERESA', 'DENISE', 'TAMMY', 'IRENE', 'JANE',
    'LORI', 'RACHEL', 'MARILYN', 'ANDREA', 'KATHRYN',
    'JANICE', 'JEAN', 'ABIGAIL', 'ALICE', 'JULIA',
    'JUDY', 'SOPHIA', 'GRACE', 'DENISE', 'AMBER',
    'MARIA', 'ROSA', 'CARMEN', 'ELENA', 'GUADALUPE',
    'LETICIA', 'ANA', 'SILVIA', 'LUCIA', 'PATRICIA',
    'YOLANDA', 'GLORIA', 'ALICIA', 'GABRIELA', 'ADRIANA',
    'DIANA', 'CLAUDIA', 'VERONICA', 'NORMA', 'RAQUEL',
    'PRIYA', 'ANITA', 'DEEPA', 'NEHA', 'SUNITA',
    'RAVI', 'AMIT', 'SANJAY', 'RAHUL', 'VIKRAM',
    'SUNIL', 'ANIL', 'RAJESH', 'MANOJ', 'AJAY',
    'JIN', 'WEI', 'MING', 'HYUN', 'SANG',
    'YOUNG', 'SUNG', 'DONG', 'SEUNG', 'CHANG',
]
# Weights: tier 1 = 3.0, tier 2 = 2.0, tier 3 = 1.5, tier 4 = 0.5, tier 5+ = 0.3
DEFAULT_FIRST_NAME_WEIGHTS = (
    [3.0] * 5 +     # Tier 1: MICHAEL..ROBERT
    [2.0] * 25 +    # Tier 2: WILLIAM..RYAN
    [1.5] * 30 +    # Tier 3: MARY..CYNTHIA
    [0.5] * 95 +    # Tier 4+: long tail
    [0.3] * (len(DEFAULT_FIRST_NAMES) - 155)  # Remaining
)
# Normalize if list sizes don't match (safety)
if len(DEFAULT_FIRST_NAME_WEIGHTS) < len(DEFAULT_FIRST_NAMES):
    DEFAULT_FIRST_NAME_WEIGHTS.extend([0.3] * (len(DEFAULT_FIRST_NAMES) - len(DEFAULT_FIRST_NAME_WEIGHTS)))
DEFAULT_FIRST_NAME_WEIGHTS = DEFAULT_FIRST_NAME_WEIGHTS[:len(DEFAULT_FIRST_NAMES)]

DEFAULT_MIDDLE_NAMES = [
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K', 'L', 'M',
    'N', 'O', 'P', 'R', 'S', 'T', 'V', 'W',
    'JAMES', 'MICHAEL', 'WILLIAM', 'ROBERT', 'DAVID', 'JOSEPH', 'JOHN',
    'THOMAS', 'DANIEL', 'PAUL', 'MARK', 'EDWARD', 'CHARLES', 'ANDREW',
    'MARIE', 'ANN', 'LYNN', 'LEE', 'GRACE', 'ROSE', 'MAE', 'JEAN',
    'ELIZABETH', 'LOUISE', 'RAE', 'JANE', 'NICOLE', 'RENEE', 'KAY',
    'KUMAR', 'SINGH', 'ALI', 'MOHAMMED', 'AHMED',
]

DEFAULT_LAST_NAMES = [
    # Tier 1: Chicago high frequency (~2-3% each)
    'PATEL', 'KIM', 'JOHNSON', 'SMITH', 'WILLIAMS',
    # Tier 2: Common (~1.5% each)
    'LEE', 'GARCIA', 'JONES', 'BROWN', 'DAVIS',
    'MARTINEZ', 'HERNANDEZ', 'RODRIGUEZ', 'LOPEZ', 'GONZALEZ',
    'WILSON', 'ANDERSON', 'THOMAS', 'TAYLOR', 'MOORE',
    'JACKSON', 'MARTIN', 'WHITE', 'HARRIS', 'THOMPSON',
    'CLARK', 'LEWIS', 'ROBINSON', 'WALKER', 'YOUNG',
    'ALLEN', 'KING', 'WRIGHT', 'SCOTT', 'HILL',
    # Tier 3: Moderate (~0.8% each)
    'GREEN', 'ADAMS', 'BAKER', 'HALL', 'NELSON',
    'CARTER', 'MITCHELL', 'PEREZ', 'ROBERTS', 'TURNER',
    'PHILLIPS', 'CAMPBELL', 'PARKER', 'EVANS', 'EDWARDS',
    'COLLINS', 'STEWART', 'SANCHEZ', 'MORRIS', 'ROGERS',
    'REED', 'COOK', 'MORGAN', 'BELL', 'MURPHY',
    'BAILEY', 'RIVERA', 'COOPER', 'RICHARDSON', 'COX',
    'HOWARD', 'WARD', 'TORRES', 'PETERSON', 'GRAY',
    'RAMIREZ', 'JAMES', 'WATSON', 'BROOKS', 'KELLY',
    'SANDERS', 'PRICE', 'BENNETT', 'WOOD', 'BARNES',
    'ROSS', 'HENDERSON', 'COLEMAN', 'JENKINS', 'PERRY',
    'POWELL', 'LONG', 'PATTERSON', 'HUGHES', 'FLORES',
    'WASHINGTON', 'BUTLER', 'SIMMONS', 'FOSTER', 'BRYANT',
    # Tier 4: Less common (~0.3% each)
    'ALEXANDER', 'RUSSELL', 'GRIFFIN', 'DIAZ', 'HAYES',
    'MYERS', 'FORD', 'HAMILTON', 'GRAHAM', 'SULLIVAN',
    'WALLACE', 'WOODS', 'COLE', 'WEST', 'JORDAN',
    'OWENS', 'REYNOLDS', 'FISHER', 'ELLIS', 'HARRISON',
    'GIBSON', 'MCDONALD', 'CRUZ', 'MARSHALL', 'GOMEZ',
    'MURRAY', 'FREEMAN', 'WELLS', 'WEBB', 'SIMPSON',
    'STEVENS', 'TUCKER', 'PORTER', 'HUNTER', 'HICKS',
    'CRAWFORD', 'HENRY', 'BOYD', 'MASON', 'MORALES',
    'KENNEDY', 'WARREN', 'DIXON', 'RAMOS', 'REYES',
    'BURNS', 'GORDON', 'SHAW', 'HOLMES', 'RICE',
    'ROBERTSON', 'HUNT', 'BLACK', 'DANIELS', 'PALMER',
    'MILLS', 'NICHOLS', 'GRANT', 'KNIGHT', 'FERGUSON',
    'ROSE', 'STONE', 'HAWKINS', 'DUNN', 'PERKINS',
    'HUDSON', 'SPENCER', 'GARDNER', 'STEPHENS', 'PAYNE',
    'PIERCE', 'BERRY', 'MATTHEWS', 'ARNOLD', 'WAGNER',
    'WILLIS', 'RAY', 'WATKINS', 'OLSON', 'CARROLL',
    'DUNCAN', 'SNYDER', 'HART', 'CUNNINGHAM', 'BRADLEY',
    # Tier 5: South Asian / East Asian / Hispanic surnames (Chicago demographics)
    'SHAH', 'SINGH', 'KUMAR', 'GUPTA', 'DESAI',
    'MEHTA', 'JAIN', 'SHARMA', 'AGARWAL', 'MODI',
    'BHATIA', 'REDDY', 'NAIR', 'RAO', 'IYER',
    'PARK', 'CHOI', 'JUNG', 'KANG', 'CHO',
    'YOON', 'JANG', 'LIM', 'HAN', 'SHIN',
    'CHEN', 'WANG', 'LI', 'ZHANG', 'LIU',
    'YANG', 'HUANG', 'WU', 'ZHOU', 'XU',
    'NGUYEN', 'TRAN', 'KHAN', 'AHMED', 'HUSSAIN',
    'MILLER', 'WEBER', 'MULLER', 'SCHMIDT', 'SCHNEIDER',
    'OCONNOR', 'MURPHY', 'BYRNE', 'OBRIEN', 'RYAN',
]
# Weights: tier 1 = 3.0, tier 2 = 1.5, tier 3 = 0.8, tier 4 = 0.3, tier 5 = 0.3
DEFAULT_LAST_NAME_WEIGHTS = (
    [3.0] * 5 +     # Tier 1: PATEL..WILLIAMS
    [1.5] * 25 +    # Tier 2: LEE..HILL
    [0.8] * 60 +    # Tier 3: GREEN..BRYANT
    [0.3] * 85 +    # Tier 4: ALEXANDER..BRADLEY
    [0.3] * (len(DEFAULT_LAST_NAMES) - 175)  # Tier 5: ethnic surnames
)
if len(DEFAULT_LAST_NAME_WEIGHTS) < len(DEFAULT_LAST_NAMES):
    DEFAULT_LAST_NAME_WEIGHTS.extend([0.3] * (len(DEFAULT_LAST_NAMES) - len(DEFAULT_LAST_NAME_WEIGHTS)))
DEFAULT_LAST_NAME_WEIGHTS = DEFAULT_LAST_NAME_WEIGHTS[:len(DEFAULT_LAST_NAMES)]

DEFAULT_TITLES = [
    'PRESIDENT', 'PRESIDENT', 'PRESIDENT', 'PRESIDENT',
    'SECRETARY', 'SECRETARY', 'SECRETARY',
    'SOLE PROPRIETOR', 'SOLE PROPRIETOR',
    'MANAGING MEMBER', 'INDIVIDUAL', 'OTHER', 'MEMBER',
    'VICE PRESIDENT', 'SHAREHOLDER', 'PARTNER', 'MANAGER',
]

# Organization data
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

SUFFIX_WEIGHTS = [
    ('INC', 0.326), ('LLC', 0.043), ('CORP', 0.028), ('CO', 0.066),
    ('COMPANY', 0.050), ('CORPORATION', 0.031), ('LIMITED', 0.026), ('SERVICES', 0.053),
]

LICENSE_CODES = [
    ('1010', 'Limited Business License'),
    ('1006', 'Retail Food Establishment'),
    ('4404', 'Regulated Business License'),
    ('1475', 'Consumption on Premises'),
]

# Department data (from production dept_cluster.py)
CHICAGO_DEPARTMENTS = [
    {'name': 'CHICAGO POLICE DEPARTMENT', 'abbrev': 'CPD', 'category': 'PUBLIC_SAFETY'},
    {'name': 'CHICAGO FIRE DEPARTMENT', 'abbrev': 'CFD', 'category': 'PUBLIC_SAFETY'},
    {'name': 'DEPARTMENT OF FAMILY AND SUPPORT SERVICES', 'abbrev': 'DFSS', 'category': 'SOCIAL_SERVICES'},
    {'name': 'CHICAGO DEPARTMENT OF TRANSPORTATION', 'abbrev': 'CDOT', 'category': 'INFRASTRUCTURE'},
    {'name': 'DEPARTMENT OF HUMAN RESOURCES', 'abbrev': 'DHR', 'category': 'ADMINISTRATIVE'},
    {'name': 'CHICAGO DEPARTMENT OF PUBLIC HEALTH', 'abbrev': 'CDPH', 'category': 'HEALTH'},
    {'name': 'DEPARTMENT OF BUILDINGS', 'abbrev': 'DOB', 'category': 'INFRASTRUCTURE'},
    {'name': 'CHICAGO DEPARTMENT OF AVIATION', 'abbrev': 'CDA', 'category': 'INFRASTRUCTURE'},
    {'name': 'DEPARTMENT OF WATER MANAGEMENT', 'abbrev': 'DWM', 'category': 'INFRASTRUCTURE'},
    {'name': 'DEPARTMENT OF HOUSING', 'abbrev': 'DOH', 'category': 'SOCIAL_SERVICES'},
    {'name': 'DEPARTMENT OF STREETS AND SANITATION', 'abbrev': 'DSS', 'category': 'INFRASTRUCTURE'},
    {'name': 'DEPARTMENT OF PLANNING AND DEVELOPMENT', 'abbrev': 'DPD', 'category': 'ADMINISTRATIVE'},
    {'name': 'DEPARTMENT OF FINANCE', 'abbrev': 'DOF', 'category': 'ADMINISTRATIVE'},
    {'name': 'OFFICE OF EMERGENCY MANAGEMENT AND COMMUNICATIONS', 'abbrev': 'OEMC', 'category': 'PUBLIC_SAFETY'},
    {'name': 'DEPARTMENT OF FLEET AND FACILITY MANAGEMENT', 'abbrev': 'DFFM', 'category': 'ADMINISTRATIVE'},
    {'name': 'DEPARTMENT OF CULTURAL AFFAIRS AND SPECIAL EVENTS', 'abbrev': 'DCASE', 'category': 'CULTURAL'},
    {'name': 'DEPARTMENT OF BUSINESS AFFAIRS AND CONSUMER PROTECTION', 'abbrev': 'BACP', 'category': 'ADMINISTRATIVE'},
    {'name': 'DEPARTMENT OF LAW', 'abbrev': 'DOL', 'category': 'ADMINISTRATIVE'},
    {'name': 'OFFICE OF THE MAYOR', 'abbrev': 'MAYOR', 'category': 'EXECUTIVE'},
    {'name': 'DEPARTMENT OF PROCUREMENT SERVICES', 'abbrev': 'DPS', 'category': 'ADMINISTRATIVE'},
]

# Contract data
CONTRACT_TYPES = [
    ('DELEGATE AGENCY', 0.30), ('CONTRACT', 0.25), ('PURCHASE ORDER', 0.20),
    ('BLANKET ORDER', 0.10), ('TASK ORDER', 0.08), ('INTERGOVERNMENTAL AGREEMENT', 0.05),
    ('OTHER', 0.02),
]

PROCUREMENT_TYPES = ['COMPETITIVE BID', 'SOLE SOURCE', 'EMERGENCY', 'SMALL PURCHASE', 'RFP', 'RFQ']

CONTRACT_DESCRIPTIONS = {
    'PUBLIC_SAFETY': ['Security services', 'Police equipment maintenance', 'Emergency response equipment'],
    'INFRASTRUCTURE': ['Road resurfacing', 'Water main replacement', 'Bridge maintenance'],
    'SOCIAL_SERVICES': ['Youth development programs', 'Senior services', 'Homeless prevention'],
    'ADMINISTRATIVE': ['IT consulting', 'Legal services', 'Accounting services'],
    'HEALTH': ['Medical supplies', 'Health screening', 'Mental health services'],
    'CULTURAL': ['Event management', 'Arts programming'],
    'EXECUTIVE': ['Strategic consulting', 'Policy analysis'],
}

AWARD_DISTRIBUTIONS = {
    'DELEGATE AGENCY': {'min': 50000, 'max': 2000000, 'mean': 500000},
    'CONTRACT': {'min': 10000, 'max': 5000000, 'mean': 250000},
    'PURCHASE ORDER': {'min': 1000, 'max': 100000, 'mean': 25000},
    'BLANKET ORDER': {'min': 5000, 'max': 500000, 'mean': 100000},
    'TASK ORDER': {'min': 10000, 'max': 1000000, 'mean': 150000},
    'INTERGOVERNMENTAL AGREEMENT': {'min': 100000, 'max': 10000000, 'mean': 1000000},
    'OTHER': {'min': 1000, 'max': 50000, 'mean': 15000},
}


# =============================================================================
# INTEGRATED GENERATOR
# =============================================================================

class IntegratedSyntheticGenerator:
    """
    Unified synthetic data generator for the MLOps Knowledge Graph pipeline.
    
    Generates all entity types with cross-entity relationships:
    - People + Organizations          (base)
    - Departments + Contracts         (extended, opt-in via parameters)
    - Person-Department assignments   (blocking signal)
    - Expected similarity edges       (for evaluation)
    
    Extended features are activated by passing num_departments / num_contracts 
    to generate(). When omitted, only base entities are created — fully 
    backward-compatible with existing pipeline.
    """
    
    def __init__(self, diagnostics: Dict[str, Any]):
        """
        Initialize with diagnostics from graph_diagnostics.py.
        
        Args:
            diagnostics: Output from GraphDiagnosticsCollector.collect_all()
        """
        self.diagnostics = diagnostics
        self._load_statistics()
        
        # Initialize variation generators
        self.person_name_generator = NameVariationGenerator(
            typo_rate=0.05,
            abbreviation_rate=0.05,
            missing_middle_rate=self.middle_name_null_rate
        )
        self.org_name_generator = OrgNameVariationGenerator(
            typo_rate=0.05,
            abbreviation_rate=0.15
        )
        self.dept_name_generator = DepartmentNameVariationGenerator()
        
        # Base entity data
        self.true_organizations: List[TrueOrganization] = []
        self.org_records: List[SyntheticOrgRecord] = []
        self.true_people: List[TruePerson] = []
        self.person_records: List[SyntheticPersonRecord] = []
        
        # Extended entity data
        self.departments: List[SyntheticDepartment] = []
        self.contracts: List[SyntheticContract] = []
        self.contract_records: List[SyntheticContractRecord] = []
        self.person_dept_assignments: List[PersonDepartmentAssignment] = []
        
        # Expected edges for evaluation
        self.expected_person_edges: List[ExpectedEdge] = []
        self.expected_org_edges: List[ExpectedEdge] = []
        
        # Cross-reference maps
        self.org_id_to_entity: Dict[str, TrueOrganization] = {}
        self.dept_name_to_entity: Dict[str, SyntheticDepartment] = {}
        self.org_contract_counts: Dict[str, int] = defaultdict(int)
        
        # Counters
        self._org_counter = 0
        self._person_counter = 0
        self._contract_counter = 0
        self._contract_record_counter = 0
        
        # Mode flags
        self.use_dissimilar_names = False
        
        logging.info("IntegratedSyntheticGenerator initialized")
    
    def _load_statistics(self):
        """Load all statistics from diagnostics."""
        # People statistics
        people = self.diagnostics.get('people', {})
        self.people_cluster_sizes = people.get('clustering', {}).get('sizes', [1]*73 + [2]*17 + [3]*5 + [4,5])
        self.people_cross_source_ratio = people.get('cross_source', {}).get('cross_source_ratio', 0.05)
        self.middle_name_null_rate = people.get('null_rates', {}).get('middleName', 0.563)
        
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
        person_to_org = cross_entity.get('person_to_org', {})
        self.employer_coverage_rate = person_to_org.get('employer_coverage_rate', 0.85)
        
        org_overlap = cross_entity.get('org_source_overlap', {})
        self.org_cross_source_rate = org_overlap.get('overlap_rate_contracts', 0.029)
        
        logging.info(f"Loaded statistics:")
        logging.info(f"  People cross-source ratio: {self.people_cross_source_ratio:.1%}")
        logging.info(f"  Employer coverage rate: {self.employer_coverage_rate:.1%}")
        logging.info(f"  Org DBA variation rate: {self.org_dba_variation_rate:.1%}")
        logging.info(f"  Middle name null rate: {self.middle_name_null_rate:.1%}")
    
    # =========================================================================
    # MAIN GENERATION METHOD
    # =========================================================================
    
    def generate(
        self,
        num_people: int = 5000,
        num_orgs: int = 1000,
        num_departments: Optional[int] = None,
        num_contracts: Optional[int] = None,
        person_dept_rate: float = 0.0,
        random_seed: Optional[int] = None,
        compute_expected_edges: bool = True,
        num_days: int = 5,
        quality_shock_day: Optional[int] = None,
        quality_shock_typo_rate: float = 0.0,
        quality_shock_employer_null_rate: float = 0.80,
    ):
        """
        Generate all synthetic data with cross-entity relationships.

        Args:
            num_people: Number of true person entities
            num_orgs: Number of true organization entities
            num_departments: Number of departments (None = skip departments)
            num_contracts: Number of contracts (None = skip contracts)
            person_dept_rate: Fraction of people to assign to departments (0 = none)
            random_seed: Random seed for reproducibility
            compute_expected_edges: Whether to compute expected similarity edges
            num_days: Number of days to assign batch days
            quality_shock_day: Batch day at which data quality degrades (None = no shock)
            quality_shock_typo_rate: Extra typo probability per name component for post-shock records
            quality_shock_employer_null_rate: Probability of nulling employer_id for post-shock records
        """
        if random_seed is not None:
            random.seed(random_seed)
            logging.info(f"Random seed: {random_seed}")
        
        logging.info("=" * 70)
        logging.info("GENERATING INTEGRATED SYNTHETIC DATA")
        logging.info("=" * 70)
        
        # Step 1: Generate departments (if requested)
        if num_departments is not None and num_departments > 0:
            logging.info(f"\nStep 1: Generating {num_departments} departments...")
            self._generate_departments(num_departments)
        else:
            logging.info("\nStep 1: Skipping department generation")
        
        # Step 2: Generate organizations
        logging.info(f"\nStep 2: Generating {num_orgs} organizations...")
        self._generate_organizations(num_orgs)
        
        # Step 3: Generate contracts (if requested and have departments)
        if num_contracts is not None and num_contracts > 0 and self.departments:
            logging.info(f"\nStep 3: Generating {num_contracts} contracts...")
            self._generate_contracts(num_contracts)
        else:
            logging.info("\nStep 3: Skipping contract generation")
        
        # Step 4: Generate people
        logging.info(f"\nStep 4: Generating {num_people} people...")
        self._generate_people(num_people)
        
        # Step 5: Assign departments to people (if requested)
        if person_dept_rate > 0 and self.departments:
            logging.info(f"\nStep 5: Assigning departments to {person_dept_rate:.0%} of people...")
            self._assign_departments_to_people(person_dept_rate)
        else:
            logging.info("\nStep 5: Skipping person-department assignments")
        
        # Step 6: Assign batch days
        logging.info("\nStep 6: Assigning batch days...")
        self._assign_batch_days(num_days=num_days)

        # Step 6.5: Apply quality shock (if configured)
        if quality_shock_day is not None:
            logging.info(f"\nStep 6.5: Applying quality shock (day >= {quality_shock_day}, "
                         f"typo_rate={quality_shock_typo_rate:.0%}, "
                         f"employer_null_rate={quality_shock_employer_null_rate:.0%})...")
            self._apply_quality_shock(quality_shock_day, quality_shock_typo_rate,
                                      num_days, quality_shock_employer_null_rate)

        # Step 7: Compute expected edges
        if compute_expected_edges:
            logging.info("\nStep 7: Computing expected similarity edges...")
            self._compute_expected_edges()
        
        # Summary
        logging.info("=" * 70)
        logging.info("GENERATION COMPLETE")
        logging.info(f"  Departments: {len(self.departments)}")
        logging.info(f"  Organizations: {len(self.true_organizations)} entities, {len(self.org_records)} records")
        logging.info(f"  Contracts: {len(self.contracts)} contracts, {len(self.contract_records)} records")
        logging.info(f"  People: {len(self.true_people)} entities, {len(self.person_records)} records")
        logging.info(f"  Person-Dept assignments: {len(self.person_dept_assignments)}")
        if compute_expected_edges:
            logging.info(f"  Expected person edges: {len(self.expected_person_edges)}")
            logging.info(f"  Expected org edges: {len(self.expected_org_edges)}")
        logging.info("=" * 70)
    
    # =========================================================================
    # DEPARTMENT GENERATION
    # =========================================================================
    
    def _generate_departments(self, num_departments: int):
        """Generate department entities with name variations."""
        depts_to_use = CHICAGO_DEPARTMENTS[:min(num_departments, len(CHICAGO_DEPARTMENTS))]
        
        for i, dept_data in enumerate(depts_to_use):
            entity_id = f"DEPT_{i+1:05d}"
            
            # Generate a name variant (abbreviation, prefix removal, etc.)
            name_variant, abbrev = self.dept_name_generator.generate_variant(dept_data)
            
            dept = SyntheticDepartment(
                entity_id=entity_id,
                department_name=dept_data['name'],  # Canonical name
                abbreviation=abbrev,
                category=dept_data['category'],
                source="SYNTHETIC"
            )
            self.departments.append(dept)
            self.dept_name_to_entity[dept_data['name']] = dept
        
        logging.info(f"  Generated {len(self.departments)} departments")
    
    # =========================================================================
    # ORGANIZATION GENERATION
    # =========================================================================
    
    def _generate_organizations(self, num_orgs: int):
        """
        Generate organization entities and records in three phases:
        1. Create true entities with initial addresses
        2. Apply commercial co-location (different businesses sharing addresses)
        3. Generate records for each entity
        """
        # Phase 1: Create all true entities
        for i in range(num_orgs):
            entity_id = f"TRUE_ORG_{i:06d}"
            
            if random.random() < self.org_cross_source_rate:
                sources = ['licenses', 'contracts']
            else:
                sources = [random.choice(['licenses', 'contracts'])]
            
            canonical_name, industry = self._generate_org_name()
            canonical_address = self._generate_address()
            
            true_org = TrueOrganization(
                entity_id=entity_id,
                canonical_name=canonical_name,
                industry=industry,
                sources=sources,
                canonical_address=canonical_address,
            )
            self.true_organizations.append(true_org)
            self.org_id_to_entity[entity_id] = true_org
        
        # Phase 2: Model commercial co-location
        self._apply_commercial_colocation()
        
        # Phase 3: Generate records for each entity
        for true_org in self.true_organizations:
            for source in true_org.sources:
                if source == 'licenses':
                    num_records = random.choice(self.license_cluster_sizes)
                else:
                    num_records = random.choice(self.contract_cluster_sizes)
                
                num_records = min(num_records, 10)
                
                for j in range(num_records):
                    record = self._generate_org_record(true_org, source, j)
                    self.org_records.append(record)
        
        # Build mapping: true_org_entity_id → [org_record_ids]
        # Used by person generation to assign org record IDs as employer references
        # instead of true entity IDs, enabling cascading resolution to demonstrate value.
        self.org_entity_to_records: Dict[str, List[str]] = defaultdict(list)
        for rec in self.org_records:
            self.org_entity_to_records[rec.true_entity_id].append(rec.record_id)
        
        multi_record_orgs = sum(1 for recs in self.org_entity_to_records.values() if len(recs) > 1)
        logging.info(f"  Org entity→record mapping: {len(self.org_entity_to_records)} entities, "
                     f"{multi_record_orgs} with multiple records")
    
    def _apply_commercial_colocation(self):
        """
        Model commercial co-location: multiple businesses at the same address.
        
        In urban environments like Chicago, businesses frequently share physical
        addresses — office buildings, strip malls, co-working spaces, and commercial
        plazas. This creates realistic false positive candidates for address-based
        entity resolution.
        
        Additionally, commercial buildings often cluster similar businesses:
        - Medical office buildings (multiple clinics, practices)
        - Construction/trade yards (multiple contractors)
        - Food courts / restaurant rows
        - Professional service buildings (consultants, law firms)
        
        This "industry clustering" means co-located businesses often share key
        name tokens, making them genuinely hard to distinguish — which is the
        primary source of false positives in real-world org entity resolution.
        """
        orgs = self.true_organizations
        num_to_colocate = int(len(orgs) * 0.40)
        if num_to_colocate < 4:
            return
        
        # Select entities to co-locate (random subset)
        indices = random.sample(range(len(orgs)), num_to_colocate)
        random.shuffle(indices)
        
        # Group into multi-tenant buildings (3-8 entities per building)
        i = 0
        colocation_groups = 0
        industry_reassigned = 0
        while i < len(indices):
            group_size = min(random.randint(3, 8), len(indices) - i)
            if group_size < 2:
                break
            
            # All entities in the group share the first entity's address
            shared_address = orgs[indices[i]].canonical_address
            
            # Industry clustering: ~60% of co-located entities share the same
            # industry word as the anchor entity (simulates commercial clusters)
            group_industry = orgs[indices[i]].industry
            # Extract business word from anchor for near-identical name pairs
            anchor_words = orgs[indices[i]].canonical_name.split()
            group_word = anchor_words[0] if anchor_words[0] in BUSINESS_WORDS else None
            
            for j in range(i + 1, i + group_size):
                orgs[indices[j]].canonical_address = shared_address
                
                # Same-industry cluster creates genuinely confusable names
                if random.random() < 0.60:
                    orgs[indices[j]].industry = group_industry
                    # 30% chance of also sharing business word prefix
                    # (e.g., "PREMIER CONSTRUCTION INC" vs "PREMIER CONSTRUCTION LLC")
                    if random.random() < 0.30:
                        orgs[indices[j]].canonical_name = self._regenerate_name_with_industry(
                            group_industry, forced_word=group_word)
                    else:
                        orgs[indices[j]].canonical_name = self._regenerate_name_with_industry(
                            group_industry)
                    industry_reassigned += 1
            
            colocation_groups += 1
            i += group_size
        
        logging.info(f"  Co-location: {colocation_groups} buildings, {num_to_colocate} entities sharing addresses")
        logging.info(f"  Industry clustering: {industry_reassigned} entities reassigned to neighbor's industry")
    
    def _regenerate_name_with_industry(self, industry: str, forced_word: str = None) -> str:
        """Generate a new org name using a specific industry word.
        
        If forced_word is provided, uses that business word instead of random,
        creating near-identical names (e.g., 'PREMIER CONSTRUCTION INC' and 
        'PREMIER CONSTRUCTION LLC' — different companies, same building).
        """
        word = forced_word if forced_word else random.choice(BUSINESS_WORDS)
        suffixes, weights = zip(*SUFFIX_WEIGHTS)
        suffix = random.choices(suffixes, weights=weights)[0]
        
        pattern = random.choice(['word_industry_suffix', 'industry_suffix', 'word_industry'])
        if pattern == 'word_industry_suffix':
            return f"{word} {industry} {suffix}"
        elif pattern == 'industry_suffix':
            return f"{industry} {suffix}"
        else:
            return f"{word} {industry}"
    
    def _generate_org_name(self) -> Tuple[str, str]:
        """Generate a realistic organization name."""
        industry = random.choice(INDUSTRY_WORDS)
        word = random.choice(BUSINESS_WORDS)
        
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
    
    def _generate_org_record(self, true_org: TrueOrganization, source: str, index: int) -> SyntheticOrgRecord:
        """Generate a single organization record."""
        self._org_counter += 1
        record_id = f"ORG_REC_{self._org_counter:07d}"
        
        name_variant = self.org_name_generator.generate_variant(true_org.canonical_name)
        
        dba_name = None
        if random.random() < self.org_dba_variation_rate:
            dba_name = self._generate_dba_name(true_org.canonical_name)
        
        # Use entity's canonical address (shared across records of the same entity)
        # With small probability of minor variation (suite number, formatting)
        address = self._vary_address(true_org.canonical_address)
        business_id = f"BUS_{random.randint(100000, 999999)}"
        
        return SyntheticOrgRecord(
            record_id=record_id,
            true_entity_id=true_org.entity_id,
            org_name=name_variant,
            dba_name=dba_name,
            address=address,
            business_id=business_id,
            source=source.upper(),
            batch_day=0,
            license_code=random.choice(LICENSE_CODES)[0] if source == 'licenses' else None,
            department=random.choice(CHICAGO_DEPARTMENTS)['name'] if source == 'contracts' else None,
            vendor_id=f"V{random.randint(10000, 99999)}" if source == 'contracts' else None,
        )
    
    def _generate_dba_name(self, canonical_name: str) -> str:
        """Generate a DBA (Doing Business As) name."""
        words = canonical_name.split()
        if len(words) > 2:
            return ' '.join(words[:2])
        return canonical_name + " DBA"
    
    def _generate_address(self) -> str:
        """Generate a realistic Chicago address."""
        street_num = random.randint(100, 9999)
        streets = ['MICHIGAN AVE', 'STATE ST', 'CLARK ST', 'HALSTED ST', 'ASHLAND AVE',
                   'WESTERN AVE', 'PULASKI RD', 'CICERO AVE', 'KEDZIE AVE', 'CALIFORNIA AVE']
        return f"{street_num} {random.choice(streets)}"
    
    def _vary_address(self, canonical_address: str) -> str:
        """
        Apply minor realistic variations to an address.
        
        In real-world data, business records from the same entity have highly
        consistent addresses (~90% identical), with occasional differences from
        data entry (suite numbers added) or formatting (abbreviation changes).
        
        The 10% variation rate means that for a 2-record entity, P(both records
        share exact address) ≈ 81%, creating a realistic recall ceiling.
        """
        r = random.random()
        if r < 0.90:
            # Exact match — most common case
            return canonical_address
        elif r < 0.95:
            # Add suite/floor number (different Address node in Neo4j)
            suite = random.choice([
                f" STE {random.randint(100, 999)}",
                f" FL {random.randint(1, 30)}",
                f" UNIT {random.choice('ABCDEFGH')}",
            ])
            return canonical_address + suite
        else:
            # Minor abbreviation variation (different Address node in Neo4j)
            variations = {
                'AVE': 'AV', 'ST': 'STREET', 'RD': 'ROAD',
                'AV': 'AVE', 'STREET': 'ST', 'ROAD': 'RD',
            }
            result = canonical_address
            for old, new in variations.items():
                if result.endswith(old):
                    result = result[:-len(old)] + new
                    break
            return result
    
    # =========================================================================
    # CONTRACT GENERATION
    # =========================================================================
    
    def _generate_contracts(self, num_contracts: int):
        """
        Generate contracts and contract records.
        
        Uses a realistic distribution where most vendors have few contracts 
        but some vendors accumulate many (power-law-like).
        """
        org_list = list(self.true_organizations)
        
        # Distribute contracts across vendors (not all orgs are vendors)
        # Weights: 50% get 1 contract, 25% get 2, etc.
        vendor_weights = [0.50, 0.25, 0.12, 0.07, 0.04, 0.02]
        
        vendor_pool = list(org_list)
        random.shuffle(vendor_pool)
        
        # Build contract-to-vendor assignment
        vendor_contract_targets: Dict[str, int] = {}
        remaining = num_contracts
        
        for org in vendor_pool:
            if remaining <= 0:
                break
            n = random.choices(range(1, len(vendor_weights) + 1), weights=vendor_weights)[0]
            n = min(n, remaining)
            vendor_contract_targets[org.entity_id] = n
            remaining -= n
        
        # Assign any leftover contracts to random existing vendors
        while remaining > 0:
            org_id = random.choice(list(vendor_contract_targets.keys()))
            vendor_contract_targets[org_id] += 1
            remaining -= 1
        
        # Generate contracts
        for org_id, n_contracts in vendor_contract_targets.items():
            for _ in range(n_contracts):
                self._contract_counter += 1
                contract_id = f"PO-{random.randint(100000, 999999)}"
                
                dept = random.choice(self.departments)
                
                contract_type = random.choices(
                    [ct[0] for ct in CONTRACT_TYPES],
                    weights=[ct[1] for ct in CONTRACT_TYPES]
                )[0]
                
                self.org_contract_counts[org_id] += 1
                
                # Generate 1-3 contract records per contract
                num_records = random.choices([1, 2, 3], weights=[0.6, 0.3, 0.1])[0]
                contract_names = []
                
                for _ in range(num_records):
                    self._contract_record_counter += 1
                    
                    descriptions = CONTRACT_DESCRIPTIONS.get(dept.category, ['General services'])
                    description = random.choice(descriptions)
                    contract_names.append(description)
                    
                    dist = AWARD_DISTRIBUTIONS.get(contract_type, AWARD_DISTRIBUTIONS['OTHER'])
                    amount = max(dist['min'], random.gauss(dist['mean'], dist['mean'] * 0.4))
                    amount = min(amount, dist['max'])
                    
                    record = SyntheticContractRecord(
                        record_id=f"CONTRACT_REC_{self._contract_record_counter:07d}",
                        contract_id=contract_id,
                        vendor_org_id=org_id,
                        name=description,
                        amount=round(amount, 2),
                        start_date="01/01/2024",
                        end_date="12/31/2024",
                        procurement_type=random.choice(PROCUREMENT_TYPES),
                        source="SYNTHETIC",
                        batch_day=0
                    )
                    self.contract_records.append(record)
                
                contract = SyntheticContract(
                    contract_id=contract_id,
                    names=contract_names,
                    department_id=dept.department_name,
                    contract_type=contract_type,
                    start_date="01/01/2024",
                    end_date="12/31/2024"
                )
                self.contracts.append(contract)
        
        avg_per_vendor = len(self.contracts) / len(vendor_contract_targets) if vendor_contract_targets else 0
        logging.info(f"  Generated {len(self.contracts)} contracts, {len(self.contract_records)} records")
        logging.info(f"  Vendors with contracts: {len(vendor_contract_targets)}, avg {avg_per_vendor:.1f}/vendor")
    
    # =========================================================================
    # PEOPLE GENERATION
    # =========================================================================
    
    def _generate_people(self, num_people: int):
        """Generate person entities and records.
        
        Employer-aware name assignment:
        Same-name entities (e.g., two "MICHAEL JOHNSON"s) are assigned to
        DIFFERENT organizations, modeling the real-world constraint that
        duplicate names within the same org would be the same person.
        This enables employer ID to serve as a disambiguation signal in
        entity resolution — the same dual-signal pattern used for 
        organizations (name + address).
        """
        org_ids = [org.entity_id for org in self.true_organizations]
        
        # Track which orgs already have a person with each (first, last) combo
        # Key: (canonical_first, canonical_last) -> set of org_ids
        name_to_orgs: dict[tuple, set] = {}
        
        # Stats
        name_collisions = 0
        employer_disambiguated = 0
        same_employer_collisions = 0
        
        for i in range(num_people):
            entity_id = f"TRUE_PERSON_{i:06d}"
            
            if random.random() < self.people_cross_source_ratio:
                sources = ['OWNERS', 'EMPLOYEES']
            else:
                sources = [random.choice(['OWNERS', 'EMPLOYEES'])]
            
            canonical_first = random.choices(DEFAULT_FIRST_NAMES, weights=DEFAULT_FIRST_NAME_WEIGHTS, k=1)[0]
            canonical_middle = random.choice(DEFAULT_MIDDLE_NAMES) if random.random() > 0.3 else None
            canonical_last = random.choices(DEFAULT_LAST_NAMES, weights=DEFAULT_LAST_NAME_WEIGHTS, k=1)[0]
            
            name_key = (canonical_first, canonical_last)
            
            # Assign employer — realistic collision model calibrated from
            # Chicago data: 38.7% of same-(first,last) collision groups share
            # the same employer, 53.2% have different employers, 8.1% mixed/null.
            # Previous version forced 0% same-employer collisions (bias).
            SAME_EMPLOYER_COLLISION_RATE = 0.387  # from Chicago real data
            employer_id = None
            if random.random() < self.employer_coverage_rate and org_ids:
                used_orgs = name_to_orgs.get(name_key, set())

                if used_orgs:
                    name_collisions += 1
                    if random.random() < SAME_EMPLOYER_COLLISION_RATE:
                        # Same-employer collision: pick an org already used by this name
                        employer_id = random.choice(list(used_orgs))
                        same_employer_collisions += 1
                    else:
                        # Different-employer collision: pick an org NOT already used
                        available_orgs = [oid for oid in org_ids if oid not in used_orgs]
                        if available_orgs:
                            employer_id = random.choice(available_orgs)
                            employer_disambiguated += 1
                        else:
                            # All orgs exhausted for this name — pick randomly
                            employer_id = random.choice(org_ids)
                else:
                    employer_id = random.choice(org_ids)
                
                # Register this name at this org
                if employer_id:
                    if name_key not in name_to_orgs:
                        name_to_orgs[name_key] = set()
                    name_to_orgs[name_key].add(employer_id)
            
            true_person = TruePerson(
                entity_id=entity_id,
                canonical_first=canonical_first,
                canonical_middle=canonical_middle,
                canonical_last=canonical_last,
                sources=sources,
                employer_id=employer_id,
            )
            self.true_people.append(true_person)
            
            cluster_size = random.choice(self.people_cluster_sizes)
            cluster_size = min(cluster_size, 5)
            
            for j in range(cluster_size):
                source = sources[j % len(sources)]
                record = self._generate_person_record(true_person, source, j)
                self.person_records.append(record)
        
        # Log collision stats
        unique_names = len(name_to_orgs)
        colliding_names = sum(1 for orgs in name_to_orgs.values() if len(orgs) > 1)
        logging.info(f"  Name collision stats: {unique_names} unique (first,last) combos")
        logging.info(f"  Names with multiple entities: {colliding_names}")
        logging.info(f"  Name collisions resolved via employer: {employer_disambiguated}/{name_collisions}")
        logging.info(f"  Same-employer collisions (not disambiguable): {same_employer_collisions}/{name_collisions}")
        
        # Log employer variant stats
        # Count how many true persons with multiple records got different org record IDs
        employer_variant_persons = 0
        employer_variant_eligible = 0
        for person in self.true_people:
            person_records = [r for r in self.person_records if r.true_entity_id == person.entity_id]
            employer_ids = set(r.employer_id for r in person_records if r.employer_id)
            if len(person_records) > 1 and person.employer_id:
                employer_variant_eligible += 1
                if len(employer_ids) > 1:
                    employer_variant_persons += 1
        logging.info(f"  Employer variants: {employer_variant_persons}/{employer_variant_eligible} "
                     f"multi-record persons got different org record IDs as employer")
    
    def _generate_person_record(self, true_person: TruePerson, source: str, index: int) -> SyntheticPersonRecord:
        """Generate a single person record.
        
        Employer ID assignment:
        Instead of using the true org entity ID, we pick a random org record ID
        from the employer's true org. For multi-record persons, each record picks
        independently — so different records of the same person may reference 
        different org record IDs (e.g., "ACME CONSTRUCTION" vs "ACME CONST LLC").
        
        This creates realistic employer-variant scenarios that cascading resolution
        (org→person) is designed to handle: after org resolution groups those records
        into the same OrganizationGroup, cascading resolution discovers they share
        the same employer, enabling a lower similarity threshold.
        """
        self._person_counter += 1
        record_id = f"PERSON_REC_{self._person_counter:07d}"
        
        first = self.person_name_generator.generate_variant(true_person.canonical_first, is_first=True)
        middle = self.person_name_generator.generate_variant(true_person.canonical_middle, is_middle=True)
        last = self.person_name_generator.generate_variant(true_person.canonical_last)
        
        if random.random() < self.null_first:
            first = None
        if random.random() < self.null_last:
            last = None
        
        parts = [p for p in [first, middle, last] if p]
        full_name = ' '.join(parts) if parts else None
        
        title = random.choice(DEFAULT_TITLES) if random.random() > self.null_title else None
        
        # Map true org entity ID → random org record ID
        employer_record_id = None
        if true_person.employer_id and hasattr(self, 'org_entity_to_records'):
            org_records = self.org_entity_to_records.get(true_person.employer_id, [])
            if org_records:
                employer_record_id = random.choice(org_records)
        
        # Fallback to true entity ID if no record mapping available
        if employer_record_id is None:
            employer_record_id = true_person.employer_id
        
        return SyntheticPersonRecord(
            record_id=record_id,
            true_entity_id=true_person.entity_id,
            first_name=first,
            middle_name=middle,
            last_name=last,
            full_name=full_name,
            source=source,
            employer_id=employer_record_id,
            title=title,
            batch_day=0,
        )
    
    # =========================================================================
    # PERSON-DEPARTMENT ASSIGNMENT
    # =========================================================================
    
    def _assign_departments_to_people(self, rate: float):
        """Create PersonRecord -> Department assignments."""
        num_to_assign = int(len(self.person_records) * rate)
        records_to_assign = random.sample(self.person_records, min(num_to_assign, len(self.person_records)))
        
        for record in records_to_assign:
            dept = random.choice(self.departments)
            
            employment_type = random.choices(['F', 'P'], weights=[0.85, 0.15])[0]
            salary_type = random.choices(['Salary', 'Hourly'], weights=[0.7, 0.3])[0]
            
            if salary_type == 'Salary':
                annual_salary = random.uniform(35000, 150000)
                hourly_rate = None
                typical_hours = 40
            else:
                hourly_rate = random.uniform(15, 75)
                annual_salary = None
                typical_hours = random.choice([20, 25, 30, 35, 40])
            
            assignment = PersonDepartmentAssignment(
                person_record_id=record.record_id,
                department_id=dept.department_name,
                employment_type=employment_type,
                salary_type=salary_type,
                typical_hours=typical_hours,
                annual_salary=round(annual_salary, 2) if annual_salary else None,
                hourly_rate=round(hourly_rate, 2) if hourly_rate else None
            )
            self.person_dept_assignments.append(assignment)
        
        logging.info(f"  Assigned {len(self.person_dept_assignments)} people to departments")
    
    # =========================================================================
    # BATCH DAY ASSIGNMENT
    # =========================================================================
    
    def _assign_batch_days(self, num_days: int = 5):
        """Assign batch days to records."""
        # Day 0 gets majority of records
        for record in self.org_records:
            record.batch_day = 0 if random.random() < 0.7 else random.randint(1, num_days - 1)

        for record in self.person_records:
            record.batch_day = 0 if random.random() < 0.7 else random.randint(1, num_days - 1)

        for record in self.contract_records:
            record.batch_day = 0 if random.random() < 0.7 else random.randint(1, num_days - 1)

    # =========================================================================
    # QUALITY SHOCK
    # =========================================================================

    def _apply_quality_shock(self, shock_day: int, shock_typo_rate: float,
                             num_days: int, shock_employer_null_rate: float = 0.0):
        """Apply data quality degradation to person records arriving on or after shock_day.

        Supports two shock mechanisms (can be combined):

        1. Name typos (shock_typo_rate > 0): Additional character-level typos per
           name component. Drops Sørensen-Dice similarity for affected pairs.

        2. Employer signal loss (shock_employer_null_rate > 0): Nulls out employer_id,
           forcing records from the permissive same-employer threshold (0.60) to the
           stricter name-only threshold. This shifts the optimal operating point:
           pairs that matched at 0.60 now need similarity > 0.85/0.90 to match,
           making the threshold choice critical.

        The employer signal loss is the primary mechanism for creating conditions
        where the Thompson Sampling bandit can demonstrate threshold adaptation.
        """
        if shock_day >= num_days:
            logging.warning(f"  Quality shock day {shock_day} >= num_days {num_days}; "
                            f"no records affected.")
            self._shock_day = shock_day
            self._shock_typo_rate = shock_typo_rate
            self._shock_employer_null_rate = shock_employer_null_rate
            self._shock_affected_count = 0
            return

        if shock_day <= 0:
            logging.warning(f"  Quality shock day {shock_day} <= 0; "
                            f"ALL records will be degraded.")

        affected = 0
        total_extra_typos = 0
        employers_nulled = 0

        for record in self.person_records:
            if record.batch_day < shock_day:
                continue

            affected += 1

            # Employer signal loss
            if record.employer_id and shock_employer_null_rate > 0:
                if random.random() < shock_employer_null_rate:
                    record.employer_id = None
                    employers_nulled += 1

            # Name typos
            if shock_typo_rate > 0:
                components_modified = 0

                if record.first_name and random.random() < shock_typo_rate:
                    record.first_name = self.person_name_generator._introduce_typo(record.first_name)
                    components_modified += 1

                if record.middle_name and random.random() < shock_typo_rate:
                    record.middle_name = self.person_name_generator._introduce_typo(record.middle_name)
                    components_modified += 1

                if record.last_name and random.random() < shock_typo_rate:
                    record.last_name = self.person_name_generator._introduce_typo(record.last_name)
                    components_modified += 1

                # Recompute full_name from (possibly modified) components
                parts = [p for p in [record.first_name, record.middle_name, record.last_name] if p]
                record.full_name = ' '.join(parts) if parts else None

                total_extra_typos += components_modified

        self._shock_day = shock_day
        self._shock_typo_rate = shock_typo_rate
        self._shock_employer_null_rate = shock_employer_null_rate
        self._shock_affected_count = affected

        logging.info(f"  Quality shock applied: {affected} records affected "
                     f"(batch_day >= {shock_day})")
        if shock_typo_rate > 0:
            logging.info(f"  Extra typos introduced: {total_extra_typos} "
                         f"(avg {total_extra_typos / max(affected, 1):.2f} per record)")
        if shock_employer_null_rate > 0:
            logging.info(f"  Employer IDs nulled: {employers_nulled}/{affected} "
                         f"({employers_nulled / max(affected, 1):.0%})")

    # =========================================================================
    # EXPECTED EDGES COMPUTATION
    # =========================================================================
    
    def _compute_expected_edges(self):
        """Compute expected similarity edges based on ground truth."""
        # Person edges
        person_records_by_entity = defaultdict(list)
        for record in self.person_records:
            person_records_by_entity[record.true_entity_id].append(record)
        
        for entity_id, records in person_records_by_entity.items():
            for i, r1 in enumerate(records):
                for r2 in records[i+1:]:
                    if r1.full_name and r2.full_name:
                        score = sorensen_dice_similarity(r1.full_name, r2.full_name)
                        if score > 0.5:
                            self.expected_person_edges.append(ExpectedEdge(
                                source_record_id=r1.record_id,
                                target_record_id=r2.record_id,
                                similarity_score=score,
                                same_entity=True,
                                entity_type='person'
                            ))
        
        # Org edges
        org_records_by_entity = defaultdict(list)
        for record in self.org_records:
            org_records_by_entity[record.true_entity_id].append(record)
        
        for entity_id, records in org_records_by_entity.items():
            for i, r1 in enumerate(records):
                for r2 in records[i+1:]:
                    if r1.org_name and r2.org_name:
                        score = sorensen_dice_similarity(r1.org_name, r2.org_name)
                        if score > 0.2:
                            self.expected_org_edges.append(ExpectedEdge(
                                source_record_id=r1.record_id,
                                target_record_id=r2.record_id,
                                similarity_score=score,
                                same_entity=True,
                                entity_type='organization'
                            ))
    
    # =========================================================================
    # EXPORT METHODS
    # =========================================================================
    
    def export_all(self, output_dir: str):
        """Export all generated data."""
        os.makedirs(output_dir, exist_ok=True)
        
        # Base entities
        self._export_org_records(os.path.join(output_dir, 'synthetic_org_records.csv'))
        self._export_org_ground_truth(os.path.join(output_dir, 'org_ground_truth.json'))
        self._export_person_records(os.path.join(output_dir, 'synthetic_person_records.csv'))
        self._export_person_ground_truth(os.path.join(output_dir, 'person_ground_truth.json'))
        self._export_cross_references(os.path.join(output_dir, 'cross_references.json'))
        self._export_expected_edges(os.path.join(output_dir, 'expected_edges.json'))
        
        # Extended entities (if generated)
        if self.departments:
            self._export_departments(os.path.join(output_dir, 'synthetic_departments.csv'))
            self._export_department_ground_truth(os.path.join(output_dir, 'department_ground_truth.json'))
        
        if self.contracts:
            self._export_contracts(os.path.join(output_dir, 'synthetic_contracts.csv'))
            self._export_contract_records(os.path.join(output_dir, 'synthetic_contract_records.csv'))
            self._export_contract_ground_truth(os.path.join(output_dir, 'contract_ground_truth.json'))
        
        if self.person_dept_assignments:
            self._export_person_dept_assignments(os.path.join(output_dir, 'person_department_assignments.csv'))
        
        # Resolution signals summary
        self._export_resolution_signals(os.path.join(output_dir, 'resolution_signals.json'))
        
        logging.info(f"\n✅ All data exported to {output_dir}")
    
    def _export_org_records(self, filepath: str):
        """Export organization records to CSV."""
        fieldnames = ['RECORD_ID', 'TRUE_ENTITY_ID', 'ORG_NAME', 'DBA_NAME', 
                      'ADDRESS', 'BUSINESS_ID', 'DATA_SOURCE', 'BATCH_DAY',
                      'LICENSE_CODE', 'DEPARTMENT', 'VENDOR_ID']
        
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for rec in self.org_records:
                writer.writerow({
                    'RECORD_ID': rec.record_id, 'TRUE_ENTITY_ID': rec.true_entity_id,
                    'ORG_NAME': rec.org_name, 'DBA_NAME': rec.dba_name,
                    'ADDRESS': rec.address, 'BUSINESS_ID': rec.business_id,
                    'DATA_SOURCE': rec.source, 'BATCH_DAY': rec.batch_day,
                    'LICENSE_CODE': rec.license_code, 'DEPARTMENT': rec.department,
                    'VENDOR_ID': rec.vendor_id,
                })
        logging.info(f"Exported {len(self.org_records)} org records to {filepath}")
    
    def _export_org_ground_truth(self, filepath: str):
        """Export organization ground truth."""
        ground_truth = {
            'metadata': {
                'num_entities': len(self.true_organizations),
                'num_records': len(self.org_records),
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
        fieldnames = ['RECORD_ID', 'TRUE_ENTITY_ID', 'FIRST_NAME', 'MIDDLE_NAME', 
                      'LAST_NAME', 'FULL_NAME', 'DATA_SOURCE', 'EMPLOYER_ID', 'TITLE', 'BATCH_DAY']
        
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for rec in self.person_records:
                writer.writerow({
                    'RECORD_ID': rec.record_id, 'TRUE_ENTITY_ID': rec.true_entity_id,
                    'FIRST_NAME': rec.first_name, 'MIDDLE_NAME': rec.middle_name,
                    'LAST_NAME': rec.last_name, 'FULL_NAME': rec.full_name,
                    'DATA_SOURCE': rec.source, 'EMPLOYER_ID': rec.employer_id,
                    'TITLE': rec.title, 'BATCH_DAY': rec.batch_day,
                })
        logging.info(f"Exported {len(self.person_records)} person records to {filepath}")
    
    def _export_person_ground_truth(self, filepath: str):
        """Export person ground truth."""
        ground_truth = {
            'metadata': {
                'num_entities': len(self.true_people),
                'num_records': len(self.person_records),
            },
            'entities': {
                person.entity_id: {
                    'canonical_name': f"{person.canonical_first} {person.canonical_middle or ''} {person.canonical_last}".strip(),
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
        """Export cross-entity references."""
        people_with_employers = [p for p in self.true_people if p.employer_id]
        cross_refs = {
            'metadata': {
                'people_with_employer': len(people_with_employers),
                'people_employer_rate': len(people_with_employers) / len(self.true_people) if self.true_people else 0,
            },
            'person_to_org': {p.entity_id: p.employer_id for p in people_with_employers},
        }
        with open(filepath, 'w') as f:
            json.dump(cross_refs, f, indent=2)
        logging.info(f"Exported cross-references to {filepath}")
    
    def _export_expected_edges(self, filepath: str):
        """Export expected similarity edges."""
        edges = {
            'metadata': {
                'person_edges': len(self.expected_person_edges),
                'org_edges': len(self.expected_org_edges),
            },
            'person_edges': [{'source': e.source_record_id, 'target': e.target_record_id, 
                             'score': round(e.similarity_score, 4), 'same_entity': e.same_entity}
                            for e in self.expected_person_edges],
            'org_edges': [{'source': e.source_record_id, 'target': e.target_record_id,
                          'score': round(e.similarity_score, 4), 'same_entity': e.same_entity}
                         for e in self.expected_org_edges],
        }
        with open(filepath, 'w') as f:
            json.dump(edges, f, indent=2)
        logging.info(f"Exported expected edges to {filepath}")
    
    def _export_departments(self, filepath: str):
        """Export departments to CSV."""
        fieldnames = ['ENTITY_ID', 'DEPARTMENT_NAME', 'ABBREVIATION', 'CATEGORY', 'SOURCE']
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for dept in self.departments:
                writer.writerow({
                    'ENTITY_ID': dept.entity_id, 'DEPARTMENT_NAME': dept.department_name,
                    'ABBREVIATION': dept.abbreviation, 'CATEGORY': dept.category, 'SOURCE': dept.source,
                })
        logging.info(f"Exported {len(self.departments)} departments to {filepath}")
    
    def _export_department_ground_truth(self, filepath: str):
        """Export department ground truth."""
        ground_truth = {
            'metadata': {'num_departments': len(self.departments)},
            'entities': {d.entity_id: {'name': d.department_name, 'abbrev': d.abbreviation, 'category': d.category}
                        for d in self.departments}
        }
        with open(filepath, 'w') as f:
            json.dump(ground_truth, f, indent=2)
        logging.info(f"Exported department ground truth to {filepath}")
    
    def _export_contracts(self, filepath: str):
        """Export contracts to CSV."""
        fieldnames = ['CONTRACT_ID', 'DEPARTMENT_ID', 'CONTRACT_TYPE', 'START_DATE', 'END_DATE', 'NAMES']
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for c in self.contracts:
                writer.writerow({
                    'CONTRACT_ID': c.contract_id, 'DEPARTMENT_ID': c.department_id,
                    'CONTRACT_TYPE': c.contract_type, 'START_DATE': c.start_date,
                    'END_DATE': c.end_date, 'NAMES': '|'.join(c.names),
                })
        logging.info(f"Exported {len(self.contracts)} contracts to {filepath}")
    
    def _export_contract_records(self, filepath: str):
        """Export contract records to CSV."""
        fieldnames = ['RECORD_ID', 'CONTRACT_ID', 'VENDOR_ORG_ID', 'NAME', 'AMOUNT',
                      'START_DATE', 'END_DATE', 'PROCUREMENT_TYPE', 'SOURCE', 'BATCH_DAY']
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for rec in self.contract_records:
                writer.writerow({
                    'RECORD_ID': rec.record_id, 'CONTRACT_ID': rec.contract_id,
                    'VENDOR_ORG_ID': rec.vendor_org_id, 'NAME': rec.name, 'AMOUNT': rec.amount,
                    'START_DATE': rec.start_date, 'END_DATE': rec.end_date,
                    'PROCUREMENT_TYPE': rec.procurement_type, 'SOURCE': rec.source, 'BATCH_DAY': rec.batch_day,
                })
        logging.info(f"Exported {len(self.contract_records)} contract records to {filepath}")
    
    def _export_contract_ground_truth(self, filepath: str):
        """Export contract ground truth."""
        ground_truth = {
            'metadata': {
                'num_contracts': len(self.contracts),
                'num_records': len(self.contract_records),
                'vendors_with_contracts': len(self.org_contract_counts),
            },
            'vendor_contract_counts': dict(self.org_contract_counts),
        }
        with open(filepath, 'w') as f:
            json.dump(ground_truth, f, indent=2)
        logging.info(f"Exported contract ground truth to {filepath}")
    
    def _export_person_dept_assignments(self, filepath: str):
        """Export person-department assignments to CSV."""
        fieldnames = ['PERSON_RECORD_ID', 'DEPARTMENT_ID', 'EMPLOYMENT_TYPE', 
                      'SALARY_TYPE', 'TYPICAL_HOURS', 'ANNUAL_SALARY', 'HOURLY_RATE']
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for a in self.person_dept_assignments:
                writer.writerow({
                    'PERSON_RECORD_ID': a.person_record_id, 'DEPARTMENT_ID': a.department_id,
                    'EMPLOYMENT_TYPE': a.employment_type, 'SALARY_TYPE': a.salary_type,
                    'TYPICAL_HOURS': a.typical_hours, 'ANNUAL_SALARY': a.annual_salary,
                    'HOURLY_RATE': a.hourly_rate,
                })
        logging.info(f"Exported {len(self.person_dept_assignments)} person-dept assignments to {filepath}")
    
    def _export_resolution_signals(self, filepath: str):
        """Export resolution signals summary."""
        signals = {
            'person_resolution': {
                'primary': {
                    'name': 'name_similarity',
                    'threshold': 'runtime parameter (--person-threshold)',
                    'production_default': 0.695,
                    'evaluation_optimal': 0.90,
                    'same_employer_threshold': 0.60,
                },
                'blocking': {'name': 'department_blocking', 'assignments': len(self.person_dept_assignments)},
            },
            'organization_resolution': {
                'primary': {'name': 'name_similarity_with_address', 'threshold': 0.3},
                'validation': {'name': 'contract_validation', 'vendors': len(self.org_contract_counts)},
            },
            'data_generated': {
                'departments': len(self.departments),
                'organizations': len(self.true_organizations),
                'org_records': len(self.org_records),
                'contracts': len(self.contracts),
                'contract_records': len(self.contract_records),
                'people': len(self.true_people),
                'person_records': len(self.person_records),
                'person_dept_assignments': len(self.person_dept_assignments),
            },
            'quality_shock': {
                'shock_day': getattr(self, '_shock_day', None),
                'shock_typo_rate': getattr(self, '_shock_typo_rate', None),
                'shock_employer_null_rate': getattr(self, '_shock_employer_null_rate', None),
                'affected_records': getattr(self, '_shock_affected_count', 0),
            },
        }
        with open(filepath, 'w') as f:
            json.dump(signals, f, indent=2)
        logging.info(f"Exported resolution signals to {filepath}")
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get summary statistics."""
        return {
            'departments': len(self.departments),
            'organizations': {'entities': len(self.true_organizations), 'records': len(self.org_records)},
            'contracts': {'contracts': len(self.contracts), 'records': len(self.contract_records)},
            'people': {'entities': len(self.true_people), 'records': len(self.person_records)},
            'person_dept_assignments': len(self.person_dept_assignments),
            'expected_edges': {'person': len(self.expected_person_edges), 'org': len(self.expected_org_edges)},
        }


# =============================================================================
# CLI
# =============================================================================

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate integrated synthetic data")
    parser.add_argument('--diagnostics', required=True, help='Path to diagnostics JSON')
    parser.add_argument('--output-dir', default='data/synthetic/', help='Output directory')
    parser.add_argument('--num-people', type=int, default=5000, help='Number of people')
    parser.add_argument('--num-orgs', type=int, default=1000, help='Number of organizations')
    parser.add_argument('--num-departments', type=int, default=None, help='Number of departments (None=skip)')
    parser.add_argument('--num-contracts', type=int, default=None, help='Number of contracts (None=skip)')
    parser.add_argument('--person-dept-rate', type=float, default=0.0, help='Person-department assignment rate')
    parser.add_argument('--seed', type=int, default=None, help='Random seed')
    parser.add_argument('--num-days', type=int, default=5, help='Number of batch days for simulation')
    parser.add_argument('--quality-shock-day', type=int, default=None,
                        help='Batch day at which data quality degrades (None=no shock)')
    parser.add_argument('--quality-shock-typo-rate', type=float, default=0.0,
                        help='Extra typo probability per name component for post-shock records')
    parser.add_argument('--quality-shock-employer-null-rate', type=float, default=0.80,
                        help='Probability of nulling employer_id for post-shock records (default: 0.80)')

    args = parser.parse_args()
    
    with open(args.diagnostics, 'r') as f:
        diagnostics = json.load(f)
    
    generator = IntegratedSyntheticGenerator(diagnostics)
    generator.generate(
        num_people=args.num_people,
        num_orgs=args.num_orgs,
        num_departments=args.num_departments,
        num_contracts=args.num_contracts,
        person_dept_rate=args.person_dept_rate,
        random_seed=args.seed,
        num_days=args.num_days,
        quality_shock_day=args.quality_shock_day,
        quality_shock_typo_rate=args.quality_shock_typo_rate,
        quality_shock_employer_null_rate=args.quality_shock_employer_null_rate,
    )
    generator.export_all(args.output_dir)