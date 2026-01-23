"""
Synthetic Organization Data Generator

Generates synthetic organization records with ground truth for evaluation.
Handles the complexity of organization names:
- Name variations (Corp, Corporation, Inc, LLC)
- DBA names
- Common word patterns
- Address variations

Usage:
    python -m mlops_evaluation.org_synthetic_generator \
        --diagnostics diagnostics/graph_diagnostics.json \
        --output-dir data/synthetic_orgs \
        --num-entities 1000

    # For algorithm testing (unique names)
    python -m mlops_evaluation.org_synthetic_generator \
        --diagnostics diagnostics/graph_diagnostics.json \
        --output-dir data/synthetic_orgs \
        --num-entities 1000 \
        --dissimilar
"""

import csv
import json
import logging
import random
import string
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from collections import defaultdict

logging.basicConfig(level=logging.INFO)


# =============================================================================
# ORGANIZATION NAME COMPONENTS
# =============================================================================

# =============================================================================
# REAL DATA STATISTICS (from analyze_org_sources.py on Chicago data)
# =============================================================================

# Common words in organization names (from licenses + contracts)
# Frequencies from real data
BUSINESS_WORDS = [
    # From contracts - most common
    "CHICAGO", "COMMUNITY", "FAMILY", "UNITED", "METROPOLITAN",
    "AMERICAN", "NEIGHBORHOOD", "YOUTH", "HOUSING", "HEALTH",
    # General business words
    "NATIONAL", "MIDWEST", "CENTRAL", "PREMIER", "PROFESSIONAL",
    "QUALITY", "RELIABLE", "TRUSTED", "FIRST", "BEST",
]

INDUSTRY_WORDS = [
    # From contracts data - top industry words
    "CONSTRUCTION", "SERVICES", "DEMOLITION", "ENGINEERING", "DEVELOPMENT",
    "ASSOCIATES", "INDUSTRIES", "CONTRACTORS", "CENTER", "INSTITUTE",
    # Food/retail (from licenses)
    "FOOD", "RESTAURANT", "CAFE", "BAKERY", "GROCERY", "MARKET",
    "BAR", "TAVERN", "GRILL", "PIZZA", "KITCHEN",
    # Professional services
    "CONSULTING", "SOLUTIONS", "MANAGEMENT", "SYSTEMS", "GROUP",
    # Other common
    "AUTO", "REPAIR", "MEDICAL", "DENTAL", "PHARMACY", "CLINIC",
    "CLEANING", "MAINTENANCE", "SUPPLY", "EQUIPMENT",
]

# Business suffixes with REAL frequencies from Chicago data
# Format: (suffix_variants, weight based on frequency)
SUFFIX_GROUPS_WEIGHTED = [
    (["INC", "INC.", "INCORPORATED"], 0.326),      # 32.6% - most common
    (["LLC", "L.L.C."], 0.043),                     # 4.3%
    (["CORP", "CORP.", "CORPORATION"], 0.059),     # 2.8% + 3.1%
    (["CO", "CO.", "COMPANY"], 0.116),             # 6.6% + 5.0%
    (["LTD", "LTD.", "LIMITED"], 0.026),           # 2.6%
    (["LP", "L.P.", "LIMITED PARTNERSHIP"], 0.003), # rare
    (["GROUP", "GRP"], 0.011),
    (["ENTERPRISES", "ENT"], 0.006),
    (["SERVICES", "SVCS"], 0.053),                 # 5.3%
]

# Legacy format for backward compatibility
SUFFIX_GROUPS = [group[0] for group in SUFFIX_GROUPS_WEIGHTED]

# Common DBA patterns
DBA_PREFIXES = ["DBA", "D/B/A", "DOING BUSINESS AS", "T/A", "TRADING AS"]

# REAL DBA variation rate from licenses data: 33.9% of orgs have different DBA
DBA_VARIATION_RATE = 0.339

# Real cluster size distributions
# From licenses: licenses per organization
LICENSES_CLUSTER_SIZES = {
    1: 31000,  # ~85% singletons
    2: 4000,
    3: 1000,
    4: 300,
    5: 150,
}

# From contracts: contracts per vendor  
CONTRACTS_CLUSTER_SIZES = {
    1: 5387,   # 38.7%
    2: 2123,   # 15.3%
    3: 1151,   # 8.3%
    4: 723,
    5: 549,
    6: 412,
    7: 333,
    8: 281,
    9: 233,
    10: 196,
}

# Real department names from contracts (top 30)
REAL_DEPARTMENTS = [
    "DEPARTMENT OF FAMILY AND SUPPORT SERVICES",
    "CHICAGO DEPARTMENT OF TRANSPORTATION",
    "DEPARTMENT OF HUMAN RESOURCES",
    "CHICAGO DEPARTMENT OF PUBLIC HEALTH",
    "DEPARTMENT OF BUILDINGS",
    "CHICAGO DEPARTMENT OF AVIATION",
    "DEPARTMENT OF WATER MANAGEMENT",
    "DEPARTMENT OF HOUSING",
    "DEPARTMENT OF PLANNING AND DEVELOPMENT",
    "DEPARTMENT OF CULTURAL AFFAIRS",
    "CHICAGO POLICE DEPARTMENT",
    "DEPARTMENT OF STREETS AND SANITATION",
    "CHICAGO FIRE DEPARTMENT",
    "DEPARTMENT OF FINANCE",
    "CHICAGO PUBLIC LIBRARY",
    "OFFICE OF BUDGET & MANAGEMENT",
    "OFFICE OF EMERGENCY MANAGEMENT AND COMMUNICATIONS",
]

# Real license codes with descriptions (top 20)
REAL_LICENSE_CODES = {
    "1010": "Limited Business License",
    "1006": "Retail Food Establishment",
    "4404": "Regulated Business License",
    "1475": "Consumption on Premises - Incidental Activity",
    "1781": "Tobacco",
    "8340": "Motor Vehicle Services License",
    "4406": "Peddler License",
    "1474": "Package Goods",
    "1023": "Children's Services Facility License",
    "7009": "Pharmaceutical Representative",
    "1470": "Tavern",
    "1050": "Public Place of Amusement",
    "8344": "Shared Kitchen User (Long Term)",
    "1477": "Outdoor Patio",
    "1009": "Manufacturing Establishments",
    "1003": "Commercial Garage",
}


@dataclass
class SyntheticOrganization:
    """Represents a true organization entity."""
    entity_id: str
    canonical_name: str
    industry: str
    address: Optional[str] = None
    business_id: Optional[str] = None  # FEIN, state ID, etc.


@dataclass
class SyntheticOrgRecord:
    """Represents a single organization record (may have variations)."""
    record_id: str
    true_entity_id: str
    name: str
    address: Optional[str] = None
    business_id: Optional[str] = None
    source: str = "licenses"
    batch_day: int = 0


class OrganizationSyntheticGenerator:
    """
    Generates synthetic organization data with ground truth.
    
    Handles realistic challenges:
    - Name variations (ACME Corp vs ACME Corporation vs ACME Inc)
    - Abbreviations (International vs INTL)
    - DBA names
    - Missing fields
    - Typos
    """
    
    def __init__(self, diagnostics: Optional[Dict] = None):
        """
        Initialize generator.
        
        Args:
            diagnostics: Optional diagnostics from real graph for realistic distributions
        """
        self.diagnostics = diagnostics or {}
        self.entities: List[SyntheticOrganization] = []
        self.records: List[SyntheticOrgRecord] = []
        self.use_dissimilar_names = False
        
        # Load distributions from diagnostics or use defaults
        self._load_distributions()
    
    def _load_distributions(self):
        """Load statistical distributions from diagnostics or use real Chicago data defaults."""
        org_diag = self.diagnostics.get('organization', {})
        licenses_diag = self.diagnostics.get('licenses', {})
        
        # Cluster size distribution - use real data from licenses
        if 'cluster_size_distribution' in org_diag:
            self.cluster_sizes = list(org_diag['cluster_size_distribution'].keys())
        else:
            # Real distribution from Chicago licenses: 85% singletons, 11% size 2, etc.
            self.cluster_sizes = (
                [1] * 85 +  # 85% singletons
                [2] * 11 +  # 11% size 2
                [3] * 3 +   # 3% size 3
                [4, 5]      # 1% size 4-5
            )
        
        # Records per day distribution
        self.records_per_day = org_diag.get('records_per_day', {
            'day_0_fraction': 0.8,
            'daily_fraction': 0.02,
        })
        
        # Null rates from real licenses data
        self.null_rates = licenses_diag.get('null_rates', {
            'address': 0.0,           # 0% null in real data
            'business_id': 0.0,       # ACCOUNT NUMBER always present
            'dba_name': 0.002,        # 0.2% null rate
            'latitude': 0.082,        # 8.2% missing lat/long
        })
        
        # Source distribution
        self.sources = org_diag.get('sources', ['licenses', 'contracts'])
        
        # DBA variation rate - KEY STATISTIC: 33.9% of orgs have different DBA
        self.dba_variation_rate = licenses_diag.get('legal_differs_from_dba_rate', DBA_VARIATION_RATE)
        
        logging.info(f"Loaded distributions: DBA variation rate = {self.dba_variation_rate:.1%}")
    
    def generate(
        self,
        num_entities: int,
        random_seed: Optional[int] = None
    ) -> Tuple[List[SyntheticOrganization], List[SyntheticOrgRecord]]:
        """
        Generate synthetic organizations and records.
        
        Args:
            num_entities: Number of true organization entities to generate
            random_seed: Random seed for reproducibility
            
        Returns:
            Tuple of (entities, records)
        """
        if random_seed is not None:
            random.seed(random_seed)
        
        self.entities = []
        self.records = []
        
        record_counter = 0
        
        for entity_idx in range(num_entities):
            entity_id = f"ORG_ENT_{entity_idx:06d}"
            
            # Generate canonical name
            if self.use_dissimilar_names:
                canonical_name = f"ORGANIZATION_{entity_idx:06d}"
                industry = "GENERAL"
            else:
                canonical_name, industry = self._generate_org_name()
            
            # Generate address and business ID
            address = self._generate_address() if random.random() > self.null_rates.get('address', 0.15) else None
            business_id = self._generate_business_id() if random.random() > self.null_rates.get('business_id', 0.4) else None
            
            entity = SyntheticOrganization(
                entity_id=entity_id,
                canonical_name=canonical_name,
                industry=industry,
                address=address,
                business_id=business_id,
            )
            self.entities.append(entity)
            
            # Determine number of records for this entity
            if self.cluster_sizes:
                num_records = random.choice(self.cluster_sizes)
            else:
                num_records = random.choices([1, 2, 3, 4, 5], weights=[50, 25, 15, 7, 3])[0]
            
            # Generate records with variations
            for rec_idx in range(num_records):
                record_id = f"ORG_REC_{record_counter:08d}"
                record_counter += 1
                
                # Generate name variation
                if self.use_dissimilar_names:
                    name = canonical_name  # No variation for dissimilar mode
                else:
                    name = self._generate_name_variation(canonical_name, rec_idx)
                
                # Maybe vary address
                rec_address = self._vary_address(address) if address and random.random() > 0.3 else address
                
                # Business ID usually consistent (if present)
                rec_business_id = business_id if random.random() > 0.1 else None
                
                # Source
                source = random.choice(self.sources) if self.sources else "licenses"
                
                record = SyntheticOrgRecord(
                    record_id=record_id,
                    true_entity_id=entity_id,
                    name=name,
                    address=rec_address,
                    business_id=rec_business_id,
                    source=source,
                    batch_day=0,  # Will be assigned later
                )
                self.records.append(record)
        
        logging.info(f"Generated {len(self.entities)} entities with {len(self.records)} records")
        return self.entities, self.records
    
    def _generate_org_name(self) -> Tuple[str, str]:
        """Generate a realistic organization name using real suffix frequencies."""
        industry = random.choice(INDUSTRY_WORDS)
        
        # Different name patterns
        pattern = random.choice(['word_industry', 'word_word_suffix', 'industry_suffix', 'possessive'])
        
        if pattern == 'word_industry':
            # MIDWEST CONSTRUCTION
            word = random.choice(BUSINESS_WORDS)
            name = f"{word} {industry}"
        elif pattern == 'word_word_suffix':
            # QUALITY BUILDING SERVICES INC
            word = random.choice(BUSINESS_WORDS)
            # Use weighted suffix selection based on real data
            suffix = self._select_weighted_suffix()
            name = f"{word} {industry} {suffix}"
        elif pattern == 'industry_suffix':
            # CONSTRUCTION CORP
            suffix = self._select_weighted_suffix()
            name = f"{industry} {suffix}"
        else:
            # JOE'S PLUMBING (possessive)
            first_names = ["JOE", "MIKE", "TONY", "SAM", "DAVE", "JOHN", "BOB", "TOM"]
            first = random.choice(first_names)
            name = f"{first}'S {industry}"
        
        return name, industry
    
    def _select_weighted_suffix(self) -> str:
        """Select a suffix based on real frequency distribution."""
        # Use weighted selection from real data
        suffixes = []
        weights = []
        for suffix_group, weight in SUFFIX_GROUPS_WEIGHTED:
            suffixes.append(suffix_group[0])  # Use primary form
            weights.append(weight)
        
        # Normalize weights
        total = sum(weights)
        weights = [w/total for w in weights]
        
        return random.choices(suffixes, weights=weights)[0]
    
    def _generate_name_variation(self, canonical: str, variation_idx: int) -> str:
        """
        Generate a variation of the canonical name.
        
        Uses real patterns from Chicago data:
        - 33.9% of orgs have different DBA names
        - Suffix changes are common (INC → INCORPORATED)
        - Abbreviations (CONSTRUCTION → CONST)
        """
        if variation_idx == 0:
            return canonical  # First record uses canonical
        
        name = canonical
        
        # Weight variation types based on real data patterns
        # DBA variations are most common (33.9% rate)
        variation_weights = {
            'suffix_change': 0.25,      # INC → INCORPORATED
            'abbreviation': 0.15,       # CONSTRUCTION → CONST
            'add_suffix': 0.10,         # ACME → ACME LLC
            'remove_suffix': 0.10,      # ACME CORP → ACME
            'typo': 0.05,               # ACME → ACMA
            'dba': 0.30,                # Based on 33.9% DBA rate
            'word_order': 0.05,         # CHICAGO CONSTRUCTION → CONSTRUCTION CHICAGO
        }
        
        variation_type = random.choices(
            list(variation_weights.keys()),
            weights=list(variation_weights.values())
        )[0]
        
        if variation_type == 'suffix_change':
            # Change suffix variant (INC → INCORPORATED)
            for suffix_group, _ in SUFFIX_GROUPS_WEIGHTED:
                for suffix in suffix_group:
                    if name.endswith(suffix):
                        new_suffix = random.choice([s for s in suffix_group if s != suffix])
                        name = name[:-len(suffix)] + new_suffix
                        return name
        
        elif variation_type == 'abbreviation':
            # Abbreviate words
            abbrevs = {
                'INTERNATIONAL': 'INTL',
                'CONSTRUCTION': 'CONST',
                'CORPORATION': 'CORP',
                'INCORPORATED': 'INC',
                'COMPANY': 'CO',
                'SERVICES': 'SVCS',
                'MANAGEMENT': 'MGMT',
                'TRANSPORTATION': 'TRANS',
                'TECHNOLOGY': 'TECH',
                'ASSOCIATES': 'ASSOC',
                'DEVELOPMENT': 'DEV',
            }
            for full, abbr in abbrevs.items():
                if full in name:
                    name = name.replace(full, abbr)
                    return name
        
        elif variation_type == 'add_suffix':
            # Add suffix if none exists
            has_suffix = any(
                name.endswith(s) 
                for group, _ in SUFFIX_GROUPS_WEIGHTED 
                for s in group
            )
            if not has_suffix:
                suffix = self._select_weighted_suffix()
                name = f"{name} {suffix}"
                return name
        
        elif variation_type == 'remove_suffix':
            # Remove suffix
            for suffix_group, _ in SUFFIX_GROUPS_WEIGHTED:
                for suffix in suffix_group:
                    if name.endswith(suffix):
                        name = name[:-len(suffix)].strip()
                        # Also remove trailing punctuation
                        name = name.rstrip('.,')
                        return name
        
        elif variation_type == 'typo':
            # Introduce typo
            name = self._add_typo(name)
            return name
        
        elif variation_type == 'dba':
            # Generate DBA-style variation (like real 33.9% that differ)
            # Examples from real data: "APPLE COMPUTER, INC" → "APPLE INC"
            #                          "SANDBURG SUPER MART INC" → "POTASH BROS. SUPERMARKET"
            name = self._generate_dba_variation(canonical)
            return name
        
        elif variation_type == 'word_order':
            # Reorder words (if multiple)
            words = name.split()
            if len(words) > 2:
                # Keep suffix at end, shuffle rest
                suffix_words = []
                main_words = []
                for word in words:
                    is_suffix = any(
                        word in group 
                        for group, _ in SUFFIX_GROUPS_WEIGHTED
                    )
                    if is_suffix:
                        suffix_words.append(word)
                    else:
                        main_words.append(word)
                random.shuffle(main_words)
                name = ' '.join(main_words + suffix_words)
                return name
        
        return name  # Return original if no variation applied
    
    def _generate_dba_variation(self, canonical: str) -> str:
        """
        Generate a DBA-style name variation.
        
        Based on real patterns like:
        - "CORK CITY PRODUCTIONS LLC" → "THE GREEN DOOR TAVERN"
        - "APPLE COMPUTER, INC" → "APPLE INC"
        """
        # Strategy 1: Simplified version (remove words, change suffix)
        if random.random() < 0.5:
            words = canonical.split()
            if len(words) > 2:
                # Remove a word, keep key identifiers
                keep_indices = [0]  # Keep first word
                if len(words) > 3:
                    keep_indices.append(len(words) - 1)  # Keep last (suffix)
                name = ' '.join(words[i] for i in range(len(words)) if i in keep_indices or random.random() > 0.5)
                return name if name else canonical
        
        # Strategy 2: Completely different name (like real DBA cases)
        # Generate a new name in the same industry
        industry = None
        for ind in INDUSTRY_WORDS:
            if ind in canonical:
                industry = ind
                break
        
        if industry:
            # Generate alternate name
            first_names = ["JOE", "MIKE", "TONY", "SAM", "DAVE", "JOHN", "THE"]
            patterns = [
                f"{random.choice(first_names)}'S {industry}",
                f"THE {industry} PLACE",
                f"{random.choice(BUSINESS_WORDS)} {industry}",
            ]
            return random.choice(patterns)
        
        return canonical
    
    def _add_typo(self, name: str) -> str:
        """Add a realistic typo to a name."""
        if len(name) < 3:
            return name
        
        typo_type = random.choice(['swap', 'double', 'drop', 'substitute'])
        
        words = name.split()
        if not words:
            return name
        
        # Pick a word to modify (not suffix)
        word_idx = random.randint(0, max(0, len(words) - 2))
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
    
    def _vary_address(self, address: str) -> str:
        """Create a variation of an address."""
        if random.random() < 0.5:
            return address  # Keep same
        
        # Expand/abbreviate street type
        expansions = {
            'ST': 'STREET', 'AVE': 'AVENUE', 'BLVD': 'BOULEVARD',
            'RD': 'ROAD', 'DR': 'DRIVE', 'LN': 'LANE'
        }
        
        for abbr, full in expansions.items():
            if address.endswith(abbr):
                return address[:-len(abbr)] + full
            if address.endswith(full):
                return address[:-len(full)] + abbr
        
        return address
    
    def _generate_business_id(self) -> str:
        """Generate a fake business ID (FEIN format)."""
        return f"{random.randint(10, 99)}-{random.randint(1000000, 9999999)}"
    
    def assign_batch_days(
        self,
        initial_fraction: float = 0.8,
        num_days: int = 30
    ):
        """
        Assign records to batch days.
        
        Args:
            initial_fraction: Fraction of records in day 0
            num_days: Number of days to distribute remaining records
        """
        random.shuffle(self.records)
        
        n_initial = int(len(self.records) * initial_fraction)
        
        for i, record in enumerate(self.records):
            if i < n_initial:
                record.batch_day = 0
            else:
                record.batch_day = random.randint(1, num_days)
        
        # Sort by batch day
        self.records.sort(key=lambda r: r.batch_day)
        
        # Log distribution
        day_counts = defaultdict(int)
        for r in self.records:
            day_counts[r.batch_day] += 1
        
        logging.info(f"Batch distribution: Day 0={day_counts[0]}, Days 1-{num_days}={sum(v for k,v in day_counts.items() if k > 0)}")
    
    def to_csv(self, filepath: str):
        """Export records to CSV."""
        fieldnames = [
            'RECORD_ID', 'ORG_NAME', 'ADDRESS', 'BUSINESS_ID',
            'DATA_SOURCE', 'BATCH_DAY', 'TRUE_ENTITY_ID'
        ]
        
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            
            for record in self.records:
                writer.writerow({
                    'RECORD_ID': record.record_id,
                    'ORG_NAME': record.name,
                    'ADDRESS': record.address or '',
                    'BUSINESS_ID': record.business_id or '',
                    'DATA_SOURCE': record.source,
                    'BATCH_DAY': record.batch_day,
                    'TRUE_ENTITY_ID': record.true_entity_id,
                })
        
        logging.info(f"Exported {len(self.records)} records to {filepath}")
    
    def export_ground_truth(self, filepath: str):
        """Export ground truth mapping."""
        ground_truth = {}
        
        for entity in self.entities:
            record_ids = [r.record_id for r in self.records if r.true_entity_id == entity.entity_id]
            ground_truth[entity.entity_id] = {
                'canonical_name': entity.canonical_name,
                'industry': entity.industry,
                'record_ids': record_ids,
            }
        
        with open(filepath, 'w') as f:
            json.dump(ground_truth, f, indent=2)
        
        logging.info(f"Exported ground truth for {len(self.entities)} entities to {filepath}")
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get generation statistics."""
        records_per_entity = defaultdict(int)
        for r in self.records:
            records_per_entity[r.true_entity_id] += 1
        
        cluster_sizes = list(records_per_entity.values())
        
        return {
            'total_entities': len(self.entities),
            'total_records': len(self.records),
            'avg_records_per_entity': sum(cluster_sizes) / len(cluster_sizes) if cluster_sizes else 0,
            'max_cluster_size': max(cluster_sizes) if cluster_sizes else 0,
            'singleton_entities': sum(1 for s in cluster_sizes if s == 1),
            'sources': list(set(r.source for r in self.records)),
            'dissimilar_mode': self.use_dissimilar_names,
        }


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    import argparse
    import os
    
    parser = argparse.ArgumentParser(description="Generate synthetic organization data")
    parser.add_argument('--diagnostics', help='Path to graph diagnostics JSON')
    parser.add_argument('--output-dir', required=True, help='Output directory')
    parser.add_argument('--num-entities', type=int, default=1000, help='Number of entities')
    parser.add_argument('--num-days', type=int, default=30, help='Number of batch days')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--dissimilar', action='store_true', 
                        help='Generate dissimilar names (for algorithm testing)')
    
    args = parser.parse_args()
    
    # Load diagnostics if provided
    diagnostics = {}
    if args.diagnostics and os.path.exists(args.diagnostics):
        with open(args.diagnostics) as f:
            diagnostics = json.load(f)
    
    # Create generator
    generator = OrganizationSyntheticGenerator(diagnostics)
    generator.use_dissimilar_names = args.dissimilar
    
    # Generate
    generator.generate(num_entities=args.num_entities, random_seed=args.seed)
    generator.assign_batch_days(initial_fraction=0.8, num_days=args.num_days)
    
    # Export
    os.makedirs(args.output_dir, exist_ok=True)
    generator.to_csv(os.path.join(args.output_dir, 'synthetic_org_records.csv'))
    generator.export_ground_truth(os.path.join(args.output_dir, 'org_ground_truth.json'))
    
    # Print stats
    stats = generator.get_statistics()
    print("\n" + "=" * 60)
    print("ORGANIZATION SYNTHETIC DATA GENERATION")
    print("=" * 60)
    for key, value in stats.items():
        print(f"  {key}: {value}")
    print("=" * 60)
