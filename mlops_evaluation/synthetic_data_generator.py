"""
Synthetic Data Generator for MLOps Knowledge Graph Evaluation

This module generates synthetic data that preserves the statistical and structural
properties of the real Chicago Knowledge Graph while providing ground truth
for entity resolution evaluation.

Usage:
    from mlops_evaluation.synthetic_data_generator import SyntheticDataGenerator
    
    # Load diagnostics from real graph
    with open('diagnostics/graph_diagnostics.json') as f:
        diagnostics = json.load(f)
    
    # Generate synthetic data
    generator = SyntheticDataGenerator(diagnostics)
    entities, records = generator.generate(num_entities=5000)
    
    # Export for Neo4j import
    generator.to_csv('data/synthetic_records.csv')
    generator.export_ground_truth('data/ground_truth.json')
"""

from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict, Any
import random
import string
import json
import csv
import logging
from collections import defaultdict

logging.basicConfig(level=logging.INFO)


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class TrueEntity:
    """Ground truth entity with canonical identity."""
    entity_id: str
    canonical_first: str
    canonical_middle: Optional[str]
    canonical_last: str
    sources: List[str]  # Which data sources this entity appears in


@dataclass
class SyntheticRecord:
    """A PersonRecord that may be a variant of a true entity."""
    record_id: str
    true_entity_id: str  # Ground truth link (hidden from resolution algorithms)
    first_name: Optional[str]
    middle_name: Optional[str]
    last_name: Optional[str]
    full_name: Optional[str]
    source: str  # 'OWNERS' or 'EMPLOYEES'
    employer_id: Optional[str]
    title: Optional[str]
    batch_day: int  # Which day this record arrives (for incremental simulation)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for CSV export."""
        return {
            'RECORD_ID': self.record_id,
            'TRUE_ENTITY_ID': self.true_entity_id,
            'Owner First Name': self.first_name,
            'Owner Middle Initial': self.middle_name,
            'Owner Last Name': self.last_name,
            'Account Number': self.employer_id,
            'Title': self.title,
            'DATA_SOURCE': self.source,
            'BATCH_DAY': self.batch_day,
        }


@dataclass
class ExpectedEdge:
    """Expected similarity edge based on ground truth."""
    source_record_id: str
    target_record_id: str
    similarity_score: float
    same_entity: bool  # True if both records belong to same true entity


# =============================================================================
# NAME VARIATION GENERATOR
# =============================================================================

class NameVariationGenerator:
    """
    Generates realistic name variations that preserve similarity.
    
    Variations include:
    - Typos (character substitution, transposition)
    - Abbreviations (typically for middle names only)
    - Missing middle names
    - Case variations
    
    IMPORTANT: Variations are designed to keep Sørensen-Dice similarity > 0.695
    so same-entity records will still be linked.
    """
    
    def __init__(
        self, 
        typo_rate: float = 0.05,        # Reduced from 0.1
        abbreviation_rate: float = 0.05, # Reduced from 0.15 (mainly for middle)
        missing_middle_rate: float = 0.563  # REAL: 56.3% from Chicago data (was 0.3)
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
        
        Only uses transposition (safest) or single character changes
        that don't drastically alter the bigram set.
        """
        if len(name) < 3:
            return name  # Too short to typo safely
        
        # Prefer transposition as it preserves most bigrams
        typo_type = random.choice(['transpose', 'transpose', 'substitute'])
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
                'n': 'm', 'm': 'n', 's': 'z', 'c': 'k', 'k': 'c'
            }
            old_char = chars[pos].lower()
            new_char = similar.get(old_char, old_char)
            chars[pos] = new_char if chars[pos].islower() else new_char.upper()
            return ''.join(chars)
        
        return name
    
    def _abbreviate(self, name: str) -> str:
        """Abbreviate to initial (only used for middle names)."""
        if name and len(name) > 1:
            return name[0].upper()
        return name


# =============================================================================
# SIMILARITY COMPUTATION
# =============================================================================

def sorensen_dice_similarity(s1: str, s2: str) -> float:
    """
    Compute SÃ¸rensen-Dice coefficient between two strings using bigrams.
    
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
# SYNTHETIC DATA GENERATOR
# =============================================================================

class SyntheticDataGenerator:
    """
    Generates synthetic data preserving statistical properties of real data.
    
    The generator uses diagnostics extracted from the real Knowledge Graph
    to ensure the synthetic data has realistic:
    - Cluster size distribution
    - Name frequency distribution
    - Cross-source entity ratio
    - Attribute null rates
    """
    
    # Default fallback names from REAL Chicago owners data (326,111 records)
    # Names weighted by actual frequency in the dataset
    DEFAULT_FIRST_NAMES = [
        # Top names (>2500 occurrences) - appear multiple times for weighting
        'MICHAEL', 'MICHAEL', 'MICHAEL', 'JOHN', 'JOHN', 'JOHN',
        'ROBERT', 'ROBERT', 'JAMES', 'JAMES', 'DAVID', 'DAVID',
        'MARIA', 'MARIA', 'WILLIAM', 'WILLIAM', 'JOSE', 'JOSE',
        'RICHARD', 'RICHARD', 'THOMAS', 'THOMAS', 'JOSEPH', 'JOSEPH',
        # Medium frequency (1000-2500)
        'DANIEL', 'MARK', 'PAUL', 'ANTHONY', 'GEORGE', 'PETER',
        'CHARLES', 'BRIAN', 'STEVEN', 'CHRISTOPHER', 'KEVIN', 'JUAN',
        'MARY', 'ANDREW', 'EDWARD', 'SCOTT', 'JEFFREY', 'MATTHEW',
        'MOHAMMAD', 'KENNETH', 'TIMOTHY', 'FRANK', 'JENNIFER', 'RONALD',
        'STEPHEN', 'ERIC', 'LUIS', 'ELIZABETH', 'JASON', 'GREGORY',
        'PATRICIA', 'SUSAN', 'PATRICK', 'DONALD', 'MOHAMMED', 'CARLOS',
        'LISA', 'BARBARA', 'MARTIN', 'NANCY', 'KAREN', 'LINDA',
    ]
    
    DEFAULT_LAST_NAMES = [
        # Top names from Chicago data - PATEL is #1, not Smith!
        'PATEL', 'PATEL', 'PATEL', 'KIM', 'KIM', 'JOHNSON', 'JOHNSON',
        'SMITH', 'SMITH', 'WILLIAMS', 'WILLIAMS', 'LEE', 'LEE',
        'GARCIA', 'GARCIA', 'HERNANDEZ', 'RODRIGUEZ', 'MARTINEZ',
        'BROWN', 'JONES', 'GONZALEZ', 'PEREZ', 'LOPEZ', 'DAVIS',
        # Medium frequency - ethnically diverse Chicago names
        'NGUYEN', 'JACKSON', 'SANCHEZ', 'MILLER', 'KHAN', 'HARRIS',
        'THOMAS', 'RAMIREZ', 'TORRES', 'CHEN', 'DIAZ', 'ALI', 'PARK',
        'WILSON', 'TAYLOR', 'ANDERSON', 'MOORE', 'ROBINSON', 'FLORES',
        'SHAH', 'THOMPSON', 'AHMED', 'RIVERA', 'GOMEZ', 'WALKER',
        'MARTIN', 'WHITE', 'LI', 'LEWIS', 'REYES', 'MORALES',
        'GUTIERREZ', 'ALVAREZ', 'ORTIZ', 'CRUZ', 'WANG', 'SINGH',
    ]
    
    # Real null rates from Chicago data
    CHICAGO_NULL_RATES = {
        'first_name': 0.030,      # 3.0%
        'middle_name': 0.563,     # 56.3% - most are missing!
        'last_name': 0.031,       # 3.1%
    }
    
    # Real name quality patterns from Chicago data
    CHICAGO_NAME_QUALITY = {
        'middle_single_char_rate': 0.677,    # 67.7% of middle names are just initials
        'hyphenated_last_rate': 0.014,       # 1.4% like "SMITH-JONES"
        'multi_word_last_rate': 0.024,       # 2.4% like "DE LA CRUZ"
    }
    
    def __init__(self, diagnostics: Dict[str, Any]):
        """
        Initialize generator with diagnostics from real graph.
        
        Args:
            diagnostics: Output from GraphDiagnosticsCollector.collect_all()
        """
        self.diagnostics = diagnostics
        self.er = diagnostics.get('entity_resolution', {})
        self.dq = diagnostics.get('data_quality', {})
        self.gs = diagnostics.get('graph_structure', {})
        
        self.name_generator = NameVariationGenerator()
        
        # Generated data
        self.true_entities: List[TrueEntity] = []
        self.records: List[SyntheticRecord] = []
        self.expected_edges: List[ExpectedEdge] = []
        
        # Internal state
        self._record_counter = 0
        
        logging.info("SyntheticDataGenerator initialized with diagnostics")
    
    def generate(
        self, 
        num_entities: int = 5000,
        random_seed: Optional[int] = None
    ) -> Tuple[List[TrueEntity], List[SyntheticRecord]]:
        """
        Generate complete synthetic dataset.
        
        Args:
            num_entities: Number of true entities to generate
            random_seed: Random seed for reproducibility
            
        Returns:
            Tuple of (true_entities, records)
        """
        if random_seed is not None:
            random.seed(random_seed)
            logging.info(f"Random seed set to {random_seed}")
        
        logging.info(f"Generating {num_entities} true entities...")
        
        # Step 1: Generate true entities
        self.true_entities = self._generate_true_entities(num_entities)
        logging.info(f"  Created {len(self.true_entities)} true entities")
        
        # Step 2: Generate records for each entity
        self.records = self._generate_records()
        logging.info(f"  Created {len(self.records)} records")
        
        # Step 3: Compute expected similarity edges
        self.expected_edges = self._compute_expected_edges()
        logging.info(f"  Computed {len(self.expected_edges)} expected edges")
        
        return self.true_entities, self.records
    
    def _get_cluster_size_distribution(self) -> List[int]:
        """Get cluster size distribution from diagnostics or use default."""
        sizes = self.er.get('cluster_sizes', [])
        
        if not sizes:
            # Default distribution from REAL Chicago data (210,370 unique names):
            # - 73.5% singletons (154,608)
            # - 16.6% pairs (34,907)
            # - 5.4% triples (11,342)
            # - ~4.5% larger clusters
            sizes = (
                [1] * 73 +   # 73.5% singletons (real Chicago data)
                [2] * 17 +   # 16.6% pairs
                [3] * 5 +    # 5.4% triples
                [4] * 2 +    # ~2%
                [5, 6, 7, 8, 9, 10]  # ~2% larger
            )
        
        return sizes
    
    def _get_common_names(self) -> Tuple[List[str], List[str]]:
        """Get common first and last names from diagnostics or use defaults."""
        # Try multiple possible key paths for compatibility
        common_names = self.er.get('common_names', {})
        
        # Try nested structure first: common_names.first_names
        if isinstance(common_names, dict):
            common_firsts = [n for n, _ in common_names.get('first_names', [])]
            common_lasts = [n for n, _ in common_names.get('last_names', [])]
        else:
            common_firsts = []
            common_lasts = []
        
        # Fall back to flat structure: common_first_names
        if not common_firsts:
            common_firsts = [n for n, _ in self.er.get('common_first_names', [])]
        if not common_lasts:
            common_lasts = [n for n, _ in self.er.get('common_last_names', [])]
        
        # Final fallback to defaults
        if not common_firsts:
            logging.warning("No common first names found in diagnostics, using defaults")
            common_firsts = self.DEFAULT_FIRST_NAMES
        if not common_lasts:
            logging.warning("No common last names found in diagnostics, using defaults")
            common_lasts = self.DEFAULT_LAST_NAMES
        
        logging.info(f"Loaded {len(common_firsts)} first names, {len(common_lasts)} last names from diagnostics")
        return common_firsts, common_lasts
    
    def _get_cross_source_ratio(self) -> float:
        """Get ratio of entities appearing in multiple sources."""
        # Try new format: cross_source_metrics.cross_source_ratio
        cross_source_metrics = self.er.get('cross_source_metrics', {})
        if cross_source_metrics and 'cross_source_ratio' in cross_source_metrics:
            ratio = cross_source_metrics['cross_source_ratio']
            logging.info(f"Using cross-source ratio from diagnostics: {ratio:.2%}")
            return ratio
        
        # Fall back to old format: cross_source_clusters / (cross + same)
        cross = self.er.get('cross_source_clusters', 0)
        same = self.er.get('same_source_clusters', 1)
        total = cross + same
        
        if total == 0:
            logging.info("No cross-source data in diagnostics, using default 10%")
            return 0.1  # Default 10% cross-source
        
        ratio = cross / total
        logging.info(f"Computed cross-source ratio: {ratio:.2%}")
        return ratio
    
    def _generate_true_entities(self, num_entities: int) -> List[TrueEntity]:
        """
        Generate ground truth entities with UNIQUE name combinations.
        
        Each entity gets a unique (first, last) combination to prevent
        different entities from being merged due to identical names.
        """
        entities = []
        common_firsts, common_lasts = self._get_common_names()
        cross_source_ratio = self._get_cross_source_ratio()
        
        # Track used name combinations to ensure uniqueness
        used_combinations = set()
        
        # Check if we should use dissimilar names (for high-F1 testing)
        use_dissimilar = getattr(self, 'use_dissimilar_names', False)
        
        if use_dissimilar:
            logging.info("Using DISSIMILAR name generation mode for high-F1 testing")
            # Generate completely unique names using random character combinations
            # This ensures NO two entities have similar names (< 0.695 threshold)
            
            consonants = "BCDFGHJKLMNPQRSTVWXYZ"
            vowels = "AEIOU"
            
            def generate_random_name(seed_val: int, length: int = 6) -> str:
                """Generate a pronounceable random name from a seed."""
                rng = random.Random(seed_val)  # Use separate RNG to not affect global state
                name = ""
                for j in range(length):
                    if j % 2 == 0:
                        name += rng.choice(consonants)
                    else:
                        name += rng.choice(vowels)
                return name
            
            for i in range(num_entities):
                # Use different seeds for first and last name to ensure uniqueness
                # Multiply by large primes to ensure no overlap in seed space
                first = generate_random_name(i * 7919 + 1, length=6)
                last = generate_random_name(i * 7919 + 104729, length=6)
                
                if random.random() < cross_source_ratio:
                    sources = ['OWNERS', 'EMPLOYEES']
                else:
                    sources = [random.choice(['OWNERS', 'EMPLOYEES'])]
                
                middle = generate_random_name(i * 7919 + 500000, length=4) if random.random() < 0.3 else None
                
                entity = TrueEntity(
                    entity_id=f"TRUE_ENTITY_{i:06d}",
                    canonical_first=first,
                    canonical_middle=middle,
                    canonical_last=last,
                    sources=sources
                )
                entities.append(entity)
            
            logging.info(f"Generated {len(entities)} entities with dissimilar random names")
            logging.info(f"  Examples: '{entities[0].canonical_first} {entities[0].canonical_last}', "
                        f"'{entities[1].canonical_first} {entities[1].canonical_last}', "
                        f"'{entities[2].canonical_first} {entities[2].canonical_last}'")
            return entities
        
        # Standard mode: use real name distributions but ensure uniqueness
        # If we need more entities than unique combinations, extend the name lists
        max_unique = len(common_firsts) * len(common_lasts)
        if num_entities > max_unique:
            logging.warning(f"Need {num_entities} entities but only {max_unique} unique combinations. "
                           "Extending name lists with suffixes.")
            # Add numbered suffixes to create more unique names
            extended_firsts = common_firsts.copy()
            extended_lasts = common_lasts.copy()
            suffix = 1
            while len(extended_firsts) * len(extended_lasts) < num_entities * 1.2:
                extended_firsts.extend([f"{n}{suffix}" for n in common_firsts[:10]])
                extended_lasts.extend([f"{n}{suffix}" for n in common_lasts[:10]])
                suffix += 1
            common_firsts = extended_firsts
            common_lasts = extended_lasts
            logging.info(f"Extended to {len(common_firsts)} first names, {len(common_lasts)} last names")
        
        for i in range(num_entities):
            # Determine sources for this entity
            if random.random() < cross_source_ratio:
                sources = ['OWNERS', 'EMPLOYEES']
            else:
                sources = [random.choice(['OWNERS', 'EMPLOYEES'])]
            
            # Generate UNIQUE canonical name combination
            attempts = 0
            while attempts < 1000:
                first = random.choice(common_firsts)
                last = random.choice(common_lasts)
                key = (first.upper(), last.upper())
                
                if key not in used_combinations:
                    used_combinations.add(key)
                    break
                attempts += 1
            
            if attempts >= 1000:
                # Fallback: generate completely random name
                first = f"FIRST_{i:05d}"
                last = f"LAST_{i:05d}"
                logging.warning(f"Could not find unique combination for entity {i}, using fallback")
            
            # Middle name (can have duplicates, as it's used less for matching)
            middle = random.choice(common_firsts) if random.random() < 0.3 else None
            
            entity = TrueEntity(
                entity_id=f"TRUE_ENTITY_{i:06d}",
                canonical_first=first,
                canonical_middle=middle,
                canonical_last=last,
                sources=sources
            )
            entities.append(entity)
        
        logging.info(f"Generated {len(entities)} entities with {len(used_combinations)} unique name combinations")
        return entities
    
    def _generate_records(self) -> List[SyntheticRecord]:
        """Generate PersonRecord variants for each true entity."""
        records = []
        cluster_sizes = self._get_cluster_size_distribution()
        
        # Get null rates from diagnostics
        # Try entity_resolution.null_rates first (new format), then data_quality (old format)
        null_rates = self.er.get('null_rates', {})
        
        if null_rates:
            # New format: null_rates contains the actual null rate
            null_first = null_rates.get('firstName', 0.03)
            null_last = null_rates.get('lastName', 0.03)
            null_middle = null_rates.get('middleName', 0.54)
            null_employer = null_rates.get('employerId', 0.09)
            null_title = null_rates.get('title', 0.0001)
            logging.info(f"Using null rates from diagnostics: first={null_first:.2%}, "
                        f"middle={null_middle:.2%}, last={null_last:.2%}")
        else:
            # Old format: records_with_X contains the presence rate (1 - null rate)
            null_first = 1.0 - self.dq.get('records_with_first_name', 0.95)
            null_last = 1.0 - self.dq.get('records_with_last_name', 0.95)
            null_middle = 1.0 - self.dq.get('records_with_middle_name', 0.3)
            null_employer = 1.0 - self.dq.get('records_with_employer_id', 0.8)
            null_title = 1.0 - self.dq.get('records_with_title', 0.5)
            logging.info("Using default null rates (no null_rates in diagnostics)")
        
        titles = ['Owner', 'President', 'Manager', 'Director', 'CEO', 'Partner', 
                  'Secretary', 'Treasurer', 'Member', 'Agent']
        
        for entity in self.true_entities:
            # Sample cluster size
            cluster_size = random.choice(cluster_sizes)
            
            # Check if we should use minimal variations (for dissimilar mode)
            use_minimal_variations = getattr(self, 'use_dissimilar_names', False)
            
            for _ in range(cluster_size):
                # Pick source from entity's allowed sources
                source = random.choice(entity.sources)
                
                if use_minimal_variations:
                    # In dissimilar mode, use canonical names with minimal variation
                    # Only allow case changes and minor typos, no abbreviations
                    first = entity.canonical_first
                    middle = entity.canonical_middle
                    last = entity.canonical_last
                    
                    # Occasionally add very minor variations (case only)
                    if random.random() < 0.3:
                        first = first.title() if first else None
                    if random.random() < 0.3:
                        last = last.title() if last else None
                else:
                    # Standard mode: Generate name variants (with appropriate flags)
                    first = self.name_generator.generate_variant(
                        entity.canonical_first, is_first=True
                    )
                    middle = self.name_generator.generate_variant(
                        entity.canonical_middle, is_middle=True
                    )
                    last = self.name_generator.generate_variant(entity.canonical_last)
                
                # Apply null rates
                if random.random() < null_first:
                    first = None
                if random.random() < null_last:
                    last = None
                if random.random() < null_middle:
                    middle = None
                
                # Construct full name
                name_parts = [p for p in [first, middle, last] if p]
                full_name = ' '.join(name_parts) if name_parts else None
                
                # Generate other attributes
                employer_id = (
                    f"ACCT_{random.randint(100000, 999999)}" 
                    if random.random() > null_employer else None
                )
                title = (
                    random.choice(titles) 
                    if random.random() > null_title else None
                )
                
                record = SyntheticRecord(
                    record_id=f"SYNTH_REC_{self._record_counter:08d}",
                    true_entity_id=entity.entity_id,
                    first_name=first,
                    middle_name=middle,
                    last_name=last,
                    full_name=full_name,
                    source=source,
                    employer_id=employer_id,
                    title=title,
                    batch_day=0  # Will be assigned later
                )
                records.append(record)
                self._record_counter += 1
        
        return records
    
    def _compute_expected_edges(self) -> List[ExpectedEdge]:
        """
        Compute expected similarity edges based on ground truth.
        
        Two types of edges:
        1. True positives: Records from same entity with similarity > 0.695
        2. False positives: Records from different entities with similarity > 0.695
        """
        edges = []
        
        # Group records by entity
        entity_to_records = defaultdict(list)
        for rec in self.records:
            entity_to_records[rec.true_entity_id].append(rec)
        
        # True positive edges (same entity)
        for entity_id, entity_records in entity_to_records.items():
            for i, rec1 in enumerate(entity_records):
                for rec2 in entity_records[i+1:]:
                    if rec1.full_name and rec2.full_name:
                        score = sorensen_dice_similarity(rec1.full_name, rec2.full_name)
                        if score > 0.695:  # Same threshold as real system
                            edges.append(ExpectedEdge(
                                source_record_id=rec1.record_id,
                                target_record_id=rec2.record_id,
                                similarity_score=score,
                                same_entity=True
                            ))
        
        # Sample potential false positives (different entities, high similarity)
        # This is computationally expensive for all pairs, so we sample
        all_records_with_names = [r for r in self.records if r.full_name]
        sample_size = min(1000, len(all_records_with_names))
        
        sampled = random.sample(all_records_with_names, sample_size)
        for i, rec1 in enumerate(sampled):
            for rec2 in sampled[i+1:]:
                if rec1.true_entity_id != rec2.true_entity_id:
                    score = sorensen_dice_similarity(rec1.full_name, rec2.full_name)
                    if score > 0.695:
                        edges.append(ExpectedEdge(
                            source_record_id=rec1.record_id,
                            target_record_id=rec2.record_id,
                            similarity_score=score,
                            same_entity=False
                        ))
        
        return edges
    
    def assign_batch_days(
        self, 
        initial_fraction: float = 0.8, 
        num_days: int = 30,
        distribution: str = 'uniform'
    ):
        """
        Assign records to batch days for incremental simulation.
        
        Args:
            initial_fraction: Fraction of records in initial load (day 0)
            num_days: Number of days to simulate after initial load
            distribution: 'uniform', 'bursty', or 'decreasing'
        """
        num_initial = int(len(self.records) * initial_fraction)
        
        # Shuffle records
        shuffled_indices = list(range(len(self.records)))
        random.shuffle(shuffled_indices)
        
        # Day 0: Initial batch
        for i in shuffled_indices[:num_initial]:
            self.records[i].batch_day = 0
        
        # Days 1-N: Incremental batches
        remaining = shuffled_indices[num_initial:]
        
        if distribution == 'uniform':
            records_per_day = len(remaining) // num_days
            for idx, i in enumerate(remaining):
                day = min(num_days, (idx // records_per_day) + 1)
                self.records[i].batch_day = day
                
        elif distribution == 'bursty':
            # Concentrate updates on certain days
            burst_days = random.sample(range(1, num_days + 1), num_days // 3)
            for i in remaining:
                if random.random() < 0.7:
                    self.records[i].batch_day = random.choice(burst_days)
                else:
                    self.records[i].batch_day = random.randint(1, num_days)
                    
        elif distribution == 'decreasing':
            # More updates early, fewer later
            for idx, i in enumerate(remaining):
                # Exponential decay
                day = int(1 + num_days * (1 - (1 - idx/len(remaining))**2))
                self.records[i].batch_day = min(day, num_days)
        
        logging.info(f"Assigned batch days: {num_initial} records on day 0, "
                     f"{len(remaining)} records on days 1-{num_days}")
    
    def to_csv(self, filepath: str, include_ground_truth: bool = False):
        """
        Export records to CSV for import into Neo4j.
        
        Args:
            filepath: Output CSV path
            include_ground_truth: If True, include TRUE_ENTITY_ID column
        """
        fieldnames = [
            'RECORD_ID', 'Owner First Name', 'Owner Middle Initial',
            'Owner Last Name', 'Account Number', 'Title', 'DATA_SOURCE', 'BATCH_DAY'
        ]
        
        if include_ground_truth:
            fieldnames.insert(1, 'TRUE_ENTITY_ID')
        
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            
            for rec in self.records:
                row = {
                    'RECORD_ID': rec.record_id,
                    'Owner First Name': rec.first_name,
                    'Owner Middle Initial': rec.middle_name,
                    'Owner Last Name': rec.last_name,
                    'Account Number': rec.employer_id,
                    'Title': rec.title,
                    'DATA_SOURCE': rec.source,
                    'BATCH_DAY': rec.batch_day,
                }
                if include_ground_truth:
                    row['TRUE_ENTITY_ID'] = rec.true_entity_id
                writer.writerow(row)
        
        logging.info(f"Exported {len(self.records)} records to {filepath}")
    
    def export_ground_truth(self, filepath: str):
        """
        Export ground truth mappings for evaluation.
        
        Includes:
        - Entity definitions (canonical names)
        - Expected clusters (entity_id -> [record_ids])
        - Expected edges (with similarity scores and same_entity flag)
        """
        # Build expected clusters
        expected_clusters = defaultdict(list)
        for rec in self.records:
            expected_clusters[rec.true_entity_id].append(rec.record_id)
        
        ground_truth = {
            'metadata': {
                'num_entities': len(self.true_entities),
                'num_records': len(self.records),
                'num_expected_edges': len(self.expected_edges),
                'similarity_threshold': 0.695,
            },
            'entities': [
                {
                    'entity_id': e.entity_id,
                    'canonical_name': ' '.join(filter(None, [
                        e.canonical_first, e.canonical_middle, e.canonical_last
                    ])),
                    'canonical_first': e.canonical_first,
                    'canonical_middle': e.canonical_middle,
                    'canonical_last': e.canonical_last,
                    'sources': e.sources,
                    'record_count': len(expected_clusters[e.entity_id]),
                }
                for e in self.true_entities
            ],
            'expected_clusters': dict(expected_clusters),
            'expected_edges': [
                {
                    'source': e.source_record_id,
                    'target': e.target_record_id,
                    'score': round(e.similarity_score, 4),
                    'same_entity': e.same_entity,
                }
                for e in self.expected_edges
            ],
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(ground_truth, f, indent=2)
        
        logging.info(f"Exported ground truth to {filepath}")
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get summary statistics of generated data."""
        # Cluster sizes
        entity_to_records = defaultdict(list)
        for rec in self.records:
            entity_to_records[rec.true_entity_id].append(rec)
        
        cluster_sizes = [len(recs) for recs in entity_to_records.values()]
        
        # Source distribution
        source_counts = defaultdict(int)
        for rec in self.records:
            source_counts[rec.source] += 1
        
        # Batch day distribution
        batch_counts = defaultdict(int)
        for rec in self.records:
            batch_counts[rec.batch_day] += 1
        
        # Edge statistics
        true_positive_edges = sum(1 for e in self.expected_edges if e.same_entity)
        false_positive_edges = len(self.expected_edges) - true_positive_edges
        
        return {
            'num_entities': len(self.true_entities),
            'num_records': len(self.records),
            'cluster_size_avg': sum(cluster_sizes) / len(cluster_sizes) if cluster_sizes else 0,
            'cluster_size_max': max(cluster_sizes) if cluster_sizes else 0,
            'singleton_count': sum(1 for s in cluster_sizes if s == 1),
            'source_distribution': dict(source_counts),
            'batch_day_distribution': dict(sorted(batch_counts.items())),
            'expected_true_positive_edges': true_positive_edges,
            'expected_false_positive_edges': false_positive_edges,
        }


# =============================================================================
# MAIN / EXAMPLE USAGE
# =============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate synthetic data for KG evaluation")
    parser.add_argument('--diagnostics', type=str, required=True,
                        help='Path to graph_diagnostics.json')
    parser.add_argument('--num-entities', type=int, default=5000,
                        help='Number of true entities to generate')
    parser.add_argument('--output-dir', type=str, default='./synthetic_data',
                        help='Output directory')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--dissimilar', action='store_true',
                        help='Generate dissimilar names (for algorithm testing). '
                             'Names will be unique IDs that won\'t match each other, '
                             'giving high F1 scores to verify algorithm correctness.')
    
    args = parser.parse_args()
    
    # Load diagnostics
    with open(args.diagnostics) as f:
        diagnostics = json.load(f)
    
    # Generate
    generator = SyntheticDataGenerator(diagnostics)
    
    # Enable dissimilar names mode if requested
    if args.dissimilar:
        generator.use_dissimilar_names = True
        print("\nâš ï¸  DISSIMILAR NAMES MODE: Generating unique non-matching names")
        print("   This mode is for testing algorithm correctness, not realistic simulation.\n")
    
    generator.generate(num_entities=args.num_entities, random_seed=args.seed)
    generator.assign_batch_days(initial_fraction=0.8, num_days=30)
    
    # Export
    import os
    os.makedirs(args.output_dir, exist_ok=True)
    
    generator.to_csv(
        f"{args.output_dir}/synthetic_records.csv",
        include_ground_truth=True
    )
    generator.export_ground_truth(f"{args.output_dir}/ground_truth.json")
    
    # Print statistics
    stats = generator.get_statistics()
    print("\n" + "=" * 60)
    print("SYNTHETIC DATA STATISTICS")
    print("=" * 60)
    for key, value in stats.items():
        print(f"  {key}: {value}")
    if args.dissimilar:
        print(f"  mode: DISSIMILAR NAMES (for algorithm testing)")
    else:
        print(f"  mode: REALISTIC (using name distributions)")
    print("=" * 60)
