"""
Graph Diagnostics Extension for Synthetic Data Generation

This module EXTENDS your existing import_profiler.py to add
diagnostics needed for synthetic data generation.

It reuses:
- Your entity_metrics structure
- Your _analyze_graph_quality() method
- Your Neo4j session patterns

And adds:
- Full distribution extraction (not just summary stats)
- Name frequency analysis
- Cross-source clustering metrics

Usage:
    from profiling.import_profiler import ProfiledChicagoImporter
    from mlops_evaluation.graph_diagnostics import SyntheticDataDiagnostics
    
    # After running your normal import with profiling:
    diagnostics = SyntheticDataDiagnostics(driver, database)
    synthetic_config = diagnostics.collect_for_synthetic_generation()
    diagnostics.save_to_json("diagnostics/synthetic_config.json")
"""

import json
import logging
from typing import Dict, List, Any, Tuple
from collections import defaultdict

logging.basicConfig(level=logging.INFO)


class SyntheticDataDiagnostics:
    """
    Collects additional diagnostics needed for synthetic data generation.
    
    Designed to complement (not replace) your import_profiler.py metrics.
    
    Your import_profiler already captures:
    - cluster counts, min/max/avg/median sizes
    - similarity_relationships count
    - louvain_modularity
    - orphaned_records, total_entities
    
    This class adds:
    - Full cluster size distribution (for sampling)
    - Common name lists (for realistic generation)
    - Cross-source ratios
    - Attribute null rates
    - Similarity score distribution
    """
    
    def __init__(self, driver, database: str = "neo4j"):
        """
        Initialize with Neo4j connection.
        
        Args:
            driver: Neo4j driver (reuse from your importer)
            database: Database name
        """
        self.driver = driver
        self.database = database
        
        # Results storage - complements entity_metrics from import_profiler
        self.synthetic_config: Dict[str, Any] = {}
    
    def collect_for_synthetic_generation(
        self, 
        existing_entity_metrics: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        Collect all diagnostics needed for synthetic data generation.
        
        Args:
            existing_entity_metrics: Optional - pass entity_metrics from 
                                     your ProfiledChicagoImporter to include
                                     
        Returns:
            Dict with all config needed for SyntheticDataGenerator
        """
        logging.info("Collecting diagnostics for synthetic data generation...")
        
        # Start with existing metrics if provided
        if existing_entity_metrics:
            self.synthetic_config['from_import_profiler'] = existing_entity_metrics
        
        # Collect additional distributions
        self.synthetic_config['cluster_size_distribution'] = self._get_cluster_size_distribution()
        self.synthetic_config['common_names'] = self._get_common_names()
        self.synthetic_config['cross_source_metrics'] = self._get_cross_source_metrics()
        self.synthetic_config['null_rates'] = self._get_null_rates()
        self.synthetic_config['similarity_score_distribution'] = self._get_similarity_distribution()
        self.synthetic_config['name_token_distribution'] = self._get_name_token_distribution()
        
        logging.info("Diagnostics collection complete")
        return self.synthetic_config
    
    def _get_cluster_size_distribution(self) -> List[int]:
        """
        Get FULL cluster size distribution (not just summary stats).
        
        Your import_profiler gives avg/min/max/median.
        This gives the actual list for sampling.
        """
        sizes = []
        
        query = """
        MATCH (pr:PersonRecord)-[:RECORD_RESOLVED_TO]->(p:Person)
        WITH p, count(pr) as cluster_size
        RETURN cluster_size
        ORDER BY cluster_size
        """
        
        with self.driver.session(database=self.database) as session:
            result = session.run(query)
            for record in result:
                sizes.append(record['cluster_size'])
        
        logging.info(f"  Cluster sizes: {len(sizes)} clusters, "
                     f"range [{min(sizes) if sizes else 0}, {max(sizes) if sizes else 0}]")
        return sizes
    
    def _get_common_names(self, top_n: int = 50) -> Dict[str, List[Tuple[str, int]]]:
        """
        Get most common first and last names.
        
        Needed to generate realistic name overlap in synthetic data.
        """
        result = {
            'first_names': [],
            'last_names': [],
            'middle_names': [],
        }
        
        # First names
        query = """
        MATCH (pr:PersonRecord)
        WHERE pr.firstName IS NOT NULL AND pr.firstName <> ''
        RETURN pr.firstName as name, count(*) as freq
        ORDER BY freq DESC
        LIMIT $limit
        """
        with self.driver.session(database=self.database) as session:
            for record in session.run(query, {'limit': top_n}):
                result['first_names'].append((record['name'], record['freq']))
        
        # Last names
        query = """
        MATCH (pr:PersonRecord)
        WHERE pr.lastName IS NOT NULL AND pr.lastName <> ''
        RETURN pr.lastName as name, count(*) as freq
        ORDER BY freq DESC
        LIMIT $limit
        """
        with self.driver.session(database=self.database) as session:
            for record in session.run(query, {'limit': top_n}):
                result['last_names'].append((record['name'], record['freq']))
        
        # Middle names/initials
        query = """
        MATCH (pr:PersonRecord)
        WHERE pr.middleName IS NOT NULL AND pr.middleName <> ''
        RETURN pr.middleName as name, count(*) as freq
        ORDER BY freq DESC
        LIMIT $limit
        """
        with self.driver.session(database=self.database) as session:
            for record in session.run(query, {'limit': top_n}):
                result['middle_names'].append((record['name'], record['freq']))
        
        logging.info(f"  Common names: {len(result['first_names'])} first, "
                     f"{len(result['last_names'])} last")
        return result
    
    def _get_cross_source_metrics(self) -> Dict[str, Any]:
        """
        Get cross-source entity linking statistics.
        
        How many Person entities have records from both OWNERS and EMPLOYEES?
        """
        query = """
        MATCH (pr:PersonRecord)-[:RECORD_RESOLVED_TO]->(p:Person)
        WITH p, collect(DISTINCT pr.source) as sources, count(pr) as record_count
        RETURN 
            sum(CASE WHEN size(sources) > 1 THEN 1 ELSE 0 END) as cross_source_entities,
            sum(CASE WHEN size(sources) = 1 THEN 1 ELSE 0 END) as single_source_entities,
            count(p) as total_entities
        """
        
        with self.driver.session(database=self.database) as session:
            result = session.run(query).single()
            
            if result:
                total = result['total_entities'] or 1
                cross = result['cross_source_entities'] or 0
                single = result['single_source_entities'] or 0
                
                metrics = {
                    'cross_source_entities': cross,
                    'single_source_entities': single,
                    'total_entities': total,
                    'cross_source_ratio': cross / total,
                }
            else:
                metrics = {
                    'cross_source_entities': 0,
                    'single_source_entities': 0,
                    'total_entities': 0,
                    'cross_source_ratio': 0.0,
                }
        
        # Also get records per source
        source_query = """
        MATCH (pr:PersonRecord)
        RETURN pr.source as source, count(*) as count
        """
        metrics['records_per_source'] = {}
        with self.driver.session(database=self.database) as session:
            for record in session.run(source_query):
                metrics['records_per_source'][record['source']] = record['count']
        
        logging.info(f"  Cross-source ratio: {metrics['cross_source_ratio']:.2%}")
        return metrics
    
    def _get_null_rates(self) -> Dict[str, float]:
        """
        Get null/missing rates per attribute.
        
        Needed to generate realistic data sparsity.
        """
        query = """
        MATCH (pr:PersonRecord)
        WITH count(pr) as total
        MATCH (pr:PersonRecord)
        RETURN 
            total,
            toFloat(sum(CASE WHEN pr.firstName IS NULL OR pr.firstName = '' THEN 1 ELSE 0 END)) / total as null_firstName,
            toFloat(sum(CASE WHEN pr.lastName IS NULL OR pr.lastName = '' THEN 1 ELSE 0 END)) / total as null_lastName,
            toFloat(sum(CASE WHEN pr.middleName IS NULL OR pr.middleName = '' THEN 1 ELSE 0 END)) / total as null_middleName,
            toFloat(sum(CASE WHEN pr.employerId IS NULL THEN 1 ELSE 0 END)) / total as null_employerId,
            toFloat(sum(CASE WHEN pr.title IS NULL OR pr.title = '' THEN 1 ELSE 0 END)) / total as null_title,
            toFloat(sum(CASE WHEN pr.fullName IS NULL OR pr.fullName = '' OR pr.fullName = ' ' OR pr.fullName = '?' THEN 1 ELSE 0 END)) / total as null_fullName
        """
        
        with self.driver.session(database=self.database) as session:
            result = session.run(query).single()
            
            if result:
                null_rates = {
                    'firstName': result['null_firstName'] or 0,
                    'lastName': result['null_lastName'] or 0,
                    'middleName': result['null_middleName'] or 0,
                    'employerId': result['null_employerId'] or 0,
                    'title': result['null_title'] or 0,
                    'fullName': result['null_fullName'] or 0,
                }
            else:
                null_rates = {}
        
        logging.info(f"  Null rates: firstName={null_rates.get('firstName', 0):.1%}, "
                     f"middleName={null_rates.get('middleName', 0):.1%}")
        return null_rates
    
    def _get_similarity_distribution(self) -> Dict[str, Any]:
        """
        Get distribution of similarity scores on IS_SIMILAR_TO edges.
        
        Helps calibrate synthetic edge generation.
        """
        query = """
        MATCH ()-[r:IS_SIMILAR_TO]->()
        WITH r.score as score
        RETURN 
            count(*) as total_edges,
            avg(score) as avg_score,
            min(score) as min_score,
            max(score) as max_score,
            percentileCont(score, 0.25) as p25,
            percentileCont(score, 0.5) as median,
            percentileCont(score, 0.75) as p75
        """
        
        with self.driver.session(database=self.database) as session:
            result = session.run(query).single()
            
            if result and result['total_edges']:
                distribution = {
                    'total_edges': result['total_edges'],
                    'avg_score': result['avg_score'],
                    'min_score': result['min_score'],
                    'max_score': result['max_score'],
                    'p25': result['p25'],
                    'median': result['median'],
                    'p75': result['p75'],
                }
            else:
                distribution = {'total_edges': 0}
        
        # Also get bucketed distribution
        bucket_query = """
        MATCH ()-[r:IS_SIMILAR_TO]->()
        WITH r.score as score
        RETURN 
            CASE 
                WHEN score >= 0.95 THEN '0.95-1.0'
                WHEN score >= 0.90 THEN '0.90-0.95'
                WHEN score >= 0.85 THEN '0.85-0.90'
                WHEN score >= 0.80 THEN '0.80-0.85'
                WHEN score >= 0.75 THEN '0.75-0.80'
                WHEN score >= 0.70 THEN '0.70-0.75'
                ELSE '<0.70'
            END as bucket,
            count(*) as count
        ORDER BY bucket DESC
        """
        
        distribution['buckets'] = {}
        with self.driver.session(database=self.database) as session:
            for record in session.run(bucket_query):
                distribution['buckets'][record['bucket']] = record['count']
        
        logging.info(f"  Similarity: {distribution.get('total_edges', 0)} edges, "
                     f"avg={distribution.get('avg_score', 0):.3f}")
        return distribution
    
    def _get_name_token_distribution(self) -> Dict[int, int]:
        """
        Get distribution of word counts in fullName.
        
        Affects full-text search behavior.
        """
        query = """
        MATCH (pr:PersonRecord)
        WHERE pr.fullName IS NOT NULL AND pr.fullName <> '' AND pr.fullName <> ' '
        WITH size(split(trim(pr.fullName), ' ')) as token_count
        RETURN token_count, count(*) as freq
        ORDER BY token_count
        """
        
        distribution = {}
        with self.driver.session(database=self.database) as session:
            for record in session.run(query):
                distribution[record['token_count']] = record['freq']
        
        logging.info(f"  Name tokens: {distribution}")
        return distribution
    
    def to_synthetic_generator_format(self) -> Dict[str, Any]:
        """
        Convert collected diagnostics to format expected by SyntheticDataGenerator.
        
        Maps to the structure expected in synthetic_data_generator.py
        """
        if not self.synthetic_config:
            self.collect_for_synthetic_generation()
        
        # Build format expected by SyntheticDataGenerator
        return {
            'entity_resolution': {
                'cluster_sizes': self.synthetic_config.get('cluster_size_distribution', []),
                'common_first_names': self.synthetic_config.get('common_names', {}).get('first_names', []),
                'common_last_names': self.synthetic_config.get('common_names', {}).get('last_names', []),
                'cross_source_clusters': self.synthetic_config.get('cross_source_metrics', {}).get('cross_source_entities', 0),
                'same_source_clusters': self.synthetic_config.get('cross_source_metrics', {}).get('single_source_entities', 0),
                'avg_similarity_score': self.synthetic_config.get('similarity_score_distribution', {}).get('avg_score', 0.75),
                'name_token_count_distribution': self.synthetic_config.get('name_token_distribution', {}),
            },
            'data_quality': {
                'records_with_first_name': 1.0 - self.synthetic_config.get('null_rates', {}).get('firstName', 0),
                'records_with_last_name': 1.0 - self.synthetic_config.get('null_rates', {}).get('lastName', 0),
                'records_with_middle_name': 1.0 - self.synthetic_config.get('null_rates', {}).get('middleName', 0),
                'records_with_employer_id': 1.0 - self.synthetic_config.get('null_rates', {}).get('employerId', 0),
                'records_with_title': 1.0 - self.synthetic_config.get('null_rates', {}).get('title', 0),
                'records_with_valid_fullname': 1.0 - self.synthetic_config.get('null_rates', {}).get('fullName', 0),
            },
            'graph_structure': {
                'records_per_source': self.synthetic_config.get('cross_source_metrics', {}).get('records_per_source', {}),
            },
            # Include raw data for reference
            '_raw': self.synthetic_config,
        }
    
    def save_to_json(self, filepath: str):
        """Save diagnostics to JSON file."""
        output = self.to_synthetic_generator_format()
        
        with open(filepath, 'w') as f:
            json.dump(output, f, indent=2, default=str)
        
        logging.info(f"Diagnostics saved to {filepath}")
    
    def print_summary(self):
        """Print human-readable summary."""
        if not self.synthetic_config:
            self.collect_for_synthetic_generation()
        
        print("\n" + "=" * 70)
        print("DIAGNOSTICS FOR SYNTHETIC DATA GENERATION")
        print("(Extends your import_profiler.py metrics)")
        print("=" * 70)
        
        # Cluster distribution
        sizes = self.synthetic_config.get('cluster_size_distribution', [])
        if sizes:
            print(f"\nCluster Size Distribution:")
            print(f"  Total clusters: {len(sizes)}")
            print(f"  Singletons: {sum(1 for s in sizes if s == 1)} ({sum(1 for s in sizes if s == 1)/len(sizes):.1%})")
            print(f"  Range: [{min(sizes)}, {max(sizes)}]")
        
        # Names
        names = self.synthetic_config.get('common_names', {})
        if names.get('first_names'):
            top3 = [n for n, _ in names['first_names'][:3]]
            print(f"\nTop First Names: {', '.join(top3)}")
        if names.get('last_names'):
            top3 = [n for n, _ in names['last_names'][:3]]
            print(f"Top Last Names: {', '.join(top3)}")
        
        # Cross-source
        cross = self.synthetic_config.get('cross_source_metrics', {})
        print(f"\nCross-Source Ratio: {cross.get('cross_source_ratio', 0):.1%}")
        print(f"Records per Source: {cross.get('records_per_source', {})}")
        
        # Null rates
        nulls = self.synthetic_config.get('null_rates', {})
        print(f"\nNull Rates:")
        for attr, rate in nulls.items():
            print(f"  {attr}: {rate:.1%}")
        
        # Similarity
        sim = self.synthetic_config.get('similarity_score_distribution', {})
        print(f"\nSimilarity Edges: {sim.get('total_edges', 0)}")
        print(f"  Avg Score: {sim.get('avg_score', 0):.3f}")
        
        print("=" * 70)


# =============================================================================
# INTEGRATION WITH YOUR PROFILER
# =============================================================================

def collect_after_import(profiled_importer, driver, database: str) -> Dict[str, Any]:
    """
    Convenience function to collect diagnostics after running your profiled import.
    
    Usage:
        # After your normal profiled import completes:
        from mlops_evaluation.graph_diagnostics import collect_after_import
        
        importer = ChicagoPeopleImporter()
        importer.import_data(owners_file)
        
        # Collect diagnostics for synthetic generation
        diagnostics = collect_after_import(importer, driver, "chicago")
    
    Args:
        profiled_importer: Your ProfiledChicagoImporter instance (after import)
        driver: Neo4j driver
        database: Database name
        
    Returns:
        Combined diagnostics (your entity_metrics + synthetic data config)
    """
    # Get your existing metrics
    existing_metrics = getattr(profiled_importer, 'entity_metrics', {})
    
    # Collect additional diagnostics
    diagnostics = SyntheticDataDiagnostics(driver, database)
    diagnostics.collect_for_synthetic_generation(existing_entity_metrics=existing_metrics)
    
    return diagnostics.to_synthetic_generator_format()


# =============================================================================
# STANDALONE USAGE
# =============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Collect diagnostics for synthetic data generation"
    )
    parser.add_argument('--uri', default='bolt://localhost:7687')
    parser.add_argument('--user', default='neo4j')
    parser.add_argument('--password', required=True)
    parser.add_argument('--database', default='chicago')
    parser.add_argument('--output', default='diagnostics/synthetic_config.json')
    
    args = parser.parse_args()
    
    from neo4j import GraphDatabase
    
    driver = GraphDatabase.driver(args.uri, auth=(args.user, args.password))
    
    diagnostics = SyntheticDataDiagnostics(driver, args.database)
    diagnostics.collect_for_synthetic_generation()
    diagnostics.print_summary()
    diagnostics.save_to_json(args.output)
    
    driver.close()
