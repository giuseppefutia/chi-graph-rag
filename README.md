# chi-graph-rag
Research project on Entity Resolution and GraphRAG.

To install all the required Python libraries, you can create a virtual environment as follows:

```bash
virtualenv -p python3 venv
source venv/bin/activate
pip install -r requirements.lock
```

You can deploy your Neo4j instance using the `docker-compose.yml` file by running the following command:

```bash
docker-compose up -d
```

# Download

You can download the data from the Chicago Data Portal by leveraging the `downloader.py` script.

Consider for instance the contracts dataset: your reference url is: https://data.cityofchicago.org/Administration-Finance/Contracts/rsxa-ify5/about_data. In this url, you can find the ID of your dataset, which is `rsxa-ify5.` You can leverage this ID to explore the dataset metadata and/or download it locally.

To check the metadata, you can run:

```bash
python downloader.py rsxa-ify5 --metadata
python downloader.py xzkq-xp2w --metadata
```

You can download the corresponding CSV file with the following command:

```bash
python downloader.py rsxa-ify5 --download --file data/contracts.csv
```

All the other files can be downloaded by running this command:

```bash
python downloader.py ezma-pppn --download --file data/owners.csv
python downloader.py xzkq-xp2w --download --file data/employees.csv
python downloader.py uupf-x98q --download --file data/licenses.csv
```

# Import

To import your data into Neo4j, you have to run the following command, specifying the import script, the database, and the input file. In case of contracts, you can run the following command:

```bash
python -m factory.contracts --backend neo4j --file contracts.csv
```

To incorporate new information into Neo4j, run the following scripts in sequence. These scripts handle both data import, similarity computation, and community detection.

```bash
python -m factory.owners --backend neo4j --file owners.csv
python -m factory.employees --backend neo4j --file employees.csv
python -m factory.people_cluster --backend neo4j # community detection of person records
python -m factory.contracts --backend neo4j --file contracts.csv
python -m factory.licenses --backend neo4j --file licenses.csv
python -m factory.orgs_cluster --backend neo4j # community detection of organizations
python -m factory.dept_cluster --backend neo4j # community detection of departments
```

To run the entire pipeline, you can use the following script:

```bash
./scripts/run_factory_pipeline.sh
```

The graph data model that defines the relational structure of the data is the following:

![Graph Model](image/graph_model.png)

## Batch Import

Here you find the scripts to load data in batch to simulate the ingestion of new records

```
python -m factory.batch_owners --backend neo4j --file batch_owners.csv
```


# Analysis

`analysis/01_contracts.ipynb` reports details about contracts data.

`analysis/02_licenses.ipynb` reports details about licenses data.

`analysis/03_clustering.ipynb` shows results related to the clustering process.

`analysis/04_use_cases` shows initial explorations related to specific use cases.

`analysis/05_graphrag` demonstrates some examples on the agent to generate cypher query.
