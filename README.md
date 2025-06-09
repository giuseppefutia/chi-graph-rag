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
```

You can download the corresponding CSV file with the following command:

```bash
python downloader.py rsxa-ify5 --download --file data/contracts.csv
```

# Import

To import your data into Neo4j, you have to run the following command, specifying the import script, the database, and the input file. In case of contracts, you can run the following command:

```bash
python -m factory.contracts --backend neo4j --file contracts.csv
```

The graph data model that defines the structure of contract data is the following:

![Contracts Graph Model](image/contracts_graph_model.png)
