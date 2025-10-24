#!/bin/bash

LOGFILE="pipeline.log"

echo "Starting pipeline..." | tee "$LOGFILE"

python -m factory.owners --backend neo4j --file owners.csv | tee -a "$LOGFILE"
python -m factory.employees --backend neo4j --file employees.csv | tee -a "$LOGFILE"
python -m factory.people_cluster --backend neo4j | tee -a "$LOGFILE"
python -m factory.contracts --backend neo4j --file contracts.csv | tee -a "$LOGFILE"
python -m factory.licenses --backend neo4j --file licenses.csv | tee -a "$LOGFILE"
python -m factory.orgs_cluster --backend neo4j | tee -a "$LOGFILE"
python -m factory.dept_cluster --backend neo4j | tee -a "$LOGFILE"

echo "Pipeline complete." | tee -a "$LOGFILE"