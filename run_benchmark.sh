#!/usr/bin/env bash
# =============================================================================
# run_benchmark.sh — Cross-backend import + clustering benchmark (macOS compatible)
#
# Full pipeline: Import (owners, employees, contracts, licenses)
#              + Clustering (batch_people, batch_orgs)
#
# Usage:
#   chmod +x run_benchmark.sh
#   ./run_benchmark.sh                          # memgraph + falkordb (default)
#   ./run_benchmark.sh memgraph                 # single backend
#   ./run_benchmark.sh memgraph falkordb neo4j  # pick backends
#   SKIP_RESET=1 ./run_benchmark.sh falkordb    # skip DB wipe (re-run)
# =============================================================================

set -euo pipefail

RESULTS_DIR="./benchmark_results"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
SUMMARY_FILE="${RESULTS_DIR}/summary_${TIMESTAMP}.txt"
SKIP_RESET="${SKIP_RESET:-0}"
BATCH_SIZE=5000

if [ $# -gt 0 ]; then
    BACKENDS="$@"
else
    BACKENDS="memgraph falkordb"
fi

mkdir -p "${RESULTS_DIR}"

# --- Lookups via case (bash 3.x compatible) ---
get_services() {
    case "$1" in
        neo4j)    echo "neo4j" ;;
        memgraph) echo "memgraph memgraph-lab" ;;
        turingdb) echo "turingdb" ;;
        falkordb) echo "falkordb" ;;
    esac
}

get_volumes() {
    case "$1" in
        neo4j)    echo "neo4j-logs neo4j-config neo4j-data neo4j-plugins" ;;
        memgraph) echo "memgraph-lib memgraph-log" ;;
        turingdb) echo "turingdb-data turingdb-history" ;;
        falkordb) echo "falkordb-data" ;;
    esac
}

get_wait() {
    case "$1" in
        neo4j)    echo 15 ;;
        memgraph) echo 5 ;;
        turingdb) echo 5 ;;
        falkordb) echo 5 ;;
    esac
}

# --- Reset backend ---
reset_backend() {
    local backend="$1"
    local services=$(get_services "$backend")
    local volumes=$(get_volumes "$backend")
    local wait_secs=$(get_wait "$backend")
    local project_prefix
    project_prefix=$(basename "$(pwd)" | tr '[:upper:]' '[:lower:]' | sed 's/[^a-z0-9]//g')

    echo "  [${backend}] Stopping..."
    docker compose stop ${services} 2>/dev/null || true
    docker compose rm -f ${services} 2>/dev/null || true

    echo "  [${backend}] Wiping volumes..."
    for vol in ${volumes}; do
        docker volume rm "${project_prefix}_${vol}" 2>/dev/null || \
        docker volume rm "${vol}" 2>/dev/null || true
    done

    echo "  [${backend}] Starting fresh..."
    docker compose up -d ${services}
    sleep "${wait_secs}"

    case "${backend}" in
        neo4j)
            for i in $(seq 1 30); do
                curl -s http://localhost:7475 > /dev/null 2>&1 && break; sleep 1
            done ;;
        memgraph)
            for i in $(seq 1 20); do
                python3 -c "from neo4j import GraphDatabase; d=GraphDatabase.driver('bolt://localhost:7688'); d.verify_connectivity(); d.close()" 2>/dev/null && break; sleep 1
            done ;;
        falkordb)
            for i in $(seq 1 20); do
                python3 -c "import redis; r=redis.Redis(); r.ping()" 2>/dev/null && break; sleep 1
            done ;;
        turingdb)
            for i in $(seq 1 20); do
                curl -s http://localhost:6666 > /dev/null 2>&1 && break; sleep 1
            done ;;
    esac

    echo "  [${backend}] ✅ Ready"
}

# --- Run a step ---
run_step() {
    local backend="$1"
    local step_name="$2"
    local log_file="$3"
    shift 3

    echo -n "  [${backend}] ${step_name}... "
    local start_time=$(python3 -c "import time; print(time.time())")

    set +e
    "$@" > "${log_file}" 2>&1
    local exit_code=$?
    set -e

    local end_time=$(python3 -c "import time; print(time.time())")
    local duration=$(python3 -c "print(f'{${end_time} - ${start_time}:.1f}')")

    if [ $exit_code -eq 0 ]; then
        echo "✅ ${duration}s"
        echo "${backend} | ${step_name} | ${duration}s | OK" >> "${SUMMARY_FILE}"
    else
        echo "❌ FAILED (${duration}s)"
        echo "${backend} | ${step_name} | ${duration}s | FAILED" >> "${SUMMARY_FILE}"
    fi

    grep -iE "(Created|Imported|Found|Clusters|Singletons|similarity|edges|records_in)" \
        "${log_file}" | tail -8 >> "${SUMMARY_FILE}" 2>/dev/null || true
    echo "" >> "${SUMMARY_FILE}"

    return $exit_code
}

# =============================================================================
# HEADER
# =============================================================================

echo "============================================================"
echo " CROSS-BACKEND IMPORT + CLUSTERING BENCHMARK"
echo " $(date)"
echo " Backends: ${BACKENDS}"
echo " Batch size: ${BATCH_SIZE}"
if [ "${SKIP_RESET}" = "1" ]; then
    echo " Reset: DISABLED"
else
    echo " Reset: ENABLED"
fi
echo "============================================================"

cat > "${SUMMARY_FILE}" <<EOF
============================================================
 CROSS-BACKEND IMPORT + CLUSTERING BENCHMARK
 Date: $(date)
 Backends: ${BACKENDS}
 Batch size: ${BATCH_SIZE}
============================================================

EOF

# =============================================================================
# MAIN
# =============================================================================

for BACKEND in ${BACKENDS}; do
    echo ""
    echo "============================================================"
    echo " ${BACKEND}"
    echo "============================================================"
    echo "" >> "${SUMMARY_FILE}"
    echo "--- ${BACKEND} ---" >> "${SUMMARY_FILE}"

    LOG_DIR="${RESULTS_DIR}/${BACKEND}_${TIMESTAMP}"
    mkdir -p "${LOG_DIR}"

    if [ "${SKIP_RESET}" != "1" ]; then
        reset_backend "${BACKEND}"
        echo ""
    fi

    # ----- PHASE 1: IMPORT -----
    echo "  --- Phase 1: Import ---"
    echo "  Phase 1: Import" >> "${SUMMARY_FILE}"

    run_step "${BACKEND}" "Import Owners" "${LOG_DIR}/01_owners.log" \
        python3 -m factory_multidb.owners --backend "${BACKEND}" --file owners.csv --batch-size "${BATCH_SIZE}" \
        || true

    run_step "${BACKEND}" "Import Employees" "${LOG_DIR}/02_employees.log" \
        python3 -m factory_multidb.employees --backend "${BACKEND}" --file employees.csv --batch-size "${BATCH_SIZE}" \
        || true

    run_step "${BACKEND}" "Import Contracts" "${LOG_DIR}/03_contracts.log" \
        python3 -m factory_multidb.contracts --backend "${BACKEND}" --file contracts.csv --batch-size "${BATCH_SIZE}" \
        || true

    run_step "${BACKEND}" "Import Licenses" "${LOG_DIR}/04_licenses.log" \
        python3 -m factory_multidb.licenses --backend "${BACKEND}" --file licenses.csv --batch-size "${BATCH_SIZE}" \
        || true

    # ----- PHASE 2: CLUSTERING -----
    echo ""
    echo "  --- Phase 2: Entity Resolution ---"
    echo "  Phase 2: Entity Resolution" >> "${SUMMARY_FILE}"

    run_step "${BACKEND}" "Cluster People" "${LOG_DIR}/05_batch_people.log" \
        python3 -m factory_multidb.batch_people --backend "${BACKEND}" \
        || true

    run_step "${BACKEND}" "Cluster Orgs" "${LOG_DIR}/06_batch_orgs.log" \
        python3 -m factory_multidb.batch_orgs --backend "${BACKEND}" \
        || true

    echo ""
    echo "  Logs: ${LOG_DIR}/"
done

# =============================================================================
# SUMMARY
# =============================================================================
echo ""
echo ""
cat "${SUMMARY_FILE}"
echo ""
echo "Saved to: ${SUMMARY_FILE}"