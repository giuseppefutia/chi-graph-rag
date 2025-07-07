import os
import configparser

from neo4j.exceptions import CypherSyntaxError

from langchain_neo4j import Neo4jGraph
from langchain_neo4j.chains.graph_qa.cypher_utils import CypherQueryCorrector, Schema

from rag.chain import (
    get_guardrails_chain,
    get_text2cypher_chain,
    get_validate_cypher_chain,
    get_correct_cypher_chain,
    get_final_answer_chain,
)

from rag.state import InputState, OverallState, OutputState

########################################################
### Initialize Neo4jGraph based on the configuration ###
########################################################

def _load_config() -> configparser.ConfigParser:
    config_path = os.path.join("../config.ini")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    parser = configparser.ConfigParser()
    parser.read(config_path)
    
    return parser

config = _load_config()

neo4j_config = config["neo4j"]
os.environ["NEO4J_URI"] = neo4j_config.get("uri", "bolt://localhost:7687")
os.environ["NEO4J_USERNAME"] = neo4j_config.get("user", "neo4j")
os.environ["NEO4J_PASSWORD"] = neo4j_config.get("password", "password")

enhanced_graph = Neo4jGraph(enhanced_schema=True, database="neo4j")

#######################
### Guardrails Test ###
#######################

def guardrails(state: InputState) -> OverallState:
    """
    Decides if the question is related to the application domain.
    """
    guardrails_output = get_guardrails_chain().invoke({"question": state.get("question")})
    database_records = None
    if guardrails_output.decision == "end":
        database_records = "This questions is not related to contracts. Therefore I cannot answer this question."
    return {
        "next_action": guardrails_output.decision,
        "database_records": database_records,
        "steps": ["guardrail"],
    }

##################################
### Generate Cypher Statements ###
##################################

def generate_cypher(state: OverallState) -> OverallState:
    """
    Generates a cypher statement based on the provided schema and user input
    """
    generated_cypher = get_text2cypher_chain().invoke(
        {
            "question": state.get("question"),
            "schema": enhanced_graph.schema,
        }
    )
    return {"cypher_statement": generated_cypher, "steps": ["generate_cypher"]}


###################################################################
### Validate Cypher Statements by Using Expertimental Utilities ###
###################################################################

corrector_schema = [
    Schema(el["start"], el["type"], el["end"])
    for el in enhanced_graph.structured_schema.get("relationships")
]
cypher_query_corrector = CypherQueryCorrector(corrector_schema)

def validate_cypher(state: OverallState) -> OverallState:
    """
    Validates the Cypher statements and maps any property values to the database.
    """
    errors = []
    mapping_errors = []
    
    # Check for syntax errors
    try:
        enhanced_graph.query(f"EXPLAIN {state.get('cypher_statement')}")
    except CypherSyntaxError as e:
        errors.append(e.message)
    
    # Experimental feature for correcting relationship directions
    corrected_cypher = cypher_query_corrector(state.get("cypher_statement"))
    if not corrected_cypher:
        errors.append("The generated Cypher statement doesn't fit the graph schema")
    if not corrected_cypher == state.get("cypher_statement"):
        print("Relationship direction was corrected")
    
    # Use LLM to find additional potential errors and get the mapping for values
    llm_output = get_validate_cypher_chain().invoke(
        {
            "question": state.get("question"),
            "schema": enhanced_graph.schema,
            "cypher": state.get("cypher_statement"),
        }
    )
    if llm_output.errors:
        errors.extend(llm_output.errors)
    if llm_output.filters:
        for filter in llm_output.filters:
            # Do mapping only for string values
            if (
                not [
                    prop
                    for prop in enhanced_graph.structured_schema["node_props"][
                        filter.node_label
                    ]
                    if prop["property"] == filter.property_key
                ][0]["type"]
                == "STRING"
            ):
                continue
            mapping = enhanced_graph.query(
                f"MATCH (n:{filter.node_label}) WHERE toLower(n.`{filter.property_key}`) = toLower($value) RETURN 'yes' LIMIT 1",
                {"value": filter.property_value},
            )
            if not mapping:
                print(
                    f"Missing value mapping for {filter.node_label} on property {filter.property_key} with value {filter.property_value}"
                )
                mapping_errors.append(
                    f"Missing value mapping for {filter.node_label} on property {filter.property_key} with value {filter.property_value}"
                )
    if mapping_errors:
        next_action = "end"
    elif errors:
        next_action = "correct_cypher"
    else:
        next_action = "execute_cypher"

    return {
        "next_action": next_action,
        "cypher_statement": corrected_cypher,
        "cypher_errors": errors,
        "steps": ["validate_cypher"],
    }

################################
### Correct the Cypher Query ###
################################

def correct_cypher(state: OverallState) -> OverallState:
    """
    Correct the Cypher statement based on the provided errors.
    """
    corrected_cypher = get_correct_cypher_chain().invoke(
        {
            "question": state.get("question"),
            "errors": state.get("cypher_errors"),
            "cypher": state.get("cypher_statement"),
            "schema": enhanced_graph.schema,
        }
    )

    return {
        "next_action": "validate_cypher",
        "cypher_statement": corrected_cypher,
        "steps": ["correct_cypher"],
    }

################################
### Execute the Cypher Query ###
################################

def execute_cypher(state: OverallState) -> OverallState:
    """
    Executes the given Cypher statement.
    """
    no_results = "I couldn't find any relevant information in the database"
    records = enhanced_graph.query(state.get("cypher_statement"))
    return {
        "database_records": records if records else no_results,
        "next_action": "end",
        "steps": ["execute_cypher"],
    }

#################################
### Generate the Final Answer ###
#################################

def generate_final_answer(state: OverallState) -> OutputState:
    """
    Decides if the question is related to movies.
    """
    final_answer = get_final_answer_chain().invoke(
        {"question": state.get("question"), "results": state.get("database_records")}
    )
    return {"answer": final_answer, "steps": ["generate_final_answer"]}