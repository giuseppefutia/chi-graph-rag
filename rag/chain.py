import os
import configparser

from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

from rag.prompt import (
    GUARD_RAIL_PROMPT,
    TEXT_2_CYPHER_PROMPT,
    QUERY_VALIDATION_PROMPT,
    QUERY_CORRECTION_PROMPT,
    ANSWER_PROMPT
)

from rag.pydantic_model import (
    GuardrailsOutput,
    ValidateCypherOutput
)

#################################################
### Initialize LLM based on the configuration ###
#################################################

def _load_config() -> configparser.ConfigParser:
    config_path = os.path.join("../config.ini")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    parser = configparser.ConfigParser()
    parser.read(config_path)
    
    return parser

config = _load_config()

params = config["openai"]
        
llm_model = ChatOpenAI(
    temperature=float(params.get("temperature", 0)),
    model=params.get("model", ""),
    api_key=params.get("apikey", ""),
    max_tokens=int(params.get("max_tokens", 1000)),
    timeout=int(params.get("timeout", 60)),
)

#########################
### Chain definitions ###
#########################

def get_guardrails_chain():
    prompt = ChatPromptTemplate.from_messages([
        SystemMessagePromptTemplate.from_template(GUARD_RAIL_PROMPT["system"]),
        HumanMessagePromptTemplate.from_template("{question}"),
    ])
    return prompt | llm_model.with_structured_output(GuardrailsOutput)


def get_text2cypher_chain():
    prompt = ChatPromptTemplate.from_messages([
        SystemMessagePromptTemplate.from_template(TEXT_2_CYPHER_PROMPT["system"]),
        HumanMessagePromptTemplate.from_template("{question}")
    ])
    return prompt | llm_model | StrOutputParser()


def get_validate_cypher_chain():
    prompt = ChatPromptTemplate.from_messages([
        SystemMessagePromptTemplate.from_template(QUERY_VALIDATION_PROMPT["system"]),
        HumanMessagePromptTemplate.from_template(QUERY_VALIDATION_PROMPT["user"])
    ])
    return prompt | llm_model.with_structured_output(ValidateCypherOutput)


def get_correct_cypher_chain():
    prompt = ChatPromptTemplate.from_messages([
        SystemMessagePromptTemplate.from_template(QUERY_CORRECTION_PROMPT["system"]),
        HumanMessagePromptTemplate.from_template(QUERY_CORRECTION_PROMPT["user"])
    ])
    return prompt | llm_model | StrOutputParser()


def get_final_answer_chain():
    prompt = ChatPromptTemplate.from_messages([
        SystemMessagePromptTemplate.from_template(ANSWER_PROMPT["system"]),
        HumanMessagePromptTemplate.from_template(ANSWER_PROMPT["user"])
    ])
    return prompt | llm_model | StrOutputParser()
