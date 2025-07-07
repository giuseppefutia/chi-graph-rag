from typing import Literal
from IPython.display import Image, display
from langgraph.graph import END, START, StateGraph

from rag.tools import (
    guardrails,
    generate_cypher,
    validate_cypher,
    correct_cypher,
    execute_cypher,
    generate_final_answer
)

from rag.state import InputState, OverallState, OutputState


class LangGraphPipeline:
    def __init__(self):
        self.graph = self._build_graph()

    def _guardrails_condition(
        self, state: OverallState
    ) -> Literal["generate_cypher", "generate_final_answer"]:
        if state.get("next_action") == "end":
            return "generate_final_answer"
        elif state.get("next_action") == "ok":
            return "generate_cypher"

    def _validate_cypher_condition(
        self, state: OverallState
    ) -> Literal["generate_final_answer", "correct_cypher", "execute_cypher"]:
        if state.get("next_action") == "end":
            return "generate_final_answer"
        elif state.get("next_action") == "correct_cypher":
            return "correct_cypher"
        elif state.get("next_action") == "execute_cypher":
            return "execute_cypher"

    def _build_graph(self):
        graph = StateGraph(OverallState, input=InputState, output=OutputState)
        graph.add_node(guardrails)
        graph.add_node(generate_cypher)
        graph.add_node(validate_cypher)
        graph.add_node(correct_cypher)
        graph.add_node(execute_cypher)
        graph.add_node(generate_final_answer)

        graph.add_edge(START, "guardrails")
        graph.add_conditional_edges("guardrails", self._guardrails_condition)
        graph.add_edge("generate_cypher", "validate_cypher")
        graph.add_conditional_edges("validate_cypher", self._validate_cypher_condition)
        graph.add_edge("execute_cypher", "generate_final_answer")
        graph.add_edge("correct_cypher", "validate_cypher")
        graph.add_edge("generate_final_answer", END)

        return graph.compile()

    def visualize(self):
        display(Image(self.graph.get_graph().draw_mermaid_png()))

    def run(self, question: str):
        return self.graph.invoke({"question": question})
