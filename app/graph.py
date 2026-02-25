from langgraph.graph import StateGraph, END
from .models import ClaimState
from .agents import (
    segregator_node,
    id_agent_node,
    discharge_agent_node,
    bill_agent_node,
    aggregator_node
)

def create_graph():
    builder = StateGraph(ClaimState)

    # Add nodes
    builder.add_node("segregator", segregator_node)
    builder.add_node("id_agent", id_agent_node)
    builder.add_node("discharge_agent", discharge_agent_node)
    builder.add_node("bill_agent", bill_agent_node)
    builder.add_node("aggregator", aggregator_node)

    # Set entry point
    builder.set_entry_point("segregator")

    # Define edges
    # After segregator, run extraction agents in parallel (or sequential as per blueprint)
    # The blueprint says: builder.add_edge("segregator", "id_agent"), etc.
    builder.add_edge("segregator", "id_agent")
    builder.add_edge("segregator", "discharge_agent")
    builder.add_edge("segregator", "bill_agent")

    # All extraction agents go to aggregator
    builder.add_edge("id_agent", "aggregator")
    builder.add_edge("discharge_agent", "aggregator")
    builder.add_edge("bill_agent", "aggregator")

    # Aggregator to END
    builder.add_edge("aggregator", END)

    return builder.compile()

graph = create_graph()
