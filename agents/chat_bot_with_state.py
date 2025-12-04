"""LangGraph chat bot with State to store converstations"""

import os
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.messages import AIMessage, HumanMessage
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")


class State(TypedDict):
    """
    Docstring for State

    :var messages: Holds list of messages
    """

    messages: Annotated[list, add_messages]


model = os.getenv("GROQ_MODEL")
print(f"Using model: {model}")

llm = ChatGroq(model=model)


def bot(state: State):
    """Calls grok llm model with context from state"""
    return {"messages": [llm.invoke(state["messages"])]}


graph = StateGraph(state_schema=State)
## node
graph.add_node("bot", bot)
# edges
graph.add_edge(START, "bot")
graph.add_edge("bot", END)

agent = graph.compile()

conversation_state: State = {"messages": []}


while True:
    user_input = input("User: ")
    if user_input.lower() == "exit":
        break

    conversation_state["messages"] += [HumanMessage(content=user_input)]

    for event in agent.stream(conversation_state, stream_mode="updates"):
        for node_name, node_update in event.items():
            if "messages" in node_update:
                messages = node_update["messages"]

                for msg in messages:
                    if isinstance(msg, AIMessage) and msg.content:
                        print(f"BOT: {msg.content}", flush=True)
