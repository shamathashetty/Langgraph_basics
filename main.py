from dotenv import load_dotenv
from typing import Annotated, Literal
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

load_dotenv()
llm = init_chat_model(
    "llama3-8b-8192",  # or "llama3-70b-4096", "mixtral-8x7b-32768", "gemma-7b-it"
    model_provider="groq"
)


class MessageClassifier(BaseModel):
    message_type: Literal["emotional", "logical"] = Field(
        ...,
        description= "classify if the message requires an emotional or logical response"
    )


class State(TypedDict):
    messages : Annotated[list, add_messages]
    message_types : str | None
    next: str | None



def classify_message(state: State):
    last_message = state["messages"][-1]
    classifier_llm = llm.with_structured_output(MessageClassifier)
    result = classifier_llm.invoke([
        {
            "role": "system",
            "content": """Classify the user message as either:
            - 'emotional': if it asks for emotional support, therapy, deals with feelings, or personal problems
            - 'logical': if it asks for facts, information, logical analysis, or practical solutions
            """
        },
        {"role": "user", "content": last_message.content}
    ])
    return {"message_type": result.message_type}


def router(state:State):
    mesasage_type = state.get("message_type","logical")
    if mesasage_type == "emotional":
        return {"next":"therapist"}
    else:
        return {"next":"logical"}
    
def therapist_agent(state: State):
    last_message = state["messages"][-1]

    messages = [
        {"role": "system",
         "content": """You are a compassionate therapist. Focus on the emotional aspects of the user's message.
                        Show empathy, validate their feelings, and help them process their emotions.
                        Ask thoughtful questions to help them explore their feelings more deeply.
                        Avoid giving logical solutions unless explicitly asked."""
         },
        {
            "role": "user",
            "content": last_message.content
        }
    ]
    reply = llm.invoke(messages)
    return {"messages": [reply]}


def logical_agent(state: State):
    last_message = state["messages"][-1]

    messages = [
        {"role": "system",
         "content": """You are a purely logical assistant. Focus only on facts and information.
            Provide clear, concise answers based on logic and evidence.
            Do not address emotions or provide emotional support.
            Be direct and straightforward in your responses."""
         },
        {
            "role": "user",
            "content": last_message.content
        }
    ]
    reply = llm.invoke(messages)
    return {"messages": [reply]}


graph_builder = StateGraph(State)

graph_builder.add_node("classify_message", classify_message)
graph_builder.add_node("router", router)
graph_builder.add_node("therapist_agent", therapist_agent)
graph_builder.add_node("logical_agent", logical_agent)
graph_builder.add_edge(START, "classify_message")
graph_builder.add_edge("classify_message", "router")

graph_builder.add_conditional_edges(
    "router",
    lambda state: state.get("next"),
    {
        "therapist": "therapist_agent",
        "logical": "logical_agent"
    }
)

graph_builder.add_edge("therapist_agent", END)
graph_builder.add_edge("logical_agent", END)


graph = graph_builder.compile()


def run_chatbot():
    state = {
        "messages": [],
        "message_types": None,
        "next": None
    }

    while True:
        user_input = input("message: ")
        if user_input.lower() in ["exit", "quit"]:
            print("Exiting chatbot. Goodbye!")
            break

        state["messages"] = state.get("messages", []) + [{"role": "user", "content": user_input}]

        state = graph.invoke(state)

        if state.get("messages") and len(state["messages"]) > 0:
            last_message = state["messages"][-1]
            print(f"Chatbot: {last_message.content}")
        else:
            print("Chatbot: No response generated.")

if __name__ == "__main__":
    run_chatbot()