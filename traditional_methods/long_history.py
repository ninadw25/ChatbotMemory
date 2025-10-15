import os
import json
from config import get_llm
from collections import deque
from langsmith import traceable

from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
# from langchain_community.embeddings import HuggingFaceEmbeddings 
from langchain_community.vectorstores import Chroma # The vector database
from langchain_huggingface import HuggingFaceEmbeddings
from pydantic import BaseModel, Field
from typing import Dict, Any, Deque, List

# --- LangSmith and LLM Setup ---
os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_API_KEY"] = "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" # Replace if needed
os.environ["LANGSMITH_PROJECT"] = "Memory_Manager_Advanced"
os.environ["LANGSMITH_ENDPOINT"] = "https://api.smith.langchain.com"

llm = get_llm()
# This model (all-MiniLM-L6-v2) 
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

class StructuredMemory(BaseModel):
    """A model to hold all extracted key-value facts from the conversation."""
    facts: Dict[str, Any] = Field(
        description="An updated dictionary of all facts known about the user and conversation. Preserve existing facts unless they are explicitly changed by the user."
    )
parser = JsonOutputParser(pydantic_object=StructuredMemory)

def format_docs(docs: List[Any]) -> str:
    """A simple utility to format the retrieved documents into a string."""
    return "\n\n".join(doc.page_content for doc in docs)

@traceable
def advanced_chat_hybrid():
    """
    Implements the most advanced memory system combining three techniques:
    1. Structured Memory (JSON facts via LLM extraction)
    2. Long-Term Semantic Memory (ChromaDB Vector Store)
    3. Short-Term Working Memory (Sliding Window / deque)
    """
    print("🤖 Advanced Hybrid Chatbot")
    print("Type 'quit' to exit\n")

    structured_memory: Dict[str, Any] = {}
    
    sliding_window_memory: Deque[str] = deque(maxlen=4) 
    
    vectorstore = Chroma(
        collection_name="long_term_memory", 
        embedding_function=embeddings
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 2}) # Retrieve top 3 relevant chunks


    conversational_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a helpful and context-aware assistant.
Your response is informed by three types of memory:

--- 1. KEY FACTS (Structured Memory) ---
This is a JSON object of core facts about the user and the conversation.
{facts}

--- 2. RELEVANT PAST EXCHANGES (Long-Term Semantic Memory) ---
These are past parts of the conversation that are most similar to the current user input.
{retrieved_docs}

--- 3. RECENT CONVERSATION (Short-Term Working Memory) ---
This is the immediate back-and-forth of our current discussion.
{recent_history}

Please synthesize all this information to provide the best possible response.
"""),
        ("human", "{user_input}")
    ])

    updater_prompt_template = PromptTemplate(
        template="""You are a data extraction bot Your job is to analyze a conversation and update a JSON object with extracted facts.
- Update existing keys if the user provides new information.
- Add new keys for new facts.
- Do not lose existing information unless the user explicitly changes it.
- Your output MUST conform to the schema provided below.
{format_instructions}
--- CURRENT JSON ---
{current_json}
--- LATEST EXCHANGE ---
Human: {latest_user_input}
AI: {latest_ai_response}
""",
        input_variables=["current_json", "latest_user_input", "latest_ai_response"],
        partial_variables={"format_instructions": parser.get_format_instructions()},
    )
    
    conversational_chain = conversational_prompt | llm
    updater_chain = updater_prompt_template | llm | parser

    while True:
        user_input = input("You: ")
        if user_input.lower() == 'quit':
            print("👋 Goodbye!")
            break

        print("\n🤖 AI is thinking...")
        
        # Retrieve Information from Memories 
        print("🔍 Searching long-term memory...")
        retrieved_docs_result = retriever.invoke(user_input)
        formatted_retrieved_docs = format_docs(retrieved_docs_result)

        formatted_recent_history = "\n".join(sliding_window_memory)

        # Invoke the Conversational Chain with All Context 
        response = conversational_chain.invoke({
            "facts": json.dumps(structured_memory, indent=2),
            "retrieved_docs": formatted_retrieved_docs,
            "recent_history": formatted_recent_history,
            "user_input": user_input
        })
        ai_message = response.content
        print(f"🤖 AI: {ai_message}\n")

        # Update All Memories After the Turn 
        print("📝 Updating all memory systems...")

        # Update Long-Term Semantic Memory
        vectorstore.add_texts([
            f"Human: {user_input}\nAI: {ai_message}"
        ])

        # Update Short-Term Working Memory
        sliding_window_memory.append(f"Human: {user_input}")
        sliding_window_memory.append(f"AI: {ai_message}")

        # Update Structured Memory
        try:
            updater_response = updater_chain.invoke({
                "current_json": json.dumps(structured_memory),
                "latest_user_input": user_input,
                "latest_ai_response": ai_message
            })
            structured_memory = updater_response['facts']
            print("✅ All memories updated successfully.\n")
        except Exception as e:
            print(f"⚠️ Warning: Could not update structured memory. Error: {e}\n")


if __name__ == "__main__":
    advanced_chat_hybrid()

