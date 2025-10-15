import os
from config import get_llm
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langsmith import traceable

from pydantic import BaseModel, Field
import json
from typing import Dict, Any

class StructuredMemory(BaseModel):
    """A model to hold all extracted key-value facts from the conversation."""
    facts: Dict[str, Any] = Field(
        description="An updated dictionary of all facts known about the user and conversation. Preserve existing facts unless they are explicitly changed by the user."
    )

# Instantiate the parser with our new, flexible schema.
parser = JsonOutputParser(pydantic_object=StructuredMemory)

os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_API_KEY"] = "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" # Replace if needed
os.environ["LANGSMITH_PROJECT"] = "Memory_Manager_JSONwin"
os.environ["LANGSMITH_ENDPOINT"] = "https://api.smith.langchain.com"

llm = get_llm()

conversation_history = {}

BASE_SYSTEM_PROMPT = "You are a helpful assistant. Keep your responses very short, concise, and to the point. Answer in 1-2 sentences maximum."



@traceable
def json_chat_with_parser():
    """
    Chatbot using a robust JsonOutputParser to manage structured memory.
    """
    print("🤖 JSON Hybrid Chatbot with Robust Parser")
    print("Type 'quit' to exit\n")

    structured_memory = {}
    last_user_input = ""
    last_ai_message = ""

    # --- FIX 1: Define the conversational prompt as a full template ---
    # We create placeholders ({facts}, {last_user}, {last_ai}) for all dynamic content.
    # This template is now defined once, outside the loop, for efficiency.
    hybrid_system_template = """You are a helpful assistant.
--- KEY FACTS ---
Here are the key facts we know about the user and conversation so far:
{facts}

--- RECENT CONVERSATION FLOW ---
This was the last thing we talked about:
You: {last_user}
AI: {last_ai}

Now, respond to the user's new message in a short and concise manner."""

    conversational_prompt = ChatPromptTemplate.from_messages([
        ("system", hybrid_system_template),
        ("human", "{user_input}")
    ])
    conversational_chain = conversational_prompt | llm

    while True:
        # --- Get user input ---
        user_input = input("You: ")
        if user_input.lower() == 'quit':
            print("👋 Goodbye!")
            break

        print("\n🤖 AI is thinking...")
        # --- FIX 2: Invoke the chain with all required variables for the template ---
        response = conversational_chain.invoke({
            "facts": json.dumps(structured_memory, indent=2),
            "last_user": last_user_input,
            "last_ai": last_ai_message,
            "user_input": user_input
        })
        ai_message = response.content
        print(f"🤖 AI: {ai_message}\n")

        # --- Prepare and invoke the MEMORY UPDATER chain with parser ---
        print("📝 Updating memory with parser...")
        
        updater_prompt_template = """You are a data extraction bot. Your job is to analyze a conversation and update a JSON object with extracted facts.
- Update existing keys if the user provides new information.
- Add new keys for new facts.
- Do not lose existing information unless the user explicitly changes it.
- Your output MUST conform to the schema provided below.

--- CURRENT JSON ---
{current_json}

--- LATEST EXCHANGE ---
Human: {latest_user_input}
AI: {latest_ai_response}
"""
        updater_prompt = PromptTemplate(
            template=updater_prompt_template,
            input_variables=["current_json", "latest_user_input", "latest_ai_response"],
            partial_variables={"format_instructions": parser.get_format_instructions()},
        )

        updater_chain = updater_prompt | llm | parser

        updater_response = updater_chain.invoke({
            "current_json": json.dumps(structured_memory),
            "latest_user_input": user_input,
            "latest_ai_response": ai_message
        })

        # Directly use the parsed dictionary output
        structured_memory = updater_response['facts']
        print("✅ Memory updated successfully.\n")
            
        # Update the short-term memory for the next loop
        last_user_input = user_input
        last_ai_message = ai_message


if __name__ == "__main__":
    json_chat_with_parser()