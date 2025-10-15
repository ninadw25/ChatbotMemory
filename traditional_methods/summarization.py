import os
from config import get_llm
from collections import deque

from langsmith import traceable

from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import StrOutputParser

os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_API_KEY"] = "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" # Replace if needed
os.environ["LANGSMITH_PROJECT"] = "Memory_Manager_Summarizer"
os.environ["LANGSMITH_ENDPOINT"] = "https://api.smith.langchain.com"

llm = get_llm()

@traceable
def summarization_chat():
    """
    Implements a memory system using a running summary and a sliding window.
    1. Long-Term Memory: A concise summary of the conversation so far.
    2. Short-Term Memory: A deque holding the last few exchanges verbatim.
    """
    print("🤖 Chatbot with Summarization Memory")
    print("Type 'quit' to exit\n")

    current_summary = "The conversation has just begun."
    
    # A deque with maxlen=4 will hold the last 2 user/AI turns.
    sliding_window_memory = deque(maxlen=4)

    # --- 2. Define the Prompt Templates ---
    # This is for the main AI that chats with the user.
    conversational_template = """You are a helpful assistant. You receive a summary of the conversation so far and the most recent messages. Use both to answer the user's question.

--- CONVERSATION SUMMARY ---
{summary}

--- RECENT MESSAGES ---
{recent_history}

Human: {user_input}
AI:"""
    conversational_prompt = ChatPromptTemplate.from_template(conversational_template)

    # This is for the specialized "summarizer" AI.
    summarizer_template = """You are a summarization bot. Your job is to take an existing summary and a new conversational exchange, and create an updated, concise summary.
- The summary should be in the third person (e.g., "The user expressed interest in...").
- It should capture the key facts and the direction of the conversation.
- Output ONLY the new summary.

--- EXISTING SUMMARY ---
{summary}

--- NEW EXCHANGE ---
{new_exchange}

--- UPDATED SUMMARY ---
"""
    summarizer_prompt = ChatPromptTemplate.from_template(summarizer_template)

    # --- 3. Create the Chains ---
    conversational_chain = conversational_prompt | llm | StrOutputParser()
    summarizer_chain = summarizer_prompt | llm | StrOutputParser()

    while True:
        # --- A. Check if the sliding window is full and a summary update is needed ---
        # This happens at the START of the loop, before the new user input is added.
        if len(sliding_window_memory) == sliding_window_memory.maxlen:
            print("\n📝 Sliding window is full. Updating summary...")
            
            # Grab the oldest exchange that is about to be "forgotten"
            oldest_exchange = f"{sliding_window_memory[0]}\n{sliding_window_memory[1]}"
            
            # Invoke the summarizer chain
            new_summary = summarizer_chain.invoke({
                "summary": current_summary,
                "new_exchange": oldest_exchange
            })
            
            current_summary = new_summary
            print("✅ Summary updated.\n")

        # --- B. Get user input and invoke the conversational chain ---
        user_input = input("You: ")
        if user_input.lower() == 'quit':
            print("👋 Goodbye!")
            break

        print("\n🤖 AI is thinking...")
        
        # Format the recent history from the deque
        formatted_recent_history = "\n".join(sliding_window_memory)

        ai_message = conversational_chain.invoke({
            "summary": current_summary,
            "recent_history": formatted_recent_history,
            "user_input": user_input
        })
        print(f"🤖 AI: {ai_message}\n")

        # --- C. Update the sliding window memory with the latest turn ---
        sliding_window_memory.append(f"Human: {user_input}")
        sliding_window_memory.append(f"AI: {ai_message}")

if __name__ == "__main__":
    summarization_chat()