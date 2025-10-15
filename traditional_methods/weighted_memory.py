import os
from config import get_llm
from langsmith import traceable

# LangChain Imports
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# --- LangSmith and LLM Setup ---
os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_API_KEY"] = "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" # Replace if needed
os.environ["LANGSMITH_PROJECT"] = "Memory_Manager_Weighted"
os.environ["LANGSMITH_ENDPOINT"] = "https://api.smith.langchain.com"

llm = get_llm()

# --- Modular, Traceable LLM Call Functions ---

# @traceable
def get_importance_score(exchange: str) -> int:
    """
    Uses an LLM to score the importance of a conversational exchange.
    Returns an integer score from 1 to 10.
    """
    print("📝 Scoring turn importance...")
    
    scorer_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a meticulous assistant. Your task is to rate the importance of the following conversational exchange for future context.
Consider if it contains key facts, user preferences, decisions, or foundational information.
- A score of 1 is for simple pleasantries (e.g., 'hello', 'thank you').
- A score of 10 is for critical, unforgettable information (e.g., a user's name, a final decision, a core goal).
Respond with ONLY a single integer from 1 to 10 and nothing else."""),
        ("human", "{exchange}")
    ])
    
    scorer_chain = scorer_prompt | llm | StrOutputParser()
    
    try:
        response = scorer_chain.invoke({"exchange": exchange})
        score = int(response.strip())
        print(f"✅ Importance score: {score}")
        return score
    except (ValueError, TypeError):
        # If the LLM fails to return a clean integer, default to a neutral score.
        print("⚠️ Warning: Could not parse score. Defaulting to 5.")
        return 5

# @traceable
def get_conversational_response(history: str, user_input: str) -> str:
    """
    Generates the main chat response based on history and new input.
    """
    print("🤖 AI is thinking...")
    
    conversational_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a helpful assistant. Use the provided conversation history to answer the user's current question.
        
--- CONVERSATION HISTORY ---
{history}
"""),
        ("human", "{user_input}")
    ])
    
    conversational_chain = conversational_prompt | llm | StrOutputParser()
    
    return conversational_chain.invoke({
        "history": history,
        "user_input": user_input
    })

# --- Main Chat Loop ---
@traceable
def weighted_memory_chat(max_memory_tokens: int = 1000):
    """
    A chatbot that uses a weighted memory system. It evicts the least important
    memories when the total token count exceeds a threshold.
    """
    print("🤖 Chatbot with Weighted Memory")
    print(f"🧠 Memory Threshold: {max_memory_tokens} tokens")
    print("Type 'quit' to exit\n")

    memory_store = []
    turn_counter = 0

    while True:
        user_input = input("You: ")
        if user_input.lower() == 'quit':
            print("👋 Goodbye!")
            break

        # 1. Prepare history for the conversational model
        # Sort by turn number to ensure correct chronological order
        memory_store.sort(key=lambda x: x['turn'])
        history_string = "\n".join([mem['text'] for mem in memory_store])

        # 2. Get the AI's response using the dedicated function
        ai_message = get_conversational_response(history_string, user_input)
        print(f"🤖 AI: {ai_message}\n")

        # 3. Create the text for the current exchange
        current_exchange = f"Human: {user_input}\nAI: {ai_message}"
        
        # 4. Score the importance of the current exchange
        importance_score = get_importance_score(current_exchange)

        # 5. Add the new exchange to memory
        memory_store.append({
            'turn': turn_counter,
            'text': current_exchange,
            'score': importance_score
        })

        # 6. Manage memory: Evict least important items if token limit is exceeded
        # Simple heuristic: 1 token ~= 4 characters
        current_tokens = sum(len(mem['text']) / 4 for mem in memory_store)
        
        while current_tokens > max_memory_tokens:
            # Find the item with the lowest score
            item_to_evict = min(memory_store, key=lambda x: x['score'])
            
            print(f"🧠 Memory limit exceeded ({int(current_tokens)}/{max_memory_tokens}). Evicting turn {item_to_evict['turn']} with score {item_to_evict['score']}...")
            
            memory_store.remove(item_to_evict)
            
            # Recalculate token count
            current_tokens = sum(len(mem['text']) / 4 for mem in memory_store)
            print(f"✅ New memory size: {int(current_tokens)} tokens.")

        turn_counter += 1

# --- FIX: Call the main chat loop function to start the application ---
if __name__ == "__main__":
    weighted_memory_chat()
