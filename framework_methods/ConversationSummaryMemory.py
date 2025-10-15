"""
ConversationSummaryMemory Example
=================================
This memory type maintains a running summary of the conversation instead of storing all messages.
It uses an LLM to create and update summaries as the conversation progresses.

Use case: Long conversations where you want to maintain context but control memory usage
Pros: Constant memory usage, captures key information
Cons: May lose some details, requires additional LLM calls for summarization
"""

from langchain.chains import ConversationChain
from langchain.memory import ConversationSummaryMemory
from dotenv import load_dotenv
from config import get_llm, get_langfuse_handler

# Load environment variables
load_dotenv()
from langfuse import Langfuse

langfuse = Langfuse(
  secret_key="sk-lf-93bd6b2a-537c-44f4-8924-5f261444da35",
  public_key="pk-lf-473489f6-6553-40e4-ad57-bd8ef3db5cd1",
  host="https://cloud.langfuse.com"
)

# Initialize Gemini LLM
llm = get_llm()
langfuse_handler = get_langfuse_handler()

# Create ConversationSummaryMemory
summary_memory = ConversationSummaryMemory(
    llm=llm,  # LLM used for summarization
    return_messages=True,
    memory_key="history"
)

# Create conversation chain with summary memory
conversation_summary = ConversationChain(
    llm=llm,
    memory=summary_memory,
    verbose=True,
    callbacks=[langfuse_handler] if langfuse_handler else []
)

@opik.track
def demo_summary_memory():
    """Demonstrate ConversationSummaryMemory functionality"""
    print("=== ConversationSummaryMemory Demo ===\n")
    
    # Simulate a longer conversation to see summarization in action
    conversations = [
        "Hi, I'm Bob, a software engineer from San Francisco.",
        "I'm currently working on a web application using React and Node.js.",
        "The app is for managing personal finances and tracking expenses.",
        "I'm having trouble with the authentication system - users can't log in properly.",
        "The error seems to be related to JWT token validation on the backend.",
        "Can you help me debug this authentication issue?",
        "Also, I need to implement a feature for categorizing expenses automatically.",
        "What machine learning approaches would work best for expense categorization?"
    ]
    
    responses = []
    for i, user_input in enumerate(conversations, 1):
        print(f"{i}. User: {user_input}")
        response = conversation_summary.predict(input=user_input)
        responses.append(response)
        print(f"   AI: {response}\n")
        
        # Show summary after a few interactions
        if i == 4:
            print("=== Summary after 4 interactions ===")
            print(f"Current summary: {summary_memory.buffer}")
            print("=" * 50 + "\n")
    
    # Final memory state
    print("=== Final Memory State ===")
    print("Summary memory contents:")
    print(summary_memory.buffer)
    print(f"\nMemory variables: {summary_memory.memory_variables}")
    
    # Show the difference - summary memory doesn't store individual messages
    print(f"\nTotal messages in chat memory: {len(summary_memory.chat_memory.messages)}")
    print("Note: Summary memory maintains a summary instead of individual messages")

@opik.track(name="MemoryManager")
def demo_summary_with_initial_summary():
    """Demonstrate ConversationSummaryMemory with an initial summary"""
    print("\n=== ConversationSummaryMemory with Initial Summary ===\n")
    
    # Create memory with an initial summary
    initial_summary = "The user is a data scientist named Carol working on a customer churn prediction project for an e-commerce company."
    
    summary_memory_with_init = ConversationSummaryMemory(
        llm=llm,
        buffer=initial_summary,  # Start with existing context
        return_messages=True,
        memory_key="history"
    )
    
    conversation_with_init = ConversationChain(
        llm=llm,
        memory=summary_memory_with_init,
        verbose=True,
        callbacks=[langfuse_handler] if langfuse_handler else []
    )
    
    print("Initial summary loaded:")
    print(initial_summary)
    print("\nContinuing conversation...\n")
    
    # Continue the conversation
    response = conversation_with_init.predict(
        input="I've finished the feature engineering phase. What should I focus on next?"
    )
    print(f"AI: {response}\n")
    
    print("Updated summary:")
    print(summary_memory_with_init.buffer)

if __name__ == "__main__":
    demo_summary_memory()
    demo_summary_with_initial_summary()