"""
ConversationBufferWindowMemory Example
======================================
This memory type maintains a sliding window of the most recent K interactions.
It keeps only the last N exchanges in memory, discarding older messages.

Use case: Long conversations where recent context is more important than full history
Pros: Controlled memory usage, maintains recent context, no additional LLM calls
Cons: Loses older context, may miss important earlier information
"""

from langchain.chains import ConversationChain
from langchain.memory import ConversationBufferWindowMemory
from dotenv import load_dotenv
from config import get_llm, get_langfuse_handler

# Load environment variables
load_dotenv()

llm = get_llm()
langfuse_handler = get_langfuse_handler()

# Create ConversationBufferWindowMemory with window size of 4 (2 user-AI pairs)
window_memory = ConversationBufferWindowMemory(
    k=4,  # Keep last 4 messages (2 exchanges)
    return_messages=True,
    memory_key="chat_history"
)

# Create conversation chain with window memory
conversation_window = ConversationChain(
    llm=llm,
    memory=window_memory,
    verbose=True,
    callbacks=[langfuse_handler] if langfuse_handler else []
)

def demo_window_memory():
    """Demonstrate ConversationBufferWindowMemory functionality"""
    print("=== ConversationBufferWindowMemory Demo (k=4) ===\n")
    
    # Simulate a conversation longer than the window size
    conversations = [
        "Hi, I'm David, a product manager at a tech startup.",
        "We're developing a mobile app for food delivery.",
        "Our main competitors are DoorDash and Uber Eats.",
        "I need help with user acquisition strategies.",
        "What are the most effective marketing channels for food delivery apps?",
        "We have a budget of $50,000 for marketing this quarter.",
        "Should we focus on social media advertising or influencer partnerships?",
        "What metrics should we track to measure campaign success?"
    ]
    
    responses = []
    for i, user_input in enumerate(conversations, 1):
        print(f"{i}. User: {user_input}")
        response = conversation_window.predict(input=user_input)
        responses.append(response)
        print(f"   AI: {response}\n")
        
        # Show memory contents after each interaction
        print(f"Messages in window: {len(window_memory.chat_memory.messages)}")
        print("Current window contents:")
        for j, message in enumerate(window_memory.chat_memory.messages):
            print(f"  {j+1}. {type(message).__name__}: {message.content[:80]}...")
        print("-" * 60 + "\n")
    
    # Final memory state
    print("=== Final Memory State ===")
    print(f"Window size (k): {window_memory.k}")
    print(f"Messages in memory: {len(window_memory.chat_memory.messages)}")
    print("Window contents:")
    for i, message in enumerate(window_memory.chat_memory.messages):
        print(f"{i+1}. {type(message).__name__}: {message.content}")

def demo_different_window_sizes():
    """Demonstrate different window sizes"""
    print("\n=== Comparing Different Window Sizes ===\n")
    
    window_sizes = [2, 6, 10]
    test_conversations = [
        "I'm working on a Python project.",
        "It's a web scraping application.",
        "I'm using BeautifulSoup and requests.",
        "The target website has anti-bot measures.",
        "What strategies can I use to avoid detection?"
    ]
    
    for k in window_sizes:
        print(f"--- Window Size k={k} ---")
        
        # Create memory with specific window size
        test_memory = ConversationBufferWindowMemory(
            k=k,
            return_messages=True,
            memory_key="chat_history"
        )
        
        test_conversation = ConversationChain(
            llm=llm,
            memory=test_memory,
            verbose=False,
            callbacks=[langfuse_handler] if langfuse_handler else []
        )
        
        # Simulate conversation
        for conversation in test_conversations:
            test_conversation.predict(input=conversation)
        
        print(f"Messages retained: {len(test_memory.chat_memory.messages)}")
        print(f"Memory usage: {k} message limit")
        
        # Show what's remembered
        if test_memory.chat_memory.messages:
            last_user_msg = None
            for msg in reversed(test_memory.chat_memory.messages):
                if hasattr(msg, 'content') and 'working on a Python' not in msg.content:
                    continue
                else:
                    last_user_msg = msg.content
                    break
            
            if last_user_msg and 'Python' in last_user_msg:
                print("✓ Remembers: Initial Python project mention")
            else:
                print("✗ Forgot: Initial Python project mention")
        
        print()

def demo_sliding_window_behavior():
    """Demonstrate how the sliding window works"""
    print("\n=== Sliding Window Behavior Demo ===\n")
    
    # Create a small window for clear demonstration
    small_window_memory = ConversationBufferWindowMemory(
        k=3,  # Very small window
        return_messages=True,
        memory_key="history"
    )
    
    small_conversation = ConversationChain(
        llm=llm,
        memory=small_window_memory,
        verbose=False,
        callbacks=[langfuse_handler] if langfuse_handler else []
    )
    
    print("Window size: 3 messages")
    print("Watching how older messages get discarded...\n")
    
    test_inputs = [
        "Remember: My favorite color is blue",
        "Remember: I live in New York",
        "Remember: I work as a teacher",
        "What do you remember about me?"
    ]
    
    for i, user_input in enumerate(test_inputs, 1):
        print(f"Step {i}: {user_input}")
        response = small_conversation.predict(input=user_input)
        
        print(f"Memory contains {len(small_window_memory.chat_memory.messages)} messages:")
        for j, msg in enumerate(small_window_memory.chat_memory.messages):
            msg_type = "User" if hasattr(msg, 'content') and any(word in msg.content.lower() for word in ['remember', 'what']) else "AI"
            print(f"  {j+1}. {msg_type}: {msg.content[:50]}...")
        print(f"AI Response: {response}\n")

if __name__ == "__main__":
    demo_window_memory()
    demo_different_window_sizes()
    demo_sliding_window_behavior()