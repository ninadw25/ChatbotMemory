"""
ConversationBufferMemory Example
================================
This memory type stores the entire conversation history in a buffer.
It keeps all messages in memory without any truncation or summarization.

Use case: Short conversations where you want to maintain full context
Pros: Complete conversation history, simple implementation
Cons: Memory usage grows linearly with conversation length
"""

from langchain_google_genai import ChatGoogleGenerativeAI
import os 
from langchain.chains import ConversationChain
from langchain.memory import ConversationBufferMemory
from dotenv import load_dotenv
from config import get_llm, get_langfuse_handler

# Load environment variables
load_dotenv()

llm = get_llm()
langfuse_handler = get_langfuse_handler()

# Create ConversationBufferMemory
buffer_memory = ConversationBufferMemory(
    return_messages=True,  # Return as message objects instead of strings
    memory_key="history"  # Key to store memory in prompt
)

# Create conversation chain with buffer memory
conversation_buffer = ConversationChain(
    llm=llm,
    memory=buffer_memory,
    verbose=True,
    callbacks=[langfuse_handler] if langfuse_handler else []
)

def demo_buffer_memory():
    """Demonstrate ConversationBufferMemory functionality"""
    print("=== ConversationBufferMemory Demo ===\n")
    
    # Simulate a conversation
    responses = []
    
    print("1. First interaction:")
    response1 = conversation_buffer.predict(input="Hi, my name is Alice and I'm a data scientist.")
    responses.append(response1)
    print(f"AI: {response1}\n")
    
    print("2. Second interaction (should remember the name):")
    response2 = conversation_buffer.predict(input="What's my name and profession?")
    responses.append(response2)
    print(f"AI: {response2}\n")
    
    print("3. Third interaction (building context):")
    response3 = conversation_buffer.predict(input="I'm working on a machine learning project about customer segmentation.")
    responses.append(response3)
    print(f"AI: {response3}\n")
    
    print("4. Fourth interaction (should remember all previous context):")
    response4 = conversation_buffer.predict(input="Can you suggest some algorithms for my project?")
    responses.append(response4)
    print(f"AI: {response4}\n")
    
    # Show the memory contents
    print("=== Memory Contents ===")
    print("Buffer memory contents:")
    print(buffer_memory.buffer)
    print(f"\nMemory variables: {buffer_memory.memory_variables}")
    
    # Show how memory grows
    print(f"\nTotal messages in memory: {len(buffer_memory.chat_memory.messages)}")
    for i, message in enumerate(buffer_memory.chat_memory.messages):
        print(f"Message {i+1}: {type(message).__name__} - {message.content[:100]}...")

if __name__ == "__main__":
    demo_buffer_memory()
