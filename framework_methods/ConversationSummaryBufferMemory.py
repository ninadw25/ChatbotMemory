"""
ConversationSummaryBufferMemory Example
=======================================
This memory type combines the best of both worlds: it maintains recent messages in full
while summarizing older messages. It keeps the last K messages and summarizes everything older.

Use case: Long conversations where recent context is crucial but older context shouldn't be lost
Pros: Balances detail and efficiency, maintains recent context, preserves older information
Cons: More complex, requires LLM calls for summarization, moderate memory usage
"""

from langchain.chains import ConversationChain
from langchain.memory import ConversationSummaryBufferMemory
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

# Create ConversationSummaryBufferMemory
summary_buffer_memory = ConversationSummaryBufferMemory(
    llm=llm,  # LLM for summarization
    max_token_limit=150,  # When to start summarizing (token count)
    return_messages=True,
    memory_key="chat_history"
)

# Create conversation chain
conversation_summary_buffer = ConversationChain(
    llm=llm,
    memory=summary_buffer_memory,
    verbose=True,
    callbacks=[langfuse_handler] if langfuse_handler else []
)

def demo_summary_buffer_memory():
    """Demonstrate ConversationSummaryBufferMemory functionality"""
    print("=== ConversationSummaryBufferMemory Demo ===\n")
    print(f"Token limit for summarization: {summary_buffer_memory.max_token_limit}")
    print("Recent messages kept in full, older messages summarized\n")
    
    # Simulate a detailed conversation
    conversations = [
        "Hi, I'm Emma, a UX designer working on an e-commerce website redesign.",
        "The current website has a 60% cart abandonment rate, which is quite high.",
        "We've identified several pain points: complex checkout process, lack of trust signals, and poor mobile experience.",
        "I'm particularly concerned about the checkout flow - it has 7 steps currently.",
        "Users also complain about not seeing security badges and return policies clearly.",
        "The mobile version loads slowly and has small buttons that are hard to tap.",
        "We're planning to A/B test a simplified 3-step checkout process.",
        "Can you suggest some best practices for reducing cart abandonment?",
        "Also, what are the most effective trust signals to display during checkout?",
        "How should we prioritize mobile optimization in our redesign?",
        "What metrics should we track beyond cart abandonment rate?",
        "Should we implement guest checkout or push for account creation?"
    ]
    
    responses = []
    for i, user_input in enumerate(conversations, 1):
        print(f"{i}. User: {user_input}")
        response = conversation_summary_buffer.predict(input=user_input)
        responses.append(response)
        print(f"   AI: {response}\n")
        
        # Show memory state evolution
        print(f"=== Memory State After Interaction {i} ===")
        print(f"Buffer (summary): {summary_buffer_memory.buffer}")
        print(f"Recent messages count: {len(summary_buffer_memory.chat_memory.messages)}")
        print(f"Token count: {summary_buffer_memory.llm.get_num_tokens(str(summary_buffer_memory.chat_memory.messages))}")
        print("-" * 80 + "\n")

def demo_token_limit_behavior():
    """Demonstrate how token limit triggers summarization"""
    print("\n=== Token Limit and Summarization Trigger Demo ===\n")
    
    # Create memory with very low token limit to trigger summarization quickly
    low_limit_memory = ConversationSummaryBufferMemory(
        llm=llm,
        max_token_limit=50,  # Very low limit for demonstration
        return_messages=True,
        memory_key="chat_history"
    )
    
    low_limit_conversation = ConversationChain(
        llm=llm,
        memory=low_limit_memory,
        verbose=False,
        callbacks=[langfuse_handler] if langfuse_handler else []
    )
    
    print(f"Using very low token limit: {low_limit_memory.max_token_limit}")
    print("Watching summarization trigger...\n")
    
    test_conversations = [
        "I'm a software architect designing a microservices system for a fintech company.",
        "The system needs to handle payment processing, user authentication, and transaction history.",
        "We're considering using Docker containers with Kubernetes for orchestration.",
        "Security is paramount - we need end-to-end encryption and fraud detection.",
        "What architectural patterns would you recommend for this system?"
    ]
    
    for i, conversation in enumerate(test_conversations, 1):
        print(f"Input {i}: {conversation}")
        response = low_limit_conversation.predict(input=conversation)
        
        print(f"Response: {response[:100]}...")
        print(f"Buffer: {low_limit_memory.buffer}")
        print(f"Recent messages: {len(low_limit_memory.chat_memory.messages)}")
        
        # Check if summarization occurred
        if low_limit_memory.buffer and len(low_limit_memory.buffer.strip()) > 0:
            print("✓ Summarization triggered!")
        else:
            print("○ No summarization yet")
        print("-" * 60 + "\n")

def demo_summary_buffer_vs_other_memories():
    """Compare ConversationSummaryBufferMemory with other memory types"""
    print("\n=== Comparison: SummaryBuffer vs Buffer vs Window ===\n")
    
    from langchain.memory import ConversationBufferMemory, ConversationBufferWindowMemory
    
    # Create different memory types
    buffer_mem = ConversationBufferMemory(return_messages=True)
    window_mem = ConversationBufferWindowMemory(k=4, return_messages=True)
    summary_buffer_mem = ConversationSummaryBufferMemory(
        llm=llm, 
        max_token_limit=100, 
        return_messages=True
    )
    
    memories = {
        "Buffer": buffer_mem,
        "Window": window_mem, 
        "SummaryBuffer": summary_buffer_mem
    }
    
    # Create conversations for each
    conversations = {}
    for name, memory in memories.items():
        conversations[name] = ConversationChain(
            llm=llm,
            memory=memory,
            verbose=False,
            callbacks=[langfuse_handler] if langfuse_handler else []
        )
    
    # Test conversation
    test_inputs = [
        "I'm planning a vacation to Japan next month.",
        "I'm interested in visiting Tokyo, Kyoto, and Osaka.",
        "I love trying local food and visiting historical sites.",
        "My budget is around $3000 for the entire trip.",
        "What are the must-visit places in each city?",
        "Can you recommend some authentic restaurants?",
        "What's the best way to travel between these cities?"
    ]
    
    print("Running same conversation through different memory types...\n")
    
    # Run conversations
    for input_text in test_inputs:
        for name, conversation in conversations.items():
            conversation.predict(input=input_text)
    
    # Compare final states
    print("=== Final Memory Comparison ===")
    for name, memory in memories.items():
        print(f"\n{name} Memory:")
        if hasattr(memory, 'buffer') and memory.buffer:
            print(f"  Summary: {memory.buffer[:100]}...")
        print(f"  Messages stored: {len(memory.chat_memory.messages)}")
        
        if name == "Buffer":
            print("  Behavior: Stores all messages")
        elif name == "Window":
            print(f"  Behavior: Stores last {memory.k} messages")
        elif name == "SummaryBuffer":
            print(f"  Behavior: Recent messages + summary (limit: {memory.max_token_limit} tokens)")

def demo_advanced_summary_buffer():
    """Demonstrate advanced ConversationSummaryBufferMemory features"""
    print("\n=== Advanced SummaryBuffer Features ===\n")
    
    # Create memory with custom configuration
    advanced_memory = ConversationSummaryBufferMemory(
        llm=llm,
        max_token_limit=200,
        return_messages=True,
        memory_key="chat_history",
        # Custom prompt for summarization (if needed)
    )
    
    # Initialize with existing summary
    advanced_memory.buffer = "User is a data engineer working on ETL pipelines for a healthcare organization."
    
    advanced_conversation = ConversationChain(
        llm=llm,
        memory=advanced_memory,
        verbose=True,
        callbacks=[langfuse_handler] if langfuse_handler else []
    )
    
    print("Starting with existing summary:")
    print(f"Initial buffer: {advanced_memory.buffer}\n")
    
    # Continue conversation
    new_inputs = [
        "I need to process patient data while ensuring HIPAA compliance.",
        "The data comes from multiple sources: EHRs, lab systems, and imaging systems.",
        "We're using Apache Airflow for workflow orchestration.",
        "What are the best practices for handling sensitive healthcare data in ETL pipelines?"
    ]
    
    for i, user_input in enumerate(new_inputs, 1):
        print(f"Continuation {i}: {user_input}")
        response = advanced_conversation.predict(input=user_input)
        print(f"AI: {response}\n")
        
        print("Updated memory state:")
        print(f"Summary: {advanced_memory.buffer}")
        print(f"Recent messages: {len(advanced_memory.chat_memory.messages)}")
        print("-" * 60 + "\n")

if __name__ == "__main__":
    demo_summary_buffer_memory()
    demo_token_limit_behavior()
    demo_summary_buffer_vs_other_memories()
    demo_advanced_summary_buffer()