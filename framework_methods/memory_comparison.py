"""
LangChain Memory Types Comparison
================================
This script demonstrates all four LangChain memory types side by side:
1. ConversationBufferMemory - Stores all messages
2. ConversationSummaryMemory - Summarizes entire conversation
3. ConversationBufferWindowMemory - Keeps last K messages 
4. ConversationSummaryBufferMemory - Recent messages + summary of older ones

Run this script to see how each memory type behaves with the same conversation.
"""

from langchain.chains import ConversationChain
from langchain.memory import (
    ConversationBufferMemory,
    ConversationSummaryMemory, 
    ConversationBufferWindowMemory,
    ConversationSummaryBufferMemory
)
from dotenv import load_dotenv
import time
import json
from datetime import datetime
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

def create_all_memory_types():
    """Create instances of all four memory types"""
    return {
        "Buffer": ConversationBufferMemory(return_messages=True),
        "Summary": ConversationSummaryMemory(llm=llm, return_messages=True),
        "Window": ConversationBufferWindowMemory(k=4, return_messages=True),
        "SummaryBuffer": ConversationSummaryBufferMemory(
            llm=llm, 
            max_token_limit=150, 
            return_messages=True
        )
    }

def create_conversations(memories):
    """Create conversation chains for each memory type"""
    conversations = {}
    for name, memory in memories.items():
        conversations[name] = ConversationChain(
            llm=llm,
            memory=memory,
            verbose=True,
            callbacks=[langfuse_handler] if langfuse_handler else []
        )
    return conversations

def run_comparison_demo():
    """Run a comprehensive comparison of all memory types"""
    print("🧠 LangChain Memory Types Comparison")
    print("=" * 50)
    
    # Create memory instances
    memories = create_all_memory_types()
    conversations = create_conversations(memories)
    
    # Test conversation about a complex topic
    test_conversation = [
        "Hi, I'm Sarah, a product manager at a SaaS startup.",
        "We're building a project management tool for remote teams.",
        "Our main competitors are Asana, Trello, and Monday.com.",
        "We want to differentiate with AI-powered task prioritization.",
        "Our target market is tech companies with 50-500 employees.",
        "We're currently in beta with 100 users and good feedback.",
        "The main feature requests are: time tracking, integrations, and mobile app.",
        "We have $2M in funding and a team of 12 people.",
        "What strategy would you recommend for our product roadmap?",
        "How should we approach the competitive landscape?",
        "What metrics should we focus on for product-market fit?"
    ]
    
    print(f"\n🎯 Running conversation with {len(test_conversation)} interactions...\n")
    
    # Initialize results storage
    comparison_results = {
        "timestamp": datetime.now().isoformat(),
        "conversation_inputs": test_conversation,
        "memory_states": {},
        "responses": {},
        "interaction_snapshots": []
    }
    
    # Initialize storage for each memory type
    for name in memories.keys():
        comparison_results["memory_states"][name] = []
        comparison_results["responses"][name] = []
    
    # Run the same conversation through all memory types
    for i, user_input in enumerate(test_conversation, 1):
        print(f"📝 Input {i}: {user_input[:60]}...")
        
        # Get responses from each memory type
        interaction_data = {
            "interaction_number": i,
            "user_input": user_input,
            "memory_states": {},
            "ai_responses": {}
        }
        
        for name, conversation in conversations.items():
            response = conversation.predict(input=user_input)
            
            # Store response
            comparison_results["responses"][name].append({
                "interaction": i,
                "user_input": user_input,
                "ai_response": response
            })
            interaction_data["ai_responses"][name] = response
        
        # Capture memory states
        for name, memory in memories.items():
            memory_state = {}
            
            if name == "Buffer":
                memory_state = {
                    "type": "Buffer",
                    "total_messages": len(memory.chat_memory.messages),
                    "storage_description": f"All {len(memory.chat_memory.messages)} messages",
                    "messages": [msg.content for msg in memory.chat_memory.messages]
                }
                
            elif name == "Summary":
                memory_state = {
                    "type": "Summary",
                    "summary": memory.buffer if memory.buffer else "No summary yet",
                    "storage_description": "Summary only",
                    "has_summary": bool(memory.buffer)
                }
                
            elif name == "Window":
                memory_state = {
                    "type": "Window",
                    "window_size": memory.k,
                    "current_messages": len(memory.chat_memory.messages),
                    "storage_description": f"Last {min(memory.k, len(memory.chat_memory.messages))} messages",
                    "messages": [msg.content for msg in memory.chat_memory.messages]
                }
                
            elif name == "SummaryBuffer":
                memory_state = {
                    "type": "SummaryBuffer",
                    "summary": memory.buffer if memory.buffer else "No summary yet",
                    "recent_messages": len(memory.chat_memory.messages),
                    "token_limit": memory.max_token_limit,
                    "storage_description": "Summary + recent messages",
                    "has_summary": bool(memory.buffer),
                    "messages": [msg.content for msg in memory.chat_memory.messages]
                }
            
            comparison_results["memory_states"][name].append(memory_state)
            interaction_data["memory_states"][name] = memory_state
        
        # Store interaction snapshot
        comparison_results["interaction_snapshots"].append(interaction_data)
        
        # Show memory state every few interactions
        if i % 3 == 0 or i == len(test_conversation):
            print(f"\n💾 Memory States After {i} Interactions:")
            print("-" * 60)
            
            for name, memory in memories.items():
                print(f"\n{name} Memory:")
                
                # Show memory-specific information
                if name == "Buffer":
                    print(f"  📚 Total messages: {len(memory.chat_memory.messages)}")
                    print(f"  💾 Storage: All {len(memory.chat_memory.messages)} messages")
                    
                elif name == "Summary":
                    print(f"  📝 Summary: {memory.buffer[:100] if memory.buffer else 'No summary yet'}...")
                    print(f"  💾 Storage: Summary only")
                    
                elif name == "Window":
                    print(f"  🪟 Window size: {memory.k}")
                    print(f"  📚 Current messages: {len(memory.chat_memory.messages)}")
                    print(f"  💾 Storage: Last {min(memory.k, len(memory.chat_memory.messages))} messages")
                    
                elif name == "SummaryBuffer":
                    print(f"  📝 Summary: {memory.buffer[:80] if memory.buffer else 'No summary yet'}...")
                    print(f"  📚 Recent messages: {len(memory.chat_memory.messages)}")
                    print(f"  🎯 Token limit: {memory.max_token_limit}")
                    print(f"  💾 Storage: Summary + recent messages")
            
            print("\n" + "=" * 60 + "\n")
    
    return memories, conversations, comparison_results

def analyze_memory_efficiency():
    """Analyze the efficiency and characteristics of each memory type"""
    print("\n📊 Memory Type Analysis")
    print("=" * 50)
    
    memories = create_all_memory_types()
    
    # Simulate memory usage
    sample_messages = [
        ("human", "I need help with my e-commerce strategy."),
        ("ai", "I'd be happy to help! What specific aspects of e-commerce strategy are you focusing on?"),
        ("human", "We're a small jewelry business transitioning from physical retail to online."),
        ("ai", "That's a significant transition. Let's discuss your target audience, product photography, and marketing channels."),
        ("human", "Our main customers are women aged 25-45 who value handcrafted, unique pieces."),
        ("ai", "Perfect! For that demographic, I'd recommend focusing on Instagram marketing, influencer partnerships, and storytelling about your craftsmanship."),
    ]
    
    # Add messages to each memory type
    for memory in memories.values():
        for role, content in sample_messages:
            if role == "human":
                memory.chat_memory.add_user_message(content)
            else:
                memory.chat_memory.add_ai_message(content)
    
    print("\n🔍 Memory Type Characteristics:")
    print("-" * 40)
    
    characteristics = {
        "Buffer": {
            "Memory Usage": "High (stores everything)",
            "Context Preservation": "Perfect (all history)",
            "Efficiency": "Low for long conversations",
            "Best For": "Short conversations, full context needed",
            "Token Growth": "Linear with conversation length"
        },
        "Summary": {
            "Memory Usage": "Low (summary only)", 
            "Context Preservation": "Good (summarized)",
            "Efficiency": "High for long conversations",
            "Best For": "Long conversations, general context",
            "Token Growth": "Constant (summary size)"
        },
        "Window": {
            "Memory Usage": "Medium (fixed window)",
            "Context Preservation": "Recent only",
            "Efficiency": "Good (predictable size)",
            "Best For": "Recent context important",
            "Token Growth": "Constant (window size)"
        },
        "SummaryBuffer": {
            "Memory Usage": "Medium (hybrid approach)",
            "Context Preservation": "Excellent (summary + recent)",
            "Efficiency": "Balanced",
            "Best For": "Long conversations with recent detail",
            "Token Growth": "Controlled (summary + window)"
        }
    }
    
    for memory_type, chars in characteristics.items():
        print(f"\n🧠 {memory_type} Memory:")
        for aspect, description in chars.items():
            print(f"  {aspect:20}: {description}")
    
    return characteristics

def demo_use_case_recommendations():
    """Provide recommendations for when to use each memory type"""
    print("\n🎯 Use Case Recommendations")
    print("=" * 50)
    
    use_cases = {
        "ConversationBufferMemory": [
            "✅ Short customer support sessions",
            "✅ Debugging sessions where full context matters", 
            "✅ Legal or medical consultations",
            "✅ Educational tutoring sessions",
            "❌ Long-running chatbots",
            "❌ High-volume applications"
        ],
        "ConversationSummaryMemory": [
            "✅ Long therapy or counseling sessions",
            "✅ Multi-day project planning",
            "✅ Research and analysis workflows",
            "✅ Personal AI assistants",
            "❌ Tasks requiring exact phrase recall",
            "❌ Technical debugging (details matter)"
        ],
        "ConversationBufferWindowMemory": [
            "✅ Customer service chatbots",
            "✅ Gaming or entertainment bots",
            "✅ Quick Q&A systems",
            "✅ Task-oriented dialogues",
            "❌ Complex problem-solving",
            "❌ Long-term relationship building"
        ],
        "ConversationSummaryBufferMemory": [
            "✅ Personal productivity assistants",
            "✅ Long-term mentoring or coaching",
            "✅ Complex project management",
            "✅ Multi-session workflows",
            "❌ Simple, stateless interactions",
            "❌ Very cost-sensitive applications"
        ]
    }
    
    for memory_type, cases in use_cases.items():
        print(f"\n🧠 {memory_type.replace('Conversation', '').replace('Memory', ' Memory')}:")
        for case in cases:
            print(f"  {case}")
    
    return use_cases

def performance_comparison():
    """Compare performance characteristics of each memory type"""
    print("\n⚡ Performance Comparison")
    print("=" * 50)
    
    print("\n📈 Scalability Analysis:")
    print("-" * 30)
    
    scalability = {
        "Buffer": "🔴 Poor - Memory grows linearly with conversation length",
        "Summary": "🟢 Excellent - Constant memory size regardless of length", 
        "Window": "🟡 Good - Fixed memory size but loses older context",
        "SummaryBuffer": "🟠 Good - Controlled growth with good context retention"
    }
    
    for memory_type, analysis in scalability.items():
        print(f"{memory_type:12}: {analysis}")
    
    print("\n💰 Cost Analysis (LLM API calls):")
    print("-" * 35)
    
    costs = {
        "Buffer": "🟢 Low - No additional LLM calls for memory management",
        "Summary": "🔴 High - LLM call for every interaction to update summary",
        "Window": "🟢 Low - No additional LLM calls", 
        "SummaryBuffer": "🟡 Medium - LLM calls only when summarization triggers"
    }
    
    for memory_type, cost in costs.items():
        print(f"{memory_type:12}: {cost}")
    
    return {
        "scalability": scalability,
        "costs": costs
    }

def save_results_to_json(comparison_results, characteristics, use_cases, performance_data, filename=None):
    """Save all comparison results to a JSON file"""
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"memory_comparison_results_{timestamp}.json"
    
    # Combine all data into a comprehensive report
    final_results = {
        "experiment_info": {
            "timestamp": comparison_results["timestamp"],
            "description": "LangChain Memory Types Comparison Results",
            "memory_types_tested": ["Buffer", "Summary", "Window", "SummaryBuffer"],
            "total_interactions": len(comparison_results["conversation_inputs"])
        },
        "conversation_data": {
            "inputs": comparison_results["conversation_inputs"],
            "responses_by_memory_type": comparison_results["responses"],
            "interaction_snapshots": comparison_results["interaction_snapshots"]
        },
        "memory_analysis": {
            "characteristics": characteristics,
            "use_case_recommendations": use_cases,
            "performance_comparison": performance_data
        },
        "final_memory_states": comparison_results["memory_states"],
        "summary": {
            "buffer_memory": {
                "description": "Stores all conversation history",
                "pros": ["Perfect context preservation", "No information loss"],
                "cons": ["High memory usage", "Token limit issues"],
                "best_for": "Short conversations requiring full context"
            },
            "summary_memory": {
                "description": "Summarizes entire conversation using LLM",
                "pros": ["Constant memory size", "Scales indefinitely"],
                "cons": ["Loses specific details", "High API costs"],
                "best_for": "Long conversations with general context needs"
            },
            "window_memory": {
                "description": "Keeps only last K messages",
                "pros": ["Fixed memory usage", "Focuses on recent context"],
                "cons": ["Loses older context", "Abrupt context cutoff"],
                "best_for": "Recent context with predictable memory"
            },
            "summary_buffer_memory": {
                "description": "Recent messages + summary of older ones",
                "pros": ["Balanced approach", "Preserves both recent and old context"],
                "cons": ["More complex", "Moderate API usage"],
                "best_for": "Long conversations requiring recent detail"
            }
        }
    }
    
    # Save to JSON file
    try:
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(final_results, f, indent=2, ensure_ascii=False)
        print(f"\n💾 Results saved to: {filename}")
        print(f"📊 File size: {os.path.getsize(filename)} bytes")
        return filename
    except Exception as e:
        print(f"❌ Error saving results: {e}")
        return None

def load_and_display_results(filename):
    """Load and display saved results from JSON file"""
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            results = json.load(f)
        
        print(f"\n📖 Loading results from: {filename}")
        print("=" * 50)
        
        # Display experiment info
        exp_info = results["experiment_info"]
        print(f"🕒 Timestamp: {exp_info['timestamp']}")
        print(f"🧪 Experiment: {exp_info['description']}")
        print(f"🔢 Total interactions: {exp_info['total_interactions']}")
        print(f"🧠 Memory types: {', '.join(exp_info['memory_types_tested'])}")
        
        # Display summary
        print(f"\n📋 Summary of Memory Types:")
        print("-" * 40)
        for mem_type, info in results["summary"].items():
            print(f"\n{mem_type.replace('_', ' ').title()}:")
            print(f"  Description: {info['description']}")
            print(f"  Best for: {info['best_for']}")
        
        return results
    except Exception as e:
        print(f"❌ Error loading results: {e}")
        return None

if __name__ == "__main__":
    print("🚀 Starting LangChain Memory Comparison Demo...")
    print("This will demonstrate all four memory types with the same conversation.\n")
    
    # Run the main comparison
    memories, conversations, comparison_results = run_comparison_demo()
    
    # Run analysis and collect data
    characteristics = analyze_memory_efficiency()
    use_cases = demo_use_case_recommendations() 
    performance_data = performance_comparison()
    
    # Save all results to JSON
    saved_file = save_results_to_json(
        comparison_results, 
        characteristics, 
        use_cases, 
        performance_data
    )
    
    print("\n✨ Demo completed! Check individual memory type files for detailed examples:")
    print("  📄 ConversationBufferMemory.py")
    print("  📄 ConversationSummaryMemory.py") 
    print("  📄 ConversationBufferWindowMemory.py")
    print("  📄 ConversationSummaryBufferMemory.py")
    
    if saved_file:
        print(f"\n💾 Complete results saved to: {saved_file}")
        print("  📊 Includes: conversation data, memory states, analysis, and recommendations")
        print("  🔍 Use load_and_display_results(filename) to view saved results")
    
    print("\n🎯 Quick Summary:")
    print("  🧠 Buffer: Best for short, detailed conversations")
    print("  📝 Summary: Best for long conversations with general context")
    print("  🪟 Window: Best for recent context with fixed memory")
    print("  🔄 SummaryBuffer: Best balance for long conversations with recent detail")
    
    # Optionally demonstrate loading saved results
    print(f"\n📖 Demonstration of loading saved results:")
    if saved_file:
        load_and_display_results(saved_file)