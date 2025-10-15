# 🧠 LangChain Memory Management Examples

A comprehensive collection of examples demonstrating different memory management techniques in LangChain for building stateful conversational AI applications.

## 📚 Overview

This project provides hands-on examples of all four major LangChain memory types, helping you understand when and how to use each approach in your conversational AI applications.

### Memory Types Covered

| Memory Type | Description | Best For | Storage Efficiency |
|-------------|-------------|----------|-------------------|
| **ConversationBufferMemory** | Stores entire conversation history | Short conversations requiring full context | Low (grows linearly) |
| **ConversationSummaryMemory** | Summarizes conversation using LLM | Long conversations with general context needs | High (constant size) |
| **ConversationBufferWindowMemory** | Keeps only last K messages | Recent context with fixed memory | Medium (fixed size) |
| **ConversationSummaryBufferMemory** | Recent messages + summary of older ones | Long conversations requiring recent detail | Good (controlled growth) |

## 🚀 Quick Start

### Prerequisites

```bash
pip install langchain-google-genai python-dotenv langchain
```

### Environment Setup

1. Create a `.env` file in the project root:
```bash
GOOGLE_API_KEY=your_google_api_key_here
```

2. Get your Google API key from [Google AI Studio](https://makersuite.google.com/app/apikey)

### Running the Examples

#### 🎯 Quick Comparison (Recommended Start)
```bash
python memory_comparison.py
```
This runs all four memory types with the same conversation for side-by-side comparison.

#### 📖 Individual Memory Type Examples
```bash
# Buffer Memory - Stores everything
python ConversationBufferMemory.py

# Summary Memory - LLM-powered summarization  
python ConversationSummaryMemory.py

# Window Memory - Sliding window approach
python ConversationBufferWindowMemory.py

# Summary Buffer Memory - Hybrid approach
python ConversationSummaryBufferMemory.py
```

## 📁 Project Structure

```
ChatbotMemory/
├── ConversationBufferMemory.py      # Basic buffer memory examples
├── ConversationSummaryMemory.py     # Summary-based memory examples  
├── ConversationBufferWindowMemory.py # Window-based memory examples
├── ConversationSummaryBufferMemory.py # Hybrid memory examples
├── memory_comparison.py             # Side-by-side comparison
├── .env                            # Environment variables (create this)
└── README.md                       # This file
```

## 🧠 Memory Type Deep Dive

### 1. ConversationBufferMemory
**Perfect recall but grows indefinitely**

```python
# Stores every message in the conversation
memory = ConversationBufferMemory(return_messages=True)
```

**✅ Pros:**
- Perfect context preservation
- No information loss
- Simple implementation

**❌ Cons:**
- Memory usage grows linearly
- Can exceed token limits
- Expensive for long conversations

**🎯 Use Cases:**
- Short customer support sessions
- Debugging sessions requiring full context
- Legal or medical consultations

### 2. ConversationSummaryMemory
**Efficient but loses specific details**

```python
# Summarizes the entire conversation
memory = ConversationSummaryMemory(
    llm=llm,
    return_messages=True
)
```

**✅ Pros:**
- Constant memory size
- Scales to unlimited conversation length
- Preserves general context

**❌ Cons:**
- Loses specific details
- Requires LLM calls for summarization
- May lose important nuances

**🎯 Use Cases:**
- Long therapy sessions
- Multi-day project planning
- Personal AI assistants

### 3. ConversationBufferWindowMemory
**Recent focus with predictable memory usage**

```python
# Keeps only the last K messages
memory = ConversationBufferWindowMemory(
    k=5,  # Keep last 5 exchanges
    return_messages=True
)
```

**✅ Pros:**
- Fixed memory usage
- Focuses on recent context
- No LLM calls needed

**❌ Cons:**
- Loses older context completely
- May miss important earlier information
- Context can be abruptly cut off

**🎯 Use Cases:**
- Customer service chatbots
- Task-oriented dialogues
- Gaming or entertainment bots

### 4. ConversationSummaryBufferMemory
**Best of both worlds approach**

```python
# Recent messages + summary of older ones
memory = ConversationSummaryBufferMemory(
    llm=llm,
    max_token_limit=150,  # When to start summarizing
    return_messages=True
)
```

**✅ Pros:**
- Balanced memory usage
- Preserves both recent detail and older context
- Configurable summarization threshold

**❌ Cons:**
- More complex implementation
- Moderate LLM usage for summarization
- Requires tuning of token limits

**🎯 Use Cases:**
- Personal productivity assistants
- Long-term mentoring applications
- Complex project management

## 📊 Performance Comparison

| Aspect | Buffer | Summary | Window | SummaryBuffer |
|--------|--------|---------|--------|---------------|
| **Memory Growth** | Linear | Constant | Constant | Controlled |
| **LLM API Calls** | None | High | None | Medium |
| **Context Quality** | Perfect | Good | Recent Only | Excellent |
| **Scalability** | Poor | Excellent | Good | Good |
| **Implementation** | Simple | Medium | Simple | Complex |

## 🛠️ Advanced Features

### Custom Summarization Prompts
```python
memory = ConversationSummaryMemory(
    llm=llm,
    prompt=custom_summary_prompt,
    return_messages=True
)
```

### Token Limit Tuning
```python
memory = ConversationSummaryBufferMemory(
    llm=llm,
    max_token_limit=200,  # Adjust based on your needs
    return_messages=True
)
```

### Loading Existing Conversations
```python
# Load with existing summary
memory = ConversationSummaryBufferMemory(llm=llm)
memory.buffer = "Previous conversation summary..."
```

## 🎯 Choosing the Right Memory Type

### Decision Framework

**For SHORT conversations (< 10 exchanges):**
→ Use **ConversationBufferMemory**

**For LONG conversations with GENERAL context needs:**
→ Use **ConversationSummaryMemory**

**For conversations where only RECENT context matters:**
→ Use **ConversationBufferWindowMemory**

**For LONG conversations needing DETAILED recent context:**
→ Use **ConversationSummaryBufferMemory**

### Cost Considerations

| Memory Type | API Calls | Cost Impact |
|-------------|-----------|-------------|
| Buffer | 0 extra | 🟢 Lowest |
| Summary | Every message | 🔴 Highest |
| Window | 0 extra | 🟢 Lowest |
| SummaryBuffer | Periodic | 🟡 Medium |

## 🔧 Troubleshooting

### Common Issues

1. **Token Limit Exceeded**
   - Use ConversationSummaryMemory or ConversationSummaryBufferMemory
   - Reduce max_token_limit for SummaryBuffer

2. **Missing Context**
   - Increase window size (k) for BufferWindow
   - Adjust max_token_limit for SummaryBuffer
   - Consider switching to Buffer or SummaryBuffer

3. **High API Costs**
   - Avoid ConversationSummaryMemory for frequent interactions
   - Use Buffer or Window for cost-sensitive applications
   - Optimize max_token_limit for SummaryBuffer

### Environment Issues

```bash
# If you get API key errors
export GOOGLE_API_KEY=your_key_here

# Or add to .env file
echo "GOOGLE_API_KEY=your_key_here" > .env
```

## 📖 Example Use Cases

### Customer Support Bot
```python
# Use Window Memory for recent context
memory = ConversationBufferWindowMemory(k=10)
```

### Personal AI Assistant  
```python
# Use Summary Buffer for long-term relationship
memory = ConversationSummaryBufferMemory(llm=llm, max_token_limit=200)
```

### Technical Support
```python
# Use Buffer Memory for full debugging context
memory = ConversationBufferMemory()
```

### Therapy or Coaching
```python
# Use Summary Memory for session-to-session continuity
memory = ConversationSummaryMemory(llm=llm)
```

## 🚀 Next Steps

1. **Run the comparison script** to see all memory types in action
2. **Experiment with different token limits** in SummaryBuffer
3. **Try custom summarization prompts** for your specific use case
4. **Implement in your own application** using the patterns shown

## 📚 Additional Resources

- [LangChain Memory Documentation](https://python.langchain.com/docs/modules/memory/)
- [Google Gemini API Documentation](https://ai.google.dev/docs)
- [LangChain ConversationChain Guide](https://python.langchain.com/docs/modules/chains/)

## 🤝 Contributing

Feel free to submit issues, suggestions, or improvements to these examples!

---

*Happy coding! 🎉*