import os
from config import get_llm
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langsmith import traceable

os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_API_KEY"] = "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" 
os.environ["LANGSMITH_PROJECT"] = "Memory_Manager"
os.environ["LANGSMITH_ENDPOINT"] = "https://api.smith.langchain.com"

llm = get_llm()

conversation_history = {}

BASE_SYSTEM_PROMPT = "You are a helpful assistant. Keep your responses very short, concise, and to the point. Answer in 1-2 sentences maximum."

@traceable
def simple_chat_with_history():
    """Simple chatbot using a dictionary for memory and injecting it into the system prompt."""
    print("🤖 Simple Dictionary Chatbot with History")
    print("Type 'quit' to exit\n")

    while True:
        history_string = ""
        for turn_number in sorted(conversation_history.keys()):
            turn_data = conversation_history[turn_number]
            history_string += f"Human: {turn_data['user']}\nAI: {turn_data['ai']}\n"

        full_system_prompt = BASE_SYSTEM_PROMPT
        if history_string: # Only add history if it's not empty
            full_system_prompt += f"\n\n--- CONVERSATION HISTORY ---\n{history_string}"

        dynamic_prompt = ChatPromptTemplate.from_messages([
            ("system", full_system_prompt),
            ("human", "{user_input}")
        ])
        chain = dynamic_prompt | llm

        user_input = input("You: ")
        if user_input.lower() == 'quit':
            print("👋 Goodbye!")
            break
        
        print("\n🤖 AI is thinking...")
        response = chain.invoke({"user_input": user_input})
        ai_message = response.content


        conversation_history[len(conversation_history)] = {
            "user": user_input,
            "ai": ai_message
        }

        print(f"🤖 AI: {ai_message}\n")

if __name__ == "__main__":
    simple_chat_with_history()