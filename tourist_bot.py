from langchain.chat_models import ChatOllama 
from langchain.schema import SystemMessage, HumanMessage 
from langchain.memory import ConversationBufferMemory 
import warnings
warnings.filterwarnings("ignore")

llm = ChatOllama(model = "llama3.2:3b")
memory = ConversationBufferMemory(return_messages=True)

print("Welcome to the Smart Tourism Guide")
print("I can help you with things like places to visit, holiday suggestions and transportation information.")

while True:

    user_input = input("You: ")

    if user_input.lower() == "quit":
        print("The program was terminated")
        break

    memory.chat_memory.add_user_message(user_input)

    messages = [
        SystemMessage(content = "You are a smart tourist guide."
                      "Help users with information about cities, historical places, local cuisine, transportation and holiday recommendations in Türkiye.")
    ] + memory.load_memory_variables({})["history"] + [HumanMessage(content=user_input)]

    response = llm(messages)

    memory.chat_memory.add_ai_message(response.content)

    print(f"Guide ai: {response.content}")