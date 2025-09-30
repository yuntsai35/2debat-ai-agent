import google.generativeai as genai
from langchain.memory import ConversationBufferMemory

#This is based on Langchain official website 
#source: https://python.langchain.com/docs/versions/migrating_memory/conversation_buffer_memory/
memory = ConversationBufferMemory(memory_key="chat_history")

def start():
    print("Debate started. Type 'exit' to stop the debate.")
    global topic, agent1_last_responses,agent2_last_responses
    topic = input("Enter the debate topic: ").title()
    if topic.lower() == "exit":
        print("Debate exited.")
        return

    print(f"The topic of debate is {topic}. Debate agent 1 is the PRO side. Debate agent 2 is the CON side.")
    rounds = 3
    agent1_last_responses = []  
    agent2_last_responses = []  

    for i in range(1, rounds + 1):
        print(f"Round {i} — PRO side (Agent 1) responds:")
        response1 = debate_agent1(topic, agent2_last_responses)
        print(response1)
        memory.save_context({"input": f"[Agent 1] {topic}"}, {"output": response1})
        agent1_last_responses.append(response1)  

        print(f"Round {i} — CON side (Agent 2) responds:")
        response2 = debate_agent2(topic, agent1_last_responses)
        print(response2)
        memory.save_context({"input": f"[Agent 2] {topic}"}, {"output": response2})
        agent2_last_responses.append(response2)

    print("--- Summary of the Debate ---")
    summary_text = summary()
    print(summary_text)

#This is based on google offical website of optional arguments
#source:https://ai.google.dev/gemini-api/docs/migrate
def debate_agent1(topic, agent2_last_responses):
    genai.configure(api_key='Type your own API key') 
    model = genai.GenerativeModel(
        'gemini-2.0-flash',
        system_instruction=(
            f"You are a professional debater in a formal debate competition on the CON side."
            f"Debate topic: {topic}"
            f"Your goal is to argue against the topic"
            f"Previous PRO side responses: {agent2_last_responses}"
            f"This is not a casual conversation. Be persuasive, focused, and concise"),
        generation_config=genai.GenerationConfig(
            max_output_tokens=300,
            temperature=0.7,
        ))

    response = model.generate_content(f"Present a compelling argument in favor of: {topic}")
    return response.text

#This is based on google offical website of optional arguments
#source:https://ai.google.dev/gemini-api/docs/migrate
def debate_agent2(topic, agent1_last_responses):
    genai.configure(api_key='Type your own API key')
    model = genai.GenerativeModel(
        'gemini-2.0-flash',
        system_instruction=(
            f"You are a professional debater in a formal debate competition on the PRO side."
            f"Debate topic:{topic}"
            f"Your goal is to argue against the topic"
            f"Previous PRO side responses: {agent1_last_responses}"
            f"This is not a casual conversation. Be persuasive, focused, and concise"
        ),
        generation_config=genai.GenerationConfig(
            max_output_tokens=300,
            temperature=0.7,
        ))

    response = model.generate_content(f"Present a compelling argument against:{topic}")
    return response.text

#This is based on google offical website of optional arguments
#source:https://ai.google.dev/gemini-api/docs/migrate
def summary():
    genai.configure(api_key='Type your own API key')
    chat_history = memory.load_memory_variables({})["chat_history"]
    model = genai.GenerativeModel(
        'gemini-2.0-flash',
        system_instruction="You are a debate summarizer. Your task is to provide a concise and objective summary of the arguments presented by both sides.",
        generation_config=genai.GenerationConfig(
            max_output_tokens=300,
            temperature=0.7,
        ))
    response = model.generate_content(f"Here is the full debate transcript:\n\n{chat_history}\n\nPlease summarize the main arguments from both PRO and CON sides clearly and fairly.")
    return response.text


if __name__ == "__main__":
    start()
