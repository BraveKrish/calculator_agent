from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent

# load api key from dot env
load_dotenv()

@tool
def add(a:float, b:float) -> float:
    """Addition"""
    return a + b

@tool
def subtract(a:float, b:float) -> float:
    """Subtraction"""
    return a - b

@tool
def mul(a:float, b:float) -> float:
    """Multiplication"""
    return a * b

@tool
def div(a:float, b:float) -> float:
    """Division"""
    if b == 0:
        return "cannot divide by 0"
    return a / b

@tool
def per(value:float, percent:float) -> float:
    """Percentage"""
    return (value * percent) / 100

@tool
def mod(a: float, b:float) -> float:
    """modulus division """
    return a % b

# create OpenAI model
model = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

# list of tools available to the agent
tools = [add,subtract,mul,div,per]

# create the agent
agent = create_agent(
    model = model,
    tools = tools,
    system_prompt=(
        "You are a helpful calculator agent. "
        "Use the available tools for mathematical calculations. "
        "Explain the final answer clearly and briefly."
    )
)

def run_agent():
    print("\nLangChain Calculator Agent Started!")
    print("Type 'exit' to stop.\n")

    while True:
        user_input = input("Ask Calculation: ")

        if user_input.lower in ["exit","quit"]:
            print("Goodbye!")
            break

        result = agent.invoke(
            {
                "messages":[
                    {
                        "role":"user",
                        "content": user_input
                    }
                ]
            }
        )

        final_message = result["messages"][-1]
        print("\nAgent Answer:")
        print(final_message.content)
        print("-" * 50)

if __name__ == "__main__":
    run_agent()