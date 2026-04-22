import asyncio
import os
import math
from dotenv import load_dotenv

from agentscope.agent import ReActAgent, UserAgent
from agentscope.formatter import OpenAIChatFormatter
from agentscope.memory import InMemoryMemory
from agentscope.model import OpenAIChatModel
from agentscope.tool import Toolkit, ToolResponse


# ─── Load environment variables ───────────────────────────────────────────────
load_dotenv()

api_key = os.environ.get("OPENAI_API_KEY")
if not api_key:
    raise ValueError("OPENAI_API_KEY not found. Check your .env file.")


# ─── Define safer calculate tool ──────────────────────────────────────────────
def calculate(expression: str) -> ToolResponse:
    """Evaluate a mathematical expression safely and return result."""

    # Allow only safe math functions
    allowed_names = {
        k: v for k, v in math.__dict__.items() if not k.startswith("_")
    }
    allowed_names["__builtins__"] = {}

    try:
        # Fix common mistake: ^ → **
        expression = expression.replace("^", "**")

        result = eval(expression, allowed_names)
        return ToolResponse(content=str(result))

    except Exception as e:
        return ToolResponse(content=f"Error: {e}")


# ─── Main entry point ─────────────────────────────────────────────────────────
async def main() -> None:
    # 1. Create toolkit
    toolkit = Toolkit()
    toolkit.register_tool_function(calculate)

    # 2. Create Math Tutor agent
    tutor = ReActAgent(
        name="MathTutor",
        sys_prompt=(
            "You are a patient and friendly math tutor. "
            "When a student asks a math question, ALWAYS use the 'calculate' tool "
            "to compute the answer. Then explain the solution step by step clearly."
        ),
        model=OpenAIChatModel(
            api_key=api_key,
            model_name="gpt-4.1-mini",  # stable model
            stream=False,  # safer for debugging
        ),
        formatter=OpenAIChatFormatter(),
        toolkit=toolkit,
        memory=InMemoryMemory(),
    )

    # 3. Create user agent
    student = UserAgent("Student")

    # 4. Start session
    print("=== Math Tutor Agent ===")
    print("Ask any math question! Type 'exit' to quit.\n")

    msg = None
    while True:
        try:
            msg = await student(msg)

            if msg.get_text_content().strip().lower() == "exit":
                print("Goodbye! Keep practicing!")
                break

            msg = await tutor(msg)

        except Exception as e:
            print(f"⚠️ Error occurred: {e}")
            continue


# ─── Run ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    asyncio.run(main())