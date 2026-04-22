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


# ─── TOOL 1: Math Calculator ──────────────────────────────────────────────────
def calculate(expression: str) -> ToolResponse:
    """Evaluate a mathematical expression safely and return result."""

    allowed_names = {
        k: v for k, v in math.__dict__.items() if not k.startswith("_")
    }
    allowed_names["__builtins__"] = {}

    try:
        expression = expression.replace("^", "**")  # fix exponent
        result = eval(expression, allowed_names)
        return ToolResponse(content=str(result))

    except Exception as e:
        return ToolResponse(content=f"Error: {e}")


# ─── TOOL 2: Unit Converter ───────────────────────────────────────────────────
def convert_units(value: float, from_unit: str, to_unit: str) -> ToolResponse:
    """Convert a numeric value between common units."""

    conversions = {
        ("km", "miles"): 0.621371,
        ("miles", "km"): 1.60934,
        ("kg", "lbs"): 2.20462,
        ("lbs", "kg"): 0.453592,
        ("celsius", "fahrenheit"): lambda x: x * 9/5 + 32,
        ("fahrenheit", "celsius"): lambda x: (x - 32) * 5/9,
    }

    key = (from_unit.lower(), to_unit.lower())

    if key not in conversions:
        return ToolResponse(
            content=f"Conversion from {from_unit} to {to_unit} is not supported."
        )

    try:
        value = float(value)  # ensure numeric
        converter = conversions[key]
        result = converter(value) if callable(converter) else value * converter

        return ToolResponse(
            content=f"{value} {from_unit} = {result:.4f} {to_unit}"
        )

    except Exception as e:
        return ToolResponse(content=f"Error: {e}")


# ─── Main entry point ─────────────────────────────────────────────────────────
async def main() -> None:
    # 1. Create toolkit
    toolkit = Toolkit()
    toolkit.register_tool_function(calculate)
    toolkit.register_tool_function(convert_units)

    # 2. Create agent
    tutor = ReActAgent(
        name="SmartAssistant",
        sys_prompt=(
            "You are a helpful assistant. "
            "Use the 'calculate' tool for math problems. "
            "Use the 'convert_units' tool for unit conversions. "
            "Always pick the correct tool when needed and explain clearly."
        ),
        model=OpenAIChatModel(
            api_key=api_key,
            model_name="gpt-4.1-mini",
            stream=False,
        ),
        formatter=OpenAIChatFormatter(),
        toolkit=toolkit,
        memory=InMemoryMemory(),
    )

    # 3. User agent
    user = UserAgent("User")

    # 4. Loop
    print("=== Smart Assistant ===")
    print("Ask math or conversion questions! Type 'exit' to quit.\n")

    msg = None
    while True:
        try:
            msg = await user(msg)

            if msg.get_text_content().strip().lower() == "exit":
                print("Goodbye!")
                break

            msg = await tutor(msg)

        except Exception as e:
            print(f"⚠️ Error: {e}")
            continue


# ─── Run ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    asyncio.run(main())