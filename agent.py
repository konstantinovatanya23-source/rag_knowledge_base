"""
ReAct Loop агент (як в homework-lesson-4, але з новим knowledge_search tool).
"""
import anthropic
from config import settings, SYSTEM_PROMPT
from tools import execute_tool, TOOLS_SCHEMA


def create_client():
    return anthropic.Anthropic(api_key=settings.anthropic_api_key)


def run_react_loop(client, messages: list, max_iterations: int = 15) -> str:
    iteration = 0

    while iteration < max_iterations:
        iteration += 1

        response = client.messages.create(
            model="claude-haiku-4-5",
            max_tokens=8096,
            system=SYSTEM_PROMPT,
            tools=TOOLS_SCHEMA,
            messages=messages,
        )

        text_blocks = []
        tool_use_blocks = []

        for block in response.content:
            if block.type == "text":
                text_blocks.append(block.text)
            elif block.type == "tool_use":
                tool_use_blocks.append(block)

        messages.append({"role": "assistant", "content": response.content})

        if not tool_use_blocks:
            return "\n".join(text_blocks) if text_blocks else "Готово."

        tool_results = []
        for tool_block in tool_use_blocks:
            tool_name = tool_block.name
            tool_input = dict(tool_block.input) if tool_block.input else {}
            tool_use_id = tool_block.id

            # Логування
            args_preview = {
                k: (v[:80] + "...") if isinstance(v, str) and len(v) > 80 else v
                for k, v in tool_input.items()
            }
            args_str = ", ".join(f'{k}="{v}"' for k, v in args_preview.items())
            print(f"\n🔧 Tool call: {tool_name}({args_str})")

            result = execute_tool(tool_name, tool_input)

            preview = result[:200] + "..." if len(result) > 200 else result
            print(f"📎 Result: {preview}")

            tool_results.append({
                "type": "tool_result",
                "tool_use_id": tool_use_id,
                "content": result,
            })

        messages.append({"role": "user", "content": tool_results})

    return "Досягнуто ліміт ітерацій."


class ResearchAgent:
    def __init__(self):
        self.client = create_client()
        self.messages = []

    def chat(self, user_input: str) -> str:
        self.messages.append({"role": "user", "content": user_input})
        return run_react_loop(self.client, self.messages, settings.max_iterations)

    def reset(self):
        self.messages = []


def create_agent():
    return ResearchAgent()
