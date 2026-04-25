"""Convert Anthropic-format messages/tools/config to Google GenAI SDK shapes."""

import json
import logging

from google import genai
from google.genai import types

from .models import Message, ToolDefinition, MessagesRequest

log = logging.getLogger("genai-code.converter")


# ---------------------------------------------------------------------------
# Text extraction helpers
# ---------------------------------------------------------------------------

def _extract_text(content: str | list[dict]) -> str:
    """Extract text from content blocks, preserving tool_result/use context."""
    if isinstance(content, str):
        return content

    parts: list[str] = []
    for block in content:
        t = block.get("type", "")
        if t == "text":
            parts.append(block.get("text", ""))
        elif t == "tool_result":
            tool_name = block.get("tool_use_id", "unknown")
            result_content = block.get("content", "")
            if isinstance(result_content, list):
                result_text = _extract_text(result_content)
            else:
                result_text = str(result_content)
            parts.append(f"Tool {tool_name} returned: {result_text}")
        elif t == "tool_use":
            tool_name = block.get("name", "")
            tool_input = block.get("input", {})
            parts.append(f"Called tool {tool_name} with: {json.dumps(tool_input)}")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Message conversion: Anthropic → GenAI Content parts
# ---------------------------------------------------------------------------

def build_contents(messages: list[Message]) -> list[types.Content]:
    """Convert Standard messages to GenAI contents, preserving tool call structure.

    This is critical for the agentic loop: tool_use → function_call,
    and tool_result → function_response in a user turn.
    """
    contents: list[types.Content] = []

    for m in messages:
        role = "user" if m.role == "user" else "model"

        # Handle simple string content
        if isinstance(m.content, str):
            if m.content.strip():
                contents.append(
                    types.Content(role=role, parts=[types.Part.from_text(text=m.content)])
                )
            continue

        # Handle structured content blocks
        parts: list[types.Part] = []
        for block in m.content:
            t = block.get("type", "")

            if t == "text" and block.get("text", "").strip():
                parts.append(types.Part.from_text(text=block["text"]))

            elif t == "tool_use":
                # Model called a tool → function_call
                parts.append(types.Part(
                    function_call=types.FunctionCall(
                        name=block["name"],
                        args=block.get("input", {}),
                    )
                ))

            elif t == "tool_result":
                # User returned tool result → flush pending parts, then function_response
                if parts:
                    contents.append(types.Content(role=role, parts=parts))
                    parts = []

                result_content = block.get("content", "")
                if isinstance(result_content, list):
                    result_text = _extract_text(result_content)
                else:
                    result_text = str(result_content)

                contents.append(types.Content(
                    role="user",
                    parts=[types.Part(
                        function_response=types.FunctionResponse(
                            name=block.get("tool_use_id", "unknown"),
                            response={"result": result_text},
                        )
                    )],
                ))

        if parts:
            contents.append(types.Content(role=role, parts=parts))

    return contents


# ---------------------------------------------------------------------------
# Schema conversion: Anthropic tool schema → GenAI Schema
# ---------------------------------------------------------------------------

def _dict_to_schema(d: dict) -> genai.types.Schema | None:
    """Recursively convert an Anthropic-style JSON schema to a GenAI Schema object."""
    if not d:
        return None

    type_map = {
        "object": genai.types.Type.OBJECT,
        "array": genai.types.Type.ARRAY,
        "string": genai.types.Type.STRING,
        "number": genai.types.Type.NUMBER,
        "integer": genai.types.Type.INTEGER,
        "boolean": genai.types.Type.BOOLEAN,
    }
    gtype = type_map.get(d.get("type", "object"), genai.types.Type.OBJECT)
    props = {k: _dict_to_schema(v) for k, v in d.get("properties", {}).items()}

    # Handle array items (required by Google GenAI)
    items = None
    if gtype == genai.types.Type.ARRAY:
        if "items" in d:
            items = _dict_to_schema(d["items"])
        else:
            items = genai.types.Schema(type=genai.types.Type.STRING)

    # Handle enum constraints (common in Claude Code tool schemas)
    enum_values = d.get("enum")

    return genai.types.Schema(
        type=gtype,
        description=d.get("description"),
        properties=props if props else None,
        required=d.get("required"),
        items=items,
        enum=enum_values,
    )


# ---------------------------------------------------------------------------
# Tool conversion: Anthropic tool defs → GenAI Tool objects
# ---------------------------------------------------------------------------

def build_tools(
    tool_defs: list[ToolDefinition] | None,
    enable_search: bool,
) -> list[types.Tool]:
    """Build GenAI Tool list from Anthropic tool definitions + search flag."""
    tools: list[types.Tool] = []

    # Disable Google Search when custom tools are present to avoid SDK errors
    use_search = enable_search
    if enable_search and tool_defs:
        log.warning("Disabling Google Search to prevent SDK conflicts when combining with custom tools.")
        use_search = False

    if use_search:
        tools.append(types.Tool(googleSearch=types.GoogleSearch()))

    if tool_defs:
        declarations = [
            types.FunctionDeclaration(
                name=td.name,
                description=td.description or "",
                parameters=_dict_to_schema(td.input_schema),
            )
            for td in tool_defs
        ]
        tools.append(types.Tool(function_declarations=declarations))

    return tools


# ---------------------------------------------------------------------------
# Generation config
# ---------------------------------------------------------------------------

def build_config(req: MessagesRequest, tools: list[types.Tool]) -> types.GenerateContentConfig:
    """Build the GenAI GenerateContentConfig from a MessagesRequest."""
    # Map thinking budget to GenAI thinking level
    thinking_level = "HIGH"
    if req.thinking:
        budget = req.thinking.get("budget_tokens", 10000)
        thinking_level = "LOW" if budget < 2000 else "MEDIUM" if budget < 8000 else "HIGH"

    # System instruction — accept both string and list-of-dicts formats
    system_instruction = None
    if req.system:
        system_instruction = req.system if isinstance(req.system, str) else _extract_text(req.system)

    # Tool config
    tool_config = None
    if req.tools:
        tool_config = types.ToolConfig(
            function_calling_config=types.FunctionCallingConfig(mode="AUTO")
        )

    return types.GenerateContentConfig(
        system_instruction=system_instruction,
        thinking_config=types.ThinkingConfig(thinking_level=thinking_level),
        tools=tools or None,
        tool_config=tool_config,
        temperature=req.temperature,
        max_output_tokens=req.effective_max_tokens,
    )
