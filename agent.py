# pip install openai pydantic python-dotenv
import os, json, math, ast, operator, re, glob
from typing import Any, Dict, List, Callable
from dataclasses import dataclass
from pydantic import BaseModel, Field
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()  # ensure OPENAI_API_KEY is available before creating the client

# ---------------------------
# 1) Tool registry
# ---------------------------
@dataclass
class Tool:
    name: str
    description: str
    schema: Dict[str, Any]
    func: Callable[[Dict[str, Any]], Dict[str, Any]]

TOOLS: Dict[str, Tool] = {}

def register_tool(tool: Tool):
    TOOLS[tool.name] = tool

# --- Safe calculator (AST-based) ---
_ALLOWED_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub,
    ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
    ast.UAdd: operator.pos, ast.USub: operator.neg,
}

def _eval_expr(node):
    if isinstance(node, ast.Num):  # Python <=3.7
        return node.n
    if isinstance(node, ast.Constant):  # Python 3.8+
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("Only numeric constants allowed.")
    if isinstance(node, ast.BinOp):
        left = _eval_expr(node.left)
        right = _eval_expr(node.right)
        op = _ALLOWED_OPS.get(type(node.op))
        if not op:
            raise ValueError(f"Operation {type(node.op).__name__} not allowed.")
        return op(left, right)
    if isinstance(node, ast.UnaryOp):
        operand = _eval_expr(node.operand)
        op = _ALLOWED_OPS.get(type(node.op))
        if not op:
            raise ValueError(f"Unary operation {type(node.op).__name__} not allowed.")
        return op(operand)
    if isinstance(node, ast.Expr):
        return _eval_expr(node.value)
    raise ValueError("Invalid expression.")

def safe_calculate(expression: str) -> float:
    # Relaxed numeric filter; converts ^ to ** for power
    expr = expression.replace("^", "**")
    tree = ast.parse(expr, mode="eval")
    return _eval_expr(tree.body)

def calc_tool(args: Dict[str, Any]) -> Dict[str, Any]:
    expr = args.get("expression", "")
    value = safe_calculate(expr)
    return {"result": value, "expression": expr}

register_tool(Tool(
    name="calc",
    description="Evaluate safe arithmetic expressions. Supports + - * / // % and ^ for power.",
    schema={
        "type": "object",
        "properties": {
            "expression": {"type": "string", "description": "Math expression, e.g., (3^2 + 5)/2"}
        },
        "required": ["expression"]
    },
    func=calc_tool
))

# --- Simple local text search (no internet) ---
def search_files_tool(args: Dict[str, Any]) -> Dict[str, Any]:
    pattern = args.get("query", "")
    folder = args.get("folder", "./")
    max_hits = int(args.get("max_hits", 5))
    hits = []
    for path in glob.glob(os.path.join(folder, "**/*.txt"), recursive=True):
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
            if pattern.lower() in text.lower():
                idx = text.lower().index(pattern.lower())
                snippet = text[max(0, idx-80): idx+80]
                hits.append({"file": path, "snippet": snippet})
                if len(hits) >= max_hits:
                    break
        except Exception:
            continue
    return {"query": pattern, "hits": hits}

register_tool(Tool(
    name="search_files",
    description="Keyword search in local .txt files (recursive). Useful for retrieving facts from local notes.",
    schema={
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "folder": {"type": "string", "default": "./"},
            "max_hits": {"type": "integer", "default": 5}
        },
        "required": ["query"]
    },
    func=search_files_tool
))

# ---------------------------
# 2) Agent I/O schemas
# ---------------------------
class DraftAnswer(BaseModel):
    reasoning_summary: str = Field(default="", max_length=300)
    answer: str = Field(default="")

# ---------------------------
# 3) LLM helper
# ---------------------------
client = OpenAI()  # expects OPENAI_API_KEY from environment

SYSTEM_PROMPT = """You are an autonomous assistant that plans, uses tools, and reflects briefly.
- When helpful, call tools to get accurate data.
- Keep 'reasoning_summary' short and high-level (do not reveal private chain-of-thought).
- Prefer correctness; do not fabricate tools or file paths.
- If confidence is low, say what is uncertain and why."""

def tool_specs_for_openai():
    specs = []
    for t in TOOLS.values():
        specs.append({
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.schema
            }
        })
    return specs

def chat_once(messages, tools=None):
    return client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        tools=tools or tool_specs_for_openai(),
        tool_choice="auto",
        temperature=0.2,
    )

# ---------------------------
# Helpers for tolerant reflection parsing
# ---------------------------
def _ci_get(d: dict, keys):
    """Case-insensitive key fetch with synonyms."""
    if not isinstance(d, dict):
        return None
    lk = {k.lower(): k for k in d.keys()}
    for k in keys:
        if k.lower() in lk:
            return d[lk[k.lower()]]
    return None

def _to_str(x):
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    return json.dumps(x, ensure_ascii=False)

# ---------------------------
# 4) The loop: Plan → Act → Reflect
# ---------------------------
def run_agent(task: str, max_iters: int = 5, reflect: bool = True) -> Dict[str, Any]:
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task},
    ]
    trace: List[Dict[str, Any]] = []

    for _ in range(max_iters):
        resp = chat_once(messages)
        msg = resp.choices[0].message

        # Tool phase
        if getattr(msg, "tool_calls", None):
            # Build a plain serializable tool_calls payload
            tool_calls_payload = []
            for tc in msg.tool_calls:
                tool_calls_payload.append({
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments or "{}"
                    }
                })
            messages.append({
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": tool_calls_payload
            })

            for tc in msg.tool_calls:
                name = tc.function.name
                args = json.loads(tc.function.arguments or "{}")
                if name not in TOOLS:
                    tool_result = {"error": f"Unknown tool: {name}"}
                else:
                    try:
                        tool_result = TOOLS[name].func(args)
                    except Exception as e:
                        tool_result = {"error": str(e)}
                trace.append({"tool": name, "args": args, "result": tool_result})
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(tool_result, ensure_ascii=False)
                })
            continue  # let the model consume tool observations

        # No tool call → model produced a draft answer
        if msg.content:
            draft = msg.content

            if not reflect:
                return {"final": draft, "trace": trace}

            # Reflection step: ask the model to verify its own answer using the trace
            reflect_messages = messages + [
                {"role": "assistant", "content": draft},
                {"role": "system", "content":
                 "Reflect briefly: if any step seems questionable or missing evidence, fix it. "
                 "Return a pure JSON object with keys exactly 'reasoning_summary' and 'answer'. No markdown."}
            ]

            try:
                reflect_resp = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=reflect_messages,
                    response_format={"type": "json_object"},
                    temperature=0.2
                )
                raw = reflect_resp.choices[0].message.content or "{}"
                try:
                    obj = json.loads(raw)
                except Exception:
                    obj = {}
            except Exception:
                obj = {}

            ans = _ci_get(obj, ["answer", "final", "output", "result", "response"]) or draft
            rs  = _ci_get(obj, ["reasoning_summary", "summary", "notes", "why"]) or "Verified once."

            validated = DraftAnswer(reasoning_summary=_to_str(rs), answer=_to_str(ans))
            return {"final": validated.answer, "reasoning_summary": validated.reasoning_summary, "trace": trace}

    # If we exit the loop without a final message:
    return {"final": "I couldn't finish within the iteration limit.", "trace": trace}

# ---------------------------
# 5) Demo
# ---------------------------
if __name__ == "__main__":
    # Example 1: Forces tool-use (calculator)
    task1 = "Compute (23^2 + 19*4 - 7) / 3. Give the numeric answer."
    result1 = run_agent(task1)
    print("\n=== DEMO 1 ===")
    print("Answer:", result1["final"])
    if "reasoning_summary" in result1:
        print("Reasoning:", result1["reasoning_summary"])
    print("Trace:", json.dumps(result1["trace"], indent=2))

    # Example 2: Local search + math (create a small notes.txt in ./demo_docs first to see hits)
    task2 = "what is computer ./demo_docs, then sum 1200 + 340. Show steps briefly."
    result2 = run_agent(task2)
    print("\n=== DEMO 2 ===")
    print("Answer:", result2["final"])
    if "reasoning_summary" in result2:
        print("Reasoning:", result2["reasoning_summary"])
    print("Trace:", json.dumps(result2["trace"], indent=2))
