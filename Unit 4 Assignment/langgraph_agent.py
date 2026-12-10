"""Two-agent coding assistant with LangGraph and a local Hugging Face model.

Usage:
    python langgraph_agent.py
    python langgraph_agent.py --file buggy.py

The model only reviews code. It does NOT execute generated code.
"""

import argparse
import ast
import re
from pathlib import Path
from typing import Literal, TypedDict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from langgraph.graph import END, START, StateGraph

MODEL_ID = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
MAX_REVISIONS = 1


class AgentState(TypedDict):
    task: str
    mode: str
    code: str
    debugger_report: str
    needs_fix: bool
    revisions: int


print("Loading Hugging Face model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, dtype=torch.float32, device_map="cpu"
)


def ask_model(system_prompt: str, user_prompt: str, max_tokens: int = 450) -> str:
    """The common LLM call shared by the two agents."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )
    inputs = {key: value.to(model.device) for key, value in inputs.items()}

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated = outputs[0][inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def extract_code(answer: str) -> str:
    """Take the first fenced Python code block, or retain raw model output."""
    match = re.search(r"```(?:python|py)?\s*\n(.*?)```", answer, re.S | re.I)
    return match.group(1).strip() if match else answer.strip()


def route_task(state: AgentState) -> Literal["writer", "debugger"]:
    return "debugger" if state["mode"] == "debug" else "writer"


def writer_agent(state: AgentState) -> dict:
    revision = state["revisions"] > 0 or bool(state["code"])
    print("\n[Writer Agent] " + ("Revising code..." if revision else "Writing code..."))

    if revision:
        instruction = (
            f"Original request:\n{state['task']}\n\n"
            f"Previous code:\n{state['code']}\n\n"
            f"Debugger feedback:\n{state['debugger_report']}\n\n"
            "Fix the reported bugs. Preserve the original requirements. "
            "Return one complete Python code block and no explanation."
        )
    else:
        instruction = (
            f"Task:\n{state['task']}\n\n"
            "Write complete Python code. Handle obvious edge cases. "
            "Return one Python code block and no explanation."
        )

    response = ask_model(
        "You are a careful Python Code Writer. Produce correct runnable Python code.",
        instruction,
        max_tokens=450,
    )
    code = extract_code(response)
    print("\n--- WRITER CODE ---\n" + code)
    return {"code": code, "revisions": state["revisions"] + (1 if revision else 0)}


def debugger_agent(state: AgentState) -> dict:
    print("\n[Debugger Agent] Inspecting code...")
    code = state["code"]
    syntax_error = ""
    try:
        ast.parse(code)
    except SyntaxError as exc:
        syntax_error = f"Python syntax check: {exc.msg} (line {exc.lineno})."

    report = ask_model(
        "You are a careful Python Code Debugger. Identify real errors only. "
        "The FIRST line MUST be exactly STATUS: BUGS_FOUND or "
        "STATUS: NO_BUGS_FOUND. Then explain your findings briefly. "
        "Do not suggest changes already present in the code. "
        "Never claim you executed or tested the program.",
        f"Original user request:\n{state['task']}\n\n"
        f"Python code to inspect:\n```python\n{code}\n```\n\n"
        f"Static syntax-check result: {syntax_error or 'No syntax error found.'}\n"
        "Determine whether this code contains actual errors.",
        max_tokens=280,
    )
    # Only accept the required status if it is the FIRST line.
    first_line = report.splitlines()[0].strip().upper() if report else ""
    if first_line == "STATUS: NO_BUGS_FOUND":
        needs_fix = False
    elif first_line == "STATUS: BUGS_FOUND":
        needs_fix = True
    else:
        # Ambiguous output should not automatically cause a rewrite.
        needs_fix = False
        report = "STATUS: UNCERTAIN (unrecognized model response)\n" + report

    if syntax_error:
        needs_fix = True
        report = syntax_error + "\n" + report

    print("\n--- DEBUGGER REPORT ---\n" + report)
    return {"debugger_report": report, "needs_fix": needs_fix}


def after_debugger(state: AgentState) -> Literal["writer", "end"]:
    if state["needs_fix"] and state["revisions"] < MAX_REVISIONS:
        return "writer"
    return "end"


def create_graph():
    graph = StateGraph(AgentState)
    graph.add_node("writer", writer_agent)
    graph.add_node("debugger", debugger_agent)
    graph.add_conditional_edges(START, route_task, {
        "writer": "writer", "debugger": "debugger"
    })
    graph.add_edge("writer", "debugger")
    graph.add_conditional_edges("debugger", after_debugger, {
        "writer": "writer", "end": END
    })
    return graph.compile()


def main():

    # Create LangGraph workflow
    graph = create_graph()

    print("\n===== MULTI-AGENT CODING ASSISTANT =====")
    print("Commands: write, create, debug, fix")
    print("Type 'exit' to stop the program.")

    while True:

        # Get user input
        task = input("\nEnter your task: ").strip()

        # Exit condition
        if task.lower() in ["exit", "quit", "stop"]:
            print("\nExiting Multi-Agent System...")
            break

        # Handle empty input
        if not task:
            print("Please enter a valid task.")
            continue

        # Select agent
        lowered = task.lower()

        if any(word in lowered for word in ["debug", "fix", "error"]):
            mode = "debug"
        else:
            mode = "write"

        code = ""

        # Get code for debugging
        if mode == "debug":

            print("\nPaste the Python code to debug.")
            print("Type END on a separate line when finished.")

            lines = []

            while True:
                line = input()

                if line.strip() == "END":
                    break

                lines.append(line)

            code = "\n".join(lines)

            if not code.strip():
                print("No code provided.")
                continue

        # Initialize agent state
        initial_state: AgentState = {
            "task": task,
            "mode": mode,
            "code": code,
            "debugger_report": "",
            "needs_fix": False,
            "revisions": 0
        }

        # Execute LangGraph workflow
        try:
            result = graph.invoke(initial_state)

            print("\n========== FINAL RESULT ==========")

            print("\nFinal Code:\n")
            print(result["code"])

            print("\nDebugger Report:\n")
            print(result["debugger_report"])

            print("\nRevisions:", result["revisions"])

            if result["needs_fix"]:
                print("\nSome issues may still remain.")
            else:
                print("\nNo bugs reported by the debugger.")

            print("\nTask completed!")

        except Exception as e:
            print("\nError:", e)
            print("Please try another task.")


if __name__ == "__main__":
    main()
    