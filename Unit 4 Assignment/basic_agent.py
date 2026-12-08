import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(MODEL)

model = AutoModelForCausalLM.from_pretrained(
    MODEL, dtype=torch.float32, device_map="cpu"
)


# Finding the agent
def decide_action(task):
    task = task.lower()
    if "write" in task or "create" in task:
        return "write"
    elif "debug" in task or "fix" in task or "error" in task or "verify" in task:
        return "debug"
    else:
        return "unknown"


def write_code(task):
    print("Writer Agent: Writing code for ", task)
    messages = [
        {"role": "system", "content": "You are an expert Python programmer."},
        {"role": "user", "content": task},
    ]
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )
    print(inputs["input_ids"].shape)
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=300,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    print("Generated token shape:", outputs.shape)
    input_length = inputs["input_ids"].shape[-1]
    generated_tokens = outputs[0][input_length:]
    response = tokenizer.decode(generated_tokens, skip_special_tokens=True)
    # print("\n=== WRITER AGENT OUTPUT ===\n")
    # print(response)
    return response


def debug_code(task):
    print("\nDebug Agent: Debugging the given code ")
    messages = [
        {
            "role": "system",
            "content": (
                "You are a careful Python debugging agent. "
                "Your responsibility is to identify genuine bugs, "
                "not to invent unnecessary improvements. "
                "If no changes required then say 'code has no bugs'"
            ),
        },
        {"role": "user", "content": task},
    ]
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )
    print(inputs["input_ids"].shape)
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=300,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    print("Generated token shape:", outputs.shape)
    print("\n")
    input_length = inputs["input_ids"].shape[-1]
    generated_tokens = outputs[0][input_length:]
    response = tokenizer.decode(generated_tokens, skip_special_tokens=True)
    # print("\n=== DEBUGGING AGENT OUTPUT ===\n")
    # print(response)
    return response


def needs_correction(debugger_output):
    debugger_output = debugger_output.strip().lower()
    if debugger_output == "the code has no bugs." or debugger_output == "no_bugs_found":
        return False
    else:
        return True


# Getting the input from the user
task = input("Enter your task: ")

action = decide_action(task)
print("Selected action:", action)

# Selecting the Agent
""" if action == "write":
    writer_output = write_code(task)
    print(writer_output)

    debugger_output = debug_code(writer_output)

    if needs_correction(debugger_output):
        print(debugger_output)
        print("Bugs Fixed")
    else:
        print("No bugs found")

elif action == "debug":
    debugger_output = debug_code(task)
    print(debugger_output)
 """
# Selecting the Agent
if action == "write":

    # Step 1: Writer generates code
    writer_output = write_code(task)

    print("\n########### ORIGINAL CODE ###########")
    print(writer_output)

    # Step 2: Debugger analyzes generated code
    debugger_output = debug_code(writer_output)

    print("\n########### DEBUGGER REPORT ###########")
    print(debugger_output)

    # Step 3: Check whether correction is needed
    if needs_correction(debugger_output):

        print("\nBugs detected. Sending feedback to Writer Agent...")

        # Step 4: Prepare correction request
        correction_task = f"""
        Original user request:
        {task}

        Original code:
        {writer_output}

        Debugger feedback:
        {debugger_output}

        Fix the bugs reported by the Debugger Agent.
        Preserve the original requirements.
        Return the corrected Python code.
        """

        # Step 5: Writer attempts to correct the code
        corrected_code = write_code(correction_task)

        print("\n########### CORRECTED CODE ###########")
        print(corrected_code)

        # Step 6: Debugger checks the corrected code
        final_debug_output = debug_code(corrected_code)

        print("\n########### FINAL DEBUGGER REPORT ###########")
        print(final_debug_output)

        if needs_correction(final_debug_output):
            print("\nSome issues may still remain.")
        else:
            print("\nNo bugs reported in the corrected code.")

    else:
        print("\nNo bugs found. Original code retained.")

elif action == "debug":

    debugger_output = debug_code(task)

    print("\n########### DEBUGGER REPORT ###########")
    print(debugger_output)

    if needs_correction(debugger_output):

        correction_task = f"""
        Original code or debugging request:
        {task}

        Debugger feedback:
        {debugger_output}

        Fix the reported bugs and return corrected Python code.
        """

        corrected_code = write_code(correction_task)

        print("\n########### CORRECTED CODE ###########")
        print(corrected_code)

    else:
        print("\nNo bugs found.")

else:
    print(
        "\nCouldn't find the action, kindly use words like 'write', 'create', 'debug' or 'fix' "
    )
    print("\nCan you rephrase the prompt?")
