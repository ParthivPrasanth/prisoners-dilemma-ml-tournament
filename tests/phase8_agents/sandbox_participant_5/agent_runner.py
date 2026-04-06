import sys
import json
import importlib.util
import builtins

def main():
    # 1. Read JSON state from stdin
    raw_input = builtins.input()
    try:
        state = json.loads(raw_input)
    except Exception as e:
        sys.stderr.write(f"JSON_ERR: {e}\n")
        print("COOPERATE")
        return

    # 2. Dynamically load the participant's module
    agent_file = "my_agent.py"
    try:
        spec = importlib.util.spec_from_file_location("participant_agent", agent_file)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except Exception as e:
        sys.stderr.write(f"LOAD_ERR: {e}\n")
        print("COOPERATE")
        return

    # 3. Validate the decide function exists
    if not hasattr(module, "decide"):
        sys.stderr.write("NO_DECIDE_ERR\n")
        print("COOPERATE")
        return

    # 4. Execute the agent's decide function
    try:
        action = module.decide(state)
        print(str(action).strip())
    except Exception:
        print("COOPERATE")

if __name__ == "__main__":
    main()
