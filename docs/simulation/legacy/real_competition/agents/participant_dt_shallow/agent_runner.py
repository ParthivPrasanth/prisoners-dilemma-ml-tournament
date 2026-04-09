import sys
import json
import importlib.util
import builtins
import types

def main():
    # 1. Dynamically load the participant's module
    agent_file = "my_agent.py"
    try:
        spec = importlib.util.spec_from_file_location("participant_agent", agent_file)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except Exception as e:
        sys.stderr.write(f"LOAD_ERR: {e}\n")
        print("COOPERATE")
        sys.exit(1)

    # 2. Validate the decide function exists
    if not hasattr(module, "decide"):
        sys.stderr.write("NO_DECIDE_ERR\n")
        print("COOPERATE")
        sys.exit(1)

    # 3. Call initialize hook if present (load model weights here)
    if hasattr(module, "initialize"):
        try:
            module.initialize()
        except Exception as e:
            sys.stderr.write(f"INIT_ERR: {e}\n")
            print("COOPERATE")
            sys.exit(1)

    # 4. Snapshot clean globals for context rebinding (Stateless Wrapper)
    # We copy all initialized parameters and utilities out 
    clean_globals = {}
    for k, v in module.__dict__.items():
        if k != 'decide':
            clean_globals[k] = v

    original_decide = module.decide

    # 5. Native REPL Process Loop
    # Signal readiness to the parent process Engine
    print("READY")
    sys.stdout.flush()

    while True:
        try:
            raw_input = sys.stdin.readline()
            if not raw_input:
                break
            
            state = json.loads(raw_input)
            
            # Rebind execution context to essentially zero-out any new global assignments
            isolated_globals = dict(clean_globals)
            isolated_decide = types.FunctionType(
                original_decide.__code__, 
                isolated_globals, 
                original_decide.__name__, 
                original_decide.__defaults__, 
                original_decide.__closure__
            )

            action = isolated_decide(state)
            print(str(action).strip())
            sys.stdout.flush()
        except Exception as e:
            # We must fail gracefully so tournament doesn't crash
            sys.stderr.write(f"RUNTIME_ERR: {e}\n")
            print("COOPERATE")
            sys.stdout.flush()

if __name__ == "__main__":
    main()
