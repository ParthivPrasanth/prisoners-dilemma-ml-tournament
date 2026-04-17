import os
import shutil
from typing import Dict

def validate_directory(path: str, max_dir_size: int, max_file_size: int, allowed_exts: set) -> tuple:
    """
    Validates a directory returning (is_valid, error_reason).
    Checks total size, individual file sizes, and file extensions.
    Ignores __pycache__ and compiled/temporary artifacts.
    """
    total_size = 0
    ignored_patterns = ["__pycache__", ".pytest_cache", ".git", ".ipynb_checkpoints"]
    ignored_exts = {".pyc", ".pyo", ".pyd"}

    for dirpath, dirnames, filenames in os.walk(path):
        # Prune ignored directories in-place to prevent os.walk from entering them
        dirnames[:] = [d for d in dirnames if d not in ignored_patterns]
        
        for f in filenames:
            ext = os.path.splitext(f)[1].lower()
            
            # Skip compiled artifacts or temporary files
            if ext in ignored_exts or f.startswith("."):
                continue

            if ext not in allowed_exts:
                return False, f"Disallowed file type: {f}"
                
            fp = os.path.join(dirpath, f)
            if not os.path.islink(fp):
                f_size = os.path.getsize(fp)
                if f_size > max_file_size:
                    return False, f"File {f} exceeds {max_file_size // 1_000_000}MB limit"
                total_size += f_size
                
    if total_size > max_dir_size:
        return False, f"Directory exceeds {max_dir_size // 1_000_000}MB limit (is {total_size // 1_000_000}MB)"
        
    return True, ""

# FIX 6: Extended list of suspicious patterns for static pre-screening
_SUSPICIOUS_PATTERNS = [
    # Path traversal
    "../", "..\\/", "..\\",
    # Import bypass attempts
    "__import__", "importlib", "ctypes", "winreg",
    # Process/shell execution
    "subprocess", "os.system", "os.popen", "os.exec",
    # Network access
    "socket", "urllib", "requests", "http.client",
    # Introspection escapes
    "__subclasses__", "__globals__", "__builtins__",
]

_MAX_DIR_SIZE_BYTES = 100_000_000   # 100 MB per team directory
_MAX_FILE_SIZE_BYTES = 50_000_000   # 50 MB per individual file
_ALLOWED_EXTENSIONS = {".py", ".pkl", ".json", ".npz", ".pt", ".h5"}


def load_agent_filepaths(submissions_dir: str) -> Dict[str, str]:
    """
    Returns a dictionary mapping team_id -> team_directory_path.
    Expects submissions_dir to contain subfolders per team:
      submissions/<team_id>/my_agent.py

    FIX 6: Performs improved static screening before accepting any submission.
    Automatically copies sandbox/agent_runner.py into each team's directory.
    """
    teams = {}
    if not os.path.exists(submissions_dir):
        return teams

    runner_src = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "agent_runner.py")
    )

    for team_id in os.listdir(submissions_dir):
        team_dir = os.path.join(submissions_dir, team_id)
        if not os.path.isdir(team_dir):
            continue

        agent_file = os.path.join(team_dir, "my_agent.py")
        if not os.path.exists(agent_file):
            continue

        # Deep validation guard (total size, file size, extensions)
        is_valid, reason = validate_directory(
            team_dir, 
            _MAX_DIR_SIZE_BYTES, 
            _MAX_FILE_SIZE_BYTES, 
            _ALLOWED_EXTENSIONS
        )
        if not is_valid:
            print(f"  [Loader] [REJECTED] {team_id}: {reason}")
            continue
        # Static source screening for known bypass patterns
        with open(agent_file, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()

        flagged = [p for p in _SUSPICIOUS_PATTERNS if p in content]
        if flagged:
            print(f"  [Loader] WARNING: Flagging {team_id} - suspicious patterns detected: "
                  f"{flagged}\n"
                  f"           (These are blocked at runtime anyway, but removing "
                  f"them makes your agent cleaner.)")
            # NOTE: We warn but do NOT hard-reject here — the sandbox
            # is the real defence. This is defence-in-depth only.

        # Inject the sandbox runner into the team's directory
        dest_runner = os.path.join(team_dir, "agent_runner.py")
        if os.path.exists(runner_src):
            shutil.copy2(runner_src, dest_runner)

        teams[team_id] = os.path.abspath(team_dir)

    return teams
