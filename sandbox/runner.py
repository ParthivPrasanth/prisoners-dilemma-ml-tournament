import subprocess
import json
import os
import sys
import threading
import time

class AgentLoadError(RuntimeError):
    pass

class PersistentAgentRunner:
    def __init__(self, team_dir: str, agent_id: str, timeout: float = 5.0, max_memory_mb: int = 512, reset_interval: int = 50):
        self.team_dir = team_dir
        self.agent_id = agent_id
        self.timeout = timeout
        self.max_memory_mb = max_memory_mb
        self.reset_interval = reset_interval
        self.process = None
        self.calls_since_reset = 0
        self._start_process()

    def _start_process(self):
        if self.process:
            self.close()

        runner_path = "agent_runner.py"
        if not os.path.exists(os.path.join(self.team_dir, runner_path)):
            self.process = None
            return

        # Enforce CPU execution to ensure fairness
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        env["TF_CPP_MIN_LOG_LEVEL"] = "3"
        env["OMP_NUM_THREADS"] = "1"

        self.process = subprocess.Popen(
            [sys.executable, "-u", runner_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=self.team_dir,
            env=env,
            bufsize=1
        )
        self.calls_since_reset = 0

        try:
            # Read lines until READY is found — agents may print() inside initialize()
            # (e.g. model-loaded messages). Those lines are benign and must be skipped.
            deadline = time.time() + self.timeout * 2.0
            ready_found = False
            last_line = ""
            while time.time() < deadline:
                remaining = deadline - time.time()
                if remaining <= 0:
                    break
                line = self._read_with_timeout(remaining)
                if not line:
                    break  # process died or pipe closed
                last_line = line
                if "READY" in line:
                    ready_found = True
                    break

            if not ready_found:
                stdout_data, stderr_data = "", ""
                try:
                    stdout_data, stderr_data = self.process.communicate(timeout=0.5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    stdout_data, stderr_data = self.process.communicate()
                raise AgentLoadError(
                    f"Agent '{self.agent_id}' failed to initialize. "
                    f"last_stdout: {last_line!r} stderr: {stderr_data}"
                )
        except TimeoutError:
            self.close()
            raise AgentLoadError(f"Agent '{self.agent_id}' timed out during initialization.")

    def _read_with_timeout(self, timeout: float) -> str:
        result = [None]
        err = [None]

        def worker():
            try:
                result[0] = self.process.stdout.readline()
            except Exception as e:
                err[0] = e

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        t.join(timeout)

        if t.is_alive():
            raise TimeoutError()
        if err[0]:
            raise err[0]
        return result[0]

    def _check_memory(self):
        if not self.process or self.process.poll() is not None:
            return False
            
        try:
            import psutil
            ps = psutil.Process(self.process.pid)
            mem_mb = ps.memory_info().rss / 1_048_576
            if mem_mb > self.max_memory_mb:
                return True
        except Exception:
            pass
        return False

    def close(self):
        if self.process:
            try:
                self.process.kill()
                self.process.communicate(timeout=0.5)
            except Exception:
                pass
            self.process = None

    def __call__(self, state: dict, raise_on_error: bool = False) -> str:
        if not self.process:
            return "COOPERATE"

        self.calls_since_reset += 1
        if self.calls_since_reset > self.reset_interval:
            self._start_process()

        input_data = json.dumps(state) + "\n"
        
        try:
            self.process.stdin.write(input_data)
            self.process.stdin.flush()
        except Exception as e:
            if raise_on_error:
                raise AgentLoadError(f"Agent '{self.agent_id}' pipe broken: {e}")
            self._start_process()
            return "COOPERATE"

        try:
            raw_output = self._read_with_timeout(self.timeout)
            
            if not raw_output:
                if raise_on_error:
                    _, stderr_data = "", ""
                    if self.process.poll() is not None:
                        _, stderr_data = self.process.communicate(timeout=0.5)
                    raise AgentLoadError(f"Agent '{self.agent_id}' died unexpectedly: {stderr_data}")
                self._start_process()
                return "COOPERATE"
                
            if self._check_memory():
                msg = f"Agent '{self.agent_id}' exceeded {self.max_memory_mb}MB memory limit."
                print(f"  [Sandbox] !! {msg}")
                self.close()
                if raise_on_error:
                    raise AgentLoadError(msg)
                self._start_process()
                return "COOPERATE"

            action = raw_output.strip().upper()
            if action in ("COOPERATE", "DEFECT", "IGNORE"):
                return action
                
            if raise_on_error:
                raise AgentLoadError(f"Agent '{self.agent_id}' produced invalid output: {raw_output.strip()}")
            return "COOPERATE"

        except TimeoutError:
            msg = f"Agent '{self.agent_id}' timed out during execution."
            print(f"  [Sandbox] !! {msg}")
            self.close()
            raise TimeoutError("Agent timed out")
