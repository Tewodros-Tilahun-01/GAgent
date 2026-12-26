"""Execute Python code safely in a sandboxed environment."""

import os
import subprocess
from pathlib import Path

from langchain_core.tools import tool


DOCKER_IMAGE = os.getenv("PYTHON_SANDBOX_IMAGE", "python:3.12-slim")


@tool
def python_executor(file_name: str) -> str:
    """Execute a Python file in an isolated Docker container.
    
    Args:
        file_name: Path to an EXISTING .py file, such as a downloaded task attachment.
            Do not invent file names. Only use this tool if a .py file was provided.
    
    Returns:
        The stdout output from the Python execution, or an error message.
    """
    # Try to find the file
    file_path = Path(file_name)
    if not file_path.exists():
        possible_paths = [
            Path.cwd() / file_name,
            Path.cwd() / "attachments" / file_name,
            Path.cwd() / "files" / file_name,
        ]
        for path in possible_paths:
            if path.exists():
                file_path = path
                break
        else:
            return f"Error: Python file '{file_name}' not found."
    
    try:
        # Pass the script as a read-only mount and invoke Python directly.
        # No shell is used, and the container has no network access.
        command = [
            "docker", "run", "--rm",
            "--network", "none",
            "--read-only",
            "--tmpfs", "/tmp:rw,nosuid,nodev,noexec,size=64m",
            "--memory", "256m",
            "--cpus", "1",
            "--pids-limit", "64",
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--mount", f"type=bind,src={file_path},dst=/sandbox/script.py,readonly",
            "--workdir", "/sandbox",
            DOCKER_IMAGE,
            "python", "-B", "/sandbox/script.py",
        ]
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=30,
        )
        
        # Combine stdout and stderr
        output = result.stdout
        if result.stderr:
            output += f"\n--- stderr ---\n{result.stderr}"
        
        if result.returncode != 0:
            return f"Python execution failed (exit code {result.returncode}):\n{output}"
        
        if not output.strip():
            return "Python code executed successfully but produced no output."
        
        return output.strip()
        
    except subprocess.TimeoutExpired:
        return "Error: Python execution timed out (30 second limit)."
    except FileNotFoundError:
        return "Error: Docker is not installed or is not available on PATH."
    except Exception as exc:
        return f"Error executing Python code: {exc}"
