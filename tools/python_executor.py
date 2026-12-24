"""Execute Python code safely in a sandboxed environment."""

import subprocess
import tempfile
from pathlib import Path
from langchain_core.tools import tool


@tool
def python_executor(file_name: str) -> str:
    """Execute a Python file and return its output.
    
    Args:
        file_name: Name of the Python file to execute (e.g., 'script.py' or 'task_id.py')
    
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
        # Read the code
        code = file_path.read_text(encoding="utf-8")
        
        # Execute in a sandboxed subprocess with timeout
        result = subprocess.run(
            ["python3", "-c", code],
            capture_output=True,
            text=True,
            timeout=30,  # 30 second timeout
            cwd=tempfile.gettempdir(),  # Run in temp directory
            env={"PYTHONPATH": ""},  # Minimal environment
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
    except Exception as exc:
        return f"Error executing Python code: {exc}"
