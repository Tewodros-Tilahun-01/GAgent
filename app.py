import os
import time
import requests
from langgraph.errors import GraphRecursionError

from agent import MAX_TOOL_CALLS, run_agent

DEFAULT_API_URL = "https://agents-course-unit4-scoring.hf.space"

# --- Agent wrapper ---
class BasicAgent:
    def __init__(self):
        print("BasicAgent initialized.")

    def __call__(self, question: str, task_id: str | None = None) -> str:
        try:
            return run_agent(question, task_id=task_id)
        except GraphRecursionError:
            return (
                "I could not complete this request because I reached the "
                f"{MAX_TOOL_CALLS}-step tool limit."
            )

def run_and_submit_all(username: str, space_id: str):
    api_url = DEFAULT_API_URL
    questions_url = f"{api_url}/questions"
    submit_url = f"{api_url}/submit"

    agent = BasicAgent()
    agent_code = f"https://huggingface.co/spaces/{space_id}/tree/main"
    print(f"Code link: {agent_code}")

    response = requests.get(questions_url, timeout=15)
    response.raise_for_status()
    questions_data = response.json()
    print(f"Fetched {len(questions_data)} questions.")

    answers_payload = []
    for item in questions_data:
        task_id = item.get("task_id")
        question_text = item.get("question")
        if not task_id or question_text is None:
            continue
        submitted_answer = agent(question_text, task_id=task_id)
        # Ensure the answer is a plain string, not a list or dict
        if not isinstance(submitted_answer, str):
            submitted_answer = str(submitted_answer)
        answers_payload.append({"task_id": task_id, "submitted_answer": submitted_answer})
        print(f"{task_id}: {submitted_answer}")
        time.sleep(30) 

    submission_data = {
        "username": username.strip(),
        "agent_code": agent_code,
        "answers": answers_payload,
    }

    print(f"Submitting {len(answers_payload)} answers...")
    response = requests.post(submit_url, json=submission_data, timeout=60)
    response.raise_for_status()
    result_data = response.json()
    print(
        f"Submission Successful!\n"
        f"User: {result_data.get('username')}\n"
        f"Score: {result_data.get('score')}% "
        f"({result_data.get('correct_count')}/{result_data.get('total_attempted')} correct)\n"
        f"Message: {result_data.get('message')}"
    )

if __name__ == "__main__":
    MY_USERNAME = "teddy3232"           # your HF username
    MY_SPACE_ID = "teddy3232/GALA_AGENT"  # owner/space-name of your Static Space
    run_and_submit_all(MY_USERNAME, MY_SPACE_ID)
