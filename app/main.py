import argparse
import json
import os
import sys

from openai import OpenAI

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")

Read = {
    "type": "function",
    "function": {
        "name": "Read",
        "description": "Read and return the contents of the file",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path":{
                    "type": "string",
                    "description": "The path to the file to read"
                }
            },
            "required": ["file_path"]
        }
    }
}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    chat = client.chat.completions.create(
        model="anthropic/claude-haiku-4.5",
        messages=[{"role": "user", "content": args.p}],
        tools=[Read],
    )

    if not chat.choices or len(chat.choices) == 0:
        raise RuntimeError("no choices in response")

    # You can use print statements as follows for debugging, they'll be visible when running tests.
    print("Logs from your program will appear here!", file=sys.stderr)

    message = chat.choices[0].message
    tool_calls = message.tool_calls or []

    if tool_calls:
        tool_call = tool_calls[0]
        function_name = tool_call.function.name
        arguments = json.loads(tool_call.function.arguments or "{}")

        if function_name != "Read":
            raise RuntimeError(f"unsupported tool: {function_name}")

        file_path = arguments["file_path"]
        with open(file_path, "r", encoding="utf-8") as f:
            file_contents = f.read()

        # Print raw file contents to stdout for the Read tool response.
        sys.stdout.write(file_contents)
        return

    print(message.content)


if __name__ == "__main__":
    main()
