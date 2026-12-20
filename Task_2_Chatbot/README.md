# CODSOFT Internship – Task 2: Chatbot with Rule-Based Responses

> Implements **CodSoft AI Internship Catalog Task 1: Chatbot with Rule-Based Responses** (located in `Task_2_Chatbot/`).

## Project Description
A simple terminal-based rule-based chatbot built with pure Python. It responds to user messages using predefined `if-elif-else` rules and basic keyword matching without using machine learning, web frameworks, or external AI APIs.

## Objective
To understand basic Natural Language Processing (NLP) concepts—such as text cleaning, lowercasing, and keyword matching—and how a chatbot manages user-bot conversations in the terminal.

## Technologies Used
- **Python 3** (standard library only: `input()`, `print()`, string operations, `if-elif-else` statements, and `datetime`)

## Features & Supported Conversation Categories
1. **Greetings:** Responds to *Hi*, *Hello*, *Hey*, *Good morning*, *Good afternoon*, *Good evening*.
2. **Introduction:** Answers *What is your name?*, *Who are you?*, *Tell me about yourself*, *What are you?*.
3. **About / Help:** Explains what the chatbot can do (*What can you do?*, *How can you help?*, *Features*, *Help*).
4. **Time and Date:** Displays the current date and time using Python's `datetime` module.
5. **General Questions:** Answers predefined questions (*How are you?*, *What is CODSOFT?*, *Who created you?*, *Tell me a joke*, *Weather*).
6. **Programming (Python):** Explains basic Python concepts (*Python*, *variables*, *loops*, *functions*, *lists*).
7. **Thank You:** Responds politely to *Thank you*, *Thanks*, *Thx*.
8. **Goodbye:** Handles *Bye*, *Goodbye*, *Exit*, *Quit*, *See you* and exits the chat.
9. **Unknown & Empty Input Handling:** Prompts on empty input, handles extra spaces and mixed case, and returns a helpful default message for unrecognized queries.

## Project Folder Structure
```text
Task_2_Chatbot/
├── chatbot.py
├── app.py
├── requirements.txt
└── README.md
```

## Installation / Setup Instructions
1. Ensure **Python 3** is installed:
   ```bash
   python3 --version
   ```
2. Navigate to the project folder:
   ```bash
   cd Task_2_Chatbot
   ```
3. No external packages are required (this project uses only Python's built-in standard library).

## Command to Run the Chatbot
```bash
python3 chatbot.py
```

## Usage Instructions
1. Run `python3 chatbot.py` (or `python3 app.py` for the alternative runner) from inside `Task_2_Chatbot/`.
2. Type a message at the `You:` prompt and press **Enter**.
3. Type `bye`, `goodbye`, `exit`, `quit`, or `see you` (or press `Ctrl+C` / `Ctrl+D`) to end the conversation.

## Sample Input / Output
```text
================================
   Welcome to RuleBot!
================================
Type 'bye', 'exit', or 'quit' to end the chat.

You: Hello!
RuleBot: Hello! Nice to meet you. How can I help you today?

You: What is your name?
RuleBot: I am RuleBot, a simple rule-based chatbot built with Python for CODSOFT Task 2.

You: What is the time?
RuleBot: The current time is 07:48 PM.

You: What is a loop in Python?
RuleBot: Loops in Python (`for` and `while`) let you repeat a block of code multiple times.

You: Thanks!
RuleBot: You're welcome! Let me know if you need help with anything else.

You: bye
RuleBot: Goodbye! Have a great day ahead.
```

## Troubleshooting
- **`python3: command not found`:** On Windows, try `python chatbot.py` or `py chatbot.py` instead of `python3 chatbot.py`.
- **`ModuleNotFoundError: No module named 'chatbot'` when running `app.py`:** Make sure you `cd Task_2_Chatbot` before running `python3 app.py`.
- **Unexpected fallback response:** RuleBot uses predefined keyword matching (`if-elif-else`). Try phrasing your question with supported keywords (e.g., `time`, `date`, `Python`, `variable`, `loop`, `function`, `list`, `joke`, `help`).

