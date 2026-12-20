from datetime import datetime


def get_bot_response(user_input):
    """Return a rule-based response for the given user message."""
    # Check for empty or whitespace-only input
    if not user_input or not user_input.strip():
        return "Please type a message so I can respond."

    # Convert input to lowercase and remove extra spaces
    cleaned_input = user_input.strip().lower()

    # Remove common punctuation and split into words for exact word matching
    no_punct = (
        cleaned_input.replace("?", "")
        .replace("!", "")
        .replace(".", "")
        .replace(",", "")
    )
    words = no_punct.split()

    # 1. Greetings
    if (
        "hi" in words
        or "hello" in words
        or "hey" in words
        or "good morning" in no_punct
        or "good afternoon" in no_punct
        or "good evening" in no_punct
    ):
        return "Hello! Nice to meet you. How can I help you today?"

    # 2. Goodbye
    elif (
        "bye" in words
        or "goodbye" in words
        or "exit" in words
        or "quit" in words
        or "see you" in no_punct
    ):
        return "Goodbye! Have a great day ahead."

    # 3. Thank You
    elif (
        "thank you" in no_punct
        or "thanks" in words
        or "thank" in words
        or "thx" in words
    ):
        return "You're welcome! Let me know if you need help with anything else."

    # 4. Introduction
    elif (
        "your name" in no_punct
        or "who are you" in no_punct
        or "about yourself" in no_punct
        or "what are you" in no_punct
    ):
        return "I am RuleBot, a simple rule-based chatbot built with Python for CODSOFT Task 2."

    # 5. About / Capabilities
    elif (
        "what can you do" in no_punct
        or "how can you help" in no_punct
        or "features" in words
        or "help" in words
    ):
        return (
            "I can reply to greetings, introduce myself, tell you the current date and time, "
            "answer basic general questions, and explain simple Python concepts!"
        )

    # 6. Time and Date
    elif "time" in words and "date" in words:
        now = datetime.now()
        return f"Current date and time: {now.strftime('%Y-%m-%d %I:%M %p')}"
    elif "time" in words:
        now = datetime.now()
        return f"The current time is {now.strftime('%I:%M %p')}."
    elif "date" in words or "day" in words or "today" in words:
        now = datetime.now()
        return f"Today's date is {now.strftime('%A, %B %d, %Y')}."

    # 7. Programming (Basic Python Questions)
    elif "variable" in words or "variables" in words:
        return "In Python, a variable is a name used to store a value, like `name = 'Alice'` or `age = 20`."
    elif "loop" in words or "loops" in words:
        return "Loops in Python (`for` and `while`) let you repeat a block of code multiple times."
    elif "function" in words or "functions" in words:
        return "A function in Python is a reusable block of code defined using the `def` keyword."
    elif "list" in words or "lists" in words:
        return "A list in Python is an ordered, changeable collection of items written in square brackets, like `[1, 2, 3]`."
    elif "python" in words or "programming" in words or "coding" in words:
        return (
            "Python is a beginner-friendly, high-level programming language known for its clean "
            "and readable syntax. You can ask me about variables, loops, functions, or lists!"
        )

    # 8. Basic General Questions
    elif "how are you" in no_punct or "how r u" in no_punct:
        return "I'm doing great, thank you for asking! How are you?"
    elif "codsoft" in words:
        return "CODSOFT offers hands-on internships where students build practical projects like this chatbot!"
    elif "who created you" in no_punct or "who made you" in no_punct:
        return "I was created as a CODSOFT internship project using Python."
    elif "joke" in words:
        return "Why do programmers prefer dark mode? Because light attracts bugs!"
    elif "weather" in words:
        return "I cannot check live weather because I am a simple offline rule-based chatbot."

    # 9. Unknown Input (Default Response)
    else:
        return (
            "Sorry, I didn't understand that. Try asking about the time, date, "
            "Python basics, or say 'help' to see what I can do."
        )
def _is_exit_command(user_input: str) -> bool:
    """Return True if the user message is a goodbye/exit command."""
    cleaned = (
        user_input.strip()
        .lower()
        .replace("?", "")
        .replace("!", "")
        .replace(".", "")
        .replace(",", "")
    )
    words = cleaned.split()
    return (
        "bye" in words
        or "goodbye" in words
        or "exit" in words
        or "quit" in words
        or "see you" in cleaned
    )


def start_chatbot():
    print("\n================================")
    print("   Welcome to RuleBot!")
    print("================================")
    print("Type 'bye', 'exit', or 'quit' to end the chat.")

    while True:
        try:
            user_input = input("\nYou: ")
        except (KeyboardInterrupt, EOFError):
            print("\nRuleBot: Goodbye! Have a great day ahead.")
            break

        response = get_bot_response(user_input)
        print("RuleBot:", response)

        if _is_exit_command(user_input):
            break


if __name__ == "__main__":
    start_chatbot()
