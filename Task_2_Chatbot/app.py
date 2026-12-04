from chatbot import get_bot_response


def main():
    """Run the terminal-based rule-based chatbot."""
    print("========================================")
    print("   Welcome to RuleBot (CODSOFT Task 2)  ")
    print("========================================")
    print("Bot: Hi! I am RuleBot. Ask me anything, or type 'bye' to exit.\n")

    while True:
        try:
            # Read user input from the terminal
            user_input = input("You: ")
        except (KeyboardInterrupt, EOFError):
            print("\nBot: Goodbye! Have a great day ahead.")
            break

        # Handle empty or whitespace-only input
        if not user_input.strip():
            print("Bot: Please type a message so I can respond.\n")
            continue

        # Get the rule-based response and print it
        bot_reply = get_bot_response(user_input)
        print(f"Bot: {bot_reply}\n")

        # Exit the loop if the user said goodbye
        cleaned = (
            user_input.strip()
            .lower()
            .replace("?", "")
            .replace("!", "")
            .replace(".", "")
            .replace(",", "")
        )
        words = cleaned.split()
        if (
            "bye" in words
            or "goodbye" in words
            or "exit" in words
            or "quit" in words
            or "see you" in cleaned
        ):
            break


if __name__ == "__main__":
    main()
