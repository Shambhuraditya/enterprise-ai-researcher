from researcher_logic import app

def main():
    print("\n🚀 SHAMBHURADITYA'S ENTERPRISE RESEARCHER ACTIVE")
    while True:
        user_msg = input("\nUser: ")
        if user_msg.lower() in ["exit", "q"]: break

        for event in app.stream({"messages": [("user", user_msg)]}, stream_mode="values"):
            msg = event["messages"][-1]
            if msg.content and not msg.tool_calls:
                print(f"\nAssistant: {msg.content}")

if __name__ == "__main__":
    main()