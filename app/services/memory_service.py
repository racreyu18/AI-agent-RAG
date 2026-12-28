
class ConversationMemory:

    def __init__(self, max_messages: int = 10):
        self.max_messages = max_messages
        self.sessions = {}

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str
    ):

        if session_id not in self.sessions:
            self.sessions[session_id] = []

        self.sessions[session_id].append({
            "role": role,
            "content": content
        })

        # Keep only the latest messages
        self.sessions[session_id] = (
            self.sessions[session_id][-self.max_messages:]
        )

    def get_history(self, session_id: str):

        return self.sessions.get(session_id, [])

    def clear_history(self, session_id: str):

        if session_id in self.sessions:
            del self.sessions[session_id]

        return True


# Create shared conversation memory
conversation_memory = ConversationMemory()
