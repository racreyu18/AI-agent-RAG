
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Application configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

OPENAI_MODEL = os.getenv(
    "OPENAI_MODEL",
    "gpt-5.4-mini"
)

APP_NAME = "AI Knowledge Agent"
APP_VERSION = "1.0.0"


# Validate API key
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY is missing!")
