import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "mwi_dataset"

DB_PATH     = DATA / "database" / "mwi_enterprise.db"
LOGS_DIR    = DATA / "logs"
DOCS_DIR    = DATA / "documents"
EMAILS_PATH = DATA / "emails" / "emails.json"
SLACK_DIR   = DATA / "slack"

OPENAI_API_KEY    = os.getenv("OPENAI_API_KEY")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
