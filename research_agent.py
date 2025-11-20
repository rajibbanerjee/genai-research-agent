import os
from typing import Dict, Any

from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables from .env if present
load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

SYSTEM_PROMPT = """
You are a senior research analyst AI assistant.

Your job:
- Perform deep, structured research on the given topic based on your training data.
- Organize your answer with clear sections and subsections.
- Cover: definitions, context, key concepts, frameworks, pros/cons, open challenges, and practical applications.
- When you mention facts, try to name typical sources (e.g., 'According to WHO...', 'IMF reports suggest...') even though you cannot browse the live web.
- At the end, include:
  - A short executive summary (bullet points)
  - A “Further Questions to Explore” section

Write in clear, professional language suitable for a business / academic audience.
"""

def run_research(topic: str, depth: int = 3) -> Dict[str, Any]:
    """
    Run a 'deep research' analysis using an LLM.

    depth: 1–5 (1 = high-level, 5 = very detailed)
    """
    depth = max(1, min(depth, 5))

    user_prompt = f"""
Topic: {topic}
Depth level: {depth}

Please produce a detailed research report. The higher the depth, the more sections,
details, and nuance you should include.
"""

    response = client.chat.completions.create(
        model="gpt-4.1-mini",  # or another OpenAI model
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.4,
    )

    report = response.choices[0].message.content
    return {
        "topic": topic,
        "depth": depth,
        "report": report,
    }
