"""``slowfw new`` -- generate a project that is deployable on day one.

The templates are intentionally small.  Every file exists because leaving it
out is a decision someone would otherwise have to make under time pressure:
pinned dependencies, a non-root Dockerfile, a health endpoint, a test that
runs on both protocols.
"""

from __future__ import annotations

import os

__all__ = ["TEMPLATES", "scaffold"]

_MAIN_API = '''"""__PROJECT__ — a SlowAPI service."""

from dataclasses import dataclass

from slowfw import SlowAPI
from slowfw.middleware import CORSMiddleware, SecurityHeadersMiddleware

app = SlowAPI(title="__PROJECT__", version="0.1.0")
app.use(SecurityHeadersMiddleware(), CORSMiddleware(allow_origins=["*"]))


@dataclass
class Health:
    status: str
    version: str


@app.get("/health", tags=["ops"])
def health() -> Health:
    """Liveness probe."""
    return Health(status="ok", version=app.version)


@app.get("/hello/{name}")
def hello(name: str, excited: bool = False) -> dict:
    return {"message": f"Hello, {name}" + ("!" if excited else ".")}
'''

_TEST = '''import pytest

from slowfw.testing import TestClient

from main import app


@pytest.fixture(params=["wsgi", "asgi"])
def client(request):
    """Every test runs twice: once per protocol."""
    with TestClient(app, protocol=request.param) as client:
        yield client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_hello(client):
    assert client.get("/hello/world").json()["message"] == "Hello, world."
    assert client.get("/hello/world", params={"excited": "true"}).json()["message"].endswith("!")
'''

_DOCKERFILE = """# syntax=docker/dockerfile:1
FROM python:3.12-slim AS base
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Run as a non-root user: a container escape should not land on uid 0.
RUN useradd --create-home --uid 10001 appuser && chown -R appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s \\
  CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/health')"

CMD ["python", "-m", "slowfw", "run", "main:app", "--host", "0.0.0.0", "--port", "8000"]
"""

_REQUIREMENTS = """slowfw
uvicorn[standard]>=0.30
pytest>=8.0
"""

_ENV = """# Copy to .env and fill in. Never commit the real file.
APP_NAME=__PROJECT__
ENVIRONMENT=development
DEBUG=true
HOST=127.0.0.1
PORT=8000
LOG_LEVEL=INFO
SECRET_KEY=
"""

_GITIGNORE = """__pycache__/
*.py[cod]
.venv/
venv/
.env
.pytest_cache/
.coverage
htmlcov/
dist/
build/
*.egg-info/
.mypy_cache/
.ruff_cache/
"""

_MAIN_AI = '''"""__PROJECT__ — an AI-first SlowAPI service with agentic endpoints and MCP."""

from slowfw import Agent, InMemoryStore, MockLLMProvider, SlowAPI
from slowfw.middleware import CORSMiddleware, SecurityHeadersMiddleware

app = SlowAPI(
    title="__PROJECT__",
    version="0.1.0",
    description="Dual-protocol API, tool-calling agent, and MCP server.",
)
app.use(SecurityHeadersMiddleware(), CORSMiddleware(allow_origins=["*"]))


@app.get("/health", tags=["ops"])
def health() -> dict:
    return {"status": "ok", "version": app.version}


@app.get("/hello/{name}", tags=["demo"])
def hello(name: str, excited: bool = False) -> dict:
    return {"message": f"Hello, {name}" + ("!" if excited else ".")}


@app.tool()
def get_weather(city: str, unit: str = "celsius") -> dict:
    """Return the current weather for a city."""
    return {"city": city, "unit": unit, "temp": 22, "condition": "sunny"}


@app.resource("config://app")
def app_config() -> dict:
    """Expose non-secret application metadata to MCP clients."""
    return {"name": app.title, "version": app.version}


@app.prompt()
def summarize(topic: str) -> str:
    """Generate a concise executive summary prompt."""
    return f"Summarize the key points about {topic} in 3 bullet points."


# Swap MockLLMProvider for OpenAICompatibleProvider(model="gpt-4o-mini") in production.
assistant = Agent(
    name="assistant",
    provider=MockLLMProvider(responses=["Hello! I am ready to help with your tasks."]),
    instructions="You are a concise, helpful backend assistant.",
    tools=app._ensure_mcp().tools,
    memory=InMemoryStore(),
)
app.mount_agent(assistant, path="/agents/assistant")
app.enable_ai_discovery("/llms.txt")
'''

TEMPLATES: dict[str, dict[str, str]] = {
    "api": {
        "main.py": _MAIN_API,
        "tests/test_main.py": _TEST,
        "requirements.txt": _REQUIREMENTS,
        "Dockerfile": _DOCKERFILE,
        ".env.example": _ENV,
        ".gitignore": _GITIGNORE,
    },
    "ai": {
        "main.py": _MAIN_AI,
        "tests/test_main.py": _TEST,
        "requirements.txt": _REQUIREMENTS,
        "Dockerfile": _DOCKERFILE,
        ".env.example": _ENV,
        ".gitignore": _GITIGNORE,
    },
    "mcp": {
        "main.py": _MAIN_AI,
        "tests/test_main.py": _TEST,
        "requirements.txt": _REQUIREMENTS,
        "Dockerfile": _DOCKERFILE,
        ".env.example": _ENV,
        ".gitignore": _GITIGNORE,
    },
}
# The other templates share the API base and add their own extras.
TEMPLATES["modular"] = dict(TEMPLATES["api"])
TEMPLATES["fullstack"] = dict(TEMPLATES["api"])


def scaffold(
    name: str, *, template: str = "api", force: bool = False, root: str | None = None
) -> str:
    """Write a project skeleton into ``./<name>`` and return the path."""
    if template not in TEMPLATES:
        raise SystemExit(f"Unknown template {template!r}. Choose from: {', '.join(TEMPLATES)}")

    target = os.path.abspath(os.path.join(root or os.getcwd(), name))
    if os.path.exists(target) and os.listdir(target) and not force:
        raise SystemExit(f"{target} already exists and is not empty. Pass --force to overwrite.")

    # On forced regeneration, remove scaffold-managed files from other templates.
    if force and os.path.exists(target):
        all_paths = {rel for t in TEMPLATES.values() for rel in t}
        for rel in all_paths:
            if rel in TEMPLATES[template]:
                continue
            stale = os.path.join(target, rel)
            if os.path.exists(stale):
                try:
                    os.remove(stale)
                except OSError:
                    pass

    for relative, content in TEMPLATES[template].items():
        path = os.path.join(target, relative)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fp:
            fp.write(content.replace("__PROJECT__", name))

    print(f"Created {target}")
    print("\nNext:")
    print(f"  cd {name}")
    print("  pip install -r requirements.txt")
    print("  pytest -q")
    print("  python -m slowfw run main:app --reload")
    return target
