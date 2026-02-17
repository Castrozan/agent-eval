import json
import os
from pathlib import Path


def _find_openclaw_auth_profile_paths() -> list[Path]:
    openclaw_agents_root = Path.home() / ".openclaw" / "agents"
    if not openclaw_agents_root.exists():
        return []
    return list(openclaw_agents_root.glob("*/agent/auth-profiles.json"))


def _extract_anthropic_token_from_profiles_file(profiles_path: Path) -> str | None:
    with open(profiles_path) as profiles_file:
        profiles_data = json.load(profiles_file)
    profiles = profiles_data.get("profiles", {})
    last_good_profile_name = profiles_data.get("lastGood", {}).get("anthropic")
    if last_good_profile_name and last_good_profile_name in profiles:
        token = profiles[last_good_profile_name].get("token")
        if token:
            return token
    for profile in profiles.values():
        if profile.get("provider") == "anthropic" and profile.get("type") == "token":
            token = profile.get("token")
            if token:
                return token
    return None


def resolve_anthropic_token_from_openclaw() -> str | None:
    for profiles_path in _find_openclaw_auth_profile_paths():
        token = _extract_anthropic_token_from_profiles_file(profiles_path)
        if token:
            return token
    return None


def configure_llm_judge_credentials() -> str:
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    anthropic_token = resolve_anthropic_token_from_openclaw()
    if anthropic_token:
        os.environ["ANTHROPIC_API_KEY"] = anthropic_token
        return "anthropic"
    raise RuntimeError(
        "No LLM judge credentials found. "
        "Set OPENAI_API_KEY or ANTHROPIC_API_KEY, "
        "or ensure openclaw auth-profiles.json contains an anthropic token."
    )


def build_judge_model_name(provider: str) -> str:
    if provider == "openai":
        return "gpt-4o"
    if provider == "anthropic":
        return "anthropic/claude-3-5-haiku-20241022"
    raise ValueError(f"Unsupported judge provider: {provider}")
