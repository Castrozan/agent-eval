import json
import os
from pathlib import Path


def _find_openclaw_auth_profile_paths() -> list[Path]:
    openclaw_agents_root = Path.home() / ".openclaw" / "agents"
    if not openclaw_agents_root.exists():
        return []
    return list(openclaw_agents_root.glob("*/agent/auth-profiles.json"))


def _extract_token_from_profiles_file(profiles_path: Path, provider: str) -> str | None:
    with open(profiles_path) as profiles_file:
        profiles_data = json.load(profiles_file)
    profiles = profiles_data.get("profiles", {})
    last_good_profile_name = profiles_data.get("lastGood", {}).get(provider)
    if last_good_profile_name and last_good_profile_name in profiles:
        token = profiles[last_good_profile_name].get("token")
        if token:
            return token
    for profile in profiles.values():
        if profile.get("provider") == provider and profile.get("type") == "token":
            token = profile.get("token")
            if token:
                return token
    return None


def _resolve_token_from_openclaw(provider: str) -> str | None:
    for profiles_path in _find_openclaw_auth_profile_paths():
        token = _extract_token_from_profiles_file(profiles_path, provider)
        if token:
            return token
    return None


def configure_llm_judge_credentials() -> None:
    if os.environ.get("OPENAI_API_KEY"):
        return
    if os.environ.get("ANTHROPIC_API_KEY"):
        return

    for provider, env_var in [("openai", "OPENAI_API_KEY"), ("anthropic", "ANTHROPIC_API_KEY")]:
        token = _resolve_token_from_openclaw(provider)
        if token:
            os.environ[env_var] = token
            return

    raise RuntimeError(
        "No LLM judge credentials found. "
        "Set OPENAI_API_KEY or ANTHROPIC_API_KEY, "
        "or ensure openclaw auth-profiles.json contains a token."
    )
