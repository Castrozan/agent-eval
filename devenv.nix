{ pkgs, ... }:
{
  languages.python = {
    enable = true;
    version = "3.12";
    venv.enable = true;
  };

  enterShell = ''
    pip install -e ".[dev]" --quiet
  '';
}
