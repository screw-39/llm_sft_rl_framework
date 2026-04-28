from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import project_path


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def create_run_dir(config: dict[str, Any], kind: str) -> Path:
    output_root = project_path(config["run"]["output_root"])
    run_name = f"{timestamp()}_{config['run'].get('name', kind)}"
    run_dir = output_root / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def snapshot_run(run_dir: Path, config: dict[str, Any], command: list[str]) -> None:
    config_path = Path(config["_config_path"])
    shutil.copy2(config_path, run_dir / "config.yaml")
    write_json(
        run_dir / "environment.json",
        {
            "command": command,
            "cwd": os.getcwd(),
            "hostname": platform.node(),
            "python": platform.python_version(),
        },
    )


def git_revision() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return None
    return result.stdout.strip()


def write_run_summary(run_dir: Path, title: str, lines: list[str]) -> None:
    body = [f"# {title}", "", f"- Created: {datetime.now().isoformat(timespec='seconds')}"]
    revision = git_revision()
    if revision:
        body.append(f"- Git revision: `{revision}`")
    body.extend(["", "## Notes", ""])
    body.extend(f"- {line}" for line in lines)
    (run_dir / "RUN_SUMMARY.md").write_text("\n".join(body) + "\n", encoding="utf-8")
