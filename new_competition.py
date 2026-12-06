"""One-click initializer for a new Kaggle competition using KAL V2.0."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import yaml


STARTER_ROOT = Path(__file__).resolve().parent


def init_competition(target_dir: Path, slug: str, name: str, id_col: str, target_col: str) -> None:
    target_dir = target_dir.resolve()
    for sub in ["configs", "data", "oof_preds", "test_preds", "reports", "cache"]:
        (target_dir / sub).mkdir(parents=True, exist_ok=True)

    # Copy src/
    shutil.copytree(STARTER_ROOT / "src", target_dir / "src", dirs_exist_ok=True)
    shutil.copy2(STARTER_ROOT / "requirements-lock.txt", target_dir / "requirements-lock.txt")

    # Render competition config
    with (STARTER_ROOT / "configs" / "competition_template.yaml").open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["competition"]["slug"] = slug
    cfg["competition"]["name"] = name
    cfg["data"]["id_column"] = id_col
    cfg["data"]["target_column"] = target_col

    cfg_out = target_dir / "configs" / f"{slug}.yaml"
    with cfg_out.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)

    # Copy templates
    for tpl_name, out_name in [
        ("cost_ledger_template.md", "cost_ledger.md"),
        ("final_report_template.md", "final_report.md"),
    ]:
        content = (STARTER_ROOT / "templates" / tpl_name).read_text(encoding="utf-8")
        content = content.replace("{{COMPETITION_NAME}}", name).replace("{{COMPETITION_SLUG}}", slug)
        (target_dir / out_name).write_text(content, encoding="utf-8")

    # Write .gitignore
    gitignore = (
        "data/\n"
        "cache/\n"
        "oof_preds/\n"
        "test_preds/\n"
        "*.csv\n"
        "*.parquet\n"
        "__pycache__/\n"
    )
    (target_dir / ".gitignore").write_text(gitignore, encoding="utf-8")
    print(f"[KAL-Starter-V2] Initialized competition '{name}' ({slug}) at: {target_dir}")
    print(f"  Config: {cfg_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Initialize a new KAL V2.0 competition workspace")
    parser.add_argument("--dir", required=True, help="Target competition directory")
    parser.add_argument("--slug", required=True, help="Competition slug (e.g. playground-series-s6e12)")
    parser.add_argument("--name", default=None, help="Human-readable competition name")
    parser.add_argument("--id-col", default="id", help="ID column name")
    parser.add_argument("--target-col", default="target", help="Target column name")
    args = parser.parse_args()

    init_competition(
        target_dir=Path(args.dir),
        slug=args.slug,
        name=args.name or args.slug,
        id_col=args.id_col,
        target_col=args.target_col,
    )


if __name__ == "__main__":
    main()
