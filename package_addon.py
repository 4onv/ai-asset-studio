from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

root = Path(__file__).resolve().parent
src = root / "ai_asset_studio"
with ZipFile(root / "ai_asset_studio-0.4.0.zip", "w", ZIP_DEFLATED) as out:
    for p in sorted(src.rglob("*")):
        if p.is_file() and p.suffix in {".py", ".toml"}:
            if p.suffix == ".py":
                compile(p.read_bytes(), str(p), "exec")
            out.write(p, p.relative_to(src).as_posix())
    out.write(root / "LICENSE", "LICENSE")
    out.write(root / "README.md", "README.md")
    out.write(root / "THIRD_PARTY.md", "THIRD_PARTY.md")
