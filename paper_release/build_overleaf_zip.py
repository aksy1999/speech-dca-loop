"""Builds a clean, standalone Overleaf upload archive (`SpeechCDRDCA_Overleaf.zip`)
with `main.tex` at the archive root (`main.tex`, `refs.bib`, `figures/*.pdf`, `tables/*.tex`),
and test-compiles it from scratch in an isolated temporary directory."""
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "paper"
TECTONIC = ROOT / ".paper_tools" / "bin" / "tectonic"


def build_and_verify_overleaf_zip() -> Path:
    out_zip = PAPER_DIR / "SpeechCDRDCA_Overleaf.zip"
    if out_zip.exists():
        out_zip.unlink()

    files_to_pack = [
        PAPER_DIR / "main.tex",
        PAPER_DIR / "refs.bib",
        *sorted((PAPER_DIR / "figures").glob("*.pdf")),
        *sorted((PAPER_DIR / "tables").glob("*.tex")),
    ]

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in files_to_pack:
            arcname = fp.relative_to(PAPER_DIR).as_posix()
            zf.write(fp, arcname=arcname)

    if TECTONIC.exists():
        with tempfile.TemporaryDirectory(prefix="overleaf_verify_") as tmpd:
            with zipfile.ZipFile(out_zip, "r") as zf:
                zf.extractall(tmpd)
            subprocess.run([str(TECTONIC), "-X", "compile", "main.tex"], cwd=tmpd, check=True)
            pdf_out = Path(tmpd) / "main.pdf"
            assert pdf_out.exists() and pdf_out.stat().st_size > 100_000, "Overleaf test compile failed!"
            print(f"[OVERLEAF-ZIP] Verified clean standalone compilation -> {pdf_out.stat().st_size:,d} bytes!")

    for dest in [
        Path.home() / "Downloads" / "SpeechCDRDCA_Overleaf.zip",
        Path.home() / "Documents" / "SpeechCDRDCA_Overleaf.zip",
        ROOT / "SpeechCDRDCA_Overleaf.zip",
    ]:
        if dest.parent.exists():
            shutil.copy2(out_zip, dest)

    print(f"[OVERLEAF-ZIP] Built {out_zip} ({out_zip.stat().st_size / 1024:.1f} KiB, {len(files_to_pack)} files)")
    return out_zip


if __name__ == "__main__":
    build_and_verify_overleaf_zip()
