"""Build the arXiv upload from main.tex: paper/arxiv/ and paper/arxiv.tar.gz, plus the metadata in arxiv_metadata.txt.

    python paper/make_arxiv.py

arXiv publishes the source, so comments are stripped (a trailing % is kept: it can matter for spacing). Only the
figures main.tex includes are copied. The abstract is converted to the plain ASCII text arXiv's form expects.
"""
import re
import shutil
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "arxiv"


def strip_comments(tex):
    lines = []
    for line in tex.splitlines():
        if re.match(r"\s*%", line):
            continue  # full-line comment
        m = re.search(r"(?<!\\)%", line)
        lines.append(line[:m.start() + 1] if m else line)  # keep the % itself
    return "\n".join(lines) + "\n"


def plain_abstract(tex):
    a = tex[tex.index("\\begin{abstract}") + len("\\begin{abstract}"):tex.index("\\end{abstract}")]
    a = a.replace("\\method{}", "SPLIT-V")
    for cmd, word in (("reuse", "reuse"), ("Reuse", "Reuse"), ("coarse", "coarse"), ("splitact", "split")):
        a = a.replace(f"\\{cmd}{{}}", word)  # small-caps action names: plain words in the metadata
    a = re.sub(r"\\(?:textbf|emph|url)\{([^}]*)\}", r"\1", a)
    a = re.sub(r"\$([^$]*)\$", lambda m: m.group(1).replace("\\times", "x"), a)
    a = a.replace("\\%", "%").replace("--", "-").replace("~", " ")
    a = " ".join(a.split())
    assert "\\" not in a and "{" not in a and "$" not in a, a
    assert a.isascii() and len(a) <= 1920, len(a)
    return a


def main():
    tex = (HERE / "main.tex").read_text()
    assert "\\todo{" not in tex.split("\\begin{document}")[1], "open TODOs left"
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "figures").mkdir(parents=True)
    (OUT / "main.tex").write_text(strip_comments(tex))
    figs = sorted(set(re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", tex)))
    for f in figs:
        src = HERE / f
        if not src.suffix:
            src = next(p for p in (src.with_suffix(e) for e in (".pdf", ".png", ".jpg")) if p.exists())
        shutil.copy(src, OUT / src.relative_to(HERE))
    with tarfile.open(HERE / "arxiv.tar.gz", "w:gz") as t:
        for p in sorted(OUT.rglob("*")):
            if p.is_file():
                t.add(p, arcname=str(p.relative_to(OUT)))
    title = re.search(r"\\title\{(.*?)\}\s*\n", tex, re.S).group(1)
    title = " ".join(re.sub(r"\\\\|\\[a-z]+\b", " ", title).split())
    abstract = plain_abstract(tex)
    meta = (f"Title: {title}\nAuthors: Gurshaan Gill\nPrimary category: cs.CV   Cross-list: cs.LG\n"
            f"Comments: {tex.count(chr(92) + 'begin{figure}')} figures, {tex.count(chr(92) + 'begin{table}')} tables. "
            "Code and demo video: https://github.com/gurshh-rain/split-v \n\n"
            f"Abstract ({len(abstract)} of 1920 characters):\n{abstract}\n")
    (HERE / "arxiv_metadata.txt").write_text(meta)
    size = (HERE / "arxiv.tar.gz").stat().st_size
    print(f"{len(figs)} figures; arxiv.tar.gz {size / 1e6:.1f} MB\n\n{meta}")


if __name__ == "__main__":
    main()
