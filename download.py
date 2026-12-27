"""download.py -- Python is used ONLY to download/unpack the code corpus.

Downloads tarballs of popular Python repositories, keeps only .py files,
shuffles at file level, and writes corpus.txt / corpus_val.txt with a
"<|endoftext|>" document separator.
"""
import io
import os
import random
import tarfile
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "corpus")
SEP = "\n<|endoftext|>\n"
CAP = 140 * 1024 * 1024  # max characters of Python text to keep

REPOS = [
    "psf/requests", "pallets/flask", "django/django", "numpy/numpy",
    "pandas-dev/pandas", "scikit-learn/scikit-learn", "sympy/sympy",
    "pytest-dev/pytest", "psf/black", "pydantic/pydantic",
    "fastapi/fastapi", "tiangolo/typer", "Textualize/rich",
    "python-poetry/poetry", "pallets/click", "tornadoweb/tornado",
    "aio-libs/aiohttp", "celery/celery", "sqlalchemy/sqlalchemy",
    "huggingface/transformers", "TheAlgorithms/Python",
    "matplotlib/matplotlib", "karpathy/nanoGPT", "karpathy/llama2.c",
    "karpathy/minbpe", "pallets/werkzeug", "urllib3/urllib3",
]


def fetch(repo):
    for br in ("main", "master"):
        url = f"https://codeload.github.com/{repo}/tar.gz/refs/heads/{br}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "cura-gpt"})
            with urllib.request.urlopen(req, timeout=180) as r:
                return r.read()
        except Exception:
            continue
    return None


def main():
    os.makedirs(OUT, exist_ok=True)
    docs = []
    total = 0
    for repo in REPOS:
        if total >= CAP:
            break
        t0 = time.time()
        blob = fetch(repo)
        if blob is None:
            print("skip (fetch failed):", repo, flush=True)
            continue
        try:
            tf = tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz")
        except Exception as e:
            print("skip (bad tar):", repo, e, flush=True)
            continue
        n_this = 0
        for m in tf:
            if not m.isfile() or not m.name.endswith(".py"):
                continue
            if m.size == 0 or m.size > 2_000_000:
                continue
            try:
                f = tf.extractfile(m)
                if f is None:
                    continue
                text = f.read().decode("utf-8", errors="ignore")
            except Exception:
                continue
            if len(text.strip()) < 32:
                continue
            docs.append(text.replace("\x00", ""))
            total += len(text)
            n_this += 1
            if total >= CAP:
                break
        print(f"{repo}: {n_this} py files | total {total/1e6:.1f} MB ({time.time()-t0:.1f}s)", flush=True)

    random.Random(1234).shuffle(docs)
    cut = int(len(docs) * 0.98)
    for name, chunk in (("corpus.txt", docs[:cut]), ("corpus_val.txt", docs[cut:])):
        with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
            for text in chunk:
                f.write(text)
                f.write(SEP)
    print(f"DONE: {len(docs)} files | train {cut} files, val {len(docs)-cut} files | {total/1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
