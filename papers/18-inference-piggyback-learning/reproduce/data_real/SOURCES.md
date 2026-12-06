# The real-model text streams (Section 5.13)

The two streams are downloaded by `exp12_real_gpt2.py prep`, which uses the first 400,000
characters of each file. The exact files this paper used are pinned by
`checksums.json`; `prep` prints a warning when a download no longer matches.

| file here | source | license |
|---|---|---|
| `base_pride_and_prejudice.txt` | https://www.gutenberg.org/files/1342/1342-0.txt (*Pride and Prejudice*, Project Gutenberg eBook #1342) | public domain in the United States; Project Gutenberg terms apply |
| `code_argparse.py` | https://raw.githubusercontent.com/python/cpython/main/Lib/argparse.py | PSF License 2.0 |
| `code_difflib.py` | https://raw.githubusercontent.com/python/cpython/main/Lib/difflib.py | PSF License 2.0 |
| `code_encoder.py` | https://raw.githubusercontent.com/python/cpython/main/Lib/json/encoder.py | PSF License 2.0 |
| `code_random.py` | https://raw.githubusercontent.com/python/cpython/main/Lib/random.py | PSF License 2.0 |
| `code_textwrap.py` | https://raw.githubusercontent.com/python/cpython/main/Lib/textwrap.py | PSF License 2.0 |

The text itself is not kept in this repository: it is third-party material, the files are large,
and CPython's headers carry their authors' addresses. `prep` fetches them into this directory on
first use, and every run after that reads them from here.
