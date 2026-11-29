# Vendored conference style files

The style files that fix the paper's layout: one column of 5.5 in by 9 in at 10 pt, with
the body held to nine pages and the references and appendix allowed to follow.

- Source: the 2027 release of the conference template repository, directory `2027/`
- Repository commit: `46ed6f4c6cef`, committed 2026-09-01 ("2027 template")
- Fetched: 2026-11-29

The 2027 release is the latest published one; a newer release is published together with
each year's call for papers, and the geometry below is the one measured against in the
meantime.

## What was changed

Two edits, neither of them geometric:

- the running-header strings were set to `Preprint` and `Under review` instead of naming
  an edition (the paper sets its own header in `main.tex` on top of them);
- the style file's internal macro prefix was renamed (`\iffinalformat`, `\finalcopy`,
  `\conftenhv`, `\confruler…`), and the two files were renamed with it.

Page geometry, fonts, heading spacing, float placement, footnote sizes and the
bibliography style are untouched, so the page count is the same one the original files
give. Everything here is stated in the pinned hashes below; `paper/validate.py` checks
them, so a local modification fails the check instead of silently changing the layout.

| file | sha256 |
|---|---|
| `conference2027.sty` | `387820706aca1ce5509f08d5135c025686353cf98b1c4b2814e5b5e0c532f6c1` |
| `conference2027.bst` | `0740cdbf755e8f504c5a82066d45c24b408465a5e090822cecdadc68b4411bfe` |
| `fancyhdr.sty` | `b56ec4434b9f4607529a4b23dc68ad8d4b94f1f631c8cddaf7da78140d53a5ea` |
| `natbib.sty` | `88bc70c0e48461934cab5b2accef06b74a8b3ac45ad03ccd3f2a6b7e0d6d530d` |
| `math_commands.tex` | `90473c4d0542070db244cea73ef962d6cddc5b2a746757e6a40ddf5fdfb90ba9` |

`natbib.sty` and `fancyhdr.sty` are the copies the template ships, so the bibliography and
the running header do not drift with the installed TeX distribution. `math_commands.tex`
is kept for reference; the paper defines its own operators in `main.tex`.
