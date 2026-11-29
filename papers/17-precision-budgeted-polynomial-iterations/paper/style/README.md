# Vendored ICLR style files

These are the official ICLR conference style files, unmodified, so that the paper's
layout is the one ICLR measures it in.

- Source: <https://github.com/ICLR/Master-Template>, directory `iclr2027/`
- Repository commit: `46ed6f4c6cef`, committed 2026-09-01 ("2027 template")
- Fetched: 2026-11-29

ICLR ships the style file of an edition with that edition's call, so the 2028 file
will be published with the 2028 call. `iclr2027_conference` is the latest official
release and the geometry, fonts, headings, running header and bibliography style a
2028 submission is measured in.

| file | sha256 |
|---|---|
| `iclr2027_conference.sty` | `797deef41724e93761426ac0cbcca46279a91cc650dd1f0ce76a4f08d2098ea6` |
| `iclr2027_conference.bst` | `2d67552db7ed38ccfccb5957b52f95656e25c249724761d3cf5f7922ad1844c5` |
| `fancyhdr.sty` | `b56ec4434b9f4607529a4b23dc68ad8d4b94f1f631c8cddaf7da78140d53a5ea` |
| `natbib.sty` | `88bc70c0e48461934cab5b2accef06b74a8b3ac45ad03ccd3f2a6b7e0d6d530d` |
| `math_commands.tex` | `90473c4d0542070db244cea73ef962d6cddc5b2a746757e6a40ddf5fdfb90ba9` |
| `iclr2027_conference.bib` | `cdd86e7d4c31854dcf2145871657c944588a6d44c3b72e160ff4baa8df1a52fb` |

`iclr2027_conference.tex` (the template's own sample paper) is kept as a reference for
how the style is meant to be used; the paper does not read it.  `natbib.sty` and
`fancyhdr.sty` are the copies the template ships, so the bibliography and the running
header do not drift with the installed TeX distribution.

Nothing in this directory is edited. `paper/validate.py` pins the hashes above, so a
local modification fails the check instead of silently changing the page layout.
