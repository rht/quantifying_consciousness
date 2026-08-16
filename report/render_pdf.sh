#!/usr/bin/env bash
# Regenerate report/report.pdf from report/report.md (report.pdf is gitignored).
# Uses an ephemeral nix shell providing markdown + WeasyPrint.
set -euo pipefail
cd "$(dirname "$0")"
nix shell --impure \
  --expr 'with import <nixpkgs> {}; python3.withPackages (p: [p.weasyprint p.markdown])' \
  -c python3 render_pdf.py
