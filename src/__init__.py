"""Traitements partagés du projet solaire."""
import sys

# Affichage correct des accents dans les consoles Windows.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (ValueError, OSError):
            pass
