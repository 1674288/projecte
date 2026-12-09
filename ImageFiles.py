# -*- coding: utf-8 -*-
"""
ImageFiles.py : gestiona el llistat d'arxius PNG de la col·lecció.

Estructura de dades: un set amb els paths dels arxius de l'última lectura.
A cada reload_fs() es compara amb la lectura anterior per saber què s'ha
afegit i què s'ha eliminat (diferència de conjunts).

Els paths es retornen tal com els troba os.walk() a partir del directori
indicat (si és absolut, són absoluts). Així valen des de qualsevol directori
de treball, i cfg.get_canonical_pathfile() els pot convertir sempre al path
relatiu a ROOT_DIR.
"""

import os
import cfg


class ImageFiles:

    def __init__(self):
        self._files = set()    # paths presents a l'última lectura
        self._added = []       # canvis de l'última crida a reload_fs()
        self._removed = []

    def reload_fs(self, path: str = None) -> None:
        """Recorre 'path' (per defecte ROOT_DIR) i actualitza la llista."""
        if path is None:
            path = cfg.get_root()

        found = set()
        for dirpath, _dirs, names in os.walk(path):
            for name in names:
                if name.lower().endswith(".png"):
                    found.add(os.path.join(dirpath, name))

        self._added = sorted(found - self._files)
        self._removed = sorted(self._files - found)
        self._files = found

    def files_added(self) -> list:
        """Paths afegits des de l'última crida a reload_fs()."""
        return list(self._added)

    def files_removed(self) -> list:
        """Paths eliminats des de l'última crida a reload_fs()."""
        return list(self._removed)

    def get_files(self) -> list:
        """Tots els paths coneguts (mètode auxiliar)."""
        return sorted(self._files)

    def __str__(self) -> str:
        return "ImageFiles({} arxius)".format(len(self._files))
