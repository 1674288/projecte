# -*- coding: utf-8 -*-
"""
SearchMetadata.py : cerca imatges per subcadena en les metadades.

Per a cada camp es guarda una vegada la llista de textos de totes les imatges
(en el mateix ordre que els UUID d'ImageData), i cada cerca només comprova
'sub in text' sobre aquesta llista. És el mateix criteri que str.find()
(distingeix majúscules i minúscules), però molt més ràpid. Les llistes es
tornen a fer sol quan ImageData canvia (get_version).
Retorna llistes simples d'UUID, sense duplicats.
"""

import cfg


class SearchMetadata:

    def __init__(self, image_data):
        self._data = image_data
        self._cache = {}     # camp -> (versió, uuids, textos)

    def _texts(self, field: str, getter):
        """(uuids, textos) del camp, refets només si les dades han canviat."""
        version = self._data.get_version() if hasattr(self._data, "get_version") else None
        entry = self._cache.get(field)
        if version is None or entry is None or entry[0] != version:
            uuids = self._data.get_uuids()
            texts = ["" if t is None else t for t in map(getter, uuids)]
            entry = (version, uuids, texts)
            if version is not None:
                self._cache[field] = entry
        return entry[1], entry[2]

    def _search(self, field: str, getter, sub) -> list:
        if sub is None:
            return []
        sub = str(sub)          # tolera valors no string (p.ex. un seed numèric)
        uuids, texts = self._texts(field, getter)
        return [uuid for uuid, text in zip(uuids, texts) if sub in text]

    def prompt(self, sub: str) -> list:
        return self._search("prompt", self._data.get_prompt, sub)

    def model(self, sub: str) -> list:
        return self._search("model", self._data.get_model, sub)

    def seed(self, sub: str) -> list:
        return self._search("seed", self._data.get_seed, sub)

    def cfg_scale(self, sub: str) -> list:
        return self._search("cfg_scale", self._data.get_cfg_scale, sub)

    def steps(self, sub: str) -> list:
        return self._search("steps", self._data.get_steps, sub)

    def sampler(self, sub: str) -> list:
        return self._search("sampler", self._data.get_sampler, sub)

    def generated(self, sub: str) -> list:
        return self._search("generated", self._data.get_generated, sub)

    def date(self, sub: str) -> list:
        return self._search("date", self._data.get_created_date, sub)

    def dimensions(self, width, height) -> list:
        """UUID de les imatges amb exactament aquestes dimensions (width x height).
        Cal haver carregat les metadades; amb valors no numèrics retorna []."""
        try:
            wanted = (int(width), int(height))
        except (TypeError, ValueError):
            return []
        return [uuid for uuid in self._data.get_uuids()
                if self._data.get_dimensions(uuid) == wanted]

    def and_operator(self, list1: list, list2: list) -> list:
        """Intersecció: UUID presents a les dues llistes (no modifica les originals)."""
        list1 = list1 or []
        in_second = set(list2 or [])
        result = []
        seen = set()
        for uuid in list1:
            if uuid in in_second and uuid not in seen:
                seen.add(uuid)
                result.append(uuid)
        return result

    def or_operator(self, list1: list, list2: list) -> list:
        """Unió sense duplicats (no modifica les originals)."""
        result = []
        seen = set()
        for uuid in list(list1 or []) + list(list2 or []):
            if uuid not in seen:
                seen.add(uuid)
                result.append(uuid)
        return result

    def __str__(self) -> str:
        return "SearchMetadata({} imatges)".format(len(self._data))
