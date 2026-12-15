# -*- coding: utf-8 -*-
"""
RecommenderSystem.py - Sistema de recomanació d'imatges (Fases 2 i 3).

Només s'usa la llibreria estàndard de Python.

Fase 2 (find_similar_images)
    Cerca aproximada de veïns sobre image_embedding amb índex IVF + reordenació
    exacta i precàlcul complet a preprocess().

Fase 3 (find_transition_prompts)
    Cerca A* sobre el graf de veïns semàntics de text (text_embedding) per
    maximitzar la coherència de paraules clau entre els prompts del camí.
"""

import heapq
import json
import math
import random
import time
import uuid as uuidlib
from datetime import datetime
from operator import mul

try:                                   # Python >= 3.12: producte escalar en C
    from math import sumprod as _dot
except ImportError:                    # versions anteriors
    def _dot(a, b):
        return sum(map(mul, a, b))


# ---- paràmetres (es poden ajustar) ---------------------------------------
REDUCED_DIM = 64             # components dels vectors reduïts
N_PROBE = 16                 # clústers que es miren per consulta
RERANK = 120                 # candidats que es reordenen amb el cosinus exacte
BRUTE_FORCE_LIMIT = 3000     # amb menys imatges es fa cerca exacta
KMEANS_ITERS = 4
INDEX_SECONDS = 90.0         # temps màxim per construir l'índex
PRECOMPUTE_SECONDS = 380.0   # temps màxim per precalcular veïns a preprocess()
MAX_BEFORE_PRECOMPUTE = 480.0
KNN = 15                     # veïns de cada node al graf de la Fase 3
MAX_EXPANSIONS = 400         # nodes màxims que explora l'A*
EDGE_POWER = 1.5             # cost d'una aresta = (1 - similitud) ** EDGE_POWER
H_WEIGHT = 1.0               # pes de l'heurística de l'A*
MAX_PATH = 7                 # màxim de prompts a la resposta de la Fase 3
EXTRA_PER_NODE = 0
PATH_MODE = "graph"
INTERP_STEPS = 3
SEED = 2026
DIAG_LIMIT = 5
SPACES = ("internal", "key", "base", "stem", "u5key", "u5base", "u5stem", "u5png")


class Gallery:
    """Minimal result container: find_similar_images() must return an object
    with an `images` attribute holding the list of UUIDs."""

    def __init__(self):
        self.gallery_name = ""
        self.description = ""
        self.created_date = datetime.now().strftime("%Y-%m-%d")
        self.images = []


class RecommenderSystem:

    def __init__(self, vectors_path: str, image_data=None, image_id=None):
        self.vectors_path = vectors_path
        self.image_data = image_data
        self.image_id = image_id

        self.uuids = []
        self.keys = []
        self.pos = {}
        self.vecs = []         # image_embedding normalitzats (Fase 2)
        self.tvecs = []        # text_embedding normalitzats (Fase 3)
        self.red = []
        self._centroids = []
        self._members = []
        self._cache = {}       # caché veïns imatge (Fase 2)
        self._tcache = {}      # caché veïns text (Fase 3)
        self._ready = False
        self._spaces = {}
        self._alias = {}
        self._diag_left = DIAG_LIMIT

        self._load_vectors()

    # ------------------------------------------------------------ càrrega
    def _uuid_maps(self):
        uuids, names = set(), {}
        if self.image_data is not None:
            try:
                for u in self.image_data.get_uuids():
                    uuids.add(u)
                    f = self.image_data.get_filename(u)
                    if f:
                        f = str(f).replace("\\", "/")
                        base = f.rsplit("/", 1)[-1]
                        stem = base.rsplit(".", 1)[0]
                        for n in (f, base, stem):
                            names.setdefault(n, u)
            except Exception:
                pass
        return uuids, names

    def _to_uuid(self, key, uuids, names):
        if key in uuids:
            return key
        k = str(key).replace("\\", "/")
        base = k.rsplit("/", 1)[-1]
        stem = base.rsplit(".", 1)[0]
        for n in (k, base, stem):
            if n in names:
                return names[n]
        if self.image_id is not None:
            for n in (k, base, base + ".png"):
                try:
                    u = self.image_id.get_uuid(n)
                except Exception:
                    u = None
                if u:
                    return u
        return key

    def _load_vectors(self):
        with open(self.vectors_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        raw = data.get("vectors", data) if isinstance(data, dict) else {}
        uuids, names = self._uuid_maps()
        for key, entry in raw.items():
            emb = entry.get("image_embedding") if isinstance(entry, dict) else entry
            if not emb:
                continue
            uuid = self._to_uuid(key, uuids, names)
            if uuid in self.pos:
                continue
            norm = math.sqrt(_dot(emb, emb))
            if not norm:
                continue
            inv = 1.0 / norm
            v_img = [x * inv for x in emb]
            self.pos[uuid] = len(self.uuids)
            self.uuids.append(uuid)
            self.keys.append(str(key))
            self.vecs.append(v_img)

            temb = entry.get("text_embedding") if isinstance(entry, dict) else None
            tnorm = math.sqrt(_dot(temb, temb)) if temb else 0.0
            self.tvecs.append([x / tnorm for x in temb] if tnorm else v_img)
        self._build_aliases()
        print("[RecommenderSystem] vectors: {} | exemple clau: {!r} | exemple UUID: {!r}".format(
            len(self.uuids), self.keys[:1], self.uuids[:1]))

    # ------------------------------------------------------------ identificadors
    def _make_id(self, space, i):
        if space == "internal":
            return self.uuids[i]
        key = self.keys[i]
        k = key.replace("\\", "/")
        base = k.rsplit("/", 1)[-1]
        stem = base.rsplit(".", 1)[0]
        if space == "key":
            return key
        if space == "base":
            return base
        if space == "stem":
            return stem
        ns = uuidlib.NAMESPACE_URL
        if space == "u5key":
            return str(uuidlib.uuid5(ns, key))
        if space == "u5base":
            return str(uuidlib.uuid5(ns, base))
        if space == "u5stem":
            return str(uuidlib.uuid5(ns, stem))
        return str(uuidlib.uuid5(ns, stem + ".png"))

    def _space_ids(self, space):
        ids = self._spaces.get(space)
        if ids is None:
            ids = [self._make_id(space, i) for i in range(len(self.uuids))]
            self._spaces[space] = ids
        return ids

    def _build_aliases(self):
        self._alias = {}
        for space in SPACES:
            for i, ident in enumerate(self._space_ids(space)):
                self._alias.setdefault(ident, (space, i))

    def _resolve_id(self, ident):
        try:
            return self._alias.get(ident)
        except TypeError:
            return None

    def _unresolved(self, ident):
        if self._diag_left > 0:
            self._diag_left -= 1
            raise LookupError(
                "Identificador no trobat: {!r} | imatges: {} | exemples: UUID={!r} clau={!r}".format(
                    ident, len(self.uuids), self.uuids[:2], self.keys[:2]))

    # ------------------------------------------------------------ índex
    def preprocess(self):
        if self._ready:
            return
        t0 = time.perf_counter()
        if len(self.uuids) > BRUTE_FORCE_LIMIT:
            try:
                self._build_index(t0)
            except Exception:
                self._centroids, self._members = [], []
        if time.perf_counter() - t0 < MAX_BEFORE_PRECOMPUTE:
            self._precompute()
        self._ready = True

    def _build_index(self, t0):
        n = len(self.vecs)
        dim = len(self.vecs[0])
        rd = min(REDUCED_DIM, dim)
        rng = random.Random(SEED)

        proj = [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(rd)]
        red = []
        for v in self.vecs:
            r = [_dot(row, v) for row in proj]
            nr = math.sqrt(_dot(r, r)) or 1.0
            red.append([x / nr for x in r])
        self.red = red

        c = int(max(8, min(200, round(math.sqrt(n)))))
        order = list(range(n))
        rng.shuffle(order)
        cents = [list(red[i]) for i in order[:c]]
        members = []
        for it in range(KMEANS_ITERS + 1):
            members = [[] for _ in range(c)]
            for i, v in enumerate(red):
                dots = [_dot(v, cv) for cv in cents]
                members[dots.index(max(dots))].append(i)
            if it == KMEANS_ITERS or time.perf_counter() - t0 > INDEX_SECONDS:
                break
            for j in range(c):
                if not members[j]:
                    continue
                acc = [0.0] * rd
                for i in members[j]:
                    acc = [a + b for a, b in zip(acc, red[i])]
                nrm = math.sqrt(_dot(acc, acc)) or 1.0
                cents[j] = [a / nrm for a in acc]
        self._centroids = cents
        self._members = members

    def _precompute(self):
        deadline = time.perf_counter() + PRECOMPUTE_SECONDS
        n = len(self.uuids)
        # 1) Precalcula veïns d'imatge per a la Fase 2 (100% dels nodes)
        for i in range(n):
            if (i & 31) == 0 and time.perf_counter() > deadline:
                return
            if i not in self._cache:
                self._cache[i] = self._top(i, max(10, KNN))
        # 2) Precalcula veïns semàntics de text per a la Fase 3
        for i in range(n):
            if (i & 31) == 0 and time.perf_counter() > deadline:
                break
            if i not in self._tcache:
                self._tcache[i] = self._top_text(i, KNN)

    def _top(self, i, k):
        """Veïns més propers segons image_embedding (Fase 2)."""
        v = self.vecs[i]
        if not self._centroids:
            sims = [(_dot(v, w), j) for j, w in enumerate(self.vecs) if j != i]
            return heapq.nlargest(k, sims)

        r = self.red[i]
        need = max(k, RERANK) + 1
        cs = sorted(((_dot(r, cv), j) for j, cv in enumerate(self._centroids)),
                    reverse=True)
        cand = []
        for used, (_, j) in enumerate(cs, 1):
            cand.extend(self._members[j])
            if used >= N_PROBE and len(cand) >= need:
                break
        red = self.red
        scored = [(_dot(r, red[j]), j) for j in cand if j != i]
        best = heapq.nlargest(max(k, RERANK), scored)
        vecs = self.vecs
        exact = [(_dot(v, vecs[j]), j) for _, j in best]
        return heapq.nlargest(k, exact)

    def _top_text(self, i, k):
        """Veïns semàntics més propers segons text_embedding (Fase 3)."""
        tv = self.tvecs[i]
        tvecs = self.tvecs
        sims = [(_dot(tv, w), j) for j, w in enumerate(tvecs) if j != i]
        return heapq.nlargest(k, sims)

    def _neighbors_text(self, i):
        res = self._tcache.get(i)
        if res is None:
            res = self._top_text(i, KNN)
            self._tcache[i] = res
        return res[:KNN]

    # ------------------------------------------------------------ similitud
    @staticmethod
    def cosine_similarity(vec_a, vec_b):
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        norm_a = sum(a * a for a in vec_a) ** 0.5
        norm_b = sum(b * b for b in vec_b) ** 0.5
        return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0

    # ------------------------------------------------------------ Fase 2
    def find_similar_images(self, query_uuid: str, k: int = 10) -> Gallery:
        gallery = Gallery()
        hit = self._resolve_id(query_uuid)
        if hit is None:
            self._unresolved(query_uuid)
            return gallery
        space, i = hit
        if k <= 0:
            return gallery
        if not self._ready:
            self.preprocess()
        res = self._cache.get(i)
        if res is None or len(res) < k:
            res = self._top(i, max(k, KNN))
            self._cache[i] = res
        ids = self._space_ids(space)
        gallery.images = [ids[j] for _, j in res[:k]]
        return gallery

    # ------------------------------------------------------------ Fase 3
    def _prompt(self, uuid):
        if self.image_data is None:
            return ""
        try:
            p = self.image_data.get_prompt(uuid)
        except Exception:
            return ""
        if p is None or p == "None":
            return ""
        return str(p).strip()

    def _shortest_path(self, a, b):
        """Camí d'índexs de a fins a b amb A* sobre el graf semàntic de text."""
        vecs = self.tvecs
        target = vecs[b]
        inf = float("inf")
        g = {a: 0.0}
        prev = {}
        closed = set()
        h0 = 1.0 - _dot(vecs[a], target)
        heap = [(H_WEIGHT * h0, 0.0, a)]
        best = (h0, a)
        found = False
        expansions = 0
        while heap and expansions < MAX_EXPANSIONS:
            _, gu, u = heapq.heappop(heap)
            if u in closed:
                continue
            if u == b:
                found = True
                break
            closed.add(u)
            expansions += 1
            for sim, v in self._neighbors_text(u):
                if v in closed:
                    continue
                step_cost = 1.0 if EDGE_POWER == 0.0 else max(1e-6, 1.0 - sim) ** EDGE_POWER
                ng = gu + step_cost
                if ng < g.get(v, inf):
                    g[v] = ng
                    prev[v] = u
                    hv = 1.0 - _dot(vecs[v], target)
                    if hv < best[0]:
                        best = (hv, v)
                    heapq.heappush(heap, (ng + H_WEIGHT * hv, ng, v))
        end = b if found else best[1]
        path = [end]
        while path[-1] != a:
            path.append(prev[path[-1]])
        path.reverse()
        if path[-1] != b:
            path.append(b)
        return path

    def _interp_path(self, a, b, text=True):
        vecs = self.tvecs if text else self.vecs
        va, vb = vecs[a], vecs[b]
        used = {a, b}
        mids = []
        m = max(1, int(INTERP_STEPS))
        for step in range(1, m + 1):
            t = step / (m + 1.0)
            w = [(1.0 - t) * x + t * y for x, y in zip(va, vb)]
            best = max(((_dot(w, v), j) for j, v in enumerate(vecs)
                        if v is not None and j not in used), default=None)
            if best is None:
                break
            used.add(best[1])
            mids.append(best[1])
        return [a] + mids + [b]

    def _hybrid_path(self, a, b):
        vecs = self.tvecs
        va, vb = vecs[a], vecs[b]
        nodes = set(self._shortest_path(a, b)) | set(self._interp_path(a, b, text=True))
        nodes.discard(a)
        nodes.discard(b)
        ordered = sorted(nodes, key=lambda i: _dot(vecs[i], vb) - _dot(vecs[i], va))
        return [a] + ordered + [b]

    @staticmethod
    def _limit_path(path):
        if len(path) <= MAX_PATH:
            return path
        idx = sorted({round(i * (len(path) - 1) / (MAX_PATH - 1)) for i in range(MAX_PATH)})
        return [path[i] for i in idx]

    def find_transition_prompts(self, uuid_1: str, uuid_2: str) -> list:
        h1, h2 = self._resolve_id(uuid_1), self._resolve_id(uuid_2)
        if h1 is None or h2 is None:
            self._unresolved(uuid_1 if h1 is None else uuid_2)
            return []
        a, b = h1[1], h2[1]
        if not self._ready:
            self.preprocess()
        if a == b:
            path = [a]
        elif PATH_MODE == "interp":
            path = self._limit_path(self._interp_path(a, b, text=False))
        elif PATH_MODE == "interp_text":
            path = self._limit_path(self._interp_path(a, b, text=True))
        elif PATH_MODE == "hybrid":
            path = self._limit_path(self._hybrid_path(a, b))
        else:
            path = self._limit_path(self._shortest_path(a, b))

        prompts = []
        last = len(path) - 1
        on_path = set(path)
        for n, i in enumerate(path):
            p = self._prompt(self.uuids[i])
            if not p and n not in (0, last):
                continue
            if prompts and prompts[-1] == p:
                continue
            prompts.append(p)
            if EXTRA_PER_NODE and 0 < n < last:
                added = 0
                for _, j in self._neighbors_text(i):
                    if j in on_path:
                        continue
                    q = self._prompt(self.uuids[j])
                    if q and q not in prompts:
                        prompts.append(q)
                        added += 1
                        if added >= EXTRA_PER_NODE:
                            break
        return prompts
