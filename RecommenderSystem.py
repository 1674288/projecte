# -*- coding: utf-8 -*-
"""
RecommenderSystem.py - Sistema de recomanació d'imatges (Fases 2 i 3).

Només s'usa la llibreria estàndard de Python.

Fase 2 (find_similar_images)
    Cerca aproximada de veïns amb un índex de tipus IVF: els vectors CLIP es
    redueixen a pocs components (projecció aleatòria), s'agrupen en clústers
    amb k-means, i cada consulta només mira els clústers més propers. Els
    millors candidats es reordenen amb els vectors complets (cosinus exacte).
    A preprocess() es calculen per avançat els veïns de totes les imatges, mentre
    quedi temps; la resta es calcula quan es demana.

Fase 3 (find_transition_prompts)
    Cerca híbrida (A* sobre el graf de veïns més propers + interpolació
    semàntica imatge-text). Els prompts de les imatges del camí són la resposta.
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
PRECOMPUTE_SECONDS = 350.0   # temps màxim per precalcular veïns a preprocess()
MAX_BEFORE_PRECOMPUTE = 450.0  # si l'índex ha trigat més, no es precalcula
KNN = 25                     # veïns de cada node al graf de la Fase 3
MAX_EXPANSIONS = 1200        # nodes que pot explorar la cerca A*
EDGE_POWER = 2.5             # cost d'una aresta = (1 - similitud) ** EDGE_POWER
H_WEIGHT = 1.0               # pes de l'heurística de l'A*
MAX_PATH = 12                # màxim de prompts a la resposta de la Fase 3
EXTRA_PER_NODE = 1           # prompts extra (veïns) afegits després de cada pas intermedi
PATH_MODE = "hybrid"         # "graph" = A* sobre veïns, "interp" = imatges properes a punts
                             # interpolats entre origen i destí, "hybrid" = totes dues,
                             # "interp_text" = com "interp" però amb els vectors de text
INTERP_STEPS = 5             # imatges intermèdies als modes "interp" i "hybrid"
SEED = 2026
DIAG_LIMIT = 5               # consultes no resoltes que mostren un diagnòstic
# Formes en què es pot identificar una imatge: UUID d'ImageData, clau del JSON,
# nom d'arxiu, nom sense extensió i UUID5 d'aquests noms.
SPACES = ("internal", "key", "base", "stem", "u5key", "u5base", "u5stem", "u5png")


class Gallery:
    """Minimal result container: find_similar_images() must return an object
    with an `images` attribute holding the list of UUIDs (you can also use your
    own Gallery class, as long as it has `images`)."""

    def __init__(self):
        self.gallery_name = ""
        self.description = ""
        self.created_date = datetime.now().strftime("%Y-%m-%d")
        self.images = []


class RecommenderSystem:
    """
    Recommender system for finding similar images and generating transition paths.

    Attributes:
        vectors_path: Path to the JSON file containing CLIP vectors
    """

    def __init__(self, vectors_path: str, image_data=None, image_id=None):
        """
        Carrega els vectors CLIP. Les claus del JSON poden ser UUID o noms de
        fitxer; es converteixen sempre a UUID amb ImageData/ImageID.
        """
        self.vectors_path = vectors_path
        self.image_data = image_data
        self.image_id = image_id

        self.uuids = []        # UUID de cada imatge (posició = índex intern)
        self.keys = []         # clau original del JSON de cada imatge
        self.pos = {}          # UUID -> índex intern
        self.vecs = []         # vectors CLIP d'imatge normalitzats
        self.tvecs = []        # vectors de text normalitzats (None si no n'hi ha)
        self.joint = []        # vectors combinats (imatge + text) normalitzats
        self.red = []          # vectors reduïts i normalitzats
        self._centroids = []   # centroides dels clústers (buit = cerca exacta)
        self._members = []     # índexs de les imatges de cada clúster
        self._cache = {}       # índex -> [(similitud, índex veí), ...] ordenat
        self._ready = False
        self._spaces = {}      # forma d'identificar -> llista d'ids (un per imatge)
        self._alias = {}       # id (de qualsevol forma) -> (forma, índex)
        self._diag_left = DIAG_LIMIT

        self._load_vectors()

    # ------------------------------------------------------------ càrrega
    def _uuid_maps(self):
        """(conjunt d'UUID, nom d'arxiu -> UUID) a partir d'ImageData."""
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
        """Converteix una clau del JSON (UUID o nom d'arxiu) en UUID."""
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

            temb = entry.get("text_embedding") if isinstance(entry, dict) else None
            tnorm = math.sqrt(_dot(temb, temb)) if temb else 0.0
            if tnorm and len(temb) == len(emb):
                v_txt = [x / tnorm for x in temb]
                comb = [0.5 * a + 0.5 * b for a, b in zip(v_img, v_txt)]
                cnorm = math.sqrt(_dot(comb, comb)) or 1.0
                v_joint = [x / cnorm for x in comb]
            else:
                v_txt = None
                v_joint = v_img

            self.pos[uuid] = len(self.uuids)
            self.uuids.append(uuid)
            self.keys.append(str(key))
            self.vecs.append(v_img)
            self.tvecs.append(v_txt)
            self.joint.append(v_joint)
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
        return str(uuidlib.uuid5(ns, stem + ".png"))          # u5png

    def _space_ids(self, space):
        ids = self._spaces.get(space)
        if ids is None:
            ids = [self._make_id(space, i) for i in range(len(self.uuids))]
            self._spaces[space] = ids
        return ids

    def _build_aliases(self):
        """Permet identificar cada imatge amb qualsevol de les formes de SPACES."""
        self._alias = {}
        for space in SPACES:
            for i, ident in enumerate(self._space_ids(space)):
                self._alias.setdefault(ident, (space, i))

    def _resolve_id(self, ident):
        """(forma, índex intern) d'un identificador, o None si no el coneixem."""
        try:
            return self._alias.get(ident)
        except TypeError:
            return None

    def _unresolved(self, ident):
        """Les primeres vegades, fa visible el problema amb un error informatiu."""
        if self._diag_left > 0:
            self._diag_left -= 1
            raise LookupError(
                "Identificador no trobat: {!r} | imatges: {} | exemples: UUID={!r} clau={!r}".format(
                    ident, len(self.uuids), self.uuids[:2], self.keys[:2]))

    # ------------------------------------------------------------ índex
    def preprocess(self):
        """Construeix l'índex i precalcula veïns mentre quedi temps."""
        if self._ready:
            return
        t0 = time.perf_counter()
        if len(self.uuids) > BRUTE_FORCE_LIMIT:
            try:
                self._build_index(t0)
            except Exception:
                self._centroids, self._members = [], []   # cerca exacta
        if time.perf_counter() - t0 < MAX_BEFORE_PRECOMPUTE:
            self._precompute()
        self._ready = True

    def _build_index(self, t0):
        n = len(self.vecs)
        dim = len(self.vecs[0])
        rd = min(REDUCED_DIM, dim)
        rng = random.Random(SEED)

        # 1) projecció aleatòria a rd components
        proj = [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(rd)]
        red = []
        for v in self.vecs:
            r = [_dot(row, v) for row in proj]
            nr = math.sqrt(_dot(r, r)) or 1.0
            red.append([x / nr for x in r])
        self.red = red

        # 2) k-means esfèric sobre els vectors reduïts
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
        for i in range(len(self.uuids)):
            if (i & 31) == 0 and time.perf_counter() > deadline:
                break
            if i not in self._cache:
                self._cache[i] = self._top(i, KNN)

    def _top(self, i, k):
        """[(similitud, índex)] dels k veïns més propers a i, de més a menys."""
        v = self.vecs[i]
        if not self._centroids:                       # cerca exacta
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

    def _neighbors(self, i):
        res = self._cache.get(i)
        if res is None:
            res = self._top(i, KNN)
            self._cache[i] = res
        return res[:KNN]

    # ------------------------------------------------------------ similitud
    @staticmethod
    def cosine_similarity(vec_a, vec_b):
        """
        Compute cosine similarity between two vectors (-1.0 to 1.0).
        Returns 0.0 for empty vectors or zero norms.
        """
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        norm_a = sum(a * a for a in vec_a) ** 0.5
        norm_b = sum(b * b for b in vec_b) ** 0.5
        return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0

    # ------------------------------------------------------------ Fase 2
    def find_similar_images(self, query_uuid: str, k: int = 10) -> Gallery:
        """
        Find k most similar images to a query image (the query is not included).

        Returns:
            Gallery object with images field containing top-k similar UUIDs
            ordered from most to least similar
        """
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
        ids = self._space_ids(space)           # mateixa forma d'identificar que la consulta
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
        """Camí d'índexs de a fins a b amb A* sobre el graf de veïns."""
        vecs = self.joint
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
            for _, v in self._neighbors(u):
                if v in closed:
                    continue
                sim = _dot(vecs[u], vecs[v])
                ng = gu + max(1e-6, 1.0 - sim) ** EDGE_POWER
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

    def _interp_path(self, a, b, text=False):
        """Camí a, w1, ..., wm, b: cada wk és la imatge més propera al punt
        interpolat entre els vectors d'a i b (a distància k/(m+1))."""
        vecs = self.tvecs if text else self.joint
        if vecs[a] is None or vecs[b] is None:
            vecs = self.joint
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
        """Nodes del camí A* i de la interpolació, ordenats d'a cap a b."""
        vecs = self.joint
        va, vb = vecs[a], vecs[b]
        nodes = set(self._shortest_path(a, b)) | set(self._interp_path(a, b))
        nodes.discard(a)
        nodes.discard(b)
        # progrés: més a prop d'a que de b -> primer
        ordered = sorted(nodes, key=lambda i: _dot(vecs[i], vb) - _dot(vecs[i], va))
        return [a] + ordered + [b]

    @staticmethod
    def _limit_path(path):
        """Redueix el camí a MAX_PATH nodes (sempre amb origen i destí)."""
        if len(path) <= MAX_PATH:
            return path
        idx = sorted({round(i * (len(path) - 1) / (MAX_PATH - 1)) for i in range(MAX_PATH)})
        return [path[i] for i in idx]

    def find_transition_prompts(self, uuid_1: str, uuid_2: str) -> list:
        """
        Find a transition path of prompts connecting two images.
        First element is the prompt of uuid_1, last is the prompt of uuid_2.
        """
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
            path = self._limit_path(self._interp_path(a, b))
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
            if EXTRA_PER_NODE and 0 < n < last:          # prompts de veïns del pas
                added = 0
                for _, j in self._neighbors(i):
                    if j in on_path:
                        continue
                    q = self._prompt(self.uuids[j])
                    if q and q not in prompts:
                        prompts.append(q)
                        added += 1
                        if added >= EXTRA_PER_NODE:
                            break
        return prompts
