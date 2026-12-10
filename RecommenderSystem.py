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


# ---- paràmetres (optimitzats per velocitat i qualitat de Fase 3) ----------
REDUCED_DIM = 64             # components dels vectors reduïts
N_PROBE = 8                  # clústers que es miren per consulta (accelera Fase 2 i precàlcul)
RERANK = 65                  # candidats reordenats amb el cosinus exacte
BRUTE_FORCE_LIMIT = 3000     # amb menys imatges es fa cerca exacta
KMEANS_ITERS = 4
INDEX_SECONDS = 90.0         # temps màxim per construir l'índex
PRECOMPUTE_SECONDS = 60.0    # temps màxim per precalcular veïns a preprocess()
MAX_BEFORE_PRECOMPUTE = 200.0
KNN = 20                     # més veïns per evitar camins tallats a la Fase 3
MAX_EXPANSIONS = 300         # nodes màxims explorats a l'A* bidireccional
EDGE_POWER = 2.2             # penalitza salts grans -> força passos molt més suaus
H_WEIGHT = 1.15              # guia l'A* cap al destí mantenint suavitat
MAX_PATH = 10                # màxim de prompts a la resposta de la Fase 3
EXTRA_PER_NODE = 0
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
    """
    Recommender system for finding similar images and generating transition paths.
    """

    def __init__(self, vectors_path: str, image_data=None, image_id=None):
        self.vectors_path = vectors_path
        self.image_data = image_data
        self.image_id = image_id

        self.uuids = []        # UUID de cada imatge (posició = índex intern)
        self.keys = []         # clau original del JSON de cada imatge
        self.pos = {}          # UUID -> índex intern
        self.vecs = []         # vectors CLIP normalitzats (llistes de floats)
        self.red = []          # vectors reduïts i normalitzats
        self._centroids = []   # centroides dels clústers (buit = cerca exacta)
        self._members = []     # índexs de les imatges de cada clúster
        self._cache = {}       # índex -> [(similitud, índex veí), ...] ordenat
        self._prompts = []     # memòria cau de prompts per índex intern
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
            self.pos[uuid] = len(self.uuids)
            self.uuids.append(uuid)
            self.keys.append(str(key))
            self.vecs.append([x * inv for x in emb])

        self._prompts = [self._fetch_prompt(u) for u in self.uuids]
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
        ids = self._space_ids(space)
        gallery.images = [ids[j] for _, j in res[:k]]
        return gallery

    # ------------------------------------------------------------ Fase 3
    def _fetch_prompt(self, uuid):
        if self.image_data is None:
            return ""
        try:
            p = self.image_data.get_prompt(uuid)
        except Exception:
            return ""
        if p is None or p == "None":
            return ""
        return str(p).strip()

    def _prompt_by_idx(self, i):
        if i < len(self._prompts):
            return self._prompts[i]
        return self._fetch_prompt(self.uuids[i])

    def _shortest_path(self, a, b):
        """
        Cerca A* bidireccional entre a i b penalitzant salts bruscos (EDGE_POWER)
        i evitant nodes intermedis sense prompt.
        """
        vecs = self.vecs
        prompts = self._prompts
        va, vb = vecs[a], vecs[b]
        inf = float("inf")

        # Frontera endavant (des de a) i endarrere (des de b)
        g_f = {a: 0.0}
        g_b = {b: 0.0}
        prev_f = {}
        prev_b = {}
        closed_f = set()
        closed_b = set()

        h0 = 1.0 - _dot(va, vb)
        heap_f = [(H_WEIGHT * h0, 0.0, a)]
        heap_b = [(H_WEIGHT * h0, 0.0, b)]

        best_meet = None
        best_cost = inf
        best_f = (h0, a)
        best_b = (h0, b)
        expansions = 0

        while heap_f and heap_b and expansions < MAX_EXPANSIONS:
            # --- pas endavant ---
            _, gu, u = heapq.heappop(heap_f)
            if u not in closed_f:
                closed_f.add(u)
                expansions += 1
                if u in g_b and gu + g_b[u] < best_cost:
                    best_cost = gu + g_b[u]
                    best_meet = u
                if best_meet is not None and gu >= best_cost:
                    break
                for sim, v in self._neighbors(u):
                    if v in closed_f:
                        continue
                    if v != b and not prompts[v]:
                        continue
                    ng = gu + max(1e-6, 1.0 - sim) ** EDGE_POWER
                    if ng < g_f.get(v, inf):
                        g_f[v] = ng
                        prev_f[v] = u
                        if v in g_b and ng + g_b[v] < best_cost:
                            best_cost = ng + g_b[v]
                            best_meet = v
                        hv = 1.0 - _dot(vecs[v], vb)
                        if hv < best_f[0]:
                            best_f = (hv, v)
                        heapq.heappush(heap_f, (ng + H_WEIGHT * hv, ng, v))

            # --- pas endarrere ---
            _, gu, u = heapq.heappop(heap_b)
            if u not in closed_b:
                closed_b.add(u)
                expansions += 1
                if u in g_f and gu + g_f[u] < best_cost:
                    best_cost = gu + g_f[u]
                    best_meet = u
                if best_meet is not None and gu >= best_cost:
                    break
                for sim, v in self._neighbors(u):
                    if v in closed_b:
                        continue
                    if v != a and not prompts[v]:
                        continue
                    ng = gu + max(1e-6, 1.0 - sim) ** EDGE_POWER
                    if ng < g_b.get(v, inf):
                        g_b[v] = ng
                        prev_b[v] = u
                        if v in g_f and ng + g_f[v] < best_cost:
                            best_cost = ng + g_f[v]
                            best_meet = v
                        hv = 1.0 - _dot(vecs[v], va)
                        if hv < best_b[0]:
                            best_b = (hv, v)
                        heapq.heappush(heap_b, (ng + H_WEIGHT * hv, ng, v))

        if best_meet is not None:
            left = [best_meet]
            while left[-1] != a:
                left.append(prev_f[left[-1]])
            left.reverse()

            right = []
            cur = best_meet
            while cur != b:
                cur = prev_b[cur]
                right.append(cur)
            return left + right

        # Fallback si no s'han trobat les dues fronteres: uneix els dos punts més propers
        left = [best_f[1]]
        while left[-1] != a:
            left.append(prev_f[left[-1]])
        left.reverse()

        right = [best_b[1]]
        while right[-1] != b:
            right.append(prev_b[right[-1]])
        return left + right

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
        path = [a] if a == b else self._limit_path(self._shortest_path(a, b))

        prompts = []
        last = len(path) - 1
        on_path = set(path)
        for n, i in enumerate(path):
            p = self._prompt_by_idx(i)
            if not p and n not in (0, last):
                continue
            if prompts and prompts[-1] == p:
                continue
            prompts.append(p)
            if EXTRA_PER_NODE and 0 < n < last:
                added = 0
                for _, j in self._neighbors(i):
                    if j in on_path:
                        continue
                    q = self._prompt_by_idx(j)
                    if q and q not in prompts:
                        prompts.append(q)
                        added += 1
                        if added >= EXTRA_PER_NODE:
                            break
        return prompts
