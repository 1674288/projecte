import heapq
import json
import math
import random
import time
import uuid as uuidlib
from datetime import datetime
from operator import mul

try:
    import numpy as np
    HAS_NP = True
except ImportError:
    HAS_NP = False

try:
    from math import sumprod as _dot
except ImportError:
    def _dot(a, b):
        return sum(map(mul, a, b))


# ---- paràmetres ----------------------------------------------------------
REDUCED_DIM = 64
N_PROBE = 12
RERANK = 100
BRUTE_FORCE_LIMIT = 3000
KMEANS_ITERS = 5
INDEX_SECONDS = 45.0
PRECOMPUTE_SECONDS = 25.0
KNN = 25                     # més connectivitat al graf de transicions
MAX_EXPANSIONS = 2500        # amb veïns precalculats, 2500 expansions triguen < 0.02 s
EDGE_POWER = 1.5             # equilibri entre passos suaus i no quedar encallat
H_WEIGHT = 1.05
MAX_PATH = 12
ALPHA_TEXT = 0.65            # pes del text_embedding vs image_embedding a Fase 3
SEED = 2026
DIAG_LIMIT = 5
SPACES = ("internal", "key", "base", "stem", "u5key", "u5base", "u5stem", "u5png")


class Gallery:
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
        self.vecs = []         # image_embedding normalitzat
        self.tvecs = []        # embedding combinat (text + imatge) per Fase 3
        self.red = []
        self._centroids = []
        self._members = []
        self._cache = {}       # veïns Fase 2 (imatge)
        self._tgraph = {}      # veïns Fase 3 (semàntic text+imatge)
        self._prompts = []
        self._np_vecs = None
        self._np_tvecs = None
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
            if isinstance(entry, dict):
                emb = entry.get("image_embedding")
                temb = entry.get("text_embedding")
            else:
                emb, temb = entry, None
            if not emb:
                continue

            uuid = self._to_uuid(key, uuids, names)
            if uuid in self.pos:
                continue

            norm = math.sqrt(_dot(emb, emb))
            if not norm:
                continue
            inv = 1.0 / norm
            v_norm = [x * inv for x in emb]

            # Vector semàntic per Fase 3 (combina text_embedding + image_embedding)
            if temb and len(temb) == len(emb):
                tnorm = math.sqrt(_dot(temb, temb))
                if tnorm > 0:
                    tinv = 1.0 / tnorm
                    comb = [ALPHA_TEXT * (t * tinv) + (1.0 - ALPHA_TEXT) * im
                            for t, im in zip(temb, v_norm)]
                    cnorm = math.sqrt(_dot(comb, comb)) or 1.0
                    t_norm = [x / cnorm for x in comb]
                else:
                    t_norm = v_norm
            else:
                t_norm = v_norm

            self.pos[uuid] = len(self.uuids)
            self.uuids.append(uuid)
            self.keys.append(str(key))
            self.vecs.append(v_norm)
            self.tvecs.append(t_norm)

        self._prompts = [self._fetch_prompt(u) for u in self.uuids]
        if HAS_NP and self.vecs:
            self._np_vecs = np.asarray(self.vecs, dtype=np.float32)
            self._np_tvecs = np.asarray(self.tvecs, dtype=np.float32)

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

        # Camí ràpid amb NumPy (~1 segon per 10.000 imatges, top-k 100% exacte)
        if HAS_NP and self._np_vecs is not None:
            self._precompute_numpy()
            self._ready = True
            return

        # Fallback Python pur si no hi ha NumPy
        if len(self.uuids) > BRUTE_FORCE_LIMIT:
            try:
                self._build_index(t0)
            except Exception:
                self._centroids, self._members = [], []
        self._precompute()
        self._ready = True

    def _precompute_numpy(self):
        """Calcula per blocs els KNN exactes d'imatge i de text+imatge en < 1.5s."""
        n = len(self.uuids)
        batch = 512
        k_img = max(10, KNN)

        # 1) Veïns per Fase 2 (image_embedding)
        V = self._np_vecs
        VT = V.T
        for start in range(0, n, batch):
            end = min(start + batch, n)
            sims = V[start:end] @ VT
            for row_idx in range(end - start):
                i = start + row_idx
                row = sims[row_idx]
                row[i] = -2.0
                top_idx = np.argpartition(row, -k_img)[-k_img:]
                top_idx = top_idx[np.argsort(row[top_idx])[::-1]]
                self._cache[i] = [(float(row[j]), int(j)) for j in top_idx]

        # 2) Graf semàntic per Fase 3 (només nodes amb prompt per evitar forats)
        valid = [i for i, p in enumerate(self._prompts) if p]
        if len(valid) > KNN + 1:
            valid_arr = np.asarray(valid, dtype=np.int32)
            TV = self._np_tvecs[valid_arr]
            TVT = TV.T
            m = len(valid)
            for start in range(0, m, batch):
                end = min(start + batch, m)
                sims = TV[start:end] @ TVT
                for r_idx in range(end - start):
                    orig_i = valid[start + r_idx]
                    row = sims[r_idx]
                    row[start + r_idx] = -2.0
                    top_local = np.argpartition(row, -KNN)[-KNN:]
                    top_local = top_local[np.argsort(row[top_local])[::-1]]
                    self._tgraph[orig_i] = [
                        (float(row[loc]), int(valid_arr[loc])) for loc in top_local
                    ]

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
        for i in range(len(self.uuids)):
            if (i & 31) == 0 and time.perf_counter() > deadline:
                break
            if i not in self._cache:
                self._cache[i] = self._top(i, KNN)

    def _top(self, i, k):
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

    def _neighbors(self, i):
        res = self._cache.get(i)
        if res is None:
            res = self._top(i, KNN)
            self._cache[i] = res
        return res[:KNN]

    def _tneighbors(self, i):
        res = self._tgraph.get(i)
        if res is not None:
            return res
        return self._neighbors(i)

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
        """A* sobre el graf semàntic (text+imatge) de a fins a b."""
        tvecs = self.tvecs
        target = tvecs[b]
        inf = float("inf")
        g = {a: 0.0}
        prev = {}
        closed = set()
        h0 = 1.0 - _dot(tvecs[a], target)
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
            for sim, v in self._tneighbors(u):
                if v in closed:
                    continue
                ng = gu + max(1e-6, 1.0 - sim) ** EDGE_POWER
                if ng < g.get(v, inf):
                    g[v] = ng
                    prev[v] = u
                    hv = 1.0 - _dot(tvecs[v], target)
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
        path = [a] if a == b else self._limit_path(self._shortest_path(a, b))

        prompts = []
        last = len(path) - 1
        for n, i in enumerate(path):
            p = self._prompt_by_idx(i)
            if not p and n not in (0, last):
                continue
            if prompts and prompts[-1] == p:
                continue
            prompts.append(p)
        return prompts
