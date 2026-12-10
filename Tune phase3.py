# -*- coding: utf-8 -*-
"""
tune_phase3.py : prova variants de l'algorisme de la Fase 3 amb les dades REALS
i la puntuació REAL (scoring.py + sample_answers/phase3_sample.json).

Posa'l a la mateixa carpeta que RecommenderSystem.py, ImageFiles.py, ImageID.py,
ImageData.py, SearchMetadata.py, cfg.py, runner.py, scoring.py i sample_answers/.
Executa:   python tune_phase3.py  [camí a clip_vectors_2026.json]
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.getcwd())

import runner                      # noqa: E402
import scoring                     # noqa: E402
import RecommenderSystem as RS     # noqa: E402

VECTORS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "clip_vectors_2026.json")
with open(os.path.join(HERE, "sample_answers", "phase3_sample.json"), encoding="utf-8") as f:
    SAMPLE = json.load(f)
PAIRS = [[t["uuid_1"], t["uuid_2"]] for t in SAMPLE["transitions"]]

# --- càrrega de les imatges, igual que fa l'autograder ---
r = runner.Runner({"limits": {"setup": 600}}, None, capture=False)
mods = r.imports()
image_data, image_id = r.setup(mods)
print("Imatges carregades:", r.p["setup"].get("metadata"))

RS.PRECOMPUTE_SECONDS = 20          # per a les proves n'hi ha prou
t0 = time.perf_counter()
system = RS.RecommenderSystem(VECTORS, image_data, image_id)
system.preprocess()
print("Sistema preparat en %.0f s" % (time.perf_counter() - t0))

BASE = dict(EDGE_POWER=1.0, H_WEIGHT=1.0, KNN=10, MAX_PATH=12, EXTRA_PER_NODE=0, MAX_EXPANSIONS=600)
VARIANTS = [("base", {})]
for ep in (0.0, 1.0, 2.0, 4.0):
    for hw in (0.0, 1.0):
        for knn in (10, 20):
            if (ep, hw, knn) != (1.0, 1.0, 10):
                VARIANTS.append(("ep=%g hw=%g knn=%d" % (ep, hw, knn), dict(EDGE_POWER=ep, H_WEIGHT=hw, KNN=knn)))
for extra in (1, 2, 4):
    for ep in (1.0, 2.0):
        VARIANTS.append(("ep=%g + %d veïns/pas" % (ep, extra), dict(EDGE_POWER=ep, EXTRA_PER_NODE=extra)))
VARIANTS.append(("ep=2 maxpath=20", dict(EDGE_POWER=2.0, MAX_PATH=20)))
VARIANTS.append(("ep=4 maxpath=20", dict(EDGE_POWER=4.0, MAX_PATH=20)))

rows = []
for name, change in VARIANTS:
    for k, v in BASE.items():
        setattr(RS, k, change.get(k, v))
    system._cache.clear()
    results, total = [], 0.0
    for a, b in PAIRS:
        t1 = time.perf_counter()
        try:
            prompts = system.find_transition_prompts(a, b)
            res = {"uuid_1": a, "uuid_2": b, "prompts": prompts}
        except Exception as exc:
            res = {"uuid_1": a, "uuid_2": b, "error": str(exc)}
        res["time"] = time.perf_counter() - t1
        total += res["time"]
        results.append(res)
    p3 = {"ran": True, "results": results, "time": total}
    try:
        score, quality, _ = scoring.score_phase3(p3, SAMPLE, time_scale=1.0)
    except Exception as exc:
        score, quality = -1, -1
        print("  (error de scoring: %s)" % exc)
    steps = [len(x.get("prompts", [])) for x in results]
    rows.append((quality, score, name, steps, total))
    print("%-28s qualitat=%s  punts=%s  passos=%s  temps=%.1fs" % (
        name, "%.3f" % quality if isinstance(quality, float) else quality,
        "%.1f" % score if isinstance(score, float) else score, steps, total))

print("\n=== MILLORS VARIANTS (per qualitat) ===")
for q, sc, name, steps, tt in sorted(rows, key=lambda x: -(x[0] if isinstance(x[0], float) else -1))[:8]:
    print("%-28s qualitat=%s  passos=%s" % (name, q, steps))
