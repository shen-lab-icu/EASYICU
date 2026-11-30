"""Fail-closed source-absence semantics check for cross-database replication."""


def check_absence_semantics(primary, target, diffs):
    ak, miss = "absence_semantics", "evidence_unavailable"
    tag = f"{ak}_mismatch"

    def extract(data):
        def tok(v):
            return v.strip().casefold() if type(v) is str and v.strip() else None

        defs = data.get("definitions") if isinstance(data, dict) else 0
        rt = data.get(ak) if isinstance(data, dict) else 0
        if not (isinstance(defs, list | None) and isinstance(rt, dict | None)):
            return None
        top, out = {k.strip(): tok(v) for k, v in (rt or {}).items() if tok(k)}, {}
        if len(top) != len(rt or ()) or None in top.values():
            return None
        for r in defs or ():
            if not isinstance(r, dict) or not tok(r.get("key")):
                return None
            if (k := r["key"].strip()) == "population":
                continue
            has, raw, nr = ak in r, r.get(ak), r.get("null_reasons")
            sem, pol = tok(raw) if has else top.get(k), tok(r.get("absence"))
            ok_s = k not in out and (raw is None or sem) and (has or k in top)
            ok_p = ("absence" not in r or pol) and (not has or sem == top.get(k, sem))
            ok_n = sem or pol or (isinstance(nr, dict) and tok(nr.get(ak)))
            if not (ok_s and ok_p and ok_n):
                return None
            out[k] = (sem, pol)
        return ({k: (v, None) for k, v in top.items()} | out) or None

    left, right = extract(primary), extract(target)
    base = {k: list(v) for k, v in (diffs or {}).items() if k != "population"}
    res = None if (left and right and left.keys() == right.keys()) else miss
    for k, (ls, lp) in () if res else sorted(left.items()):
        if ls != right[k][0] or (lp and right[k][1] and lp != right[k][1]):
            res, base[k] = tag, list(dict.fromkeys([*base.get(k, ()), tag]))
        res = miss if not res and lp != right[k][1] else res
    if not res and isinstance(diffs, dict):
        keep = {k: v for k, rs in base.items() if (v := [x for x in rs if x != tag])}
        diffs.clear() or diffs.update(keep)
    return {"reason": res, "definition_differences": base} if res else None
