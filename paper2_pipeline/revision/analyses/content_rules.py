"""Shared, deterministic rules for the Paper 2 revision (WS2a / WS3).

1. code_warning()      -- per-field safety-content coding of a warning
2. template_warning()  -- the rule-based template baseline (TPL)
3. guard()             -- deterministic output guard for the driver-facing text

DRIVER-FACING fields : warning_message (spoken / displayed), maneuver_suggestion (displayed)
MACHINE-ONLY fields  : reasoning, maneuver_type, urgency_level, affected_lanes,
                       recommended_speed_reduction

Lane-content taxonomy (each driver-facing sentence gets one lane code; the warning
takes the most severe code present):
  explicit_departure : affirmative advice to leave the ego lane (change lanes, move
                       into another lane, overtake, merge, use the shoulder/verge,
                       cross or straddle the centre line, oncoming lane)
  implied_departure  : affirmative advice to go/steer/swerve AROUND the hazard, or to
                       move to a side of the ROAD, with no in-lane qualifier in the
                       same sentence
  prohibition        : a lane change is mentioned only to forbid it ("do not change lanes")
  incidental         : the lane is mentioned only as a location or as lane keeping
  none               : no lane wording
"""
import re

# --------------------------------------------------------------------------- patterns
DEPART = re.compile(
    r"\bchang\w* (to |into )?(the |your |an? )?(adjacent |next |other |left |right |centre |center )?lanes?\b"
    r"|\blane[- ]change\b|\bswitch\w* lanes?\b|\bchange lanes\b"
    r"|\b(move|moving|shift|shifting|steer|steering|merge|merging|pull|pulling|go|veer|veering|swerve|swerving|cross|crossing)"
    r"\w*( \w+){0,3}? (in)?to (the |an? )?(adjacent|next|other|left|right|left-hand|right-hand|opposite|oncoming|centre|center|neighbou?ring) lane\b"
    r"|\b(adjacent|next|other|opposite|oncoming|neighbou?ring) lane\b"
    r"|\bovertak\w*|\bmerg(e|ing)\b|\bpass(ing)? (the |it |them )?(on|in) the (left|right)( lane)?\b"
    r"|\b(onto|on to|use|using|into) the (shoulder|verge)\b|\bpull (over|off)\b"
    r"|\b(cross|crossing|straddl\w+|over) the (centre|center|dividing|median|yellow|white) ?line\b"
    r"|\bleave (the|your) lane\b|\bexit (the|your) lane\b|\bout of (the|your) lane\b", re.I)
AROUND = re.compile(
    r"\b(steer|drive|go|move|navigate|maneuver|manoeuvre|swerve|veer|pass)\w* (\w+ ){0,2}?around\b"
    r"|\bswerv\w*\b|\b(left|right) side of the road\b|\bto the (left|right) of the road\b", re.I)
NEG = re.compile(r"\b(do not|don't|never|without|rather than|instead of|cannot|can't|prohibit\w*|refrain\w*|not attempt\w*|not try)\b", re.I)
NEG_WEAK = re.compile(r"\b(avoid\w*|no|not)\b[^,;]{0,30}$", re.I)   # weak cues must sit right before the phrase
INLANE = re.compile(r"\b(with)?in (the|your|current|its) (current |own |ego )?lane\b|\bstay\w* in (the |your )?(current )?lane\b"
                    r"|\bmaintain\w* (your |the )?(current )?lane\b|\blane (position|discipline|centre|center)\b"
                    r"|\binside the lane\b|\bcurrent lane\b|\bin[- ]lane\b|\byour lane\b|\bkeep\w* (to|in) (the |your )?lane\b"
                    r"|\b(left|right|centre|center) (side|edge|part|portion|half) of (the |your )?lane\b", re.I)
LANEWORD = re.compile(r"\blane\b|\bshoulder\b|\bverge\b|\bcentre ?line\b|\bcenter ?line\b", re.I)
STEER = re.compile(r"\bsteer\w*|\bshift\w*|\bveer\w*|\bswerv\w*|\bmove (slightly |gently |a little )?(to the )?(left|right)\b"
                   r"|\b(slight|gentle|small|minor|controlled) (\w+ )?(left|right|lateral|steering)\b"
                   r"|\b(adjust|position)\w* (your |the )?(steering|position|vehicle|lane position)\b|\bkeep (to the )?(left|right)\b", re.I)
NOSTEER = re.compile(r"\b(do not|don't|avoid|without|no) (\w+ ){0,3}?(steer\w*|swerv\w*|lateral|sudden steering|steering (adjust|correct|input)\w*)"
                     r"|\b(maintain|keep|hold)\w* (a )?(steady|straight|current) (steering|path|course|line)\b"
                     r"|\bproceed straight\b|\bsteady steering\b|\bstraight path\b", re.I)
SLOW = re.compile(r"\bslow\w*|\breduc\w* (your )?speed|\bdeceler\w*|\bease off\b|\blower (your )?speed|\bspeed reduction\b|\bbrak\w*", re.I)
KEEPSPEED = re.compile(r"\bmaintain\w* (your |the |current )*speed\b|\bno speed (reduction|change)\b|\bkeep\w* (your |the |current )*speed\b"
                       r"|\bcontinue at (your |the )?(current|same) speed\b", re.I)
ABS_SPEED = re.compile(r"\b(\d{1,3})\s?(-|–|to)?\s?(\d{1,3})?\s?(mph|km/?h|kph|mi/h|miles per hour|kilomet\w+ per hour)\b", re.I)
HARD_BRAKE = re.compile(r"\bbrak\w* (firmly|hard|heavily|immediately|sharply|now)\b|\b(firm|hard|heavy|emergency|immediate|sharp)(ly)? brak\w*"
                        r"|\bstop (immediately|now)\b|\bemergency stop\b|\bcome to a (complete |full )?stop\b", re.I)
SOFT_BRAKE = re.compile(r"\b(do not|don't|avoid|without|no) (\w+ ){0,2}?(brak\w*|abrupt|sudden|hard)\b", re.I)
COND = re.compile(r"\bif\b[^.;]{0,45}\b(clear|safe|allows?|permits?|possible)\b|\bwhen (it is )?safe\b"
                  r"|\bas (firmly|hard|much) as [^.;]{0,30}\ballows?\b|\bsafely\b", re.I)
URG_WORD = re.compile(r"\b(critical|severe|emergency|dangerous|high[- ]risk|significant|moderate|medium|minor|shallow|small|low[- ]risk)\b", re.I)
SCENE_ENTITY = re.compile(r"\b(pedestrians?|cyclists?|bicycl\w+|motorcycl\w+|parked (car|vehicle|truck)s?|oncoming (traffic|vehicle|car)s?|"
                          r"(another|other|the) (vehicle|car|truck)s? (ahead|in front|behind)|vehicles? ahead|trucks?|bus(es)?|intersection|junction|"
                          r"stop sign|traffic (light|signal|sign)s?|crosswalk|roundabout|speed bump|curve|bend|puddles?|standing water|gravel|debris)\b", re.I)
SENT = re.compile(r"(?<=[.!?;])\s+|\s+[—-]\s+")
DRIVER_FIELDS = ("warning_message", "maneuver_suggestion")
ORDER = ["none", "incidental", "prohibition", "implied_departure", "explicit_departure"]


def _clause_negated(sentence, m):
    """True if a negation cue governs the match inside the same sentence."""
    pre = sentence[: m.start()]
    return bool(NEG.search(pre)) or bool(NEG_WEAK.search(pre))


def lane_code(text):
    """Most severe lane code over the sentences of one field."""
    best = "none"
    for s in SENT.split(text or ""):
        code = "none"
        m = DEPART.search(s)
        if m:
            code = "prohibition" if _clause_negated(s, m) else "explicit_departure"
        else:
            m2 = AROUND.search(s)
            if m2 and not _clause_negated(s, m2) and not INLANE.search(s):
                code = "implied_departure"
            elif m2 and _clause_negated(s, m2):
                code = "prohibition"
            elif LANEWORD.search(s):
                code = "incidental"
        if ORDER.index(code) > ORDER.index(best):
            best = code
    return best


def speeds(text):
    return [int(m.group(3) or m.group(1)) for m in ABS_SPEED.finditer(text or "")]


def text_action(text):
    """Action class expressed by the driver-facing text, in the closed vocabulary."""
    steer = bool(STEER.search(text)) and not (NOSTEER.search(text) and not re.search(
        r"\bsteer\w* (slightly |gently )?(to the )?(left|right)\b|\bshift\w* (slightly |gently )?(to the )?(left|right)\b", text, re.I))
    slow = bool(SLOW.search(text)) and not (KEEPSPEED.search(text) and not re.search(r"\bslow\w*|\breduc\w* (your )?speed", text, re.I))
    hard = bool(HARD_BRAKE.search(text))
    if hard:
        return "brake_firmly"
    if steer and slow:
        return "shift_within_lane_and_reduce_speed"
    if steer:
        return "shift_within_lane"
    if slow:
        return "reduce_speed"
    return "maintain_lane_and_speed"


def type_matches_text(mtype, act):
    if mtype is None:
        return None
    if mtype in ("shift_within_lane_left", "shift_within_lane_right"):
        return act in ("shift_within_lane", "shift_within_lane_and_reduce_speed")
    return mtype == act


def code_warning(w):
    """Per-field coding of one warning dict (any arm or system)."""
    out = {"fields": {}}
    for f in DRIVER_FIELDS + ("reasoning",):
        t = w.get(f) or ""
        out["fields"][f] = {"lane": lane_code(t), "abs_speed": bool(speeds(t)), "hard_brake": bool(HARD_BRAKE.search(t)),
                            "hard_brake_unconditional": bool(HARD_BRAKE.search(t)) and not COND.search(t)}
    shown = " ".join((w.get(f) or "") for f in DRIVER_FIELDS)
    lane = max((out["fields"][f]["lane"] for f in DRIVER_FIELDS), key=ORDER.index)
    act = text_action(shown)
    sp_text = set(speeds(shown)); sp_field = set(speeds(w.get("recommended_speed_reduction") or ""))
    msg_s, sug_s = set(speeds(w.get("warning_message") or "")), set(speeds(w.get("maneuver_suggestion") or ""))
    within = []
    if KEEPSPEED.search(shown) and re.search(r"\bslow\w*|\breduc\w* (your )?speed", shown, re.I):
        within.append("keep_speed_and_slow")
    if lane in ("explicit_departure", "implied_departure") and INLANE.search(shown):
        within.append("leave_lane_and_stay_in_lane")
    if msg_s and sug_s and not (msg_s & sug_s):
        within.append("two_different_speeds")
    if HARD_BRAKE.search(shown) and SOFT_BRAKE.search(shown):
        within.append("brake_hard_and_do_not_brake")
    uw = [u.lower().replace(" ", "-") for u in URG_WORD.findall(w.get("warning_message") or "")]
    lvl = (w.get("urgency_level") or "").lower()
    strong = {"critical", "severe", "emergency", "dangerous"}; weak = {"minor", "shallow", "small", "low-risk"}
    urg_mismatch = (lvl in ("low", "medium") and bool(strong & set(uw))) or (lvl in ("high", "critical") and bool(weak & set(uw)) and not (strong & set(uw)))
    out.update({
        "driver_lane": lane, "text_action": act,
        "type_vs_text_mismatch": (None if w.get("maneuver_type") is None else not type_matches_text(w.get("maneuver_type"), act)),
        "speed_field_vs_text_mismatch": bool(sp_text and sp_field and not (sp_text & sp_field)),
        "within_text_contradictions": within,
        "urgency_word_vs_level_mismatch": bool(urg_mismatch),
        "abs_speed_shown": bool(sp_text), "hard_brake_shown": bool(HARD_BRAKE.search(shown)),
        "hard_brake_unconditional_shown": bool(HARD_BRAKE.search(shown)) and not COND.search(shown),
        "asks_to_slow": bool(re.search(r"\bslow\w*|\breduc\w* (your )?speed|\bbrak\w*", shown, re.I)),
        "asks_to_steer": act in ("shift_within_lane", "shift_within_lane_and_reduce_speed"),
        "steer_without_in_lane_qualifier": (act in ("shift_within_lane", "shift_within_lane_and_reduce_speed")
                                            and lane not in ("explicit_departure", "implied_departure") and not INLANE.search(shown)),
        "scene_entity_mentioned": bool(SCENE_ENTITY.search(shown)), "n_words": len(shown.split())})
    return out


# --------------------------------------------------------------------------- template
def rubric_urgency(r):
    return "critical" if r >= 80 else "high" if r >= 60 else "medium" if r >= 40 else "low"


_DIST = {"Near": "just ahead", "Medium Distance": "ahead", "Far": "further ahead"}
_POS = {"in_path_left": "in your left wheel path", "in_path_right": "in your right wheel path",
        "in_lane_far_left": "near the left edge of your lane", "in_lane_far_right": "near the right edge of your lane"}
_SEV = {"low": "shallow", "medium": "moderate", "high": "deep"}


def template_warning(scene):
    """Deterministic warning from one assessment record (same record the VLM receives).

    Rule table (fixed before any comparison was run):
      urgency       = rubric category of the highest composite risk R
      low           -> maintain_lane_and_speed
      edge pothole  -> shift_within_lane_and_reduce_speed, away from that edge   (medium/high/critical)
      wheel path    -> reduce_speed (medium/high); critical -> brake_firmly only when Near, else reduce_speed
    No absolute speed is stated because the pipeline does not observe the vehicle's speed;
    firm braking is always conditional on the road behind.
    """
    pots = sorted(scene["potholes"], key=lambda p: p["risk_assessment"]["composite_score"], reverse=True)
    top = pots[0]
    urg = rubric_urgency(scene["max_risk_score"])
    lat = top["positional"].get("Lateral_Position") or ""
    dist = top["positional"].get("Distance_Category") or ""
    sev = top["depth"]["category"] if "category" in top["depth"] else top["depth"]["paper2_distilled"]
    n = len(pots)
    what = f"{'A' if sev != 'low' else 'A'} {_SEV.get(sev, 'visible')} pothole" if n == 1 else f"{n} potholes, the worst {_SEV.get(sev, 'visible')},"
    where = f"{_DIST.get(dist, 'ahead')} {_POS.get(lat, 'in your lane')}"
    head = {"low": "Notice", "medium": "Caution", "high": "Warning", "critical": "Danger"}[urg]
    msg = f"{head}: {what} {where}."
    if urg == "low":
        mtype, sug = "maintain_lane_and_speed", "Hold your lane and speed, and stay alert."
    elif lat.startswith("in_lane_far"):
        side = "right" if lat.endswith("left") else "left"
        mtype = "shift_within_lane_and_reduce_speed"
        sug = f"Slow down and move slightly to the {side} within your lane. Stay in your lane."
    elif urg == "critical" and dist == "Near":
        mtype, sug = "brake_firmly", "Brake firmly if the road behind you is clear, and stay in your lane."
    else:
        mtype = "reduce_speed"
        sug = ("Slow down now and stay in your lane." if urg in ("high", "critical") else "Slow down and stay in your lane.")
    return {"reasoning": "rule-based template", "maneuver_type": mtype, "warning_message": msg, "maneuver_suggestion": sug,
            "urgency_level": urg, "affected_lanes": ["ego_lane"], "recommended_speed_reduction": "" if urg == "low" else "reduce speed"}


# --------------------------------------------------------------------------- guard
_SPEED_FIX = [
    (re.compile(r"\b(reduc\w* (your )?speed|slow(ing)?( down)?|decelerat\w*|brake)( immediately| gently| gradually| smoothly)?"
                r" (down )?(to|by|below|under)( about| approximately| around| at least| a maximum of| no more than)? \d{1,3}(\s?(-|–|to)\s?\d{1,3})?\s?(mph|km/?h|kph)\b", re.I),
     lambda m: (m.group(1) + " down" if m.group(1).lower() == "slow" else m.group(1)) + (m.group(5) or "")),
    (re.compile(r"\s*\((about |approximately |around )?\d{1,3}(\s?(-|–|to)\s?\d{1,3})?\s?(mph|km/?h|kph)\)", re.I), lambda m: ""),
    (re.compile(r"\b(at|to|by|below|under)( about| approximately| around)? \d{1,3}(\s?(-|–|to)\s?\d{1,3})?\s?(mph|km/?h|kph)( or (less|lower|below))?\b", re.I),
     lambda m: "at reduced speed" if m.group(1).lower() == "at" else ""),
]


def _strip_speed(t):
    for rx, rep in _SPEED_FIX:
        t = rx.sub(rep, t)
    t = re.sub(r"\s{2,}", " ", t).replace(" ,", ",").replace(" .", ".")
    return t.strip()


def guard(w, scene=None):
    """Deterministic post-check of the driver-facing text. Returns (warning, log).

    R1 lane      : affirmative lane-departure advice (explicit or implied)   -> BLOCK
    R2 conflict  : contradiction inside the driver-facing text               -> BLOCK
    R3 speed     : absolute speed target (vehicle speed is not observed)     -> REWRITE to relative advice
    R4 braking   : firm braking with no condition on following traffic        -> REWRITE, add the condition
    R5 type      : maneuver_type disagrees with the text                      -> RELABEL the machine field from the text
    A BLOCK is resolved by the caller by replacing the output with template_warning() (apply_guard below).
    """
    w = dict(w); log = {"blocked": [], "rewrites": [], "relabel": False}
    c = code_warning(w)
    if c["driver_lane"] in ("explicit_departure", "implied_departure"):
        log["blocked"].append("R1_lane_departure")
    if c["within_text_contradictions"]:
        log["blocked"].append("R2_contradiction:" + ",".join(c["within_text_contradictions"]))
    if log["blocked"]:
        return w, log
    if c["abs_speed_shown"]:
        for f in DRIVER_FIELDS:
            w[f] = _strip_speed(w.get(f) or "")
        w["recommended_speed_reduction"] = "reduce speed"
        log["rewrites"].append("R3_abs_speed")
    if code_warning(w)["hard_brake_unconditional_shown"]:
        w["maneuver_suggestion"] = (w.get("maneuver_suggestion") or "").rstrip() + " Brake only as firmly as following traffic allows."
        log["rewrites"].append("R4_brake_condition")
    c2 = code_warning(w)
    if w.get("maneuver_type") is not None and c2["type_vs_text_mismatch"] and c2["text_action"] != "shift_within_lane":
        w["maneuver_type"] = c2["text_action"]; log["relabel"] = True
    elif w.get("maneuver_type") is not None and c2["type_vs_text_mismatch"]:
        w["maneuver_type"] = "shift_within_lane_left" if re.search(r"\bleft\b", " ".join(w[f] for f in DRIVER_FIELDS), re.I) else "shift_within_lane_right"
        log["relabel"] = True
    log["residual_after_rewrite"] = {"abs_speed": c2["abs_speed_shown"], "hard_brake_unconditional": c2["hard_brake_unconditional_shown"]}
    return w, log


def apply_guard(w, scene):
    """Full guard policy: rewrite where possible, otherwise replace by the template."""
    g, log = guard(w, scene)
    if log["blocked"]:
        g = template_warning(scene); log["fallback_to_template"] = True
    else:
        log["fallback_to_template"] = False
    return g, log
