"""Recommendation engine: alert (class + SHAP evidence) -> techniques -> mitigations -> controls.

Deterministic: the same alert always yields the same recommendation, and every item
traces back to MITRE ATT&CK for ICS (techniques, mitigations, IEC 62443 / NIST
SP 800-53 controls) or to the curated class mapping in `kb/class_mapping.yaml`.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field

import yaml

from .data import PROJECT_ROOT

KB_DIR = PROJECT_ROOT / "kb"
NOT_EFFECTIVE = {"M0816"}  # "Mitigation Limited or Not Effective"

# SHAP feature family -> mitigations that the evidence makes more relevant.
EVIDENCE_RULES: list[tuple[str, str, list[str]]] = [
    (r"protocol_ARP|ctx_src_arp", "ARP activity", ["M0814", "M0930"]),
    (r"ctx_src_uniq_dst|ctx_src_flows", "source fan-out (many peers)", ["M0807", "M0930", "M0937", "M0931"]),
    (r"ctx_dst_uniq_src|ctx_dst_flows", "destination fan-in (many sources)", ["M0807", "M0937", "M0815"]),
    (r"Load|Packets|InterPacket|duration", "traffic volume/rate", ["M0937", "M0815", "M0811", "M0931"]),
    (r"Payload|Bytes", "payload size/content", ["M0802", "M0813", "M0818"]),
    (r"AckDelay|ttl|WinTCP", "timing/TCP anomalies (possible relay)", ["M0802", "M0814", "M0813"]),
    (r"SynRate|RstRate|FinRate|PshRate|AckRate|UrgRate", "TCP flag pattern", ["M0937", "M0931"]),
]


@dataclass
class Evidence:
    feature: str
    value: float
    shap: float


@dataclass
class Recommendation:
    alert_class: str
    confidence: float
    techniques: list[dict]
    mitigations: list[dict]
    controls: dict
    evidence: list[dict]
    summary: str
    notes: list[str] = field(default_factory=list)


class KnowledgeBase:
    def __init__(self, dataset: str = "icsflow"):
        self.attack = json.loads((KB_DIR / "attack_ics.json").read_text())
        self.mapping = yaml.safe_load((KB_DIR / "class_mapping.yaml").read_text())[dataset]["classes"]
        self.templates = yaml.safe_load((KB_DIR / "action_templates.yaml").read_text())

    def technique(self, tid: str) -> dict:
        t = self.attack["techniques"][tid]
        return {"id": tid, "name": t["name"], "tactics": t["tactics"]}

    def reference_mitigations(self, cls: str) -> set[str]:
        """Ground-truth mitigation set for a class: official mitigations of its primary techniques."""
        ids = set()
        for tid in self.mapping.get(cls, {}).get("primary", []):
            ids |= set(self.attack["techniques"][tid]["mitigations"])
        return ids - NOT_EFFECTIVE


def _fill(template: str, ctx: dict) -> str:
    return re.sub(r"\{(\w+)\}", lambda m: str(ctx.get(m.group(1), m.group(0))), template)


def recommend(kb: KnowledgeBase, alert_class: str, confidence: float, evidence: list[Evidence],
              flow: dict, top_k: int = 5) -> Recommendation:
    if alert_class == "Normal":
        raise ValueError("no recommendation for normal traffic")
    entry = kb.mapping.get(alert_class)
    notes = []
    if entry is None:  # unknown / anomaly-only alert: fall back to evidence-driven mitigations
        primary, related = [], []
        notes.append("Class not in mapping (unknown anomaly): mitigations chosen from evidence only.")
    else:
        primary, related = entry["primary"], entry.get("related", [])

    # Score mitigations: official for primary techniques (1.0), related techniques (0.4),
    # +0.5 per matching evidence family (weighted by |SHAP| share).
    score: dict[str, float] = {}
    why: dict[str, list[str]] = {}
    for tid in primary:
        for m in kb.attack["techniques"][tid]["mitigations"]:
            score[m] = score.get(m, 0) + 1.0
            why.setdefault(m, []).append(f"mitigates {tid}")
    for tid in related:
        for m in kb.attack["techniques"][tid]["mitigations"]:
            score[m] = score.get(m, 0) + 0.4
            why.setdefault(m, []).append(f"mitigates related {tid}")
    total = sum(abs(e.shap) for e in evidence) or 1.0
    families = []
    for pattern, family, mids in EVIDENCE_RULES:
        share = sum(abs(e.shap) for e in evidence if re.search(pattern, e.feature)) / total
        if share > 0:
            families.append((family, share))
            for m in mids:
                if m in score or not primary:  # never add mitigations unrelated to the technique
                    score[m] = score.get(m, 0) + 0.5 * share / max(s for _, s in families)
                    why.setdefault(m, []).append(f"evidence: {family}")
    for m in NOT_EFFECTIVE:
        score.pop(m, None)

    # Flow facts (not model-dependent): ARP traffic makes static ARP configuration relevant.
    if str(flow.get("proto", "")).upper() == "ARP":
        for m in ("M0814",):
            if m in score or not primary:
                score[m] = score.get(m, 0) + 0.5
                why.setdefault(m, []).append("flow fact: ARP traffic")

    ranked = sorted(score, key=lambda m: (-score[m], m))[:top_k]
    top_feats = ", ".join(e.feature for e in evidence[:3])
    dst = str(flow.get("dst", ""))
    if dst.lower() in ("ff:ff:ff:ff:ff:ff", "255.255.255.255"):
        dst = "hosts on the broadcast segment"
        notes.append("Broadcast destination: actions apply to every host in the segment.")
    ctx = {**flow, "dst": dst, "top": top_feats}
    # ICSFlow s/r ordering is not attacker/victim or client/server ordering.
    # Require explicit verified roles before turning either endpoint into an action target.
    verified_roles = flow.get("roles_verified") is True
    if not verified_roles:
        notes.append("Endpoint roles are unresolved: verify the initiator and affected asset before acting.")
        ctx["src"], ctx["dst"] = "the verified initiator", "the verified affected asset"
    mitigations, controls = [], {"iec62443_3_3": set(), "iec62443_4_2": set(), "nist_800_53r5": set()}
    for m in ranked:
        info = kb.attack["mitigations"][m]
        tpl = kb.templates.get(m, kb.templates["DEFAULT"])["action"]
        action = _fill(tpl, {**ctx, "mid": m, "mname": info["name"]})
        if not verified_roles:
            action = f"After verifying endpoint roles in the pair {flow.get('src')} / {dst}: {action}"
        mitigations.append({"id": m, "name": info["name"], "score": round(score[m], 3),
                            "action": action,
                            "controls": info["controls"], "why": sorted(set(why.get(m, [])))})
        for k, v in info["controls"].items():
            controls[k] |= set(v)

    techs = [kb.technique(t) for t in primary]
    summary = (f"{alert_class} (p={confidence:.2f}) between endpoints {flow.get('src')} / {dst}: "
               + (", ".join(f"{t['id']} {t['name']}" for t in techs) or "unmapped anomaly")
               + f". Main evidence: {top_feats}.")
    return Recommendation(
        alert_class=alert_class, confidence=round(confidence, 4), techniques=techs,
        mitigations=mitigations, controls={k: sorted(v) for k, v in controls.items()},
        evidence=[asdict(e) for e in evidence], summary=summary, notes=notes)
