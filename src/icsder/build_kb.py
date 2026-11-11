"""Build the knowledge base from the official MITRE ATT&CK for ICS STIX bundle.

Techniques, mitigations, the technique<-mitigation relations and the security-control
mappings (IEC 62443-3-3 SR, IEC 62443-4-2 CR, NIST SP 800-53 Rev. 5) are taken as
published by MITRE (mitigation `labels`). Nothing is hand-written here; the only
curated part of the KB is `kb/class_mapping.yaml` (dataset class -> technique).
Run: .venv/bin/python -m src.icsder.build_kb
"""

from __future__ import annotations

import json
import re

from .data import PROJECT_ROOT

STIX = PROJECT_ROOT / "data" / "raw" / "kb_sources" / "ics-attack.json"
OUT = PROJECT_ROOT / "kb" / "attack_ics.json"


def _ext_id(obj: dict) -> str | None:
    return next((r["external_id"] for r in obj.get("external_references", [])
                 if r.get("source_name") == "mitre-attack"), None)


def _alive(obj: dict) -> bool:
    return not obj.get("revoked") and not obj.get("x_mitre_deprecated")


def _clean(text: str) -> str:
    text = re.sub(r"\(Citation:[^)]*\)", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def _controls(labels: list[str]) -> dict[str, list[str]]:
    out = {"iec62443_3_3": [], "iec62443_4_2": [], "nist_800_53r5": []}
    for lab in labels:
        if lab.startswith("IEC 62443-3-3"):
            out["iec62443_3_3"] += re.findall(r"SR \d+\.\d+(?: RE\(\d+\))?", lab)
        elif lab.startswith("IEC 62443-4-2"):
            out["iec62443_4_2"] += re.findall(r"CR \d+\.\d+(?: RE\(\d+\))?", lab)
        elif lab.startswith("NIST SP 800-53"):
            out["nist_800_53r5"] += [c.strip() for c in lab.split(" - ", 1)[-1].replace(";", ",").split(",") if c.strip()]
    return {k: sorted(set(v)) for k, v in out.items()}


def build() -> dict:
    bundle = json.loads(STIX.read_text())["objects"]
    version = next(o.get("x_mitre_version") for o in bundle if o["type"] == "x-mitre-collection")
    techniques = {o["id"]: o for o in bundle if o["type"] == "attack-pattern" and _alive(o)}
    mitigations = {o["id"]: o for o in bundle if o["type"] == "course-of-action" and _alive(o)}

    kb = {"source": "MITRE ATT&CK for ICS (STIX, attack-stix-data)", "version": version,
          "techniques": {}, "mitigations": {}}
    for o in mitigations.values():
        kb["mitigations"][_ext_id(o)] = {
            "name": o["name"], "description": _clean(o.get("description", "")),
            "controls": _controls(o.get("labels", [])), "techniques": [],
        }
    for o in techniques.values():
        kb["techniques"][_ext_id(o)] = {
            "name": o["name"], "description": _clean(o.get("description", "")),
            "tactics": [p["phase_name"] for p in o.get("kill_chain_phases", [])],
            "mitigations": [],
        }
    for r in bundle:
        if (r["type"] == "relationship" and r["relationship_type"] == "mitigates" and _alive(r)
                and r["source_ref"] in mitigations and r["target_ref"] in techniques):
            m, t = _ext_id(mitigations[r["source_ref"]]), _ext_id(techniques[r["target_ref"]])
            kb["techniques"][t]["mitigations"].append(m)
            kb["mitigations"][m]["techniques"].append(t)
    for section in ("techniques", "mitigations"):
        for v in kb[section].values():
            key = "mitigations" if section == "techniques" else "techniques"
            v[key] = sorted(set(v[key]))
    return kb


def main() -> None:
    kb = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(kb, indent=1, ensure_ascii=False))
    with_ctrl = sum(1 for m in kb["mitigations"].values() if any(m["controls"].values()))
    print(f"ATT&CK for ICS v{kb['version']}: {len(kb['techniques'])} techniques, "
          f"{len(kb['mitigations'])} mitigations ({with_ctrl} with IEC/NIST controls) -> {OUT}")


if __name__ == "__main__":
    main()
