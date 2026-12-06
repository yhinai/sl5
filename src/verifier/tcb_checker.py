"""Minimal-TCB Independent Certificate Checker (<=150 LOC, zero z3/networkx/LLM)."""
from __future__ import annotations

import hashlib, json, time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

from src.data.ir_schema import (
    AssetType, DataflowDirection, DataflowMechanism, FacilityIR,
    INVARIANT_REGISTRY, VerificationCertificate, WitnessViolation, ZoneTier, senl_rank,
)

SCIF = frozenset({ZoneTier.SCIF_WEIGHT_ENCLAVE, ZoneTier.TEMPEST_SHIELDED_RACK})
UNTRUSTED = frozenset({ZoneTier.PUBLIC_INTERNET, ZoneTier.CORPORATE_LAN})
CRIT_TYPES = frozenset({
    AssetType.GPU_CLUSTER, AssetType.WEIGHT_STORAGE, AssetType.HSM_KMS,
    AssetType.DATA_DIODE, AssetType.CROSS_DOMAIN_GUARD,
})
CP_PRIVS = frozenset({"guard_operator", "credential_admin", "firmware_update"})
INV14_CTRLS = ("CM-7(5)", "SI-7(9)", "SR-9", "SR-10", "SR-11", "SR-13")
SL5_60 = frozenset("AC-2 AC-2(13) AC-3 AC-3(2) AC-4 AC-4(9) AC-4(15) CM-7 CM-7(5) IA-3 IR-4 PE-2 PE-2(3) PE-3 PE-3(8) PE-19 PE-19(1) PM-12 PS-2 PS-3 PS-6 RA-3 SA-4 SA-11 SA-17 SA-20 SA-21 SC-7 SC-7(10) SC-7(21) SC-8 SC-8(1) SC-8(5) SC-12 SC-13 SC-15 SC-15(3) SC-28 SC-28(3) SC-29 SC-32 SC-49 SI-3 SI-3(10) SI-4 SI-7 SI-7(9) SI-7(10) SI-7(15) SR-3 SR-3(1) SR-3(3) SR-5 SR-5(2) SR-6 SR-9 SR-9(1) SR-10 SR-11 SR-13".split())
MWAV_38 = frozenset(f"MWAV-{i:02d}" for i in range(1, 39))


@dataclass(frozen=True)
class TCBCheckResult:
    accepted: bool; hash_valid: bool; verdict_consistent: bool; witnesses_checked: int
    failed_checks: list[str] = field(default_factory=list); check_time_ms: float = 0.0; tcb_loc: int = 0


def compute_certificate_hash(cert: VerificationCertificate) -> str:
    payload = {
        "facility_id": cert.facility_id, "verdict": cert.verdict,
        "violations": [v.model_dump(mode="json") for v in cert.violations],
        "k0_exposed_vectors": cert.k0_exposed_vectors, "k1_cutsets": cert.k1_cutsets,
        "k2_cutsets": cert.k2_cutsets,
        "verified_control_vector_coverage": cert.verified_control_vector_coverage,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _check_path(path: list[str], flows: dict) -> bool:
    if len(path) < 3 or len(path) % 2 == 0:
        return False
    for i in range(0, len(path) - 2, 2):
        u, fid, w = path[i], path[i + 1], path[i + 2]
        f = flows.get(fid)
        if not f or not ((f.source_asset_id == u and f.dest_asset_id == w) or (
            f.direction == DataflowDirection.BIDIRECTIONAL and f.source_asset_id == w and f.dest_asset_id == u
        )):
            return False
    return True


def _has_cycle(edges: list[str]) -> bool:
    adj: dict[str, list[str]] = {}
    for e in edges:
        if "->" in e:
            a, b = e.split("->", 1)
            adj.setdefault(a, []).append(b)
    color: dict[str, int] = {}
    def dfs(u: str) -> bool:
        color[u] = 1
        for nxt in adj.get(u, ()):
            if color.get(nxt) == 1 or (color.get(nxt, 0) == 0 and dfs(nxt)):
                return True
        color[u] = 2
        return False
    return any(color.get(n, 0) == 0 and dfs(n) for n in adj)


def _check_witness(
    v: WitnessViolation, fac: FacilityIR, zones: dict, assets: dict, flows: dict,
    actors: dict, claims: dict, valid_edges: Optional[set[tuple[str, str]]],
) -> bool:
    inv, ents, path, impl = v.invariant_id, set(v.violated_entities), v.attack_path, set(fac.implemented_controls)
    if inv not in INVARIANT_REGISTRY or not ents or not v.unsat_core:
        return False
    if inv == "INV-01":
        if len(path) == 1:
            a = assets.get(path[0])
            return bool(a and a.holds_model_weights and zones.get(a.zone_id) and zones[a.zone_id].tier in UNTRUSTED)
        s, t = (assets.get(path[0]), assets.get(path[-1])) if path else (None, None)
        return _check_path(path, flows) and bool(s and s.holds_model_weights and t and zones.get(t.zone_id) and zones[t.zone_id].tier in UNTRUSTED)
    if inv == "INV-02":
        if any(f and f.mechanism == DataflowMechanism.HARDWARE_DATA_DIODE and f.direction == DataflowDirection.BIDIRECTIONAL for f in (flows.get(e) for e in ents)):
            return True
        return _check_path(path, flows) and assets.get(path[-1]) is not None and zones[assets[path[-1]].zone_id].tier in SCIF
    if inv == "INV-03":
        s, t = (assets.get(path[0]), assets.get(path[-1])) if path else (None, None)
        return _check_path(path, flows) and bool(s and s.asset_type in {AssetType.DCIM_COOLING_POWER, AssetType.BMC_OOB_MGMT} and t and zones[t.zone_id].tier in UNTRUSTED)
    if inv == "INV-04":
        return any(a and (a.holds_model_weights or a.holds_crypto_keys) and ((z := zones.get(a.zone_id)) is None or z.tier not in SCIF or not (z.icd705_compliant and z.tempest_shielded and z.acoustic_attenuated and z.air_gapped)) for a in (assets.get(e) for e in ents))
    if inv == "INV-05":
        return any(z and z.tier in SCIF and not z.wireless_prohibited for z in (zones.get(e) for e in ents)) or any(f and f.mechanism == DataflowMechanism.WIRELESS_RF for f in (flows.get(e) for e in ents))
    if inv == "INV-06":
        return any(f and f.mechanism == DataflowMechanism.PHYSICAL_CONDUIT and (not f.screened_by_guard or "PE-3(8)" not in impl) for f in (flows.get(e) for e in ents)) or any(ac and senl_rank(ac.senl_tier) < 4 and (not ac.escort_required or ac.escorted_by_actor_id == ac.actor_id or (e2 := actors.get(ac.escorted_by_actor_id or "")) is None or senl_rank(e2.senl_tier) < 4 or not e2.account_active or e2.revocation_overdue) for ac in (actors.get(e) for e in ents))
    if inv == "INV-07":
        return any(ac and (ac.revocation_overdue or {"weight_read", "media_export"} <= set(ac.privileges) or {"weight_read", "key_access"} <= set(ac.privileges) or {"code_sign", "allowlist_admin"} <= set(ac.privileges)) for ac in (actors.get(e) for e in ents))
    if inv == "INV-08":
        pair = [actors[e] for e in ents if e in actors]
        return any(ac and not ac.escort_required and (senl_rank(ac.senl_tier) < 4 or not ac.vetted_continuously) for ac in pair) or (len(pair) >= 2 and (not ({"AC-3(2)", "PM-12"} <= impl) or any(not ac.vetted_continuously for ac in pair)))
    if inv == "INV-09":
        return any(a and (a.holds_model_weights or a.holds_crypto_keys) and (not a.encrypted_at_rest or not a.fips_validated_crypto or not ({"SC-28(3)", "SC-12", "SC-13"} <= impl)) for a in (assets.get(e) for e in ents)) or any(f and f.carries_weights_or_secrets and (not f.encrypted_in_transit or "SC-8(1)" not in impl) for f in (flows.get(e) for e in ents))
    if inv == "INV-10":
        return any(f and f.mechanism == DataflowMechanism.INFERENCE_API and (f.bandwidth_capped_bps is None or f.bandwidth_capped_bps > 1e6) for f in (flows.get(e) for e in ents)) or (_check_path(path, flows) and all(not flows[path[i]].screened_by_guard for i in range(1, len(path), 2)))
    if inv == "INV-11":
        return any(e not in SL5_60 or e not in impl for e in ents if e not in claims) or any(cl and (cl.control_id not in SL5_60 or cl.control_id not in impl or cl.target_vector_id not in MWAV_38 or any(a not in SL5_60 for a in cl.assumed_controls)) for cl in (claims.get(e) for e in ents))
    if inv == "INV-12":
        return any(cl and (valid_edges is None or (cl.control_id, cl.target_vector_id) not in valid_edges) for cl in (claims.get(e) for e in ents))
    if inv == "INV-13":
        return _has_cycle(path) or any(e not in impl for e in ents if e not in claims)
    if inv == "INV-14":
        return any(a and ((a.asset_type in CRIT_TYPES and not (a.allowlisted_code_only and a.firmware_verified and a.supply_chain_provenance_verified and a.tamper_evident_sealed)) or (a.asset_type == AssetType.PHYSICAL_MEDIA_STATION and not a.tamper_evident_sealed)) for a in (assets.get(e) for e in ents)) or any(c not in impl for c in INV14_CTRLS)
    if inv == "INV-15":
        return any(ac and bool(set(ac.privileges) & CP_PRIVS) and (senl_rank(ac.senl_tier) < 4 or not ac.vetted_continuously or not ac.account_active or ac.revocation_overdue) for ac in (actors.get(e) for e in ents))
    return False


def check_certificate(
    facility: FacilityIR, cert: VerificationCertificate,
    valid_edges: Optional[Iterable[tuple[str, str]]] = None,
) -> TCBCheckResult:
    """Independently verify certificate hash, verdict consistency, and every witness."""
    t0 = time.perf_counter()
    failed: list[str] = []
    hash_ok = cert.facility_id == facility.facility_id and compute_certificate_hash(cert) == cert.certificate_hash
    if not hash_ok:
        failed.append("certificate_hash_or_facility_id_mismatch")
    verdict_ok = (cert.verdict == "PASS") == (len(cert.violations) == 0)
    if not verdict_ok:
        failed.append("verdict_violations_inconsistent")
    zones, assets = {z.zone_id: z for z in facility.zones}, {a.asset_id: a for a in facility.assets}
    flows, actors = {f.flow_id: f for f in facility.dataflows}, {a.actor_id: a for a in facility.actors}
    claims = {c.claim_id: c for c in facility.control_claims}
    edge_set = set(valid_edges) if valid_edges is not None else None
    for idx, viol in enumerate(cert.violations):
        if not _check_witness(viol, facility, zones, assets, flows, actors, claims, edge_set):
            failed.append(f"witness_{idx}_{viol.invariant_id}_invalid")
    loc = len(Path(__file__).read_text(encoding="utf-8").splitlines())
    return TCBCheckResult(
        accepted=not failed, hash_valid=hash_ok, verdict_consistent=verdict_ok,
        witnesses_checked=len(cert.violations), failed_checks=failed,
        check_time_ms=round((time.perf_counter() - t0) * 1000.0, 4), tcb_loc=loc,
    )
