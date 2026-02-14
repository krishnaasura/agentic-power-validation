"""
Multi-scenario system risk analysis for power-system datasets.

Implements simplified DC power flow, N-1 contingency simulation, and
structured JSON output with:
  • System Stability Index (0–1)
  • Critical violations list
  • Recommended mitigations

Usage
-----
    from src.analysis import evaluate_system_risk
    report = evaluate_system_risk(buses_df, branches_df, generators_df)
    print(json.dumps(report, indent=2))
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ═════════════════════════════════════════════════════════════════════
# DC Power Flow solver
# ═════════════════════════════════════════════════════════════════════

class DCPowerFlow:
    """Simplified DC power flow solver.

    Assumptions (standard DC approximation):
        - Voltage magnitudes are 1.0 p.u. at all buses.
        - Resistance is neglected (r ≈ 0).
        - Angle differences are small ⇒ sin(θ) ≈ θ.
        - Line flow: P_ij = (θ_i − θ_j) / x_ij.

    The solver builds the B-matrix (bus susceptance) from branch
    reactances, designates the first bus as the slack (θ = 0), and
    solves B′θ′ = P′ for the remaining bus angles.

    Args:
        buses: Must contain ``id``, ``load_mw``.
        branches: Must contain ``from_bus``, ``to_bus``, ``x``, ``rate_a``.
        generators: Optional; must contain ``bus_id``, ``p_gen``.
        base_mva: System base power in MVA.
    """

    def __init__(
        self,
        buses: pd.DataFrame,
        branches: pd.DataFrame,
        generators: pd.DataFrame | None = None,
        base_mva: float = 100.0,
    ) -> None:
        self.buses = buses.copy()
        self.branches = branches.copy()
        self.generators = generators.copy() if generators is not None else None
        self.base_mva = base_mva

        # Results (populated after solve)
        self.angles: Dict[int, float] = {}
        self.line_flows: List[Dict[str, Any]] = []
        self.solved = False

    # ------------------------------------------------------------------
    # Build & solve
    # ------------------------------------------------------------------

    def solve(self) -> "DCPowerFlow":
        """Solve the DC power flow and populate ``angles`` and ``line_flows``.

        Returns:
            Self, for method chaining.
        """
        bus_ids = sorted(self.buses["id"].astype(int).tolist())
        n = len(bus_ids)
        id_to_idx = {bid: i for i, bid in enumerate(bus_ids)}

        # --- Net injection vector P (p.u.) --------------------------------
        p_inject = np.zeros(n)

        # Subtract loads
        for _, row in self.buses.iterrows():
            bid = int(row["id"])
            if bid in id_to_idx:
                p_inject[id_to_idx[bid]] -= row.get("load_mw", 0.0) / self.base_mva

        # Add generation
        if self.generators is not None and not self.generators.empty:
            for _, row in self.generators.iterrows():
                bid = int(row["bus_id"])
                if bid in id_to_idx:
                    p_inject[id_to_idx[bid]] += row.get("p_gen", 0.0) / self.base_mva

        # --- B-matrix (susceptance) ---------------------------------------
        b_matrix = np.zeros((n, n))

        valid_branches = []
        for _, row in self.branches.iterrows():
            fb = int(row["from_bus"])
            tb = int(row["to_bus"])
            x = float(row["x"])

            if fb not in id_to_idx or tb not in id_to_idx:
                continue
            if abs(x) < 1e-12:
                # Skip zero-reactance branches (would cause singularity)
                logger.warning(
                    "Skipping branch %d→%d: zero reactance", fb, tb
                )
                continue

            bij = 1.0 / x  # susceptance
            i, j = id_to_idx[fb], id_to_idx[tb]

            b_matrix[i, i] += bij
            b_matrix[j, j] += bij
            b_matrix[i, j] -= bij
            b_matrix[j, i] -= bij

            valid_branches.append((fb, tb, x, float(row.get("rate_a", 1e6))))

        # --- Solve Bʹθʹ = Pʹ  (remove slack bus = index 0) ---------------
        slack_idx = 0
        non_slack = [i for i in range(n) if i != slack_idx]

        if len(non_slack) == 0:
            # Single-bus system
            self.angles = {bus_ids[0]: 0.0}
            self.solved = True
            return self

        b_reduced = b_matrix[np.ix_(non_slack, non_slack)]
        p_reduced = p_inject[non_slack]

        try:
            theta_reduced = np.linalg.solve(b_reduced, p_reduced)
        except np.linalg.LinAlgError:
            logger.error("B-matrix is singular — system may be disconnected")
            self.solved = False
            return self

        # Reconstruct full angle vector
        theta = np.zeros(n)
        for k, ns_idx in enumerate(non_slack):
            theta[ns_idx] = theta_reduced[k]

        self.angles = {bus_ids[i]: float(theta[i]) for i in range(n)}

        # --- Compute line flows -------------------------------------------
        self.line_flows = []
        for fb, tb, x, rate_a in valid_branches:
            i, j = id_to_idx[fb], id_to_idx[tb]
            flow_pu = (theta[i] - theta[j]) / x
            flow_mw = flow_pu * self.base_mva
            loading_pct = abs(flow_mw) / rate_a * 100 if rate_a > 0 else 0.0

            self.line_flows.append({
                "from_bus": fb,
                "to_bus": tb,
                "flow_mw": round(flow_mw, 4),
                "rate_a_mva": rate_a,
                "loading_pct": round(loading_pct, 2),
                "overloaded": bool(loading_pct > 100.0),
            })

        self.solved = True
        return self

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get_overloaded_branches(self) -> List[Dict[str, Any]]:
        """Return branches where loading exceeds 100% of thermal rating."""
        return [lf for lf in self.line_flows if lf["overloaded"]]

    def max_loading_pct(self) -> float:
        """Return the highest loading percentage across all branches."""
        if not self.line_flows:
            return 0.0
        return max(lf["loading_pct"] for lf in self.line_flows)


# ═════════════════════════════════════════════════════════════════════
# Contingency analyser
# ═════════════════════════════════════════════════════════════════════

@dataclass
class ContingencyResult:
    """Result of a single contingency scenario."""

    removed_branch: str
    removed_capacity_mva: float
    overloaded_branches: List[Dict[str, Any]]
    max_loading_pct: float
    all_line_flows: List[Dict[str, Any]]
    angles: Dict[int, float]
    solved: bool


class ContingencyAnalyzer:
    """N-1 contingency analysis.

    Removes the highest-capacity branch from the network, re-runs DC
    power flow, and checks the remaining branches for thermal overloads.

    Args:
        buses: Cleaned bus DataFrame.
        branches: Cleaned branch DataFrame.
        generators: Optional generator DataFrame.
        base_mva: System base power in MVA.
    """

    def __init__(
        self,
        buses: pd.DataFrame,
        branches: pd.DataFrame,
        generators: pd.DataFrame | None = None,
        base_mva: float = 100.0,
    ) -> None:
        self.buses = buses
        self.branches = branches
        self.generators = generators
        self.base_mva = base_mva

    # ------------------------------------------------------------------

    def _find_highest_capacity_branch(self) -> int:
        """Return the index (in self.branches) of the highest-rated branch."""
        if "rate_a" in self.branches.columns:
            return int(self.branches["rate_a"].idxmax())
        return 0  # fallback: first branch

    def run(self) -> ContingencyResult:
        """Run the N-1 contingency by removing the top-capacity branch."""
        drop_idx = self._find_highest_capacity_branch()
        dropped = self.branches.iloc[drop_idx]
        removed_label = (
            f"{int(dropped['from_bus'])}→{int(dropped['to_bus'])}"
        )
        removed_cap = float(dropped.get("rate_a", 0))

        # Build reduced branch set
        branches_n1 = self.branches.drop(index=drop_idx).reset_index(drop=True)

        logger.info(
            "Contingency: removing branch %s (%.0f MVA)",
            removed_label, removed_cap,
        )

        pf = DCPowerFlow(
            buses=self.buses,
            branches=branches_n1,
            generators=self.generators,
            base_mva=self.base_mva,
        ).solve()

        return ContingencyResult(
            removed_branch=removed_label,
            removed_capacity_mva=removed_cap,
            overloaded_branches=pf.get_overloaded_branches(),
            max_loading_pct=pf.max_loading_pct(),
            all_line_flows=pf.line_flows,
            angles=pf.angles,
            solved=pf.solved,
        )


# ═════════════════════════════════════════════════════════════════════
# Mitigation recommender
# ═════════════════════════════════════════════════════════════════════

def _recommend_mitigations(
    base_overloads: List[Dict[str, Any]],
    contingency: ContingencyResult,
) -> List[Dict[str, Any]]:
    """Generate actionable mitigation recommendations.

    Examines base-case overloads and contingency results to produce
    prioritised engineering recommendations (re-dispatch, line upgrades,
    topology adjustments).

    Args:
        base_overloads: Overloaded branches from the base-case solution.
        contingency: Result of the N-1 contingency scenario.

    Returns:
        A list of recommendation dicts, each with keys ``priority``,
        ``type``, ``description``, and ``target``.
    """
    mitigations: List[Dict[str, str]] = []

    # Base-case overloads
    for ol in base_overloads:
        mitigations.append({
            "category": "thermal_upgrade",
            "target": f"Branch {ol['from_bus']}→{ol['to_bus']}",
            "description": (
                f"Upgrade thermal rating — currently loaded at "
                f"{ol['loading_pct']:.1f}% of {ol['rate_a_mva']} MVA "
                f"in the base case."
            ),
            "priority": "HIGH",
        })

    # Contingency overloads
    for ol in contingency.overloaded_branches:
        already = any(
            m["target"] == f"Branch {ol['from_bus']}→{ol['to_bus']}"
            for m in mitigations
        )
        if not already:
            mitigations.append({
                "category": "redundancy",
                "target": f"Branch {ol['from_bus']}→{ol['to_bus']}",
                "description": (
                    f"Add parallel path or upgrade capacity — loaded at "
                    f"{ol['loading_pct']:.1f}% after loss of branch "
                    f"{contingency.removed_branch}."
                ),
                "priority": "HIGH",
            })

    # General recommendation if contingency removed a critical line
    if contingency.max_loading_pct > 80:
        mitigations.append({
            "category": "topology",
            "target": f"Branch {contingency.removed_branch}",
            "description": (
                f"Consider adding a parallel transmission path for branch "
                f"{contingency.removed_branch} ({contingency.removed_capacity_mva:.0f} MVA). "
                f"Its loss causes max loading of {contingency.max_loading_pct:.1f}%."
            ),
            "priority": "MEDIUM",
        })

    # Load shedding recommendation
    if contingency.max_loading_pct > 120:
        mitigations.append({
            "category": "operational",
            "target": "System-wide",
            "description": (
                "Prepare load-shedding schemes — contingency scenario "
                "exceeds 120% thermal loading on at least one branch."
            ),
            "priority": "CRITICAL",
        })

    if not mitigations:
        mitigations.append({
            "category": "none",
            "target": "System",
            "description": "No immediate mitigations required — system is within limits.",
            "priority": "LOW",
        })

    return mitigations


# ═════════════════════════════════════════════════════════════════════
# Top-level evaluation function
# ═════════════════════════════════════════════════════════════════════

def evaluate_system_risk(
    buses: pd.DataFrame,
    branches: pd.DataFrame,
    generators: pd.DataFrame | None = None,
    base_mva: float = 100.0,
) -> Dict[str, Any]:
    """Evaluate multi-scenario system risk and return structured JSON.

    Runs base-case DC power flow combined with N-1 contingency analysis
    and computes a composite System Stability Index (SSI).

    Args:
        buses: Cleaned bus data (columns: ``id``, ``voltage_kv``, ``load_mw``).
        branches: Cleaned branch data (columns: ``from_bus``, ``to_bus``,
            ``r``, ``x``, ``rate_a``).
        generators: Optional generator data (columns: ``bus_id``, ``p_gen``).
        base_mva: System base power in MVA.

    Returns:
        A dict containing ``system_stability_index``, ``risk_level``,
        ``critical_violations``, ``recommended_mitigations``,
        ``base_case``, and ``contingency_case``.
    """
    # ---- Base-case DC power flow ----------------------------------------
    base_pf = DCPowerFlow(
        buses=buses, branches=branches,
        generators=generators, base_mva=base_mva,
    ).solve()

    base_overloads = base_pf.get_overloaded_branches()

    total_load = float(buses["load_mw"].sum()) if "load_mw" in buses.columns else 0.0
    total_gen = 0.0
    if generators is not None and not generators.empty and "p_gen" in generators.columns:
        total_gen = float(generators["p_gen"].sum())

    # ---- Contingency (N-1) ----------------------------------------------
    contingency = ContingencyAnalyzer(
        buses=buses, branches=branches,
        generators=generators, base_mva=base_mva,
    ).run()

    # ---- System Stability Index -----------------------------------------
    total_branches_contingency = len(contingency.all_line_flows)
    n_overloaded = len(contingency.overloaded_branches)

    if total_branches_contingency > 0:
        ssi = 1.0 - (n_overloaded / total_branches_contingency)
    else:
        ssi = 0.0

    ssi = round(max(0.0, min(1.0, ssi)), 4)

    # ---- Critical violations --------------------------------------------
    violations: List[Dict[str, Any]] = []

    for ol in base_overloads:
        violations.append({
            "type": "base_case_overload",
            "branch": f"{ol['from_bus']}→{ol['to_bus']}",
            "flow_mw": ol["flow_mw"],
            "rating_mva": ol["rate_a_mva"],
            "loading_pct": ol["loading_pct"],
            "severity": "CRITICAL" if ol["loading_pct"] > 120 else "HIGH",
        })

    for ol in contingency.overloaded_branches:
        violations.append({
            "type": "contingency_overload",
            "branch": f"{ol['from_bus']}→{ol['to_bus']}",
            "flow_mw": ol["flow_mw"],
            "rating_mva": ol["rate_a_mva"],
            "loading_pct": ol["loading_pct"],
            "contingency": f"Loss of branch {contingency.removed_branch}",
            "severity": "CRITICAL" if ol["loading_pct"] > 120 else "HIGH",
        })

    # ---- Mitigations ----------------------------------------------------
    mitigations = _recommend_mitigations(base_overloads, contingency)

    # ---- Assemble structured report -------------------------------------
    report: Dict[str, Any] = {
        "system_stability_index": ssi,
        "contingency_scenario": (
            f"Removed branch {contingency.removed_branch} "
            f"(highest capacity: {contingency.removed_capacity_mva:.0f} MVA)"
        ),
        "critical_violations": violations,
        "recommended_mitigations": mitigations,
        "base_case": {
            "total_load_mw": round(total_load, 2),
            "total_generation_mw": round(total_gen, 2),
            "total_branches": len(base_pf.line_flows),
            "overloaded_branches": len(base_overloads),
            "max_loading_pct": round(base_pf.max_loading_pct(), 2),
            "bus_angles_rad": {
                str(k): round(v, 6) for k, v in base_pf.angles.items()
            },
            "line_flows": base_pf.line_flows,
        },
        "contingency_case": {
            "removed_branch": contingency.removed_branch,
            "removed_capacity_mva": contingency.removed_capacity_mva,
            "total_branches": total_branches_contingency,
            "overloaded_branches": n_overloaded,
            "max_loading_pct": round(contingency.max_loading_pct, 2),
            "solved": contingency.solved,
            "bus_angles_rad": {
                str(k): round(v, 6) for k, v in contingency.angles.items()
            },
            "line_flows": contingency.all_line_flows,
        },
    }

    return report


# ═════════════════════════════════════════════════════════════════════
# CLI demo
# ═════════════════════════════════════════════════════════════════════

def main() -> None:
    """Run a demo evaluation with sample data and print the JSON report."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    # Build a well-connected 5-bus sample network for the demo
    # (main.py's sample data intentionally has invalid branches)
    buses_df = pd.DataFrame([
        {"id": 1, "voltage_kv": 230.0, "zone": 1, "area": 1, "load_mw": 50.0},
        {"id": 2, "voltage_kv": 228.0, "zone": 1, "area": 1, "load_mw": 40.0},
        {"id": 3, "voltage_kv": 230.0, "zone": 1, "area": 1, "load_mw": 30.0},
        {"id": 4, "voltage_kv": 229.0, "zone": 2, "area": 1, "load_mw": 20.0},
        {"id": 5, "voltage_kv": 231.0, "zone": 2, "area": 1, "load_mw": 10.0},
    ])

    branches_df = pd.DataFrame([
        {"from_bus": 1, "to_bus": 2, "r": 0.01, "x": 0.10, "b": 0.02, "rate_a": 100, "rate_b": 0},
        {"from_bus": 2, "to_bus": 3, "r": 0.02, "x": 0.20, "b": 0.03, "rate_a": 80,  "rate_b": 0},
        {"from_bus": 3, "to_bus": 4, "r": 0.015,"x": 0.15, "b": 0.01, "rate_a": 60,  "rate_b": 0},
        {"from_bus": 1, "to_bus": 4, "r": 0.03, "x": 0.12, "b": 0.01, "rate_a": 120, "rate_b": 0},
        {"from_bus": 4, "to_bus": 5, "r": 0.02, "x": 0.18, "b": 0.01, "rate_a": 50,  "rate_b": 0},
        {"from_bus": 2, "to_bus": 5, "r": 0.025,"x": 0.22, "b": 0.02, "rate_a": 70,  "rate_b": 0},
    ])

    generators_df = pd.DataFrame([
        {"bus_id": 1, "p_gen": 120, "q_gen": 30, "p_max": 200, "p_min": 10},
        {"bus_id": 3, "p_gen": 50,  "q_gen": 10, "p_max": 100, "p_min": 5},
    ])

    print("\n🔍  System Risk Evaluation")
    print("=" * 60)
    print(f"   Buses:      {len(buses_df)}")
    print(f"   Branches:   {len(branches_df)}")
    print(f"   Generators: {len(generators_df)}")
    print("=" * 60)

    report = evaluate_system_risk(
        buses=buses_df,
        branches=branches_df,
        generators=generators_df,
    )


    print(f"\n📊  System Stability Index: {report['system_stability_index']}")
    print(f"📋  Contingency: {report['contingency_scenario']}")

    print(f"\n{'─' * 60}")
    print("  Critical Violations:")
    if report["critical_violations"]:
        for v in report["critical_violations"]:
            print(f"    ❌ [{v['severity']}] {v['type']}: Branch {v['branch']} "
                  f"at {v['loading_pct']:.1f}% loading")
    else:
        print("    ✅ No critical violations")

    print(f"\n{'─' * 60}")
    print("  Recommended Mitigations:")
    for m in report["recommended_mitigations"]:
        icon = {"CRITICAL": "🔴", "HIGH": "🟠", "MEDIUM": "🟡", "LOW": "🟢"}
        print(f"    {icon.get(m['priority'], '⚪')} [{m['priority']}] {m['description']}")

    print(f"\n{'─' * 60}")
    print("  Base-case Line Flows:")
    for lf in report["base_case"]["line_flows"]:
        status = "⚠️ OVERLOAD" if lf["overloaded"] else "✓"
        print(f"    Branch {lf['from_bus']}→{lf['to_bus']}: "
              f"{lf['flow_mw']:>8.2f} MW  ({lf['loading_pct']:>6.1f}% of "
              f"{lf['rate_a_mva']} MVA)  {status}")

    print(f"\n{'─' * 60}")
    print("  Contingency Line Flows:")
    for lf in report["contingency_case"]["line_flows"]:
        status = "⚠️ OVERLOAD" if lf["overloaded"] else "✓"
        print(f"    Branch {lf['from_bus']}→{lf['to_bus']}: "
              f"{lf['flow_mw']:>8.2f} MW  ({lf['loading_pct']:>6.1f}% of "
              f"{lf['rate_a_mva']} MVA)  {status}")

    print(f"\n{'═' * 60}")
    print("  Full structured JSON report:")
    print(f"{'═' * 60}")
    print(json.dumps(report, indent=2))
    print()


if __name__ == "__main__":
    main()
