"""Data quality and consistency engine for power system datasets.

Accepts Pandas DataFrames and performs three categories of checks:
    1. Sanity — zero/negative impedance in branches.
    2. Consistency — voltage deviations exceeding ±5%.
    3. Connectivity — islanded (disconnected) buses via Union-Find.

All issues are collected into a ``ValidationReport``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Set

import pandas as pd


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------

@dataclass
class ValidationIssue:
    """A single issue discovered during validation.

    Attributes:
        check: Category of the check (e.g. ``"impedance"``).
        severity: ``"warning"`` or ``"error"``.
        element_id: Identifier of the offending element.
        message: Human-readable description of the issue.
    """

    check: str  # e.g. "impedance", "voltage_deviation", "islanded_bus"
    severity: str  # "warning" | "error"
    element_id: str  # identifier of the offending element
    message: str


@dataclass
class ValidationReport:
    """Aggregated results from all quality checks.

    Attributes:
        issues: List of ``ValidationIssue`` objects found during
            validation.  Empty when all checks pass.
    """

    issues: List[ValidationIssue] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        """Return ``True`` if no issues were found."""
        return len(self.issues) == 0

    @property
    def error_count(self) -> int:
        """Return the number of error-severity issues."""
        return sum(1 for i in self.issues if i.severity == "error")

    @property
    def warning_count(self) -> int:
        """Return the number of warning-severity issues."""
        return sum(1 for i in self.issues if i.severity == "warning")

    def summary(self) -> str:
        """Return a one-line human-readable summary string."""
        status = "PASSED" if self.passed else "FAILED"
        return (
            f"Validation {status}: "
            f"{self.error_count} error(s), {self.warning_count} warning(s)"
        )


# ---------------------------------------------------------------------------
# Core engine
# ---------------------------------------------------------------------------

class DataQualityEngine:
    """Runs data-quality checks on power-system DataFrames.

    Args:
        buses: Must contain columns ``id``, ``voltage_kv``.
        branches: Must contain columns ``from_bus``, ``to_bus``, ``r``, ``x``.
        generators: Optional generator DataFrame with ``bus_id``, ``p_gen``.
        nominal_voltage_kv: Reference voltage for the ±5% deviation check.
    """

    def __init__(
        self,
        buses: pd.DataFrame,
        branches: pd.DataFrame,
        generators: pd.DataFrame | None = None,
        nominal_voltage_kv: float = 230.0,
    ) -> None:
        self.buses = buses
        self.branches = branches
        self.generators = generators
        self.nominal_voltage_kv = nominal_voltage_kv

    # ------------------------------------------------------------------
    # 1. Sanity check – zero / negative impedance
    # ------------------------------------------------------------------

    def check_impedance(self) -> List[ValidationIssue]:
        """Flag branches whose resistance or reactance is zero or negative.

        Returns:
            A list of ``ValidationIssue`` objects with severity ``"error"``.
        """
        issues: List[ValidationIssue] = []

        for idx, row in self.branches.iterrows():
            problems: List[str] = []

            if row["r"] <= 0:
                problems.append(f"r={row['r']}")
            if row["x"] <= 0:
                problems.append(f"x={row['x']}")

            if problems:
                branch_label = f"Branch {row['from_bus']}->{row['to_bus']}"
                issues.append(
                    ValidationIssue(
                        check="impedance",
                        severity="error",
                        element_id=branch_label,
                        message=(
                            f"{branch_label} has zero/negative impedance "
                            f"({', '.join(problems)})"
                        ),
                    )
                )

        return issues

    # ------------------------------------------------------------------
    # 2. Consistency check – voltage deviation > 5 %
    # ------------------------------------------------------------------

    def check_voltage_deviation(self) -> List[ValidationIssue]:
        """Flag buses whose voltage deviates more than 5% from nominal.

        The nominal voltage is set via ``nominal_voltage_kv`` at construction.

        Returns:
            A list of ``ValidationIssue`` objects with severity ``"warning"``.
        """
        issues: List[ValidationIssue] = []
        nominal = self.nominal_voltage_kv

        for idx, row in self.buses.iterrows():
            voltage = row["voltage_kv"]
            deviation_pct = abs(voltage - nominal) / nominal * 100

            if deviation_pct > 5.0:
                issues.append(
                    ValidationIssue(
                        check="voltage_deviation",
                        severity="warning",
                        element_id=f"Bus {row['id']}",
                        message=(
                            f"Bus {row['id']} voltage {voltage:.2f} kV "
                            f"deviates {deviation_pct:.1f}% from nominal "
                            f"{nominal:.2f} kV (limit: 5%)"
                        ),
                    )
                )

        return issues

    # ------------------------------------------------------------------
    # 3. Connectivity check – islanded buses
    # ------------------------------------------------------------------

    def check_islanded_buses(self) -> List[ValidationIssue]:
        """Detect buses that are not reachable from the rest of the network.

        Uses a Union-Find (disjoint-set) approach: every branch merges its
        two endpoints into one connected component.  Any component that is
        not the largest connected group is flagged as islanded.

        Returns:
            A list of ``ValidationIssue`` objects with severity ``"error"``.
        """
        all_bus_ids: Set[int] = set(self.buses["id"].tolist())

        # Build adjacency via union-find -----------------------------------
        parent: dict[int, int] = {b: b for b in all_bus_ids}

        def find(n: int) -> int:
            while parent[n] != n:
                parent[n] = parent[parent[n]]  # path compression
                n = parent[n]
            return n

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        for _, row in self.branches.iterrows():
            fb, tb = int(row["from_bus"]), int(row["to_bus"])
            if fb in all_bus_ids and tb in all_bus_ids:
                union(fb, tb)

        # Identify the largest component -----------------------------------
        components: dict[int, List[int]] = {}
        for bus in all_bus_ids:
            root = find(bus)
            components.setdefault(root, []).append(bus)

        if not components:
            return []

        largest_root = max(components, key=lambda r: len(components[r]))

        # Flag buses NOT in the largest component --------------------------
        issues: List[ValidationIssue] = []
        for root, members in components.items():
            if root == largest_root:
                continue
            for bus_id in sorted(members):
                issues.append(
                    ValidationIssue(
                        check="islanded_bus",
                        severity="error",
                        element_id=f"Bus {bus_id}",
                        message=(
                            f"Bus {bus_id} is islanded (disconnected from "
                            f"the main network component)"
                        ),
                    )
                )

        return issues

    # ------------------------------------------------------------------
    # Run all checks
    # ------------------------------------------------------------------

    def run_all(self) -> ValidationReport:
        """Execute every registered check and return a consolidated report.

        Returns:
            A ``ValidationReport`` containing all discovered issues.
        """
        report = ValidationReport()
        report.issues.extend(self.check_impedance())
        report.issues.extend(self.check_voltage_deviation())
        report.issues.extend(self.check_islanded_buses())
        return report
