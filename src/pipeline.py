"""
Reusable validation pipeline for power-system datasets.

Chains four stages — Ingestion → Standardization → Validation →
Transformation — to produce a cleaned dataset ready for simulation.
Includes AI-assisted fuzzy column-name matching and error-reduction
rate tracking.

Usage
-----
    from src.pipeline import ValidationPipeline

    pipeline = ValidationPipeline()
    result = pipeline.run("path/to/buses.csv", data_type="bus")
    print(result.summary())
    print(f"Error reduction: {result.error_reduction_rate():.1f}%")
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pandas as pd
from thefuzz import fuzz

from .validation import DataQualityEngine, ValidationIssue, ValidationReport

logger = logging.getLogger(__name__)


# ═════════════════════════════════════════════════════════════════════
# Canonical column schemas
# ═════════════════════════════════════════════════════════════════════

class DataType(str, Enum):
    """Supported power-system data types."""

    BUS = "bus"
    BRANCH = "branch"
    GENERATOR = "generator"


# Mapping: canonical_name → list of common aliases (used as extra hints
# during fuzzy matching so that even very different names map correctly)
CANONICAL_COLUMNS: Dict[DataType, Dict[str, List[str]]] = {
    DataType.BUS: {
        "id": ["bus_id", "bus_number", "bus_num", "bus_no", "bus name",
               "busname", "bus_name", "name", "number", "no"],
        "voltage_kv": ["voltage", "volt_kv", "volt kv", "v_kv", "kv",
                       "nominal_voltage", "voltage(kv)", "voltage_kv"],
        "zone": ["zone_id", "zone_number", "zone_num", "bus_zone"],
        "area": ["area_id", "area_number", "area_num", "bus_area"],
        "load_mw": ["load", "p_load", "active_load", "mw_load", "load_p",
                    "active_power_load", "pload", "load(mw)"],
    },
    DataType.BRANCH: {
        "from_bus": ["from", "fbus", "from_bus_id", "bus_from", "i_bus",
                     "source", "source_bus", "from bus"],
        "to_bus": ["to", "tbus", "to_bus_id", "bus_to", "j_bus",
                   "dest", "destination_bus", "to bus"],
        "r": ["resistance", "r_pu", "r_per_unit", "res", "branch_r"],
        "x": ["reactance", "x_pu", "x_per_unit", "react", "branch_x"],
        "b": ["susceptance", "b_pu", "b_per_unit", "charging", "line_b",
              "line_charging"],
        "rate_a": ["rating_a", "mva_rating", "thermal_rating",
                   "long_term_rating", "rate a", "ratea"],
        "rate_b": ["rating_b", "short_term_rating", "rate b", "rateb"],
    },
    DataType.GENERATOR: {
        "bus_id": ["gen_bus", "generator_bus", "bus", "connected_bus",
                   "bus_number", "gen_bus_id"],
        "p_gen": ["pgen", "active_power", "p_output", "mw_output",
                  "generation_mw", "p_generation", "active_gen"],
        "q_gen": ["qgen", "reactive_power", "q_output", "mvar_output",
                  "generation_mvar", "q_generation", "reactive_gen"],
        "p_max": ["pmax", "max_power", "max_mw", "p_upper", "max_output",
                  "max_active_power"],
        "p_min": ["pmin", "min_power", "min_mw", "p_lower", "min_output",
                  "min_active_power"],
    },
}


# ═════════════════════════════════════════════════════════════════════
# Pipeline context — carries state between stages
# ═════════════════════════════════════════════════════════════════════

@dataclass
class ColumnMapping:
    """Records how a raw column was mapped to a canonical name."""

    raw_name: str
    canonical_name: str
    match_score: int
    matched_via: str  # "exact", "alias", "fuzzy", or "unmatched"


@dataclass
class PipelineContext:
    """Mutable context object passed through every pipeline stage."""

    # Input
    file_path: str = ""
    data_type: DataType = DataType.BUS

    # Ingestion
    raw_df: pd.DataFrame = field(default_factory=pd.DataFrame)

    # Standardization
    column_mappings: List[ColumnMapping] = field(default_factory=list)
    standardized_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    unmapped_columns: List[str] = field(default_factory=list)

    # Validation
    validation_report: Optional[ValidationReport] = None
    flagged_row_indices: List[int] = field(default_factory=list)

    # Transformation
    cleaned_df: pd.DataFrame = field(default_factory=pd.DataFrame)

    # Metrics
    pre_validation_rows: int = 0
    post_validation_rows: int = 0
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


# ═════════════════════════════════════════════════════════════════════
# Stage 1 — Ingestion
# ═════════════════════════════════════════════════════════════════════

class IngestionStage:
    """Load CSV or Excel data into a raw DataFrame.

    Auto-detects format from the file extension:
    • ``.csv`` → ``pd.read_csv``
    • ``.xlsx`` / ``.xls`` → ``pd.read_excel``
    """

    SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}

    def __call__(self, ctx: PipelineContext) -> PipelineContext:
        path = Path(ctx.file_path).expanduser().resolve()

        if not path.exists():
            ctx.errors.append(f"File not found: {path}")
            return ctx

        ext = path.suffix.lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            ctx.errors.append(
                f"Unsupported file format '{ext}'. "
                f"Supported: {', '.join(sorted(self.SUPPORTED_EXTENSIONS))}"
            )
            return ctx

        try:
            if ext == ".csv":
                ctx.raw_df = pd.read_csv(path)
            else:
                ctx.raw_df = pd.read_excel(path)
        except Exception as exc:
            ctx.errors.append(f"Failed to read {path.name}: {exc}")
            return ctx

        ctx.pre_validation_rows = len(ctx.raw_df)
        logger.info(
            "Ingested %d rows × %d cols from %s",
            len(ctx.raw_df), len(ctx.raw_df.columns), path.name,
        )
        return ctx


# ═════════════════════════════════════════════════════════════════════
# Stage 2 — Standardization (AI-assisted fuzzy matching)
# ═════════════════════════════════════════════════════════════════════

class StandardizationStage:
    """Normalize column names to canonical schema using fuzzy matching.

    For every raw column name the stage tries, in order:
        1. **Exact match** — raw name already equals the canonical name.
        2. **Alias match** — raw name (lowercased, stripped) matches a
           known alias for a canonical column.
        3. **Fuzzy match** — ``thefuzz.fuzz.ratio`` against all canonical
           names and their aliases; the best score above ``threshold`` wins.
        4. **Unmatched** — column is kept as-is and a warning is logged.

    Args:
        threshold: Minimum fuzzy-match score (0–100) to accept a mapping.
    """

    def __init__(self, threshold: int = 70) -> None:
        self.threshold = threshold

    # ------------------------------------------------------------------

    @staticmethod
    def _normalize(name: str) -> str:
        """Lower-case, replace whitespace/parens with underscores, strip."""
        name = name.strip().lower()
        name = re.sub(r"[() /\\-]+", "_", name)
        name = re.sub(r"_+", "_", name).strip("_")
        return name

    def _build_lookup(
        self, data_type: DataType,
    ) -> Tuple[Dict[str, str], Dict[str, str]]:
        """Build exact-lookup and alias-lookup dicts for the given schema."""
        schema = CANONICAL_COLUMNS.get(data_type, {})
        exact: Dict[str, str] = {}   # normalized_canonical → canonical
        alias: Dict[str, str] = {}   # normalized_alias → canonical

        for canonical, aliases in schema.items():
            norm_c = self._normalize(canonical)
            exact[norm_c] = canonical
            for a in aliases:
                alias[self._normalize(a)] = canonical

        return exact, alias

    def _best_fuzzy(
        self,
        raw_norm: str,
        schema: Dict[str, List[str]],
    ) -> Tuple[str, int]:
        """Return (canonical_name, score) of the best fuzzy match."""
        best_name = ""
        best_score = 0

        for canonical, aliases in schema.items():
            for candidate in [canonical] + aliases:
                score = fuzz.ratio(raw_norm, self._normalize(candidate))
                if score > best_score:
                    best_score = score
                    best_name = canonical

        return best_name, best_score

    # ------------------------------------------------------------------

    def __call__(self, ctx: PipelineContext) -> PipelineContext:
        if ctx.raw_df.empty:
            ctx.warnings.append("Standardization skipped — no data ingested.")
            return ctx

        schema = CANONICAL_COLUMNS.get(ctx.data_type, {})
        exact_lookup, alias_lookup = self._build_lookup(ctx.data_type)

        rename_map: Dict[str, str] = {}
        mapped_canonicals: set[str] = set()

        for raw_col in ctx.raw_df.columns:
            raw_norm = self._normalize(raw_col)

            # 1. Exact match
            if raw_norm in exact_lookup:
                target = exact_lookup[raw_norm]
                rename_map[raw_col] = target
                mapped_canonicals.add(target)
                ctx.column_mappings.append(
                    ColumnMapping(raw_col, target, 100, "exact")
                )
                continue

            # 2. Alias match
            if raw_norm in alias_lookup:
                target = alias_lookup[raw_norm]
                rename_map[raw_col] = target
                mapped_canonicals.add(target)
                ctx.column_mappings.append(
                    ColumnMapping(raw_col, target, 100, "alias")
                )
                continue

            # 3. Fuzzy match
            best_name, best_score = self._best_fuzzy(raw_norm, schema)
            if best_score >= self.threshold and best_name not in mapped_canonicals:
                rename_map[raw_col] = best_name
                mapped_canonicals.add(best_name)
                ctx.column_mappings.append(
                    ColumnMapping(raw_col, best_name, best_score, "fuzzy")
                )
                logger.info(
                    "Fuzzy mapped '%s' → '%s' (score %d)",
                    raw_col, best_name, best_score,
                )
                continue

            # 4. Unmatched
            ctx.unmapped_columns.append(raw_col)
            ctx.column_mappings.append(
                ColumnMapping(raw_col, raw_col, 0, "unmatched")
            )
            ctx.warnings.append(
                f"Column '{raw_col}' could not be mapped to any "
                f"canonical {ctx.data_type.value} column (best score: "
                f"{best_score} for '{best_name}')."
            )

        ctx.standardized_df = ctx.raw_df.rename(columns=rename_map)
        logger.info(
            "Standardized %d/%d columns",
            len(rename_map), len(ctx.raw_df.columns),
        )
        return ctx


# ═════════════════════════════════════════════════════════════════════
# Stage 3 — Validation
# ═════════════════════════════════════════════════════════════════════

class ValidationStage:
    """Run DataQualityEngine on the standardized data.

    Args:
        nominal_voltage_kv: Reference voltage for the deviation check.
        buses_df: Optionally inject a pre-loaded buses DataFrame (used
            when validating branch/generator data that needs bus info).
        branches_df: Same as above but for branch data.
    """

    def __init__(
        self,
        nominal_voltage_kv: float = 230.0,
        buses_df: pd.DataFrame | None = None,
        branches_df: pd.DataFrame | None = None,
    ) -> None:
        self.nominal_voltage_kv = nominal_voltage_kv
        self._extra_buses = buses_df
        self._extra_branches = branches_df

    # ------------------------------------------------------------------

    def _extract_element_indices(
        self,
        issues: List[ValidationIssue],
        df: pd.DataFrame,
        data_type: DataType,
    ) -> List[int]:
        """Map validation issues back to row indices in the DataFrame."""
        flagged: List[int] = []

        for issue in issues:
            if issue.severity != "error":
                continue

            if data_type == DataType.BUS and "Bus" in issue.element_id:
                try:
                    bus_id = int(float(issue.element_id.split()[-1]))
                    if "id" in df.columns:
                        mask = df["id"] == bus_id
                        flagged.extend(df.index[mask].tolist())
                except (ValueError, IndexError):
                    pass

            elif data_type == DataType.BRANCH and "Branch" in issue.element_id:
                try:
                    parts = issue.element_id.replace("Branch ", "").split("->")
                    fb = int(float(parts[0]))
                    tb = int(float(parts[1]))
                    if "from_bus" in df.columns and "to_bus" in df.columns:
                        mask = (df["from_bus"] == fb) & (df["to_bus"] == tb)
                        flagged.extend(df.index[mask].tolist())
                except (ValueError, IndexError):
                    pass

        return flagged

    # ------------------------------------------------------------------

    def __call__(self, ctx: PipelineContext) -> PipelineContext:
        if ctx.standardized_df.empty:
            ctx.warnings.append("Validation skipped — no data to validate.")
            return ctx

        df = ctx.standardized_df
        data_type = ctx.data_type

        # Build the DataFrames the engine expects
        buses = pd.DataFrame(columns=["id", "voltage_kv"])
        branches = pd.DataFrame(columns=["from_bus", "to_bus", "r", "x"])
        generators = None

        if data_type == DataType.BUS:
            buses = df
        elif data_type == DataType.BRANCH:
            branches = df
        elif data_type == DataType.GENERATOR:
            generators = df

        # Overlay any externally supplied companion DataFrames
        if self._extra_buses is not None and buses.empty:
            buses = self._extra_buses
        if self._extra_branches is not None and branches.empty:
            branches = self._extra_branches

        engine = DataQualityEngine(
            buses=buses,
            branches=branches,
            generators=generators,
            nominal_voltage_kv=self.nominal_voltage_kv,
        )
        report = engine.run_all()
        ctx.validation_report = report
        ctx.flagged_row_indices = self._extract_element_indices(
            report.issues, df, data_type,
        )

        logger.info(
            "Validation complete: %s (flagged %d rows)",
            report.summary(), len(ctx.flagged_row_indices),
        )
        return ctx


# ═════════════════════════════════════════════════════════════════════
# Stage 4 — Transformation
# ═════════════════════════════════════════════════════════════════════

class TransformationStage:
    """Remove error-flagged rows and output the cleaned dataset.

    Args:
        drop_flagged: If ``True`` (default), rows flagged with errors
            during validation are removed from the output.
    """

    def __init__(self, drop_flagged: bool = True) -> None:
        self.drop_flagged = drop_flagged

    def __call__(self, ctx: PipelineContext) -> PipelineContext:
        if ctx.standardized_df.empty:
            ctx.warnings.append(
                "Transformation skipped — no standardized data."
            )
            return ctx

        df = ctx.standardized_df.copy()

        if self.drop_flagged and ctx.flagged_row_indices:
            indices_to_drop = list(set(ctx.flagged_row_indices))
            df = df.drop(index=indices_to_drop).reset_index(drop=True)
            logger.info(
                "Dropped %d flagged rows → %d rows remain",
                len(indices_to_drop), len(df),
            )

        # Coerce numeric columns where possible
        for col in df.columns:
            if df[col].dtype == object:
                try:
                    df[col] = pd.to_numeric(df[col])
                except (ValueError, TypeError):
                    pass

        ctx.cleaned_df = df
        ctx.post_validation_rows = len(df)
        return ctx


# ═════════════════════════════════════════════════════════════════════
# Pipeline result
# ═════════════════════════════════════════════════════════════════════

@dataclass
class PipelineResult:
    """Immutable snapshot of a completed pipeline run."""

    file_path: str
    data_type: DataType
    pre_validation_rows: int
    post_validation_rows: int
    column_mappings: List[ColumnMapping]
    unmapped_columns: List[str]
    validation_report: Optional[ValidationReport]
    cleaned_df: pd.DataFrame
    warnings: List[str]
    errors: List[str]

    # ------------------------------------------------------------------
    # Error reduction rate
    # ------------------------------------------------------------------

    def error_reduction_rate(self) -> float:
        """Calculate the percentage of rows removed during validation.

        Returns:
            ``(pre - post) / pre * 100``.  Returns ``0.0`` when there
            are no pre-validation rows (avoids division by zero).

        Example::

            >>> result.pre_validation_rows
            50
            >>> result.post_validation_rows
            30
            >>> result.error_reduction_rate()
            40.0
        """
        if self.pre_validation_rows == 0:
            return 0.0
        removed = self.pre_validation_rows - self.post_validation_rows
        return (removed / self.pre_validation_rows) * 100.0

    # ------------------------------------------------------------------
    # Pretty printing
    # ------------------------------------------------------------------

    def summary(self) -> str:
        """Return a human-readable summary of the pipeline run."""
        lines = [
            "═" * 60,
            "  Pipeline Result",
            "═" * 60,
            f"  File:              {self.file_path}",
            f"  Data type:         {self.data_type.value}",
            f"  Rows (raw):        {self.pre_validation_rows}",
            f"  Rows (cleaned):    {self.post_validation_rows}",
            f"  Error reduction:   {self.error_reduction_rate():.1f}%",
            "─" * 60,
        ]

        # Column mappings
        lines.append("  Column Mappings:")
        for cm in self.column_mappings:
            icon = {"exact": "✓", "alias": "≈", "fuzzy": "🔍", "unmatched": "?"}
            lines.append(
                f"    {icon.get(cm.matched_via, '?')} "
                f"'{cm.raw_name}' → '{cm.canonical_name}' "
                f"({cm.matched_via}, score={cm.match_score})"
            )

        if self.unmapped_columns:
            lines.append(f"  Unmapped columns:  {', '.join(self.unmapped_columns)}")

        # Validation
        lines.append("─" * 60)
        if self.validation_report:
            lines.append(f"  {self.validation_report.summary()}")
            for issue in self.validation_report.issues:
                icon = "❌" if issue.severity == "error" else "⚠️"
                lines.append(f"    {icon} [{issue.check}] {issue.message}")
        else:
            lines.append("  No validation report available.")

        # Warnings
        if self.warnings:
            lines.append("─" * 60)
            lines.append("  Warnings:")
            for w in self.warnings:
                lines.append(f"    ⚠️  {w}")

        if self.errors:
            lines.append("─" * 60)
            lines.append("  Errors:")
            for e in self.errors:
                lines.append(f"    ❌  {e}")

        lines.append("═" * 60)
        return "\n".join(lines)


# ═════════════════════════════════════════════════════════════════════
# Main pipeline
# ═════════════════════════════════════════════════════════════════════

class ValidationPipeline:
    """Chainable validation pipeline for power-system data.

    Args:
        stages: Custom stage list. Defaults to the standard four stages:
            ``[IngestionStage, StandardizationStage, ValidationStage,
            TransformationStage]``.
        fuzzy_threshold: Passed to ``StandardizationStage`` (default 70).
        nominal_voltage_kv: Passed to ``ValidationStage`` (default 230.0).
        drop_flagged: Passed to ``TransformationStage`` (default ``True``).
    """

    def __init__(
        self,
        stages: Sequence[Callable[[PipelineContext], PipelineContext]] | None = None,
        fuzzy_threshold: int = 70,
        nominal_voltage_kv: float = 230.0,
        drop_flagged: bool = True,
    ) -> None:
        if stages is not None:
            self.stages = list(stages)
        else:
            self.stages: List[Callable[[PipelineContext], PipelineContext]] = [
                IngestionStage(),
                StandardizationStage(threshold=fuzzy_threshold),
                ValidationStage(nominal_voltage_kv=nominal_voltage_kv),
                TransformationStage(drop_flagged=drop_flagged),
            ]

    # ------------------------------------------------------------------

    def run(
        self,
        file_path: str,
        data_type: str | DataType = DataType.BUS,
    ) -> PipelineResult:
        """Execute the full pipeline on a file.

        Args:
            file_path: Path to a CSV or Excel file.
            data_type: One of ``"bus"``, ``"branch"``, ``"generator"``.

        Returns:
            A ``PipelineResult`` containing the cleaned DataFrame,
            validation report, column mappings, and the
            ``error_reduction_rate()`` method.
        """
        if isinstance(data_type, str):
            data_type = DataType(data_type.lower())

        ctx = PipelineContext(file_path=file_path, data_type=data_type)

        for stage in self.stages:
            ctx = stage(ctx)
            if ctx.errors:
                # Stop early on fatal errors
                logger.error("Pipeline halted: %s", ctx.errors[-1])
                break

        return PipelineResult(
            file_path=ctx.file_path,
            data_type=ctx.data_type,
            pre_validation_rows=ctx.pre_validation_rows,
            post_validation_rows=ctx.post_validation_rows,
            column_mappings=ctx.column_mappings,
            unmapped_columns=ctx.unmapped_columns,
            validation_report=ctx.validation_report,
            cleaned_df=ctx.cleaned_df,
            warnings=ctx.warnings,
            errors=ctx.errors,
        )

    # ------------------------------------------------------------------
    # Convenience: run from sample data
    # ------------------------------------------------------------------

    @staticmethod
    def demo() -> PipelineResult:
        """Run the pipeline on a generated sample CSV with messy column names.

        Creates a temporary CSV with non-standard column headers to
        demonstrate the fuzzy-matching standardization.
        """
        import tempfile

        # Build a CSV with intentionally messy column names
        data = {
            "Bus Name": [1, 2, 3, 4, 5],
            "Voltage(kV)": [230.0, 228.0, 210.0, 245.0, 229.0],
            "ZONE": [1, 1, 1, 2, 2],
            "Area ID": [1, 1, 1, 1, 1],
            "Active Load MW": [50.0, 30.0, 20.0, 10.0, 0.0],
        }

        with tempfile.NamedTemporaryFile(
            suffix=".csv", mode="w", delete=False,
        ) as tmp:
            df = pd.DataFrame(data)
            df.to_csv(tmp.name, index=False)
            tmp_path = tmp.name

        # Also write a companion branch file for cross-validation
        branch_data = {
            "from_bus": [1, 2, 3, 1],
            "to_bus": [2, 3, 4, 4],
            "r": [0.01, 0.02, 0.0, 0.03],
            "x": [0.1, 0.2, 0.15, -0.1],
            "b": [0.02, 0.03, 0.01, 0.01],
            "rate_a": [100, 100, 80, 120],
            "rate_b": [0, 0, 0, 0],
        }
        branch_path = Path(tmp_path).parent / "branches.csv"
        pd.DataFrame(branch_data).to_csv(branch_path, index=False)

        pipeline = ValidationPipeline()
        return pipeline.run(tmp_path, data_type="bus")


# ═════════════════════════════════════════════════════════════════════
# CLI entry-point
# ═════════════════════════════════════════════════════════════════════

def main() -> None:
    """Run the demo pipeline and print results."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    print("\n🔧  Running pipeline demo with messy column names …\n")
    result = ValidationPipeline.demo()
    print(result.summary())

    print(f"\n📊  Cleaned dataset ({result.post_validation_rows} rows):")
    print(result.cleaned_df.to_string(index=False))
    print()


if __name__ == "__main__":
    main()
