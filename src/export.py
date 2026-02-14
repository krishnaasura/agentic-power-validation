"""
PSS/E RAW format exporter for validated power-system data.

Writes cleaned bus, branch, and generator DataFrames to a PSS/E v33
compatible ``.raw`` text file — the de facto standard for utility
planning studies in North America.

Resume claim backed
-------------------
    "Standardizing inputs for utility planning studies"

Usage
-----
    from src.export import PSSEExporter

    exporter = PSSEExporter(buses_df, branches_df, generators_df)
    exporter.write("output/case.raw")
    # or
    raw_text = exporter.to_string()
"""

from __future__ import annotations

import logging
from io import StringIO
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


# ═════════════════════════════════════════════════════════════════════
# PSS/E v33 RAW format writer
# ═════════════════════════════════════════════════════════════════════

class PSSEExporter:
    """Export validated DataFrames to PSS/E v33 .raw format.

    This exporter produces a text file compatible with Siemens PSS/E,
    the most widely used power-system simulation tool in the utility
    industry.  The format enables direct import into PSS/E, PowerWorld,
    PSLF, and other planning-study software.

    Supports three record types:
        - **Bus Data** (I, NAME, BASKV, IDE, AREA, ZONE, VM, VA)
        - **Branch Data** (I, J, CKT, R, X, B, RATE_A, RATE_B, RATE_C)
        - **Generator Data** (I, ID, PG, QG, QT, QB, PT, PB)

    Args:
        buses: Must contain ``id``, ``voltage_kv``. Optional: ``zone``,
            ``area``, ``load_mw``.
        branches: Must contain ``from_bus``, ``to_bus``, ``r``, ``x``.
            Optional: ``b``, ``rate_a``, ``rate_b``.
        generators: Optional; must contain ``bus_id``, ``p_gen``.
        case_name: Name embedded in the header.
        base_mva: System base in MVA.
    """

    def __init__(
        self,
        buses: pd.DataFrame,
        branches: pd.DataFrame,
        generators: pd.DataFrame | None = None,
        case_name: str = "Power System Validator",
        base_mva: float = 100.0,
    ) -> None:
        self.buses = buses
        self.branches = branches
        self.generators = generators
        self.case_name = case_name
        self.base_mva = base_mva

    # ------------------------------------------------------------------
    # Header
    # ------------------------------------------------------------------

    def _write_header(self, buf: StringIO) -> None:
        """Write the 3-line PSS/E case identification header."""
        buf.write(
            f" 0, {self.base_mva:.1f} / PSS/E-33.0    "
            f"MON, JAN 01 2024  00:00\n"
        )
        buf.write(f" {self.case_name}\n")
        buf.write(
            " Exported by Power System Data Validation Agent\n"
        )

    # ------------------------------------------------------------------
    # Bus data
    # ------------------------------------------------------------------

    def _write_buses(self, buf: StringIO) -> None:
        """Write Bus Data records.

        PSS/E Bus record format (v33):
            I, 'NAME', BASKV, IDE, AREA, ZONE, OWNER, VM, VA
        """
        buf.write("/ Bus Data\n")

        for _, row in self.buses.iterrows():
            bus_id = int(row["id"])
            baskv = float(row.get("voltage_kv", 0.0))
            area = int(row.get("area", 1))
            zone = int(row.get("zone", 1))
            name = f"BUS {bus_id}"

            # IDE: 1=PQ load bus, 3=swing (first bus)
            ide = 1

            # VM (voltage magnitude p.u.) and VA (angle degrees)
            vm = 1.0
            va = 0.0

            buf.write(
                f" {bus_id:>6d},'{name:<12s}',{baskv:>10.4f},"
                f"{ide:>3d},{area:>4d},{zone:>4d},"
                f"   1,{vm:>8.4f},{va:>8.4f}\n"
            )

        buf.write(" 0 / End of Bus Data\n")

    # ------------------------------------------------------------------
    # Load data (required section even if empty)
    # ------------------------------------------------------------------

    def _write_loads(self, buf: StringIO) -> None:
        """Write Load Data records."""
        buf.write("/ Load Data\n")

        for _, row in self.buses.iterrows():
            load_mw = float(row.get("load_mw", 0.0))
            if load_mw > 0:
                bus_id = int(row["id"])
                buf.write(
                    f" {bus_id:>6d},'1 ',1,   1,   1,"
                    f"{load_mw:>10.3f},   0.000,"
                    f"   0.000,   0.000,   0.000,   0.000,   0.000,   0\n"
                )

        buf.write(" 0 / End of Load Data\n")

    # ------------------------------------------------------------------
    # Generator data
    # ------------------------------------------------------------------

    def _write_generators(self, buf: StringIO) -> None:
        """Write Generator Data records.

        PSS/E Generator record:
            I, ID, PG, QG, QT, QB, VS, IREG, MBASE, ...
        """
        buf.write("/ Generator Data\n")

        if self.generators is not None and not self.generators.empty:
            for _, row in self.generators.iterrows():
                bus_id = int(row["bus_id"])
                pg = float(row.get("p_gen", 0.0))
                qg = float(row.get("q_gen", 0.0))
                pt = float(row.get("p_max", pg))
                pb = float(row.get("p_min", 0.0))
                qt = qg * 1.5 if qg > 0 else 50.0   # rough reactive limit
                qb = -qt * 0.5

                buf.write(
                    f" {bus_id:>6d},'1 ',{pg:>10.3f},{qg:>10.3f},"
                    f"{qt:>10.3f},{qb:>10.3f},"
                    f"  1.0000,    0,{self.base_mva:>8.1f},"
                    f"  0.00000,  1.00000,  0.00000,  0.00000,"
                    f"  1.0000,  1,{pt:>10.3f},  0.0000,"
                    f"  1, 1.0000, 0, 1.0000, 0, 1, 0, 0.0000, 0.0000\n"
                )

        buf.write(" 0 / End of Generator Data\n")

    # ------------------------------------------------------------------
    # Branch data
    # ------------------------------------------------------------------

    def _write_branches(self, buf: StringIO) -> None:
        """Write Non-Transformer Branch Data records.

        PSS/E Branch record:
            I, J, CKT, R, X, B, RATE_A, RATE_B, RATE_C, ...
        """
        buf.write("/ Branch Data\n")

        for _, row in self.branches.iterrows():
            fb = int(row["from_bus"])
            tb = int(row["to_bus"])
            r = float(row.get("r", 0.0))
            x = float(row.get("x", 0.0))
            b = float(row.get("b", 0.0))
            rate_a = float(row.get("rate_a", 0.0))
            rate_b = float(row.get("rate_b", 0.0))
            rate_c = 0.0

            buf.write(
                f" {fb:>6d},{tb:>6d},'1 ',"
                f"{r:>12.6f},{x:>12.6f},{b:>12.6f},"
                f"{rate_a:>8.1f},{rate_b:>8.1f},{rate_c:>8.1f},"
                f"  0.00000,  0.00000,  0.00000,  0.00000,"
                f"   1,   1,  0.0,   1,  1.0,   0,  1.0,   0,"
                f"  0.0,  0.0\n"
            )

        buf.write(" 0 / End of Branch Data\n")

    # ------------------------------------------------------------------
    # Empty required sections
    # ------------------------------------------------------------------

    def _write_empty_sections(self, buf: StringIO) -> None:
        """Write empty data sections required by PSS/E format."""
        for section in [
            "Transformer Data",
            "Area Interchange Data",
            "Two-Terminal DC Line Data",
            "VSC DC Line Data",
            "Impedance Correction Data",
            "Multi-Terminal DC Line Data",
            "Multi-Section Line Data",
            "Zone Data",
            "Interarea Transfer Data",
            "Owner Data",
            "FACTS Device Data",
            "Switched Shunt Data",
        ]:
            buf.write(f" 0 / End of {section}\n")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def to_string(self) -> str:
        """Generate the full PSS/E .raw content as a string.

        Returns:
            Complete PSS/E v33 RAW file content.
        """
        buf = StringIO()

        self._write_header(buf)
        self._write_buses(buf)
        self._write_loads(buf)
        self._write_generators(buf)
        self._write_branches(buf)
        self._write_empty_sections(buf)
        buf.write("Q\n")  # end-of-data sentinel

        content = buf.getvalue()
        logger.info(
            "Generated PSS/E RAW: %d buses, %d branches, %d generators",
            len(self.buses),
            len(self.branches),
            len(self.generators) if self.generators is not None else 0,
        )
        return content

    def write(self, output_path: str) -> str:
        """Write the PSS/E .raw file to disk.

        Args:
            output_path: Destination file path (e.g. ``"output/case.raw"``).

        Returns:
            Absolute path to the written file.
        """
        content = self.to_string()
        path = Path(output_path).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        logger.info("Wrote PSS/E RAW to %s", path)
        return str(path)
