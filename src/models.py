"""
Pydantic schemas for large-scale power system infrastructure data.

Defines validated data models for buses, branches, and generators that
enforce type safety and domain constraints at the data-ingestion boundary.
"""

from pydantic import BaseModel, Field


class Bus(BaseModel):
    """Represents a bus (node) in the power system network.

    Attributes:
        id: Unique identifier for the bus.
        voltage_kv: Nominal voltage in kilovolts (must be positive).
        zone: Zone identifier for the bus.
        area: Area identifier for the bus.
        load_mw: Active power load in megawatts.
    """

    id: int = Field(..., description="Unique bus identifier")
    voltage_kv: float = Field(..., gt=0, description="Nominal voltage in kV")
    zone: int = Field(..., description="Zone identifier")
    area: int = Field(..., description="Area identifier")
    load_mw: float = Field(default=0.0, description="Active power load in MW")


class Branch(BaseModel):
    """Represents a branch (transmission line or transformer) connecting two buses.

    Attributes:
        from_bus: Source bus identifier.
        to_bus: Destination bus identifier.
        r: Resistance in per-unit (must be non-negative).
        x: Reactance in per-unit.
        b: Total line charging susceptance in per-unit.
        rate_a: Long-term thermal rating in MVA.
        rate_b: Short-term thermal rating in MVA.
    """

    from_bus: int = Field(..., description="Source bus ID")
    to_bus: int = Field(..., description="Destination bus ID")
    r: float = Field(..., ge=0, description="Resistance (p.u.)")
    x: float = Field(..., description="Reactance (p.u.)")
    b: float = Field(default=0.0, description="Line charging susceptance (p.u.)")
    rate_a: float = Field(..., gt=0, description="Long-term thermal rating (MVA)")
    rate_b: float = Field(default=0.0, ge=0, description="Short-term thermal rating (MVA)")


class Generator(BaseModel):
    """Represents a generator connected to a bus.

    Attributes:
        bus_id: Identifier of the bus the generator is connected to.
        p_gen: Active power generation in MW.
        q_gen: Reactive power generation in MVAr.
        p_max: Maximum active power output in MW.
        p_min: Minimum active power output in MW.
    """

    bus_id: int = Field(..., description="Connected bus ID")
    p_gen: float = Field(default=0.0, description="Active power generation (MW)")
    q_gen: float = Field(default=0.0, description="Reactive power generation (MVAr)")
    p_max: float = Field(..., description="Maximum active power output (MW)")
    p_min: float = Field(default=0.0, description="Minimum active power output (MW)")
