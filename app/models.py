from typing import List, Dict, Optional
from pydantic import BaseModel, Field

class Slot(BaseModel):
    slot_id: str = Field(..., description="Unique identifier for the slot in the topology")
    required_type: str = Field(..., description="The type of cell required for this slot (e.g., diff_pair)")
    connection_map: Dict[str, str] = Field(..., description="Map from Cell Port Name to Topology Net Name")
    # NEW: Explicit knowledge fields
    description: str = Field(default="", description="Human-readable name, e.g., 'Input Stage'")
    performance_impact: str = Field(default="", description="How this slot affects specs, e.g., 'Determines Noise & CMRR'")
    suggested_variants: List[str] = Field(default=[], description="Hints on valid cell choices, e.g., ['PMOS_Diff_Pair', 'NMOS_Diff_Pair']")

class Topology(BaseModel):
    name: str = Field(..., description="Name of the topology")
    description: str = Field("", description="Description of the topology")
    slots: List[Slot] = Field(..., description="List of slots to be filled")
    spice_template: str = Field(..., description="Jinja2 template for the SPICE netlist")

class Cell(BaseModel):
    name: str = Field(..., description="Name of the basic cell")
    type: str = Field(..., description="Type of the cell (e.g., diff_pair)")
    description: str = Field("", description="Description of the cell")
    ports: List[str] = Field(..., description="List of port names")
    spice_content: str = Field(..., description="Raw SPICE subcircuit definition")

class SlotAnalysis(BaseModel):
    slot_id: str
    design_impact: str # Populated from DB + Context
    recommended_cell: str # The cell ID selected (or recommended)

class TopologySelectionOutput(BaseModel):
    selected_id: str = Field(..., description="The ID of the chosen topology")
    reasoning: str = Field(..., description="A detailed explanation of why this ID was selected over others")
    composition: List[SlotAnalysis] = Field(..., description="A list of the specific sub-blocks that constitute this topology")

class CellSelectionOutput(BaseModel):
    slot_id: str
    selected_cell_id: str
    available_options: List[str] = Field(..., description="List of all cell names considered for this slot")
    reasoning: str = Field(..., description="Why the selected cell is better than the others based on the spec")
    performance_highlight: str = Field(..., description="Key performance attributes of the selected cell (e.g., 'Low Noise, High Area')")
