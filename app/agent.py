import os
import json
import datetime
from typing import TypedDict, Optional, Dict, List, Annotated
from pathlib import Path
from dotenv import load_dotenv
import jinja2

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from models import Topology, Cell, TopologySelectionOutput, SlotAnalysis, CellSelectionOutput
from database import load_topologies, get_topology_by_name, load_cells, get_cells_by_type
from assembler import assemble_netlist

# Load Environment Variables
load_dotenv()

PROMPTS_DIR = Path(__file__).parent / "prompts"
jinja_env = jinja2.Environment(loader=jinja2.FileSystemLoader(str(PROMPTS_DIR)))

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "gpt-3.5-turbo")

# Initialize LLM
llm = ChatOpenAI(
    base_url=LLM_BASE_URL,
    api_key=LLM_API_KEY,
    model=LLM_MODEL_NAME,
    temperature=0,
    streaming=True
)

# Define State
class AgentState(TypedDict):
    user_spec: str
    topology_proposal: Optional[TopologySelectionOutput]  # Structured Output
    final_topology: Optional[Topology]  # Object
    cell_proposals: Optional[Dict[str, CellSelectionOutput]]  # SlotID -> CellSelectionOutput
    final_cells: Optional[Dict[str, Cell]]  # SlotID -> CellObject
    netlist_output: Optional[str]

# --- Node Logic ---

def node_propose_topology(state: AgentState):
    spec = state["user_spec"]
    topologies = load_topologies()
    
    # Create context string
    topo_descriptions = []
    for t in topologies:
        # Include detailed slot info in context
        slots_info = []
        for s in t.slots:
            slots_info.append(f"  - Slot: {s.slot_id} ({s.description})")
            slots_info.append(f"    Impact: {s.performance_impact}")
            slots_info.append(f"    Suggested: {', '.join(s.suggested_variants)}")
        
        topo_desc = f"- ID: {t.name}\n  Desc: {t.description}\n" + "\n".join(slots_info)
        topo_descriptions.append(topo_desc)
        
    context_str = "\n\n".join(topo_descriptions)
    
    template = jinja_env.get_template("topology_proposal.jinja2")
    prompt = template.render(spec=spec, context_str=context_str)

    response = llm.stream([HumanMessage(content=prompt)])
    content = ""
    for chunk in response:
        content += chunk.content
    
    try:
        # Robust parsing
        content = content.strip()
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0]
        elif "```" in content:
             content = content.split("```")[1].split("```")[0]
        
        # Parse into Pydantic Model
        data = json.loads(content)
        selection = TopologySelectionOutput(**data)
        
        return {"topology_proposal": selection}
    except Exception as e:
        print(f"Error parsing topology proposal: {e}")
        # Default fallback if parsing fails
        if topologies:
            # Construct a basic fallback composition based on first topology
            # But wait, if LLM tried to say NONE and failed JSON, we might want to respect that?
            # Assuming fallback to first valid topology for robustness unless explicit refusal logic was clearer.
            # But if the list is empty, we must fallback to NONE.
            
            t = topologies[0]
            # ...
            
        # If no topologies or critical error
        fallback = TopologySelectionOutput(
            selected_id="NONE",
            reasoning="System Error: Could not parse topology proposal or no topologies available.",
            composition=[]
        )
        return {"topology_proposal": fallback}

def node_commit_topology(state: AgentState):
    proposal = state["topology_proposal"]
    if not proposal:
        raise ValueError("No topology proposal found.")
        
    # Handle dict deserialization (resumed state)
    if isinstance(proposal, dict):
        proposal = TopologySelectionOutput(**proposal)
        
    topo_id = proposal.selected_id
    topology = get_topology_by_name(topo_id)
    if not topology:
        raise ValueError(f"Topology {topo_id} not found in DB.")
    return {"final_topology": topology}

def node_propose_cells(state: AgentState):
    spec = state["user_spec"]
    topology = state["final_topology"]
    
    # Handle dict deserialization
    if isinstance(topology, dict):
        topology = Topology(**topology)
    
    proposals = {}
    
    for slot in topology.slots:
        candidates = get_cells_by_type(slot.required_type)
        if not candidates:
            continue
            
        # Context for this slot
        cand_desc = [f"- ID: {c.name}, Desc: {c.description}" for c in candidates]
        context_str = "\n".join(cand_desc)
        
        template = jinja_env.get_template("cell_proposal.jinja2")
        prompt = template.render(
            spec=spec,
            topology_name=topology.name,
            slot_id=slot.slot_id,
            slot_desc=slot.description,
            slot_impact=slot.performance_impact,
            slot_suggestions=", ".join(slot.suggested_variants),
            context_str=context_str
        )
        
        response = llm.stream([HumanMessage(content=prompt)])
        content = ""
        for chunk in response:
            content += chunk.content
        try:
             # Robust parsing
             content = content.strip()
             if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
             elif "```" in content:
                content = content.split("```")[1].split("```")[0]
             
             data = json.loads(content)
             
             # Construct CellSelectionOutput
             # Ensure slot_id is added
             data["slot_id"] = slot.slot_id
             selection = CellSelectionOutput(**data)
             
             proposals[slot.slot_id] = selection
        except Exception as e:
             print(f"Error parsing cell proposal for {slot.slot_id}: {e}")
             # Fallback
             fallback = CellSelectionOutput(
                 slot_id=slot.slot_id,
                 selected_cell_id=candidates[0].name,
                 available_options=[c.name for c in candidates],
                 reasoning="Fallback selection due to parsing error.",
                 performance_highlight="Unknown"
             )
             proposals[slot.slot_id] = fallback
             
    return {"cell_proposals": proposals}

def node_commit_cells(state: AgentState):
    proposals = state["cell_proposals"]
    final_cells = {}
    
    # Load actual objects
    all_cells = load_cells()
    cell_map = {c.name: c for c in all_cells}
    
    for slot_id, proposal in proposals.items():
        # Handle dict deserialization (resumed state)
        if isinstance(proposal, dict):
            proposal = CellSelectionOutput(**proposal)
            
        cell_name = proposal.selected_cell_id
        
        if cell_name in cell_map:
            final_cells[slot_id] = cell_map[cell_name]
        else:
             raise ValueError(f"Cell {cell_name} not found for slot {slot_id}")
             
    return {"final_cells": final_cells}

import re

def node_generate(state: AgentState):
    topo = state["final_topology"]
    cells = state["final_cells"]
    
    # Handle dict deserialization
    if isinstance(topo, dict):
        topo = Topology(**topo)
        
    if isinstance(cells, dict):
        # final_cells is Dict[str, Cell]
        # If serialized, it might be Dict[str, dict]
        new_cells = {}
        for k, v in cells.items():
            if isinstance(v, dict):
                new_cells[k] = Cell(**v)
            else:
                new_cells[k] = v
        cells = new_cells
    
    netlist = assemble_netlist(topo, cells)
    
    # 1. Quality Assurance: Verify netlist integrity
    if not netlist or not netlist.strip():
        print("\n[Error] Generated netlist is empty.")
        return {"netlist_output": None}

    # 2. Sanitize Circuit Name
    clean_name = re.sub(r'[^a-zA-Z0-9]', '', topo.name)
    
    # 3. Generate Date String
    date_str = datetime.datetime.now().strftime("%Y%m%d")
    
    # 4. Construct Filename with Uniqueness Check
    output_dir = Path(__file__).parent.parent / "output"
    output_dir.mkdir(exist_ok=True)
    
    base_filename = f"{clean_name}_{date_str}"
    extension = ".sp"
    
    counter = 0
    while True:
        suffix = f"_{counter:03d}" if counter > 0 else ""
        filename = f"{base_filename}{suffix}{extension}"
        file_path = output_dir / filename
        if not file_path.exists():
            break
        counter += 1
    
    try:
        # 5. Save File
        with open(file_path, "w") as f:
            f.write(netlist)
            
        # 6. Verify Saved Content
        with open(file_path, "r") as f:
            saved_content = f.read()
            
        if saved_content != netlist:
            raise IOError("Content verification failed.")
            
        print(f"\n[Success] Netlist saved to: {file_path}")
        
    except Exception as e:
        print(f"\n[Error] Failed to save netlist: {e}")
    
    return {"netlist_output": netlist}

# --- Graph Definition ---

def check_topology_match(state: AgentState):
    proposal = state["topology_proposal"]
    
    # Handle dict deserialization
    if isinstance(proposal, dict):
        selected_id = proposal.get("selected_id")
    elif proposal:
        selected_id = proposal.selected_id
    else:
        selected_id = None
        
    if selected_id == "NONE":
        return "stop"
    return "continue"

def get_graph(interactive: bool = False):
    workflow = StateGraph(AgentState)
    
    workflow.add_node("propose_topo", node_propose_topology)
    workflow.add_node("commit_topo", node_commit_topology)
    workflow.add_node("propose_cells", node_propose_cells)
    workflow.add_node("commit_cells", node_commit_cells)
    workflow.add_node("generate", node_generate)
    
    workflow.set_entry_point("propose_topo")
    
    workflow.add_conditional_edges(
        "propose_topo",
        check_topology_match,
        {
            "continue": "commit_topo",
            "stop": END
        }
    )
    # workflow.add_edge("propose_topo", "commit_topo") # Replaced by conditional edge
    workflow.add_edge("commit_topo", "propose_cells")
    workflow.add_edge("propose_cells", "commit_cells")
    workflow.add_edge("commit_cells", "generate")
    workflow.add_edge("generate", END)
    
    checkpointer = MemorySaver()
    
    interrupt_before = []
    if interactive:
        # Interrupt BEFORE committing. 
        # This allows the user to see 'topology_proposal' (set by propose_topo) 
        # and modify it before 'commit_topo' runs.
        interrupt_before = ["commit_topo", "commit_cells"]
        
    return workflow.compile(checkpointer=checkpointer, interrupt_before=interrupt_before)
