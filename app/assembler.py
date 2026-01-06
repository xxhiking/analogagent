import jinja2
from typing import Dict
from models import Topology, Cell

def assemble_netlist(topology: Topology, selections: Dict[str, Cell]) -> str:
    """
    Merges the Topology SPICE template with selected Basic Cells.
    """
    # 1. Prepare Jinja2 Template
    template = jinja2.Template(topology.spice_template)
    
    # 2. Build Context
    context = {}
    subckt_definitions = []
    
    for slot in topology.slots:
        selected_cell = selections.get(slot.slot_id)
        if not selected_cell:
            raise ValueError(f"No cell selected for slot: {slot.slot_id}")
            
        # Map Connection Map (Topology Nets -> Cell Ports)
        # The topology defines connection_map as { "CELL_PORT_NAME": "TOPOLOGY_NET_NAME" }
        # We need to construct the node list string in the order of the Cell's ports.
        
        # Example:
        # Cell Ports: ["IN_P", "IN_N", "TAIL", "OUT_P", "OUT_N"]
        # Topology Map: {"IN_P": "vp", "IN_N": "vn", ...}
        
        node_list = []
        for port in selected_cell.ports:
            # Find which topology net connects to this cell port
            # The slot.connection_map keys are usually generic port names (e.g., IN_P)
            # We assume the slot definition and cell definition use compatible port naming conventions
            # or we map directly if keys match.
            
            # Check if the port name exists in the connection map
            topo_net = slot.connection_map.get(port)
            if not topo_net:
                # Fallback/Warning: If not mapped, maybe connect to 0 or leave floating?
                # For safety, let's use a dummy node or raise error.
                # Assuming strict mapping for now.
                topo_net = f"net_{slot.slot_id}_{port}" 
            
            node_list.append(topo_net)
            
        # Create context variables for Jinja2
        # {{ input_stage_nodes }} -> "vp vn net_tail vo1_p vo1_n"
        # {{ input_stage_name }} -> "PMOS_Diff_Pair_LowNoise"
        
        context[f"{slot.slot_id}_nodes"] = " ".join(node_list)
        context[f"{slot.slot_id}_name"] = selected_cell.name
        
        # Collect subcircuit definition
        # Avoid duplicates if multiple slots use the same cell
        if selected_cell.spice_content not in subckt_definitions:
            subckt_definitions.append(selected_cell.spice_content)
            
    # 3. Add subckt definitions to context
    context["subckt_definitions"] = "\n".join(subckt_definitions)
    
    # 4. Render
    return template.render(context)
