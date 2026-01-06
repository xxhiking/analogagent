import uuid
import sys
import os

# Add project root to sys.path to support running this script directly
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table
from rich.syntax import Syntax

from agent import get_graph
from models import TopologySelectionOutput, CellSelectionOutput

console = Console()

def print_banner():
    console.print(Panel.fit(
        "[bold cyan]Analog Circuit Design Agent[/bold cyan]\n"
        "[dim]Powered by LangGraph & Qwen-32B[/dim]",
        border_style="blue"
    ))

def print_topology_proposal(proposal_data):
    if isinstance(proposal_data, dict):
        proposal = TopologySelectionOutput(**proposal_data)
    else:
        proposal = proposal_data

    # Check for Refusal
    if proposal.selected_id == "NONE":
        console.print(Panel(
            f"[bold]Reasoning:[/bold]\n{proposal.reasoning}",
            title="Request Rejected",
            border_style="red"
        ))
        return

    # Display detailed proposal
    composition_str = "\n".join([
        f"- {item.slot_id}: {item.recommended_cell} ({item.design_impact})" 
        if isinstance(item, object) and hasattr(item, 'slot_id') 
        else str(item) 
        for item in proposal.composition
    ])
    
    console.print(Panel(
        f"Selected ID: [bold cyan]{proposal.selected_id}[/bold cyan]\n\n"
        f"[bold]Reasoning:[/bold]\n{proposal.reasoning}\n\n"
        f"[bold]Composition:[/bold]\n{composition_str}",
        title="Topology Selection Log"
    ))

def print_cell_proposals(proposals_data):
    console.print(Panel("[bold]Cell Selection Log[/bold]", style="magenta"))
    
    for slot_id, proposal in proposals_data.items():
         # Handle dict deserialization
         if isinstance(proposal, dict):
             proposal = CellSelectionOutput(**proposal)
             
         console.print(Panel(
             f"Slot: [bold cyan]{slot_id}[/bold cyan]\n"
             f"Range: {proposal.available_options}\n"
             f"Selected: [bold green]{proposal.selected_cell_id}[/bold green]\n"
             f"Reasoning: {proposal.reasoning}\n"
             f"Highlight: [italic]{proposal.performance_highlight}[/italic]",
             title=f"Slot: {slot_id}",
             border_style="magenta"
         ))

def main():
    print_banner()
    
    while True:
        console.print("\n[bold]New Session[/bold]")
        spec = Prompt.ask("What is your design spec? (or type 'exit')")
        if spec.lower() in ["exit", "quit"]:
            break
            
        mode_choice = Prompt.ask("Mode", choices=["1", "2"], default="1")
        is_interactive = (mode_choice == "2")
        
        # Initialize Graph
        graph = get_graph(interactive=is_interactive)
        thread_id = str(uuid.uuid4())
        config = {"configurable": {"thread_id": thread_id}}
        
        # Initial State
        initial_state = {
            "user_spec": spec,
            "topology_proposal": None,
            "cell_proposals": None
        }
        
        # Start Execution
        # We use a loop to handle potential interrupts
        current_state = initial_state
        # For the first run, we just pass the input
        # In subsequent runs (resuming), we pass None or updates
        
        # We need to manage the loop manually to handle interrupts effectively
        # stream() yields events. If interrupted, it stops yielding.
        
        stop = False
        resume_update = None # State update for resumption
        printed_events = set() # Track what we've already printed
        
        while not stop:
            try:
                # Decide input for stream: initial inputs OR None (if resuming)
                input_data = resume_update if resume_update else (current_state if current_state == initial_state else None)
                
                if resume_update:
                     # Update state first
                     graph.update_state(config, resume_update)
                     input_data = None # Resume execution
                
                events = graph.stream(input_data, config=config, stream_mode="values")
                
                # Consume events to ensure execution happens
                for event in events:
                    # Check and print Topology Proposal
                    if "topology_proposal" in event and event["topology_proposal"]:
                        prop = event["topology_proposal"]
                        # Create a unique key for this proposal content (e.g., ID + timestamp approximation or just ID)
                        # Since we want to print upgrades/changes, let's use the object itself if hashable, or ID.
                        # Objects might change type (dict vs obj).
                        # Let's use the ID for simplicity, assuming one proposal per session usually, 
                        # or if it changes (override), the ID changes.
                        prop_id = prop["selected_id"] if isinstance(prop, dict) else prop.selected_id
                        
                        # We also want to re-print if we are in a new "phase" or if it's an override.
                        # But for now, let's just ensure we print it once per unique ID encountered.
                        if f"topo_{prop_id}" not in printed_events:
                            print_topology_proposal(prop)
                            printed_events.add(f"topo_{prop_id}")

                    # Check and print Cell Proposals
                    if "cell_proposals" in event and event["cell_proposals"]:
                        props = event["cell_proposals"]
                        # Track if we printed these cells. 
                        # We can key by the set of keys?
                        # Or just check if we printed "cells" for this topology?
                        # Let's use a simpler marker.
                        if "cells_printed" not in printed_events:
                            print_cell_proposals(props)
                            printed_events.add("cells_printed")
                            
                            # If we overrode, we might want to print again.
                            # But simple logic for now.
                
                # Check status
                snapshot = graph.get_state(config)
                
                # ... existing comments ...
                
                if not snapshot.next:
                    # Finished
                    final_state = snapshot.values
                    if final_state.get("netlist_output"):
                        syntax = Syntax(final_state["netlist_output"], "spice", theme="monokai", line_numbers=True)
                        console.print(Panel(syntax, title="Generated Netlist", border_style="green"))
                    else:
                        console.print("[red]Workflow finished but no netlist generated.[/red]")
                    stop = True
                    
                else:
                    # Interrupted
                    next_node = snapshot.next[0]
                    
                    # If we are stuck at the same node even after resuming, break the loop to avoid infinite print
                    # In a real app we might want to prompt again, but here it looks like a loop.
                    # Actually, for interrupt_before, we just need to confirm we want to proceed.
                    # If we provided no update (None), it should just run the node.
                    # Why does it loop? 
                    # Because stream(None) runs the graph. The graph hits interrupt_before=["commit_topo"]. 
                    # It stops BEFORE running commit_topo. 
                    # So we show the prompt. User hits Enter. 
                    # We loop back. input_data is None. 
                    # We call stream(None). Graph starts. Hits interrupt_before=["commit_topo"] AGAIN immediately.
                    # It stops again.
                    
                    # FIX: To bypass the interrupt on the second pass, we need to use Command(resume=True) or update state.
                    # However, simpler fix for `interrupt_before`: 
                    # When we resume, we are strictly speaking "resuming the graph execution".
                    # LangGraph requires a Command or specific input to bypass the interrupt.
                    
                    # For this version of LangGraph, let's try to pass a dummy update if user just hit Enter,
                    # OR we can rely on the fact that if we just update state with same values it might proceed?
                    # No.
                    
                    # Standard way: use Command. But we are using basic stream.
                    # Let's try sending a Command object if supported, or just None?
                    # Actually, if we use `interrupt_before`, we need to update state to proceed or use `Command(resume=...)`
                    
                    # Workaround: If user confirms (Enter), we can just set resume_update to a dummy or re-set the proposal.
                    # This effectively "updates" the state and might nudge it forward?
                    # Better yet: LangGraph checkpointer treats `None` input as "resume".
                    # But `interrupt_before` checks strictly before the node.
                    
                    if next_node == "commit_topo":
                        # Proposal already printed by event loop if new.
                        # We just need the prompt.
                        
                        # Re-fetch for context in case we need it, but we rely on the log above.
                        # Actually, for interactive mode, it's nice to see the prompt right after the log.
                        
                        user_input = Prompt.ask("Press [bold]Enter[/bold] to confirm, or type a [bold]New ID[/bold] to override")
                        if user_input.strip():
                            # ... override logic ...
                            from app.models import TopologySelectionOutput
                            new_proposal = TopologySelectionOutput(
                                selected_id=user_input.strip(),
                                reasoning="User override",
                                composition=[] # Empty for override
                            )
                            resume_update = {"topology_proposal": new_proposal}
                            console.print(f"[yellow]Overriding with: {user_input}[/yellow]")
                            
                            # Remove from printed so we see the new one?
                            # printed_events.discard(f"topo_{user_input.strip()}") 
                            # Actually we should add it so we don't duplicate if stream yields it again?
                            # If we override, the next stream loop will yield the new proposal.
                            # So we should let the loop print it.
                        else:
                             # User accepted.
                             resume_update = None
                             
                             # CRITICAL FIX: If we just hit Enter, we want to execute 'commit_topo'.
                             # ... existing fix ...
                             proposal = snapshot.values["topology_proposal"]
                             resume_update = {"topology_proposal": proposal}
                             console.print("[dim]Confirming selection...[/dim]")

                    elif next_node == "commit_cells":
                        # Cells already printed by event loop.
                        
                        user_input = Prompt.ask("Press [bold]Enter[/bold] to confirm, or type [bold]'slot:cell'[/bold] to override")
                        if user_input.strip():
                             # ... override ...
                             try:
                                s, c = user_input.split(":")
                                s = s.strip()
                                c = c.strip()
                                
                                proposals = snapshot.values["cell_proposals"]
                                # We need to update the specific proposal with new ID
                                current_prop = proposals.get(s)
                                if current_prop:
                                    if isinstance(current_prop, dict):
                                        from app.models import CellSelectionOutput
                                        current_prop = CellSelectionOutput(**current_prop)
                                    
                                    # Create new proposal with override
                                    from app.models import CellSelectionOutput
                                    new_prop = CellSelectionOutput(
                                        slot_id=s,
                                        selected_cell_id=c,
                                        available_options=current_prop.available_options,
                                        reasoning="User Override",
                                        performance_highlight="Manual Selection"
                                    )
                                    proposals[s] = new_prop
                                    resume_update = {"cell_proposals": proposals}
                                    console.print(f"[yellow]Updated proposals.[/yellow]")
                                    
                                    # Allow re-printing if needed?
                                    # printed_events.discard("cells_printed")
                                else:
                                    console.print(f"[red]Slot {s} not found.[/red]")
                                    resume_update = {"cell_proposals": proposals}
                             except Exception as e:
                                console.print(f"[red]Invalid format or error: {e}[/red]")
                                resume_update = {"cell_proposals": proposals}
                        else:
                            proposals = snapshot.values["cell_proposals"]
                            resume_update = {"cell_proposals": proposals}
                            console.print("[dim]Confirming selection...[/dim]")

            except Exception as e:
                console.print(f"[red]Error:[/red] {e}")
                stop = True

if __name__ == "__main__":
    main()
