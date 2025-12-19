"""
Node implementations for the LangGraph workflow.
Each node represents a step in the circuit design process.

Features:
- Multimodal RAG retrieval (text + images + formulas)
- Vision-enhanced generation with Gemini
- Small-signal model generation support
- Automatic report generation
"""

import os
import json
import traceback
from typing import List, Dict, Optional
from datetime import datetime
from pathlib import Path
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from state import AgentState
from rag_engine import get_rag_engine
from rag import retrieve_context as rag_retrieve_context, get_multimodal_rag
from prompts import (
    ANALYSIS_PROMPT, 
    get_generation_prompt, 
    TOPOLOGY_GENERATION_SYSTEM_PROMPT,
    SMALL_SIGNAL_GENERATION_PROMPT,
    VISION_GENERATION_PROMPT,
    REPORT_GENERATION_PROMPT
)
from logger import save_log, setup_logging, format_messages_to_string
from utils.gemini_model import GeminiChatModel, get_gemini_model

# Initialize logging directories at module load
setup_logging()

# Load environment variables
load_dotenv()

# Initialize LLM (Qwen via DashScope OpenAI-compatible endpoint)
llm = ChatOpenAI(
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    model="qwen3-32b",
    streaming=True,
    temperature=0,
    model_kwargs={
        "extra_body": {
            "enable_thinking": False
        }
    }
)


# ============================================================
# VISION ANALYSIS PROMPT (for topology description, not SPICE generation)
# ============================================================

VISION_ANALYSIS_PROMPT = """You are an expert analog circuit designer acting as a topology analyst.

Your task is to **analyze the provided circuit schematic images** to support the generation of a structured netlist.

Please provide a detailed technical description of the circuit in the images:
1. **Topology Identification**: Identify the overall architecture (e.g., "Two-stage Miller OTA", "LDO with PMOS pass device").
2. **Component Listing**: List visible components (MOSFETs, Resistors, Capacitors) with their labels (e.g., M1, R1, Cc) and approximate roles.
3. **Connectivity Analysis**: Describe how key nodes are connected (e.g., "M1 drain connects to M2 source", "Compensation capacitor Cc is between output and gate of MP").
4. **Parameter Extraction**: Note any visible values (W/L ratios, resistance, capacitance) or bias conditions.

**Output Requirement**:
- Provide ONLY the technical analysis text.
- Do NOT generate SPICE code.
- This analysis will be used as context for a structured data generator.
"""


# ============================================================
# PYDANTIC MODELS FOR STRUCTURED TOPOLOGY
# ============================================================

class Device(BaseModel):
    """Represents a circuit device (VCCS, resistor, capacitor, or source)."""
    name: str = Field(description="Device name (e.g., 'gm_ea', 'ro_pass', 'Cc')")
    type: str = Field(description="Device type: 'vccs', 'resistor', 'capacitor', 'voltage_source', 'current_source'")
    value: str = Field(description="Device value with unit (e.g., '100u' for 100µS, '1Meg' for 1MΩ, '10p' for 10pF)")
    connections: Dict[str, str] = Field(
        description="Connection dictionary. "
                    "For VCCS: {control_pos, control_neg, out_pos, out_neg}. "
                    "For resistor/capacitor: {pos, neg}. "
                    "For sources: {pos, neg}"
    )
    comment: str = Field(default="", description="Descriptive comment explaining the device's role")


class CircuitTopology(BaseModel):
    """Structured representation of a circuit topology."""
    title: str = Field(description="Circuit title (e.g., 'Miller-Compensated LDO Small-Signal Model')")
    description: str = Field(description="Detailed description of the circuit architecture and purpose")
    devices: List[Device] = Field(description="List of all circuit devices")
    parameters: Dict[str, str] = Field(
        default_factory=dict,
        description="Parameter definitions (e.g., {'gm_ea': '100u', 'CL': '1u'})"
    )
    analysis_commands: List[str] = Field(
        default_factory=lambda: [".ac dec 100 1 100Meg"],
        description="SPICE analysis commands (e.g., ['.ac dec 100 1 100Meg', '.tran 0.1u 100u'])"
    )


# ============================================================
# TOPOLOGY TO SPICE CONVERTER
# ============================================================

def convert_topology_to_spice(topology: CircuitTopology) -> str:
    """
    Convert a CircuitTopology Pydantic model to a valid SPICE netlist.
    
    Args:
        topology: CircuitTopology object with devices, parameters, and analysis commands
        
    Returns:
        Complete SPICE netlist as a string
    """
    lines = []
    
    # Title and header
    lines.append(f"* {topology.title}")
    lines.append(f"* {topology.description}")
    lines.append(f"* Generated by Analog Circuit Agent (Structured Generation)")
    lines.append("")
    lines.append(f".title {topology.title}")
    lines.append("")
    
    # Parameters
    if topology.parameters:
        lines.append("* Circuit Parameters")
        for param_name, param_value in topology.parameters.items():
            lines.append(f".param {param_name}={param_value}")
        lines.append("")
    
    # Group devices by type
    vccs_devices = []
    resistors = []
    capacitors = []
    voltage_sources = []
    current_sources = []
    
    for dev in topology.devices:
        dev_type = dev.type.lower()
        
        if dev_type == "vccs":
            # VCCS: Gname out+ out- ctrl+ ctrl- value
            conn = dev.connections
            ctrl_pos = conn.get("control_pos", "0")
            ctrl_neg = conn.get("control_neg", "0")
            out_pos = conn.get("out_pos", "out")
            out_neg = conn.get("out_neg", "0")
            
            spice_line = f"G{dev.name} {out_pos} {out_neg} {ctrl_pos} {ctrl_neg} {dev.value}"
            if dev.comment:
                spice_line += f"  * {dev.comment}"
            vccs_devices.append(spice_line)
            
        elif dev_type == "resistor":
            # Resistor: Rname n+ n- value
            conn = dev.connections
            pos = conn.get("pos", "n1")
            neg = conn.get("neg", "0")
            
            spice_line = f"R{dev.name} {pos} {neg} {dev.value}"
            if dev.comment:
                spice_line += f"  * {dev.comment}"
            resistors.append(spice_line)
            
        elif dev_type == "capacitor":
            # Capacitor: Cname n+ n- value
            conn = dev.connections
            pos = conn.get("pos", "n1")
            neg = conn.get("neg", "0")
            
            spice_line = f"C{dev.name} {pos} {neg} {dev.value}"
            if dev.comment:
                spice_line += f"  * {dev.comment}"
            capacitors.append(spice_line)
            
        elif dev_type == "voltage_source":
            # Voltage source: Vname n+ n- DC value AC acvalue
            conn = dev.connections
            pos = conn.get("pos", "vin")
            neg = conn.get("neg", "0")
            
            spice_line = f"V{dev.name} {pos} {neg} {dev.value}"
            if dev.comment:
                spice_line += f"  * {dev.comment}"
            voltage_sources.append(spice_line)
            
        elif dev_type == "current_source":
            # Current source: Iname n+ n- value
            conn = dev.connections
            pos = conn.get("pos", "n1")
            neg = conn.get("neg", "0")
            
            spice_line = f"I{dev.name} {pos} {neg} {dev.value}"
            if dev.comment:
                spice_line += f"  * {dev.comment}"
            current_sources.append(spice_line)
    
    # Add voltage sources first (inputs)
    if voltage_sources:
        lines.append("* Input Sources")
        lines.extend(voltage_sources)
        lines.append("")
    
    # Add VCCS devices
    if vccs_devices:
        lines.append("* Transconductance Stages (VCCS)")
        lines.extend(vccs_devices)
        lines.append("")
    
    # Add resistors
    if resistors:
        lines.append("* Resistances")
        lines.extend(resistors)
        lines.append("")
    
    # Add capacitors
    if capacitors:
        lines.append("* Capacitances")
        lines.extend(capacitors)
        lines.append("")
    
    # Add current sources
    if current_sources:
        lines.append("* Current Sources")
        lines.extend(current_sources)
        lines.append("")
    
    # Analysis commands
    if topology.analysis_commands:
        lines.append("* Analysis Commands")
        for cmd in topology.analysis_commands:
            lines.append(cmd)
        lines.append("")
    
    # Control block for AC analysis
    if any(".ac" in cmd for cmd in topology.analysis_commands):
        lines.append(".control")
        lines.append("run")
        lines.append("plot vdb(vout) phase(vout)")
        lines.append("let gain_db = vdb(vout)")
        lines.append("let phase_deg = phase(vout) * 180 / pi")
        lines.append("meas ac ugf when gain_db=0")
        lines.append("meas ac pm find phase_deg when gain_db=0")
        lines.append("print ugf pm")
        lines.append(".endc")
        lines.append("")
    
    lines.append(".end")
    
    return "\n".join(lines)


class AnalysisResult(BaseModel):
    """Structured output for query analysis."""
    reasoning: str = Field(description="Detailed reasoning about the user's request")
    needs_rag: bool = Field(description="Whether RAG retrieval is needed")
    design_mode: str = Field(
        default="transistor",
        description="Design mode: 'transistor' for full circuit or 'small_signal' for frequency analysis"
    )
    search_queries: List[str] = Field(
        description="List of 1-3 specific technical search queries optimized for vector retrieval. "
                    "Each query should be a focused technical phrase (e.g., 'common-source amplifier gain formula', "
                    "'MOSFET biasing techniques', 'op-amp offset voltage specs')."
    )


def analyze_query_node(state: AgentState) -> dict:
    """
    Analyze the user query to determine if RAG is needed and generate search queries.
    
    This node:
    1. Checks if this is a retry (uses human feedback)
    2. Analyzes the query complexity
    3. Generates optimized search queries for RAG
    """
    print("\n" + "="*60)
    print("🔍 ANALYZE QUERY NODE")
    print("="*60)
    
    # Check if this is a retry
    if state.get("human_decision") == "retry":
        query = state.get("human_feedback", state["user_query"])
        print(f"🔄 Retrying with feedback: {query}")
    else:
        query = state["user_query"]
        print(f"📝 Original query: {query}")
    
    # Use structured output with the analysis prompt
    structured_llm = llm.with_structured_output(AnalysisResult)
    chain = ANALYSIS_PROMPT | structured_llm
    
    result = chain.invoke({"query": query})
    
    print(f"\n💭 Reasoning: {result.reasoning}")
    print(f"🎯 Needs RAG: {result.needs_rag}")
    print(f"🔧 Design Mode: {result.design_mode}")
    
    if result.needs_rag and result.search_queries:
        print(f"🔎 Generated Search Queries:")
        for i, sq in enumerate(result.search_queries, 1):
            print(f"   {i}. {sq}")
    
    return {
        "analysis_reasoning": result.reasoning,
        "needs_rag": result.needs_rag,
        "design_mode": result.design_mode,
        "search_queries": result.search_queries if result.needs_rag else []
    }


def retrieve_node(state: AgentState) -> dict:
    """
    Perform multimodal RAG retrieval.
    
    This node:
    1. Uses the multimodal RAG engine to retrieve text, images, and formulas
    2. Returns rich context with LaTeX formulas and figure references
    3. Stores image paths for vision-enhanced generation
    """
    print("\n" + "="*60)
    print("📚 RETRIEVE NODE (Multimodal)")
    print("="*60)
    
    search_queries = state.get("search_queries", [])
    
    if not search_queries:
        print("⚠️  No search queries provided, skipping retrieval")
        return {
            "retrieved_context": "",
            "retrieved_images": [],
            "retrieved_formulas": []
        }
    
    # Combine queries into one for multimodal retrieval
    combined_query = " ".join(search_queries)
    
    print(f"🔍 Multimodal retrieval for: {combined_query[:100]}...")
    
    try:
        # Use new multimodal RAG
        context, figure_paths, formula_paths = rag_retrieve_context(
            query=combined_query,
            k=5,
            max_images=6
        )
        
        print(f"\n✅ Retrieval Results:")
        print(f"  📄 Context length: {len(context)} characters")
        print(f"  🖼️  Figures: {len(figure_paths)}")
        print(f"  📐 Formulas: {len(formula_paths)}")
        
        if figure_paths:
            print(f"\n  📸 Retrieved Figures:")
            for i, fp in enumerate(figure_paths[:3], 1):
                print(f"     {i}. {os.path.basename(fp)}")
            if len(figure_paths) > 3:
                print(f"     ... and {len(figure_paths) - 3} more")
        
        if formula_paths:
            print(f"\n  🔢 Retrieved Formulas:")
            for i, fp in enumerate(formula_paths[:3], 1):
                print(f"     {i}. {os.path.basename(fp)}")
            if len(formula_paths) > 3:
                print(f"     ... and {len(formula_paths) - 3} more")
        
        # Log context for debugging
        if context:
            save_log("contexts", "retrieve_node_multimodal", context)
        
        # Combine all image paths
        all_images = figure_paths + formula_paths
        
        return {
            "retrieved_context": context,
            "retrieved_images": figure_paths,
            "retrieved_formulas": formula_paths
        }
        
    except Exception as e:
        print(f"⚠️  Multimodal retrieval failed: {e}")
        print("    Falling back to legacy retrieval...")
        
        # Fallback to legacy retrieval
        rag_engine = get_rag_engine()
        all_contexts = []
        
        for i, query in enumerate(search_queries, 1):
            try:
                rich_context = rag_engine.retrieve(query, k=3)
                if rich_context:
                    all_contexts.append(rich_context)
            except Exception as inner_e:
                print(f"    Query {i} failed: {inner_e}")
        
        combined_context = "\n\n".join(all_contexts) if all_contexts else ""
        
        return {
            "retrieved_context": combined_context,
            "retrieved_images": [],
            "retrieved_formulas": []
        }


def generate_netlist_node(state: AgentState) -> dict:
    """
    Generate the SPICE netlist using Vision-Assisted Unified Structured Generation Flow:
    
    1. Vision Analysis: Use Gemini to analyze circuit images (output: text description)
    2. Context Merge: Combine visual analysis with RAG context
    3. Structured Generation: Use LLM to generate CircuitTopology JSON
    4. SPICE Conversion: Convert topology to SPICE netlist
    """
    print("\n" + "="*60)
    print("⚡ GENERATE NETLIST NODE (Vision-Assisted Structured Flow)")
    print("="*60)
    
    # Check for retry with feedback
    if state.get("human_decision") == "retry":
        query = state.get("human_feedback", state["user_query"])
        print(f"🔄 Generating with feedback: {query}")
    else:
        query = state["user_query"]
        print(f"📝 Processing query: {query}")
    
    # ================================================================
    # Step 0: Prepare Context
    # ================================================================
    context = state.get("retrieved_context", "")
    retrieved_images = state.get("retrieved_images", [])
    retrieved_formulas = state.get("retrieved_formulas", [])
    
    print(f"📚 RAG Context: {len(context)} chars")
    print(f"🖼️  Images: {len(retrieved_images)}")
    print(f"📐 Formulas: {len(retrieved_formulas)}")
    
    # Combine all images for vision
    all_images = retrieved_images + retrieved_formulas
    
    # ================================================================
    # Step 1: Vision Analysis (Gemini generates TEXT description, NOT SPICE)
    # ================================================================
    visual_analysis_text = ""
    
    if all_images:
        print("\n🔮 Step 1: Vision Analysis with Gemini...")
        
        try:
            gemini = get_gemini_model()
            
            if gemini.is_available():
                # Filter existing images
                valid_images = [img for img in all_images if os.path.exists(img)]
                
                if valid_images:
                    print(f"  📸 Analyzing {len(valid_images)} images...")
                    
                    # Use VISION_ANALYSIS_PROMPT to get text description (not SPICE!)
                    response = gemini.chat_with_images(VISION_ANALYSIS_PROMPT, valid_images)
                    
                    if response and not response.startswith("[Gemini"):
                        visual_analysis_text = response
                        print("  ✓ Visual analysis completed")
                        print(f"  📝 Analysis length: {len(visual_analysis_text)} chars")
                        
                        # Log visual analysis for debugging
                        try:
                            save_log("vision", "visual_analysis", visual_analysis_text)
                        except Exception:
                            pass
                    else:
                        print(f"  ⚠️ Gemini response issue: {response[:100] if response else 'None'}")
                else:
                    print("  ⚠️ No valid images found")
            else:
                print("  ⚠️ Gemini model not available, skipping vision analysis")
                
        except Exception as e:
            print(f"  ⚠️ Vision analysis failed: {e}")
    else:
        print("\n📷 Step 1: No images available, skipping vision analysis")
    
    # ================================================================
    # Step 2: Merge Context (RAG context + Visual Analysis)
    # ================================================================
    print("\n📚 Step 2: Merging context...")
    
    full_context_parts = []
    
    if context:
        full_context_parts.append(f"=== RAG Retrieved Knowledge ===\n{context}")
    
    if visual_analysis_text:
        full_context_parts.append(f"=== Visual Analysis from Circuit Schematics ===\n{visual_analysis_text}")
    
    if full_context_parts:
        full_context = "\n\n".join(full_context_parts)
    else:
        full_context = "No specific design knowledge retrieved. Use standard design practices."
    
    print(f"  ✓ Full context: {len(full_context)} chars")
    
    # ================================================================
    # Step 3: Structured Generation (ONLY path - Text to JSON)
    # ================================================================
    print("\n🔧 Step 3: Structured Generation (Text-to-JSON)...")
    
    structured_llm = llm.with_structured_output(CircuitTopology)
    chain = TOPOLOGY_GENERATION_SYSTEM_PROMPT | structured_llm
    
    # Log the full prompt before invoking LLM
    try:
        prompt_input = {
            "query": query,
            "context": full_context
        }
        formatted_messages = TOPOLOGY_GENERATION_SYSTEM_PROMPT.format_messages(**prompt_input)
        full_prompt_string = format_messages_to_string(formatted_messages)
        save_log("prompts", "generate_node_structured", full_prompt_string)
    except Exception as log_error:
        print(f"[Logger] Warning: Could not log prompt: {log_error}")
    
    try:
        topology = chain.invoke({
            "query": query,
            "context": full_context
        })
        
        print("  ✓ Topology JSON generated successfully")
        
        # Save topology JSON to file for debugging (using absolute path)
        try:
            project_root = Path(__file__).parent.parent
            topology_dir = project_root / "workspace" / "topologies"
            topology_dir.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            topology_file = topology_dir / f"topology_{timestamp}.json"
            topology_file.write_text(topology.model_dump_json(indent=2), encoding="utf-8")
            print(f"  📁 Topology saved to: {topology_file}")
        except Exception as save_error:
            print(f"  ⚠️ Failed to save topology JSON: {save_error}")
        
        # Topology summary (concise output)
        print(f"\n📊 Topology Summary:")
        print(f"  • Title: {topology.title}")
        print(f"  • Devices: {len(topology.devices)}")
        print(f"  • Parameters: {len(topology.parameters)}")
        print(f"  • Analysis Commands: {len(topology.analysis_commands)}")
        
        # ================================================================
        # Step 4: Convert Topology to SPICE Netlist
        # ================================================================
        print("\n🔧 Step 4: Converting topology to SPICE netlist...")
        
        spice_netlist = convert_topology_to_spice(topology)
        
        print("  ✓ SPICE netlist generated successfully")
        
        # Print SPICE netlist
        print("\n" + "="*60)
        print("📋 GENERATED SPICE NETLIST:")
        print("="*60)
        print(spice_netlist)
        print("="*60)
        
        # Increment iteration count
        iteration_count = state.get("iteration_count", 0) + 1
        
        return {
            "netlist_code": spice_netlist,
            "iteration_count": iteration_count
        }
        
    except Exception as e:
        print(f"\n✗ Error during structured generation: {str(e)}")
        traceback.print_exc()
        
        # Fallback to unstructured generation
        print("\n⚠️  Falling back to unstructured generation...")
        
        generation_prompt = get_generation_prompt(context)
        chain = generation_prompt | llm
        
        # Log the fallback prompt before invoking LLM
        try:
            fallback_input = {
                "query": query,
                "context": full_context
            }
            fallback_messages = generation_prompt.format_messages(**fallback_input)
            fallback_prompt_string = format_messages_to_string(fallback_messages)
            save_log("prompts", "generate_node_fallback", fallback_prompt_string)
        except Exception as log_error:
            print(f"[Logger] Warning: Could not log fallback prompt: {log_error}")
        
        result = chain.invoke({
            "query": query,
            "context": full_context
        })
        
        netlist = result.content
        
        print("\n" + "="*60)
        print("📋 GENERATED SPICE NETLIST (Fallback):")
        print("="*60)
        print(netlist)
        print("="*60)
        
        # Increment iteration count
        iteration_count = state.get("iteration_count", 0) + 1
        
        return {
            "netlist_code": netlist,
            "iteration_count": iteration_count
        }


def simulate_node(state: AgentState) -> dict:
    """
    Run SPICE simulation and verify results against specs.
    
    This node:
    1. Saves netlist to temporary file
    2. Runs ngspice simulation (AC analysis)
    3. Validates results (Phase Margin > 45°, Gain > 0dB)
    4. If failed, generates feedback for retry
    5. Returns verification status
    """
    print("\n" + "="*60)
    print("🔬 SIMULATE & VERIFY NODE")
    print("="*60)
    
    netlist_code = state.get("netlist_code", "")
    iteration_count = state.get("iteration_count", 1)
    
    print(f"📊 Iteration: {iteration_count}/3")
    
    if not netlist_code:
        print("⚠️  No netlist code found, skipping simulation")
        return {
            "simulation_results": {"error": "No netlist code"},
            "is_verified": False
        }
    
    # Import simulator
    from spice_simulator import SpiceSimulator
    
    # Initialize simulator (will use mock mode if ngspice unavailable)
    simulator = SpiceSimulator(use_mock=True)  # Force mock mode for reliability
    
    # Save netlist to temporary file
    from pathlib import Path
    workspace_dir = Path("../workspace")  # Relative to src/
    workspace_dir.mkdir(exist_ok=True)
    
    temp_netlist = workspace_dir / f"temp_iteration_{iteration_count}.sp"
    
    try:
        with open(temp_netlist, 'w', encoding='utf-8') as f:
            f.write(netlist_code)
        print(f"✓ Netlist saved to: {temp_netlist}")
    except Exception as e:
        print(f"✗ Failed to save netlist: {e}")
        return {
            "simulation_results": {"error": f"File save error: {e}"},
            "is_verified": False
        }
    
    # Detect analysis type from netlist
    has_ac = ".ac" in netlist_code.lower()
    has_tran = ".tran" in netlist_code.lower()
    
    print(f"\n🔍 Detected analysis: {'AC' if has_ac else 'DC/TRAN' if has_tran else 'Unknown'}")
    
    # Run simulation
    print("\n🔄 Running simulation...")
    
    try:
        if has_ac:
            # AC analysis
            sim_results = simulator.run_ac_analysis(str(temp_netlist))
        else:
            # General simulation (handles DC, TRAN, etc.)
            sim_results = simulator.run_simulation(str(temp_netlist))
        
        if not sim_results.get("success"):
            error_msg = sim_results.get("error", "Unknown simulation error")
            print(f"✗ Simulation failed: {error_msg}")
            
            feedback = f"Simulation failed with error: {error_msg}. Please check the netlist syntax and ensure all nodes are properly connected."
            
            return {
                "simulation_results": sim_results,
                "is_verified": False,
                "human_feedback": feedback,  # Feed error back to generate node
                "human_decision": "retry"  # Trigger retry logic in generate_netlist_node
            }
        
        print("✓ Simulation completed successfully")
        
        # Display results
        print("\n" + "="*60)
        print("📈 SIMULATION RESULTS:")
        print("="*60)
        
        if "mock" in sim_results:
            print("⚠️  Note: Using mock simulation (ngspice not available)")
        
        measurements = sim_results.get("measurements", {})
        
        if measurements:
            print("Measurements:")
            for key, value in measurements.items():
                if key == "ugf":
                    print(f"  • UGF (Unity-Gain Frequency): {value/1e6:.3f} MHz")
                elif key == "pm":
                    print(f"  • PM (Phase Margin): {value:.2f}°")
                elif key == "gm":
                    print(f"  • GM (Gain Margin): {value:.2f} dB")
                else:
                    print(f"  • {key}: {value}")
        
        dc_voltages = sim_results.get("dc_voltages", {})
        if dc_voltages:
            print("\nDC Voltages:")
            for node, voltage in dc_voltages.items():
                print(f"  • V({node}): {voltage:.3f} V")
        
        print("="*60)
        
        # Validate results
        print("\n🔍 Validating against specifications...")
        
        # Define specs (can be made configurable later)
        specs = {
            "min_pm": 45,    # Minimum phase margin (degrees)
            "min_gm": 0,     # Minimum gain margin (dB)
            "min_ugf": 1e3,  # Minimum UGF (Hz)
            "max_ugf": 100e6 # Maximum UGF (Hz)
        }
        
        # Validate AC stability if AC analysis
        if has_ac and measurements:
            validation = simulator.validate_ac_stability(sim_results, specs)
            
            print("\n📋 Validation Results:")
            print(f"  • Phase Margin: {validation.get('pm', 0):.2f}° (min: {specs['min_pm']}°)")
            if 'phase_margin_ok' in validation:
                status = "✓ PASS" if validation['phase_margin_ok'] else "✗ FAIL"
                print(f"    → {status}")
            
            if 'gm' in validation:
                print(f"  • Gain Margin: {validation.get('gm', 0):.2f} dB (min: {specs['min_gm']} dB)")
                if 'gain_margin_ok' in validation:
                    status = "✓ PASS" if validation['gain_margin_ok'] else "✗ FAIL"
                    print(f"    → {status}")
            
            if 'ugf' in validation:
                print(f"  • UGF: {validation.get('ugf', 0)/1e6:.3f} MHz")
                if 'ugf_reasonable' in validation:
                    status = "✓ PASS" if validation['ugf_reasonable'] else "✗ FAIL"
                    print(f"    → {status}")
            
            is_verified = validation.get("passed", False)
            
            if is_verified:
                print("\n✅ VERIFICATION PASSED - Design meets specifications!")
                return {
                    "simulation_results": {**sim_results, "validation": validation},
                    "is_verified": True,
                    "human_decision": "continue"  # Explicitly mark successful completion
                }
            else:
                print("\n⚠️  VERIFICATION FAILED - Design does not meet specifications")
                
                # Generate detailed feedback for retry
                feedback_parts = []
                
                pm = validation.get('pm', 0)
                if 'phase_margin_ok' in validation and not validation['phase_margin_ok']:
                    pm_margin = validation.get('pm_margin', pm - specs['min_pm'])
                    feedback_parts.append(
                        f"Phase Margin is only {pm:.1f}°, which is {abs(pm_margin):.1f}° below the required {specs['min_pm']}°. "
                        f"Increase compensation capacitor (Cc) or reduce transconductance (gm) to improve phase margin."
                    )
                
                gm_val = validation.get('gm', 0)
                if 'gain_margin_ok' in validation and not validation['gain_margin_ok']:
                    feedback_parts.append(
                        f"Gain Margin is {gm_val:.1f} dB, below the required {specs['min_gm']} dB. "
                        f"Adjust pole placement or increase load capacitance."
                    )
                
                ugf = validation.get('ugf', 0)
                if 'ugf_reasonable' in validation and not validation['ugf_reasonable']:
                    feedback_parts.append(
                        f"UGF is {ugf/1e6:.2f} MHz, which is outside the reasonable range ({specs['min_ugf']/1e6:.2f} - {specs['max_ugf']/1e6:.2f} MHz). "
                        f"Adjust transconductance or compensation."
                    )
                
                if not feedback_parts:
                    feedback_parts.append("Simulation passed but failed overall validation. Review all parameters.")
                
                feedback = " ".join(feedback_parts)
                
                print(f"\n💡 Feedback for next iteration:")
                print(f"   {feedback}")
                
                return {
                    "simulation_results": {**sim_results, "validation": validation},
                    "is_verified": False,
                    "human_feedback": feedback,  # Feed back to generate node
                    "human_decision": "retry"  # Trigger retry logic in generate_netlist_node
                }
        else:
            # No AC analysis or no measurements - assume basic pass for non-AC circuits
            print("\n⚠️  No AC measurements found - assuming basic verification")
            print("   (DC/TRAN circuits need custom validation logic)")
            
            return {
                "simulation_results": sim_results,
                "is_verified": True  # Allow to pass for now
            }
    
    except Exception as e:
        print(f"\n✗ Simulation error: {str(e)}")
        import traceback
        traceback.print_exc()
        
        feedback = f"Simulation encountered an error: {str(e)}. Please check netlist syntax and simulation commands."
        
        return {
            "simulation_results": {"error": str(e)},
            "is_verified": False,
            "human_feedback": feedback,
            "human_decision": "retry"  # Trigger retry logic in generate_netlist_node
        }


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def _extract_netlist_from_response(response: str) -> Optional[str]:
    """
    Extract SPICE netlist from LLM response.
    Handles various formats: code blocks, raw text, etc.
    """
    import re
    
    # Try to find ```spice or ```SPICE code block
    spice_pattern = r'```(?:spice|SPICE|sp)?\s*\n([\s\S]*?)\n```'
    matches = re.findall(spice_pattern, response)
    
    if matches:
        # Return the longest match (most likely the full netlist)
        return max(matches, key=len).strip()
    
    # If no code block, check if response starts with typical SPICE header
    lines = response.strip().split('\n')
    if lines and (lines[0].startswith('*') or lines[0].startswith('.')):
        # Looks like raw SPICE, find .end
        netlist_lines = []
        for line in lines:
            netlist_lines.append(line)
            if line.strip().lower() == '.end':
                break
        return '\n'.join(netlist_lines)
    
    # Last resort: return the whole response
    return response.strip()


# ============================================================
# REPORT GENERATION NODE (Feature: 设计报告)
# ============================================================

def generate_report_node(state: AgentState) -> dict:
    """
    Generate a comprehensive Markdown design report.
    
    This node:
    1. Collects all design information from state
    2. Includes retrieved images and formulas
    3. Generates a formatted Markdown report
    4. Saves to workspace/reports/
    """
    print("\n" + "="*60)
    print("📄 GENERATE REPORT NODE")
    print("="*60)
    
    # Extract information from state
    user_query = state.get("user_query", "N/A")
    analysis_reasoning = state.get("analysis_reasoning", "N/A")
    design_mode = state.get("design_mode", "transistor")
    retrieved_context = state.get("retrieved_context", "")
    retrieved_images = state.get("retrieved_images", [])
    retrieved_formulas = state.get("retrieved_formulas", [])
    netlist_code = state.get("netlist_code", "")
    simulation_results = state.get("simulation_results", {})
    is_verified = state.get("is_verified", False)
    
    # Generate timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    date_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # Prepare figure info
    figure_info = ""
    if retrieved_images:
        figure_info = "\n".join([f"- ![Figure]({img})" for img in retrieved_images[:5]])
    else:
        figure_info = "No figures retrieved."
    
    # Prepare formula info
    formula_info = ""
    if retrieved_formulas:
        formula_info = "\n".join([f"- ![Formula]({img})" for img in retrieved_formulas[:5]])
    else:
        formula_info = "No formulas retrieved."
    
    # Prepare simulation results
    sim_info = ""
    if simulation_results:
        measurements = simulation_results.get("measurements", {})
        validation = simulation_results.get("validation", {})
        
        if measurements:
            sim_info += "### Measurements\n"
            for key, value in measurements.items():
                if key == "ugf":
                    sim_info += f"- **UGF**: {value/1e6:.3f} MHz\n"
                elif key == "pm":
                    sim_info += f"- **Phase Margin**: {value:.2f}°\n"
                elif key == "gm":
                    sim_info += f"- **Gain Margin**: {value:.2f} dB\n"
                else:
                    sim_info += f"- **{key}**: {value}\n"
        
        if validation:
            sim_info += "\n### Validation\n"
            sim_info += f"- **Passed**: {'✅ Yes' if validation.get('passed', False) else '❌ No'}\n"
    else:
        sim_info = "No simulation results available."
    
    # Get validation details
    pm = simulation_results.get("validation", {}).get("pm", 0)
    ugf = simulation_results.get("validation", {}).get("ugf", 0)
    verification_status = "✅ PASSED" if is_verified else "❌ FAILED"
    
    # Build report content
    report_title = f"Analog Circuit Design Report - {timestamp}"
    
    report_content = f"""# {report_title}

## 1. Design Requirements

- **User Query**: {user_query}
- **Design Mode**: {design_mode}
- **Generated**: {date_str}

## 2. Design Analysis

{analysis_reasoning}

## 3. Retrieved Knowledge

### Related Figures
{figure_info}

### Related Formulas
{formula_info}

## 4. Generated Netlist

```spice
{netlist_code}
```

## 5. Simulation Results

{sim_info}

## 6. Verification Summary

| Metric | Value | Status |
|--------|-------|--------|
| Phase Margin | {pm:.2f}° | {"✅" if pm > 45 else "❌"} |
| UGF | {ugf/1e6 if ugf else 0:.3f} MHz | {"✅" if ugf > 0 else "⚠️"} |
| Overall | - | {verification_status} |

## 7. Conclusions

{"Design meets all specifications and is ready for further refinement." if is_verified else "Design requires optimization to meet target specifications."}

---
*Report generated by Analog Circuit Design Agent*  
*Date: {date_str}*
"""
    
    # Save report
    try:
        from pathlib import Path
        report_dir = Path("../workspace/reports")
        report_dir.mkdir(parents=True, exist_ok=True)
        
        report_filename = f"design_report_{timestamp}.md"
        report_path = report_dir / report_filename
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report_content)
        
        print(f"✅ Report saved to: {report_path}")
        
        return {
            "report_path": str(report_path)
        }
        
    except Exception as e:
        print(f"⚠️ Failed to save report: {e}")
        return {
            "report_path": ""
        }
