"""
Test script for Structured Generation (Text-to-JSON-to-SPICE)

This script tests the new structured generation workflow:
1. LLM generates CircuitTopology JSON
2. Python converts JSON to SPICE netlist
"""

import os
import sys
import json
from dotenv import load_dotenv

# Add the current directory to path
sys.path.insert(0, os.path.dirname(__file__))

# Load environment variables
load_dotenv()

# Import after path is set
from nodes import (
    CircuitTopology, 
    Device, 
    convert_topology_to_spice,
    llm
)
from prompts import TOPOLOGY_GENERATION_SYSTEM_PROMPT


def test_pydantic_models():
    """Test 1: Verify Pydantic models work correctly"""
    print("\n" + "="*80)
    print("TEST 1: Pydantic Model Validation")
    print("="*80)
    
    try:
        # Create a simple LDO topology
        topology = CircuitTopology(
            title="Test LDO Small-Signal Model",
            description="Simple test topology with error amplifier and pass device",
            devices=[
                Device(
                    name="gm_ea",
                    type="vccs",
                    value="100u",
                    connections={
                        "control_pos": "vin",
                        "control_neg": "gnd",
                        "out_pos": "vg",
                        "out_neg": "gnd"
                    },
                    comment="Error amplifier transconductance"
                ),
                Device(
                    name="ro_ea",
                    type="resistor",
                    value="1Meg",
                    connections={"pos": "vg", "neg": "gnd"},
                    comment="Error amplifier output resistance"
                ),
                Device(
                    name="gm_pass",
                    type="vccs",
                    value="10m",
                    connections={
                        "control_pos": "vg",
                        "control_neg": "gnd",
                        "out_pos": "vout",
                        "out_neg": "gnd"
                    },
                    comment="Pass device transconductance"
                ),
                Device(
                    name="CL",
                    type="capacitor",
                    value="1u",
                    connections={"pos": "vout", "neg": "gnd"},
                    comment="Load capacitance"
                )
            ],
            parameters={
                "gm_ea": "100u",
                "ro_ea": "1Meg",
                "gm_pass": "10m",
                "CL": "1u"
            },
            analysis_commands=[".ac dec 100 1 100Meg"]
        )
        
        print("✓ CircuitTopology model created successfully")
        print(f"  • Title: {topology.title}")
        print(f"  • Devices: {len(topology.devices)}")
        print(f"  • Parameters: {len(topology.parameters)}")
        
        # Test JSON serialization
        topology_json = topology.model_dump()
        print("\n✓ JSON serialization successful")
        print(json.dumps(topology_json, indent=2)[:500] + "...")
        
        return True
        
    except Exception as e:
        print(f"✗ Pydantic model test failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def test_topology_to_spice_converter():
    """Test 2: Verify topology-to-SPICE conversion"""
    print("\n" + "="*80)
    print("TEST 2: Topology-to-SPICE Converter")
    print("="*80)
    
    try:
        # Create a Miller-compensated LDO topology
        topology = CircuitTopology(
            title="Miller-Compensated LDO Small-Signal Model",
            description="Three-stage LDO with Miller compensation",
            devices=[
                Device(
                    name="IN",
                    type="voltage_source",
                    value="DC 0.6 AC 1",
                    connections={"pos": "vin", "neg": "0"},
                    comment="Input reference voltage"
                ),
                Device(
                    name="gm_ea",
                    type="vccs",
                    value="100u",
                    connections={
                        "control_pos": "vin",
                        "control_neg": "fb",
                        "out_pos": "n_ea_out",
                        "out_neg": "0"
                    },
                    comment="Error amplifier transconductance"
                ),
                Device(
                    name="ro_ea",
                    type="resistor",
                    value="1Meg",
                    connections={"pos": "n_ea_out", "neg": "0"},
                    comment="Error amplifier output resistance"
                ),
                Device(
                    name="gm_buffer",
                    type="vccs",
                    value="500u",
                    connections={
                        "control_pos": "n_ea_out",
                        "control_neg": "0",
                        "out_pos": "n_buffer_out",
                        "out_neg": "0"
                    },
                    comment="Buffer stage transconductance"
                ),
                Device(
                    name="ro_buffer",
                    type="resistor",
                    value="500k",
                    connections={"pos": "n_buffer_out", "neg": "0"},
                    comment="Buffer output resistance"
                ),
                Device(
                    name="Cp",
                    type="capacitor",
                    value="5p",
                    connections={"pos": "n_buffer_out", "neg": "0"},
                    comment="Pass device gate capacitance"
                ),
                Device(
                    name="gm_pass",
                    type="vccs",
                    value="10m",
                    connections={
                        "control_pos": "n_buffer_out",
                        "control_neg": "0",
                        "out_pos": "vout",
                        "out_neg": "0"
                    },
                    comment="Pass device transconductance"
                ),
                Device(
                    name="ro_pass",
                    type="resistor",
                    value="100k",
                    connections={"pos": "vout", "neg": "0"},
                    comment="Pass device output resistance"
                ),
                Device(
                    name="CL",
                    type="capacitor",
                    value="1u",
                    connections={"pos": "vout", "neg": "0"},
                    comment="Load capacitance"
                ),
                Device(
                    name="Cc",
                    type="capacitor",
                    value="5p",
                    connections={"pos": "n_ea_out", "neg": "vout"},
                    comment="Miller compensation capacitor"
                ),
                Device(
                    name="1",
                    type="resistor",
                    value="50k",
                    connections={"pos": "vout", "neg": "fb"},
                    comment="Feedback resistor (upper)"
                ),
                Device(
                    name="2",
                    type="resistor",
                    value="50k",
                    connections={"pos": "fb", "neg": "0"},
                    comment="Feedback resistor (lower)"
                )
            ],
            parameters={
                "gm_ea": "100u",
                "ro_ea": "1Meg",
                "gm_buffer": "500u",
                "ro_buffer": "500k",
                "gm_pass": "10m",
                "ro_pass": "100k",
                "Cp": "5p",
                "Cc": "5p",
                "CL": "1u"
            },
            analysis_commands=[".ac dec 100 1 100Meg"]
        )
        
        print("✓ Created Miller-compensated LDO topology")
        
        # Convert to SPICE
        spice_netlist = convert_topology_to_spice(topology)
        
        print("\n✓ SPICE conversion successful")
        print("\n" + "="*80)
        print("GENERATED SPICE NETLIST:")
        print("="*80)
        print(spice_netlist)
        print("="*80)
        
        # Verify key elements
        assert "Ggm_ea" in spice_netlist, "Missing VCCS"
        assert "Rro_ea" in spice_netlist, "Missing resistor"
        assert "CCc" in spice_netlist, "Missing capacitor"
        assert ".param" in spice_netlist, "Missing parameters"
        assert ".ac dec" in spice_netlist, "Missing AC analysis"
        
        print("\n✓ All assertions passed")
        
        # Save to file for inspection
        output_path = "test_structured_output.sp"
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(spice_netlist)
        print(f"\n✓ Netlist saved to: {output_path}")
        
        return True
        
    except Exception as e:
        print(f"✗ Converter test failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def test_llm_structured_output():
    """Test 3: Verify LLM structured output generation"""
    print("\n" + "="*80)
    print("TEST 3: LLM Structured Output Generation")
    print("="*80)
    
    if not os.getenv("DASHSCOPE_API_KEY"):
        print("⚠️  DASHSCOPE_API_KEY not found, skipping LLM test")
        return True
    
    try:
        # Create structured LLM
        structured_llm = llm.with_structured_output(CircuitTopology)
        chain = TOPOLOGY_GENERATION_SYSTEM_PROMPT | structured_llm
        
        # Test query
        test_query = "Design a simple LDO with error amplifier and pass device"
        test_context = "A basic LDO consists of an error amplifier (gm~100µS) and a pass transistor (gm~10mS)."
        
        print(f"Query: {test_query}")
        print(f"Context: {test_context}")
        print("\n🔄 Invoking LLM with structured output...")
        
        topology = chain.invoke({
            "query": test_query,
            "context": test_context
        })
        
        print("\n✓ LLM returned structured topology")
        print(f"  • Title: {topology.title}")
        print(f"  • Description: {topology.description[:100]}...")
        print(f"  • Devices: {len(topology.devices)}")
        print(f"  • Parameters: {len(topology.parameters)}")
        
        # Print full JSON
        print("\n" + "="*80)
        print("LLM-GENERATED TOPOLOGY JSON:")
        print("="*80)
        print(json.dumps(topology.model_dump(), indent=2, ensure_ascii=False))
        print("="*80)
        
        # Convert to SPICE
        print("\n🔄 Converting to SPICE...")
        spice_netlist = convert_topology_to_spice(topology)
        
        print("\n✓ SPICE conversion successful")
        print("\n" + "="*80)
        print("LLM-GENERATED SPICE NETLIST:")
        print("="*80)
        print(spice_netlist)
        print("="*80)
        
        # Save both JSON and SPICE
        json_path = "test_llm_topology.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(topology.model_dump(), f, indent=2, ensure_ascii=False)
        print(f"\n✓ JSON saved to: {json_path}")
        
        spice_path = "test_llm_netlist.sp"
        with open(spice_path, 'w', encoding='utf-8') as f:
            f.write(spice_netlist)
        print(f"✓ SPICE saved to: {spice_path}")
        
        return True
        
    except Exception as e:
        print(f"✗ LLM structured output test failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests"""
    print("\n" + "="*80)
    print("STRUCTURED GENERATION TEST SUITE")
    print("Testing Text-to-JSON-to-SPICE Workflow")
    print("="*80)
    
    results = {}
    
    # Test 1: Pydantic models
    results['pydantic'] = test_pydantic_models()
    
    # Test 2: Converter
    results['converter'] = test_topology_to_spice_converter()
    
    # Test 3: LLM structured output
    results['llm'] = test_llm_structured_output()
    
    # Summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    
    for test_name, passed in results.items():
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"{test_name.upper()}: {status}")
    
    all_passed = all(results.values())
    
    if all_passed:
        print("\n🎉 ALL TESTS PASSED!")
        return 0
    else:
        print("\n⚠️  SOME TESTS FAILED")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
