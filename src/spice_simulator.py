"""
SPICE Simulator: Automatically run ngspice simulations and parse results
Adapted for analog-circuit-agent with workspace directory structure
"""
import subprocess
import os
import re
from typing import Dict, List, Optional
from pathlib import Path

class SpiceSimulator:
    """SPICE simulator wrapper for ngspice"""
    
    def __init__(self, ngspice_path: str = "ngspice", use_mock: bool = False):
        """
        Initialize simulator
        
        Args:
            ngspice_path: Path to ngspice executable (default: search in PATH)
            use_mock: Use mock simulation (for testing or when ngspice unavailable)
        """
        self.ngspice_path = ngspice_path
        self.use_mock = use_mock
        self.output_dir = Path("../workspace/simulation_results")  # Relative to src/
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Check ngspice availability
        if not use_mock:
            self.ngspice_available = self._check_ngspice_available()
            if not self.ngspice_available:
                print("[Simulator] ⚠️  Switching to mock mode (ngspice not available)")
                self.use_mock = True
    
    def _check_ngspice_available(self) -> bool:
        """Check if ngspice is installed"""
        try:
            print(f"[Simulator] Checking ngspice: {self.ngspice_path}")
            result = subprocess.run(
                [self.ngspice_path, "--version"],
                capture_output=True,
                text=True,
                timeout=10
            )
            if result.returncode == 0:
                print(f"[Simulator] ✓ ngspice found")
                return True
            else:
                print(f"[Simulator] ⚠️  ngspice returned error: {result.returncode}")
                return False
        except subprocess.TimeoutExpired:
            print(f"[Simulator] ⚠️  ngspice check timeout")
            return False
        except FileNotFoundError:
            print(f"[Simulator] ⚠️  ngspice not found in PATH")
            return False
        except Exception as e:
            print(f"[Simulator] ⚠️  ngspice check failed: {type(e).__name__}: {e}")
            return False
    
    def run_simulation(self, netlist_path: str) -> Dict:
        """
        Run SPICE simulation
        
        Args:
            netlist_path: Path to netlist file
            
        Returns:
            Simulation results dictionary
        """
        if self.use_mock:
            return self._mock_simulate(netlist_path)
        
        print(f"[Simulator] Running simulation: {os.path.basename(netlist_path)}")
        
        # Prepare output file
        output_log = self.output_dir / f"{Path(netlist_path).stem}_output.log"
        
        try:
            # Run ngspice in batch mode
            cmd = [
                self.ngspice_path,
                "-b",  # Batch mode
                netlist_path,
                "-o", str(output_log)
            ]
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=30
            )
            
            if result.returncode != 0:
                print(f"[Simulator] ✗ Simulation failed")
                print(f"  Error: {result.stderr[:200]}")
                return {
                    "success": False,
                    "error": result.stderr
                }
            
            # Parse output
            with open(output_log, 'r', encoding='utf-8') as f:
                output = f.read()
            
            results = self._parse_output(output)
            results["success"] = True
            results["log_file"] = str(output_log)
            
            print(f"[Simulator] ✓ Simulation complete")
            return results
            
        except subprocess.TimeoutExpired:
            print(f"[Simulator] ✗ Simulation timeout")
            return {"success": False, "error": "Simulation timeout (30s)"}
        except Exception as e:
            print(f"[Simulator] ✗ Simulation error: {e}")
            return {"success": False, "error": str(e)}
    
    def run_ac_analysis(self, netlist_path: str) -> Dict:
        """
        Run AC analysis
        
        Returns:
            {
                "success": bool,
                "ugf": float,  # Unity-gain frequency (Hz)
                "pm": float,   # Phase margin (degrees)
                "gm": float,   # Gain margin (dB)
                "measurements": dict
            }
        """
        results = self.run_simulation(netlist_path)
        
        if not results.get("success"):
            return results
        
        # Extract AC analysis results
        ac_results = {
            "success": True,
            "measurements": results.get("measurements", {})
        }
        
        # Extract key metrics
        meas = ac_results["measurements"]
        ac_results["ugf"] = meas.get("ugf", 0.0)
        ac_results["pm"] = meas.get("pm", 0.0)
        ac_results["gm"] = meas.get("gm", 0.0)
        
        return ac_results
    
    def _parse_output(self, output: str) -> Dict:
        """
        Parse ngspice output
        
        Extracts:
        - DC operating point
        - Measurement results (.meas commands)
        - AC response data
        """
        results = {
            "dc_voltages": {},
            "dc_currents": {},
            "measurements": {}
        }
        
        # Parse .meas measurement results
        # Format: ugf = 1.234e+06
        meas_pattern = r'(\w+)\s*=\s*([-+]?[\d.]+[eE]?[-+]?\d*)'
        for match in re.finditer(meas_pattern, output):
            name = match.group(1)
            value = float(match.group(2))
            results["measurements"][name] = value
        
        # Parse DC operating point
        dc_section = re.search(
            r'(Operating Point|Node voltages).*?(?=\n\s*\n|\Z)',
            output,
            re.DOTALL | re.IGNORECASE
        )
        
        if dc_section:
            dc_text = dc_section.group(0)
            voltage_pattern = r'v\((\w+)\)\s*=\s*([-+]?[\d.]+[eE]?[-+]?\d*)'
            for match in re.finditer(voltage_pattern, dc_text):
                node = match.group(1)
                voltage = float(match.group(2))
                results["dc_voltages"][node] = voltage
        
        return results
    
    def _mock_simulate(self, netlist_path: str) -> Dict:
        """
        Mock simulation (for testing without ngspice)
        Returns typical LDO simulation results
        """
        print(f"[Simulator] 🧪 Mock simulation mode: {os.path.basename(netlist_path)}")
        
        # Detect circuit type from filename or content
        netlist_content = ""
        try:
            with open(netlist_path, 'r', encoding='utf-8') as f:
                netlist_content = f.read().lower()
        except:
            pass
        
        is_small_signal = "smallsignal" in netlist_path.lower() or "small_signal" in netlist_path.lower()
        
        # Randomly vary results to simulate iteration improvements
        import random
        import hashlib
        
        # Use file content hash for deterministic randomness
        seed = int(hashlib.md5(netlist_content.encode()).hexdigest()[:8], 16)
        random.seed(seed)
        
        if is_small_signal or ".ac" in netlist_content:
            # Small-signal model: Return AC results
            # Simulate gradual improvement over iterations
            base_pm = random.uniform(35, 75)  # Varies between designs
            
            return {
                "success": True,
                "measurements": {
                    "ugf": random.uniform(0.5e6, 5e6),  # 0.5-5 MHz
                    "pm": base_pm,  # Phase margin
                    "gm": random.uniform(8, 20)  # Gain margin 8-20 dB
                },
                "mock": True
            }
        else:
            # Transistor-level: Return DC results
            return {
                "success": True,
                "dc_voltages": {
                    "vout": random.uniform(1.15, 1.25),
                    "vin": 3.3,
                    "vfb": random.uniform(0.58, 0.62),
                    "gnd": 0.0
                },
                "dc_currents": {},
                "measurements": {},
                "mock": True
            }
    
    def validate_ac_stability(self, ac_results: Dict, spec: Dict) -> Dict:
        """
        Validate AC stability
        
        Args:
            ac_results: AC simulation results
            spec: Stability specs {"min_pm": 45, "min_gm": 6, ...}
        """
        checks = {}
        
        pm = ac_results.get("pm")
        gm = ac_results.get("gm")
        ugf = ac_results.get("ugf")
        
        # Phase margin
        if pm is not None:
            min_pm = spec.get("min_pm", 45)
            checks["phase_margin_ok"] = pm > min_pm
            checks["pm"] = pm
            checks["pm_margin"] = pm - min_pm  # How much headroom
        
        # Gain margin
        if gm is not None:
            min_gm = spec.get("min_gm", 6)
            checks["gain_margin_ok"] = gm > min_gm
            checks["gm"] = gm
        
        # UGF range
        if ugf is not None:
            min_ugf = spec.get("min_ugf", 1e3)
            max_ugf = spec.get("max_ugf", 100e6)
            checks["ugf_reasonable"] = min_ugf < ugf < max_ugf
            checks["ugf"] = ugf
        
        checks["passed"] = all(v for k, v in checks.items() if k.endswith("_ok") or k.endswith("_reasonable"))
        
        return checks
