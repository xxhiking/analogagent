import json
import os
from typing import List, Optional
from models import Topology, Cell

DB_DIR = "db"
TOPOLOGIES_DIR = os.path.join(DB_DIR, "topologies")
CELLS_DIR = os.path.join(DB_DIR, "cells")

def load_topologies() -> List[Topology]:
    topologies = []
    if not os.path.exists(TOPOLOGIES_DIR):
        return []
    for filename in os.listdir(TOPOLOGIES_DIR):
        if filename.endswith(".json"):
            filepath = os.path.join(TOPOLOGIES_DIR, filename)
            try:
                with open(filepath, "r") as f:
                    data = json.load(f)
                    topologies.append(Topology(**data))
            except Exception as e:
                print(f"Error loading topology {filename}: {e}")
    return topologies

def load_cells() -> List[Cell]:
    cells = []
    if not os.path.exists(CELLS_DIR):
        return []
    for filename in os.listdir(CELLS_DIR):
        if filename.endswith(".json"):
            filepath = os.path.join(CELLS_DIR, filename)
            try:
                with open(filepath, "r") as f:
                    data = json.load(f)
                    cells.append(Cell(**data))
            except Exception as e:
                print(f"Error loading cell {filename}: {e}")
    return cells

def get_topology_by_name(name: str) -> Optional[Topology]:
    topologies = load_topologies()
    for t in topologies:
        if t.name == name:
            return t
    return None

def get_cells_by_type(cell_type: str) -> List[Cell]:
    cells = load_cells()
    return [c for c in cells if c.type == cell_type]
