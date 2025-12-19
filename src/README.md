# Analog Circuit Design Agent 🔌⚡

A production-grade AI system for generating SPICE netlists using **LangGraph**, **LangChain 0.3+**, and **Active RAG with Query Expansion**.

## 🌟 Key Features

### 1. **Active RAG with Query Expansion**
- The agent doesn't just use your raw query for retrieval
- It analyzes your request and generates 1-3 **optimized technical search queries**
- Each query targets specific design knowledge (e.g., "MOSFET W/L ratio calculation", "op-amp compensation techniques")
- Results are deduplicated and combined for maximum relevance

### 2. **Multi-Format Knowledge Base**
- Ingests: PDF, JSON, Markdown, TXT
- Powered by ChromaDB (persistent vector store)
- DashScope text-embedding-v3 for high-quality embeddings

### 3. **Interactive Wizard CLI**
- No command-line arguments required
- Conversational setup: Mode → Query → Data Ingestion
- User-friendly prompts at every step

### 4. **Session Loop with Memory**
- **Refine/Retry**: Keep context, iterate on design
- **New Task**: Clear memory, start fresh
- **Exit**: Save and quit

### 5. **Step-by-Step HITL (Human-in-the-Loop)**
- Interactive mode pauses after **every node**
- Review outputs, provide feedback, retry steps
- Full control over the generation process

## 🏗️ Architecture

```
┌─────────────────┐
│  START (Wizard) │
└────────┬────────┘
         ▼
┌─────────────────┐
│ ANALYZE QUERY   │◄─────┐
│  • Reasoning    │      │ Retry Loop
│  • RAG needed?  │      │ (with feedback)
│  • Generate     │      │
│    search       │      │
│    queries      │      │
└────────┬────────┘      │
         ▼               │
    [Needs RAG?]         │
         │               │
    Yes  │  No           │
         ▼               │
┌─────────────────┐      │
│ RETRIEVE        │──────┤
│  • Multi-query  │      │
│  • Deduplicate  │      │
│  • Combine      │      │
└────────┬────────┘      │
         ▼               │
┌─────────────────┐      │
│ GENERATE        │──────┘
│  • SPICE netlist│
│  • With context │
└────────┬────────┘
         ▼
    [Post-Task Menu]
         │
    ┌────┼────┐
    │    │    │
 Refine New Exit
```

### Graph Flow Details

1. **analyze_query_node**: 
   - Uses structured output (Pydantic)
   - Generates `AnalysisResult` with reasoning, needs_rag flag, and search_queries
   - Handles retry feedback

2. **retrieve_node**:
   - Iterates through search_queries
   - Performs retrieval for each query
   - Deduplicates by content hash
   - Combines results

3. **generate_netlist_node**:
   - Takes user query + RAG context
   - Generates production-ready SPICE netlist
   - Handles retry feedback

## 📦 Installation

### Prerequisites
- Python 3.9+
- DashScope API Key ([Get one here](https://dashscope.aliyun.com/))

### Setup

1. **Clone or navigate to the project**:
   ```bash
   cd d:\code\analog-circuit-agent
   ```

2. **Create virtual environment**:
   ```bash
   conda create -n circuit-agent python=3.10
   conda activate circuit-agent
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment**:
   ```bash
   cp .env.example .env
   # Edit .env and add your DashScope API key
   ```

5. **Prepare documents (optional)**:
   ```bash
   mkdir documents
   # Add your design guides (PDF, JSON, MD, TXT) to documents/
   ```

## 🚀 Usage

### Basic Launch

```bash
python -m main
```

### Wizard Flow

1. **Mode Selection**:
   ```
   [1] Auto Mode (runs without pausing)
   [2] Interactive Mode (pause after each step)
   ```

2. **Query Input**:
   ```
   📝 Enter Your Circuit Design Request:
   > Design a two-stage CMOS op-amp with 60dB gain
   ```

3. **Data Ingestion** (optional):
   ```
   📚 Do you want to ingest design documents?
   [y] Yes, ingest from a folder
   [n] No, use existing knowledge base
   ```

4. **Execution**:
   - **Auto Mode**: Runs all nodes automatically
   - **Interactive Mode**: Pauses after each node
     ```
     ⏸️  PAUSED (Interactive Mode)
     📊 Current State:
       • Reasoning: The user wants...
       • Search Queries: ["CMOS op-amp two-stage design", ...]
     
     🤔 What would you like to do?
     [c] Continue to next step
     [r] Retry this step with feedback
     ```

5. **Post-Task Menu**:
   ```
   📋 What's next?
   [1] Refine/Retry - Improve current result (keeps context)
   [2] New Task - Start fresh (clears context)
   [3] Exit
   ```

### Example Session

```
⚡ ANALOG CIRCUIT DESIGN AGENT ⚡

🧙 Setup Wizard

📋 Select Execution Mode:
  [1] Auto Mode
  [2] Interactive Mode
Your choice: 2

📝 Enter Your Circuit Design Request:
> Design a common-source amplifier with 10dB gain

📚 Do you want to ingest design documents?
Your choice: y
Enter folder path: ./documents

[Ingestion process...]

🚀 Starting agent...

========================================
🔍 ANALYZE QUERY NODE
========================================
📝 Original query: Design a common-source amplifier with 10dB gain

💭 Reasoning: User needs a common-source amplifier with specific gain...
🎯 Needs RAG: True
🔎 Generated Search Queries:
   1. common-source amplifier gain formula
   2. MOSFET transconductance calculation
   3. load resistor selection amplifier

⏸️  PAUSED (Interactive Mode)
🤔 What would you like to do?
[c] Continue to next step
[r] Retry this step with feedback
Your choice: c

========================================
📚 RETRIEVE NODE
========================================
🔍 Performing retrieval for 3 queries...

Query 1: common-source amplifier gain formula
  ✓ Retrieved 3 documents
Query 2: MOSFET transconductance calculation
  ✓ Retrieved 3 documents
...

📊 Total unique documents: 7
✅ Retrieved context length: 4523 characters

[Continue to generation...]

========================================
⚡ GENERATE NETLIST NODE
========================================

========================================
📋 GENERATED SPICE NETLIST:
========================================
* Common-Source Amplifier with 10dB Gain
* Date: 2025-12-10

VDD vdd 0 DC 5V
VIN vin 0 DC 0.5 AC 1

M1 vout vin 0 0 NMOS W=10u L=1u
RD vdd vout 10k

.model NMOS NMOS (KP=100u VTO=0.7)
.op
.ac dec 10 1 1Meg
.print ac v(vout)
.end
========================================

✅ Task Completed!

📋 What's next?
[1] Refine/Retry
[2] New Task
[3] Exit
Your choice: 1

🔄 Refining current design...
💬 Enter your refinement instructions: Increase gain to 20dB

[Agent runs again with new query and existing context...]
```

## 📁 Project Structure

```
analog-circuit-agent/
├── __init__.py              # Package initialization
├── state.py                 # AgentState TypedDict definition
├── rag.py                   # Document ingestion & retrieval
├── nodes.py                 # Node implementations (analyze, retrieve, generate)
├── graph.py                 # LangGraph workflow & routing
├── main.py                  # CLI wizard & session loop
├── requirements.txt         # Dependencies
├── .env.example            # Environment template
├── README.md               # This file
├── documents/              # Your design documents (PDF, JSON, MD, TXT)
└── chroma_db/              # ChromaDB persistent storage (auto-generated)
```

## 🔧 Configuration

### Environment Variables (.env)

```env
DASHSCOPE_API_KEY=sk-your-api-key-here
```

### Model Configuration

Located in `nodes.py`:

```python
llm = ChatOpenAI(
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    model="qwen-plus",  # Change to qwen-max for better quality
    temperature=0.7
)
```

### RAG Configuration

Located in `rag.py`:

```python
# Embedding model
embeddings = DashScopeEmbeddings(
    model="text-embedding-v3",
    dashscope_api_key=os.getenv("DASHSCOPE_API_KEY")
)

# Text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,      # Adjust for your documents
    chunk_overlap=200,
    length_function=len,
    separators=["\n\n", "\n", " ", ""]
)

# Retriever
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})  # Top-k results
```

## 🎯 Advanced Usage

### 1. **Programmatic Usage**

```python
from analog_circuit_agent.graph import build_graph
from analog_circuit_agent.state import AgentState
from langchain_core.runnables import RunnableConfig

# Build graph
app = build_graph(is_interactive=False)

# Create state
state = AgentState(
    user_query="Design a current mirror with 1mA reference",
    execution_mode="auto",
    analysis_reasoning="",
    needs_rag=False,
    search_queries=[],
    retrieved_context="",
    netlist_code="",
    human_decision="",
    human_feedback=""
)

# Run
config = RunnableConfig(configurable={"thread_id": "my-thread"})
result = app.invoke(state, config)

print(result["netlist_code"])
```

### 2. **Custom Node Functions**

Add your own nodes to `nodes.py`:

```python
def validate_netlist_node(state: AgentState) -> dict:
    """Custom node to validate SPICE syntax."""
    netlist = state["netlist_code"]
    # Add your validation logic
    is_valid = validate_spice_syntax(netlist)
    return {"validation_passed": is_valid}
```

### 3. **Extend State**

Add custom fields to `state.py`:

```python
class AgentState(TypedDict):
    # Existing fields...
    netlist_code: str
    
    # Add custom fields
    simulation_results: str
    validation_errors: List[str]
    performance_metrics: dict
```

## 🐛 Troubleshooting

### ImportError: cannot import name 'X' from 'langchain'

**Solution**: This project uses modern LangChain 0.3+ imports. Ensure you have:
```bash
pip install --upgrade langchain>=0.3 langchain-core>=0.3 langchain-text-splitters>=0.3
```

### ChromaDB: Collection not found

**Solution**: Run document ingestion first:
```python
from analog_circuit_agent.rag import ingest_documents
ingest_documents("./documents")
```

### DashScope API Error

**Solution**: 
1. Check your API key in `.env`
2. Verify API quota at https://dashscope.console.aliyun.com/
3. Try a different model: `qwen-turbo` (faster) or `qwen-max` (better quality)

### Graph Execution Hangs

**Solution**: 
- Check for infinite loops in routing logic
- Verify `human_decision` is being reset properly
- Add debug prints in node functions

## 📚 Key Technologies

- **LangGraph 0.2+**: State machine orchestration
- **LangChain 0.3+**: LLM chaining & prompts
- **Qwen (通义千问)**: Advanced LLM via DashScope
- **ChromaDB**: Vector database for RAG
- **Pydantic**: Structured outputs
- **DashScope Embeddings**: text-embedding-v3

## 🤝 Contributing

Contributions welcome! Areas for improvement:
- [ ] Add SPICE syntax validation node
- [ ] Integrate with ngspice for simulation
- [ ] Support more document formats (DOCX, HTML)
- [ ] Add performance metrics tracking
- [ ] Build web UI with Gradio/Streamlit
- [ ] Multi-agent collaboration (design + optimization)

## 📄 License

MIT License - feel free to use in your projects!

## 🙏 Acknowledgments

- LangChain team for the amazing framework
- Alibaba DashScope for Qwen models
- ChromaDB team for the vector database

---

**Built with ❤️ for the Analog Design Community**

For questions or issues, please open a GitHub issue or contact the maintainers.
