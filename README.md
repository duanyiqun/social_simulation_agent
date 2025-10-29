# Social Simulation Agent Framework (LangChain + OpenAI)

This repository provides a modular, interpretable multi-agent simulation framework in Python using LangChain and OpenAI models. It targets social/policy dynamics where agents represent stakeholder groups (citizens, organizations, governments, media, etc.).

## Features
- Modular agents with personality (OCEAN/Schwartz), dynamic memory (short + long with FAISS), communication style, influence/trust modeling, belief/state tracking.
- Interpretable, reproducible logs of memory recalls, prompts, outputs, and belief updates.
- Scenario-based policy simulation with exogenous events and metric tracking (adoption, polarization, influence centrality, radicalization).

## Quick Start
1. Create and activate a virtual environment:
   - macOS/Linux: `python -m venv .venv && source .venv/bin/activate`
   - Windows: `python -m venv .venv && .venv\\Scripts\\activate`

2. Install dependencies:
   - `pip install -r requirements.txt`

3. Set environment variables (or `.env` file at repo root):
   - `OPENAI_API_KEY=your_api_key_here`
   - Optional: `OPENAI_MODEL=gpt-4o-mini` (or your preferred model ID)

4. Run the example simulation:
   - `python main.py`

It will simulate 5–10 agents for several ticks, produce logs at `logs/sim_log.jsonl`, and print summary metrics.

## Notes on LangChain Imports
This project attempts to import from `langchain.llms.OpenAI` and `langchain.vectorstores.FAISS` first to match requested style. If not available (modern LangChain), it falls back to `langchain_community.llms.OpenAI` and `langchain_community.vectorstores.FAISS`. Embeddings use `langchain_openai.OpenAIEmbeddings`.

## Structure
- `social_sim/`
  - `agent.py`: Agent and submodule aggregation
  - `personality.py`: OCEAN/Schwartz personality engine
  - `memory_module.py`: Short-term buffer + FAISS-based long-term memory
  - `influence.py`: Trust matrix and belief update dynamics
  - `communication.py`: Communication style model
  - `policy_engine.py`: Exogenous policy/event dispatcher
  - `world.py`: SimulationWorld orchestrating ticks, messaging, metrics
  - `utils/`
    - `config.py`: Environment and configuration helpers
    - `logging.py`: JSONL logger for interpretability
    - `prompts.py`: Structured prompt templates
- `main.py`: Example simulation run (environmental policy scenario)

## Reliability Practices
- Structured prompts constrain reasoning: agents act as bounded rational actors.
- Low temperature and fixed personality/trust unless controlled updates.
- All reasoning chains and state transitions are logged.
- Optional meta-evaluator hooks for sanity checks (stubbed, extendable).

## License
No explicit license. Contact the author if you need to use or extend.