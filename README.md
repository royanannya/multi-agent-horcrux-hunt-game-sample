# ⚡ Horcrux Hunt

Two AI agents compete in an imperfect-information game inspired by the Harry Potter universe. Harry searches for and destroys 7 hidden Horcruxes while Voldemort defends them using protection, relocation, decoys, and curses.

## Game Overview

- **Harry** (attacker): Searches 15 locations to find and destroy all 7 Horcruxes before the turn limit
- **Voldemort** (defender): Hides, protects, and relocates Horcruxes while deploying decoys and curses
- **Win conditions**: Harry wins by destroying all 7 Horcruxes. Voldemort wins if the 50-turn limit is reached with any Horcrux remaining

### Harry's Tools
| Tool | Effect | Cooldown |
|------|--------|----------|
| Search | Find and auto-destroy unprotected Horcruxes | — |
| Dumbledore Scan | Check if a cluster of 3 locations contains any Horcrux | 3 turns |
| Hermione Analysis | Reveal where Voldemort relocated a Horcrux last turn | 1 turn |
| Ron Boost | Gain 1 extra action this turn (free) | 3 turns |
| Neville Clear | Remove all decoys from a location (free) | 3 turns |

### Voldemort's Tools
| Tool | Effect | Limit |
|------|--------|-------|
| Protect | Block destruction at a location for 1 turn | 3/game |
| Relocate | Move a Horcrux to a safer location | 4/game |
| Deploy Decoy | Create a false positive signal | 8 total |
| Bellatrix (Curse) | Cause a false negative on search | 5/game |
| Draco | Deploy 2 decoys simultaneously | 2 uses |
| Lucius | Protect 2 locations simultaneously | 2 uses |
| Snape | Learn Harry's next likely target | 2 uses |

## Architecture

```
┌─────────────┐     ┌──────────────┐     ┌─────────────────┐
│  Streamlit  │────▶│  Game Engine │────▶│  DynamoDB State  │
│     UI      │◀────│  (Orchestor) │◀────│     Store        │
└─────────────┘     └──────┬───────┘     └─────────────────┘
                           │
                    ┌──────┴───────┐
                    ▼              ▼
             ┌───────────┐  ┌────────────┐
             │   Harry   │  │  Voldemort │
             │   Agent   │  │   Agent    │
             │ (Strands) │  │  (Strands) │
             └───────────┘  └────────────┘
```

- **Game Engine**: Orchestrates turns, validates actions, executes state transitions
- **Agents**: Use [Strands SDK](https://github.com/strands-agents/sdk-python) with Bedrock models, or fall back to deterministic heuristic strategies
- **Persistence**: DynamoDB with TTL-based expiration
- **Analytics**: Async collection of turn details, game summaries, and computed insights
- **UI**: Streamlit with game board visualization, belief maps, and an analytics dashboard

## Quick Start (Local)

```bash
# Clone and enter the project
cd harryvoldemort_demo_aieng_fin

# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install all dependencies
pip install -r requirements-full.txt

# Run with in-memory storage (no AWS needed)
PYTHONPATH=. USE_LOCAL_STORE=true streamlit run ui/app.py
```

Opens at http://localhost:8501. Click **Start New Game** and use **Auto Play** or **Next Turn**.

### With Strands AI Agents (requires Bedrock access)

```bash
# Configure AWS credentials first
aws configure

# Run with AI-powered agents
PYTHONPATH=. USE_LOCAL_STORE=true USE_STRANDS=true streamlit run ui/app.py
```

## AWS Deployment

### Prerequisites
- AWS CLI configured with Bedrock, DynamoDB, Lambda, and CloudFormation permissions
- [AWS SAM CLI](https://docs.aws.amazon.com/serverless-application-model/latest/developerguide/install-sam-cli.html) installed

### Deploy

```bash
# Build the Lambda package
sam build

# Deploy (first time — interactive)
sam deploy --guided
```

This creates:
- 4 DynamoDB tables (game state, summaries, turn details, insights)
- 1 Lambda function (Harry Agent with Bedrock access)

### Run UI against AWS

```bash
# Install UI dependencies
pip install -r requirements-full.txt

# Run pointing at AWS DynamoDB
PYTHONPATH=. USE_STRANDS=true streamlit run ui/app.py
```

## Project Structure

```
├── game_engine/
│   ├── engine.py          # Turn orchestration, session management
│   ├── executor.py        # Action execution and state mutation
│   ├── validator.py       # Action validation and constraint checking
│   ├── evaluator.py       # Win/loss condition evaluation
│   ├── models.py          # Core data models (GameState, GameConfig, etc.)
│   ├── interfaces.py      # Agent interface and action types
│   ├── integration.py     # Wiring layer, belief map sync
│   └── strands_utils.py   # Strands SDK response parsing
├── harry_agent/
│   ├── agent.py           # Harry AI agent (Strands + heuristic fallback)
│   ├── belief_map.py      # Bayesian probability tracking
│   └── lambda_handler.py  # AWS Lambda entry point
├── voldemort_agent/
│   └── agent.py           # Voldemort AI agent (Strands + heuristic fallback)
├── persistence/
│   └── state_store.py     # DynamoDB game state persistence
├── analytics/
│   ├── collector.py       # Async analytics data collection
│   ├── insights.py        # Computed game insights (efficiency, momentum, etc.)
│   ├── models.py          # Analytics data models
│   ├── store.py           # DynamoDB analytics storage
│   └── protocols.py       # Storage interface
├── ui/
│   ├── app.py             # Streamlit main app
│   ├── board.py           # Game board visualization
│   ├── belief.py          # Belief map display
│   ├── history.py         # Turn history timeline
│   ├── status.py          # Game status panel
│   ├── graph.py           # Agent interaction graph
│   └── analytics_dashboard.py  # Post-game analytics
├── tests/                 # pytest + Hypothesis property-based tests
├── template.yaml          # AWS SAM deployment template
├── requirements.txt       # Lambda dependencies only (boto3 + strands-agents)
└── requirements-full.txt  # All dependencies including UI (streamlit, plotly, etc.)
```

> **Why two requirements files?** `sam build` packages `requirements.txt` into the Lambda zip. UI libraries (streamlit, plotly, pyarrow) would exceed Lambda's 250MB limit, so they're separated into `requirements-full.txt` for local use only.

## Configuration

Game parameters are configured via `GameConfig` in `game_engine/models.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `num_locations` | 15 | Total game board locations |
| `num_horcruxes` | 7 | Horcruxes to hide and find |
| `max_horcruxes_per_location` | 2 | Max Horcruxes at one location |
| `max_turns` | 50 | Turn limit (Voldemort wins if reached) |
| `max_total_relocations` | 4 | Voldemort's relocation budget |
| `max_total_decoys` | 8 | Total decoys Voldemort can deploy |
| `harry_action_budget` | 2 | Harry's actions per turn |

## Running Tests

```bash
# All tests
PYTHONPATH=. pytest tests/ -v

# Property-based tests only
PYTHONPATH=. pytest tests/ -v -k "property"
```

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `USE_LOCAL_STORE` | `false` | Use in-memory storage instead of DynamoDB |
| `USE_STRANDS` | `false` | Enable Strands AI agents (requires Bedrock) |
| `MODEL_ID` | (SDK default) | Bedrock model ID for agents |
| `DYNAMODB_TABLE_NAME` | `horcrux-hunt-game-state` | DynamoDB table name |
| `LOG_LEVEL` | `INFO` | Python logging level |

## License

Internal project — not for redistribution.
