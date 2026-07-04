# PRD: Medicaid Audit Research Agent

## Overview

A multi-agent research system that answers natural language questions about Medicaid audit data by planning analytical strategies, querying a PostgreSQL database, interpreting results, and compiling narrative reports. The system uses an orchestrator-worker architecture managed by a Ralph Loop for iterative refinement.

**Tech stack:** Python, OpenAI Agents SDK, PostgreSQL (read-only), Markdown files for state and output.

**Core pattern:** Ralph Loop (outer iteration with fresh context) wrapping an orchestrator-worker agent chain (Planner → SQL Agent → Analyst → Report Compiler) with a non-blocking Evaluator.

---

## Architecture

### System Flow

```
User Question (string)
    │
    ▼
RALPH LOOP (main.py)
│  Reads:  workspace/research_plan.md, workspace/findings.md
│  Writes: workspace/research_plan.md, workspace/findings.md
│
│  ┌──────────────────────────────────────────────┐
│  │  ITERATION N                                 │
│  │                                              │
│  │  1. Planner reads state files                │
│  │     → Emits analytical tasks (or decides     │
│  │       research is complete)                  │
│  │                                              │
│  │  2. SQL Agent receives task                  │
│  │     → Checks predefined query skills first   │
│  │     → Falls back to custom SQL if needed     │
│  │     → Returns structured results             │
│  │                                              │
│  │  3. Analyst receives results                 │
│  │     → Interprets in Medicaid audit context   │
│  │     → Returns observations and insights      │
│  │                                              │
│  │  4. Planner evaluates progress               │
│  │     → Updates research_plan.md (mark done)   │
│  │     → Appends to findings.md                 │
│  │     → Decides: loop again or finalize        │
│  │                                              │
│  └──────────────────────────────────────────────┘
│
│  ON COMPLETION:
│  │
│  │  5. Report Compiler                          │
│  │     → Reads findings.md + research_plan.md   │
│  │     → Produces final_report.md               │
│  │                                              │
│  │  6. Evaluator                                │
│  │     → Reviews final_report.md                │
│  │     → Writes eval_comments.md                │
│  │     → Non-blocking (report ships regardless) │
│
▼
OUTPUT: workspace/final_report.md + workspace/eval_comments.md
```

### Ralph Loop Mechanics

Each iteration of the Ralph Loop is a full OpenAI Agents SDK session. The loop runner (`main.py`) handles:

- Reading workspace state files and injecting them as context
- Running the agent chain for one iteration
- Writing updated state back to workspace files
- Checking the completion flag from the Planner
- Enforcing a max iteration limit (configurable, default 5)
- Starting a fresh SDK session on the next iteration (clean context)

The Planner signals completion by setting `status: complete` in `research_plan.md`. The loop runner checks this after each iteration.

### Agent Definitions (OpenAI Agents SDK)

Each agent is defined using the OpenAI Agents SDK `Agent` class. Agents communicate via handoffs within a single iteration. The Planner is the entry agent and orchestrates handoffs to the SQL Agent and Analyst. The Report Compiler and Evaluator run as separate agent invocations after the loop exits.

### Hierarchical Context Loading

Inspired by the filesystem-as-agent pattern, each agent's system prompt is assembled from two layers:

1. **Shared context (`shared_context.md`):** Project-level knowledge that every agent needs. This is the equivalent of a root-level `CLAUDE.md`. It contains: what the Medicaid audit database is, what kind of data it holds (audit reports, findings, recommendations, questioned costs), the general domain vocabulary, the scope of the dataset (which states, time range, report types), and high-level constraints (read-only access, no hallucinated data). This file is loaded once by `main.py` and prepended to every agent's system prompt.

2. **Agent-specific prompt (`agents/{name}/prompt.md`):** Role-specific instructions unique to that agent. The Planner's prompt covers task decomposition strategy. The SQL Agent's prompt covers query construction rules. The Analyst's prompt covers interpretation guidelines. These files assume the shared context has already been loaded and do NOT duplicate domain knowledge.

This two-layer approach ensures:
- Domain knowledge is defined once and stays consistent across all agents
- Agent prompts stay focused and short (role-only, no repeated boilerplate)
- Changes to domain context (e.g., adding a new table to the database) require editing one file, not five
- Token budget is predictable: shared context is a fixed cost, agent prompts are small deltas

**Context assembly at runtime (in `main.py`):**

```
agent_system_prompt = shared_context + "\n---\n" + agent_specific_prompt
```

For the SQL Agent, a third layer is added: the skill context (SKILL.md + schema.md) is appended or made available via tools, depending on token budget.

---

## Directory Structure

```
research_agent/
├── main.py                          # Ralph Loop runner + entry point
├── config.py                        # Settings: DB connection, models, limits
├── requirements.txt                 # Python dependencies
│
├── shared_context.md                # Project-level context loaded by ALL agents
│
├── agents/
│   ├── __init__.py
│   ├── planner/
│   │   ├── __init__.py
│   │   ├── prompt.md                # Planner system prompt
│   │   └── agent.py                 # Agent definition + tools
│   ├── sql_agent/
│   │   ├── __init__.py
│   │   ├── prompt.md                # SQL Agent system prompt
│   │   ├── agent.py                 # Agent definition + tools
│   │   └── skills/
│   │       ├── SKILL.md             # Skill instructions: when/how to use queries
│   │       ├── schema.md            # Full database schema reference
│   │       ├── queries/             # Predefined SQL query library
│   │       │   └── (*.sql files)    # Built in Phase 2
│   │       └── examples.md          # Example: task description → query choice
│   ├── analyst/
│   │   ├── __init__.py
│   │   ├── prompt.md                # Analyst system prompt
│   │   └── agent.py                 # Agent definition
│   ├── report_compiler/
│   │   ├── __init__.py
│   │   ├── prompt.md                # Report compiler system prompt
│   │   └── agent.py                 # Agent definition
│   └── evaluator/
│       ├── __init__.py
│       ├── prompt.md                # Evaluator system prompt + rubric
│       └── agent.py                 # Agent definition
│
├── tools/
│   ├── __init__.py
│   ├── db.py                        # Read-only Postgres query executor
│   ├── file_ops.py                  # Read/write workspace markdown files
│   └── skill_loader.py              # Load and match predefined SQL queries
│
├── workspace/                       # Per-session state (gitignored, created at runtime)
│   ├── research_plan.md             # Living task list with status
│   ├── findings.md                  # Accumulated results + interpretations
│   ├── final_report.md              # Final output
│   └── eval_comments.md             # Evaluator feedback
│
└── utils/
    ├── __init__.py
    ├── cost_tracker.py              # Token usage + cost logging
    └── logger.py                    # Structured run logging
```

---

## Component Specifications

### 1. `shared_context.md` — Project-Level Context

**File:** `shared_context.md` (project root)

**Role:** Single source of truth for domain knowledge shared by all agents. Loaded by `main.py` and prepended to every agent's system prompt.

**Contents must include:**

- **Project identity:** This is a multi-agent research system for analyzing Medicaid audit data.
- **Database overview:** The PostgreSQL database contains extracted data from ~111 federal and state Medicaid audit reports. Data includes audit reports, findings, recommendations, questioned costs, and keyword classifications.
- **Data model summary:** Brief description of the star schema — fact tables (findings, recommendations), dimension tables (reports, states, programs, keywords), and pre-computed fields (severity scores, dollar amounts). NOT the full schema (that lives in the SQL Agent's skills/schema.md), but enough for any agent to understand what kind of data exists.
- **Domain vocabulary:** Key terms defined — finding, recommendation, questioned cost, federal share, severity score, program area, audit type (performance, compliance, financial), report source (OIG, GAO, state auditor).
- **Dataset scope:** Which states are represented, time range of reports, types of auditing bodies included.
- **Global constraints:** All database access is read-only. Agents must never fabricate data points. All claims in reports must trace to actual query results.
- **Agent team overview:** Brief description of the agent roles (Planner, SQL Agent, Analyst, Report Compiler, Evaluator) so each agent understands its place in the pipeline and what the other agents do. This helps agents format their outputs appropriately for the next agent in the chain.

**Design principles:**

- Keep it under 1500 tokens. This is injected into every agent call, so brevity matters.
- Write in second person ("You are part of a research agent team...") so it reads naturally as a system prompt prefix.
- No role-specific instructions — those belong in each agent's `prompt.md`.
- Update this file whenever the database schema changes, new reports are ingested, or the agent team structure evolves.

### 2. `main.py` — Ralph Loop Runner

**Responsibility:** Entry point. Accepts a user question, initializes a workspace session, and runs the iterative agent loop.

**Behavior:**

1. Accept user question as a CLI argument or stdin
2. Load `shared_context.md` from project root (this is prepended to all agent prompts)
3. Create a fresh `workspace/` directory (or clean existing)
4. Initialize `research_plan.md` with the user question and status `in_progress`
5. Loop:
   a. Read `research_plan.md` and `findings.md`
   b. Build context string from both files
   c. Assemble agent system prompts: `shared_context + agent_prompt` for each agent
   d. Create a fresh OpenAI Agents SDK `Runner` with the Planner as entry agent
   e. Run the agent chain, passing context + user question
   f. Parse the Planner's output: updated plan and new findings
   g. Write updated `research_plan.md` and append to `findings.md`
   h. Check if Planner set `status: complete` → exit loop
   i. Check iteration count against max → exit loop with warning
6. Run Report Compiler agent (with assembled shared_context + compiler prompt) with `findings.md` + `research_plan.md` as input
7. Write `final_report.md`
8. Run Evaluator agent (with assembled shared_context + evaluator prompt) with `final_report.md` + `findings.md` as input
9. Write `eval_comments.md`
10. Print summary: iterations used, total tokens, output file paths

**Configuration (via `config.py`):**

- `MAX_ITERATIONS`: Default 5
- `PLANNER_MODEL`: Model for planner agent (e.g., `gpt-4o`)
- `SQL_AGENT_MODEL`: Model for SQL agent
- `ANALYST_MODEL`: Model for analyst
- `REPORT_MODEL`: Model for report compiler
- `EVALUATOR_MODEL`: Model for evaluator
- `DB_CONNECTION_STRING`: PostgreSQL read-only connection
- `WORKSPACE_DIR`: Path to workspace directory

### 3. Planner Agent

**File:** `agents/planner/agent.py`
**Prompt:** `agents/planner/prompt.md`
**Context:** Receives `shared_context.md` (prepended) + own `prompt.md`

**Role:** Decomposes the user question into analytical sub-tasks, dispatches them to the SQL Agent and Analyst, tracks progress, and decides when research is complete.

**System prompt must include (in `prompt.md` — domain knowledge comes from shared context):**

- Role definition: you are a research planner for Medicaid audit data analysis
- Input format: you will receive the user's original question, the current research plan, and accumulated findings
- Task decomposition strategy: break the question into specific, answerable analytical tasks
- Each task must have: an ID, a description, a clear data need, and a status (pending/in_progress/complete/skipped)
- Scaling rules: simple factual questions need 1-2 tasks; comparative questions need 3-5; broad analytical questions may need 5-10
- Completion criteria: all critical tasks are complete OR the accumulated findings sufficiently answer the original question
- Output format: updated research plan markdown + any new findings to append

**Tools available:**

- `dispatch_sql_task(task_description: str) -> str` — hands off a task to the SQL Agent, returns structured results
- `dispatch_analysis(results: str, task_context: str) -> str` — hands off query results to the Analyst, returns interpretation
- `read_workspace_file(filename: str) -> str` — reads a file from workspace/
- `write_workspace_file(filename: str, content: str) -> None` — writes a file to workspace/

**SDK wiring:** The Planner uses OpenAI Agents SDK handoffs to delegate to the SQL Agent and Analyst. These are defined as tools that internally invoke sub-agents via `Runner.run()`.

### 4. SQL Agent

**File:** `agents/sql_agent/agent.py`
**Prompt:** `agents/sql_agent/prompt.md`
**Skills:** `agents/sql_agent/skills/`
**Context:** Receives `shared_context.md` (prepended) + own `prompt.md` + skills loaded via tools

**Role:** Translates analytical task descriptions into SQL queries, executes them, and returns structured results. Uses predefined query skills first, falls back to custom SQL.

**System prompt must include (in `prompt.md` — database overview comes from shared context):**

- Role definition: you translate analytical questions about Medicaid audit data into SQL queries
- Skill-first strategy: ALWAYS check predefined queries in the skills library before writing custom SQL. The SKILL.md file explains how to match tasks to predefined queries.
- Schema awareness: the full schema is provided in skills/schema.md. Reference it for all table/column names.
- Read-only constraint: you may only execute SELECT queries. No INSERT, UPDATE, DELETE, DDL.
- Error handling: if a query returns no results or errors, try a modified approach (up to 2 retries). Report what you tried.
- Output format: return results as a markdown table with a brief description of what the query retrieved. Include the SQL query used.

**Tools available:**

- `execute_query(sql: str) -> str` — runs a read-only SQL query against the database, returns results as formatted text
- `list_skill_queries() -> str` — returns a list of all predefined queries with their descriptions
- `get_skill_query(query_name: str) -> str` — returns the SQL and description for a specific predefined query
- `get_schema() -> str` — returns the database schema reference

**Skill loading behavior:**

The `skill_loader.py` module reads all `.sql` files from `agents/sql_agent/skills/queries/`. Each SQL file must have a header comment block:

```sql
-- name: severity_by_state
-- description: Aggregates finding severity scores by state, showing average, max, and count
-- use_when: Questions about severity distribution, which states have worst findings, severity comparisons
-- parameters: none
```

The SQL Agent's `list_skill_queries` tool returns names + descriptions + use_when hints. The agent matches the current task to a predefined query or decides to write custom SQL.

### 5. Analyst Agent

**File:** `agents/analyst/agent.py`
**Prompt:** `agents/analyst/prompt.md`
**Context:** Receives `shared_context.md` (prepended) + own `prompt.md`

**Role:** Interprets raw query results in the context of Medicaid auditing. Produces analytical observations, not formatted reports.

**System prompt must include (in `prompt.md` — domain vocabulary comes from shared context):**

- Role definition: you are a Medicaid audit domain expert who interprets data analysis results
- Domain knowledge: explain what severity scores mean, contextualize dollar amounts (questioned costs, federal share), interpret finding categories and recommendation types
- Pattern recognition: look for recurring findings across states, correlations between finding types and dollar impacts, temporal trends
- Output format: return 2-5 bullet-point observations per result set. Each observation should state what the data shows and why it matters. Flag anything surprising or noteworthy.
- Limitations: do not speculate beyond what the data supports. If the sample is too small to draw conclusions, say so.

**Tools available:** None. The Analyst receives data as text input and returns interpretive text. It does not query the database directly.

### 6. Report Compiler Agent

**File:** `agents/report_compiler/agent.py`
**Prompt:** `agents/report_compiler/prompt.md`
**Context:** Receives `shared_context.md` (prepended) + own `prompt.md`

**Role:** Assembles a coherent analytical report from the research plan and accumulated findings.

**System prompt must include (in `prompt.md` — dataset scope and vocabulary come from shared context):**

- Role definition: you compile research findings into clear, well-structured analytical reports
- Input: you receive the original user question, the research plan (showing what was investigated), and all accumulated findings with analyst interpretations
- Report structure:
  - Title (derived from the user question)
  - Executive summary (2-3 sentences answering the core question)
  - Key findings (organized thematically, not by query order)
  - Supporting data (tables, specific numbers — cite which queries produced them)
  - Limitations and caveats
  - Methodology note (brief: what was queried and how)
- Formatting: use markdown with headers, tables, and emphasis. Keep it professional but readable.
- Citation: reference specific audit reports from the database when possible (by report title, state, year)
- Length: scale to complexity. Simple questions get 1-page reports. Complex analyses get multi-section reports.

**Tools available:**

- `read_workspace_file(filename: str) -> str` — reads findings and plan

### 7. Evaluator Agent

**File:** `agents/evaluator/agent.py`
**Prompt:** `agents/evaluator/prompt.md`
**Context:** Receives `shared_context.md` (prepended) + own `prompt.md`

**Role:** Reviews the final report and provides quality feedback. Non-blocking — comments are saved alongside the report but do not prevent output.

**System prompt must include (in `prompt.md` — data constraints come from shared context):**

- Role definition: you evaluate research reports for quality, accuracy, and completeness
- Evaluation criteria:
  - **Responsiveness:** Does the report actually answer the original question?
  - **Data support:** Are all claims backed by query results in the findings?
  - **Completeness:** Are there obvious analytical angles that were missed?
  - **Accuracy:** Do the numbers in the report match the raw query results?
  - **Clarity:** Is the report well-organized and readable?
- Output format: a markdown document with a 1-5 rating for each criterion, a brief justification for each rating, and an overall assessment paragraph with specific suggestions for improvement
- Tone: constructive. This is feedback for future iterations, not a pass/fail gate.

**Tools available:**

- `read_workspace_file(filename: str) -> str` — reads the report and findings for comparison

---

## Tool Specifications

### `tools/db.py` — Database Query Executor

**Function:** `execute_query(sql: str) -> str`

- Connects to PostgreSQL using connection string from `config.py`
- Validates the query is read-only (must start with SELECT or WITH; reject anything containing INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, TRUNCATE, GRANT, REVOKE)
- Executes with a statement timeout (configurable, default 30 seconds)
- Returns results formatted as a markdown table (headers + rows)
- If results exceed a row limit (configurable, default 100 rows), truncate and note the total count
- On error, return the error message (not a stack trace) so the SQL Agent can adapt
- Uses a connection pool (e.g., psycopg2 pool or asyncpg) for efficiency

### `tools/file_ops.py` — Workspace File Operations

**Functions:**

- `read_workspace_file(filename: str) -> str` — reads from workspace directory, returns content or "File not found"
- `write_workspace_file(filename: str, content: str) -> None` — writes to workspace directory (overwrites)
- `append_workspace_file(filename: str, content: str) -> None` — appends to existing file with a section separator

All operations are scoped to the workspace directory. No path traversal allowed.

### `tools/skill_loader.py` — SQL Skill Loader

**Functions:**

- `list_skill_queries() -> str` — scans `agents/sql_agent/skills/queries/*.sql`, parses header comments, returns a formatted list of available queries with name, description, and use_when
- `get_skill_query(query_name: str) -> str` — returns the full SQL content for a named query
- `match_skill_query(task_description: str) -> Optional[str]` — (optional/future) uses embeddings or keyword matching to suggest a predefined query for a task

---

## Workspace File Formats

### `research_plan.md`

```markdown
# Research Plan

## Question
{original user question}

## Status
in_progress | complete

## Tasks

### Task 1
- **ID:** task_001
- **Description:** {what analytical question to answer}
- **Data need:** {what data to retrieve from the database}
- **Status:** pending | in_progress | complete | skipped
- **Notes:** {any observations about this task}

### Task 2
...
```

### `findings.md`

```markdown
# Research Findings

## Task: task_001 — {description}
**Query used:** {SQL or predefined query name}
**Results:**
| col1 | col2 | col3 |
|------|------|------|
| ...  | ...  | ...  |

**Analyst observations:**
- {observation 1}
- {observation 2}

---

## Task: task_002 — {description}
...
```

### `eval_comments.md`

```markdown
# Evaluation Comments

## Ratings
- **Responsiveness:** {1-5} — {justification}
- **Data support:** {1-5} — {justification}
- **Completeness:** {1-5} — {justification}
- **Accuracy:** {1-5} — {justification}
- **Clarity:** {1-5} — {justification}

## Overall Assessment
{paragraph with specific suggestions}
```

---

## Implementation Order

Build and test in this order. Each step should be independently verifiable.

### Step 1: Project Scaffolding
- [ ] Create directory structure
- [ ] Create `config.py` with all settings (use environment variables for secrets)
- [ ] Create `requirements.txt` (openai, psycopg2-binary, python-dotenv)
- [ ] Create `__init__.py` files
- [ ] Write `shared_context.md` with database overview, domain vocabulary, dataset scope, global constraints, and agent team overview (target: under 1500 tokens)
- [ ] Verify: project imports work, config loads, shared_context.md is readable

### Step 2: Database Tools
- [ ] Implement `tools/db.py` with connection pooling and read-only validation
- [ ] Implement `tools/file_ops.py` with workspace scoping
- [ ] Implement `tools/skill_loader.py` with SQL file parsing
- [ ] Verify: can connect to database, execute a test query, read/write workspace files, list skill queries

### Step 3: SQL Agent Skills (separate phase)
- [ ] Write `agents/sql_agent/skills/schema.md` from database introspection
- [ ] Write `agents/sql_agent/skills/SKILL.md` with usage instructions
- [ ] Write `agents/sql_agent/skills/examples.md` with task-to-query mappings
- [ ] Write predefined SQL queries in `agents/sql_agent/skills/queries/`
- [ ] Verify: skill_loader correctly parses and returns all queries

### Step 4: Individual Agent Definitions
- [ ] Write `agents/planner/prompt.md` (role-specific only; domain knowledge comes from shared_context.md)
- [ ] Implement `agents/planner/agent.py` — define Agent with tools for dispatching tasks and file ops
- [ ] Write `agents/sql_agent/prompt.md` (role-specific only)
- [ ] Implement `agents/sql_agent/agent.py` — define Agent with query execution and skill tools
- [ ] Write `agents/analyst/prompt.md` (role-specific only)
- [ ] Implement `agents/analyst/agent.py` — define Agent (no tools, interpretation only)
- [ ] Write `agents/report_compiler/prompt.md` (role-specific only)
- [ ] Implement `agents/report_compiler/agent.py` — define Agent with file reading
- [ ] Write `agents/evaluator/prompt.md` (role-specific only)
- [ ] Implement `agents/evaluator/agent.py` — define Agent with file reading
- [ ] Implement prompt assembly utility: function that loads `shared_context.md` + agent `prompt.md` and returns combined system prompt
- [ ] Verify: each agent can be instantiated with assembled prompt and responds to a test input independently

### Step 5: Agent Wiring + Handoffs
- [ ] Wire Planner → SQL Agent handoff (Planner tool calls SQL Agent via Runner)
- [ ] Wire Planner → Analyst handoff
- [ ] Test a single iteration: Planner decomposes a question, dispatches one task to SQL Agent, sends results to Analyst, updates workspace files
- [ ] Verify: workspace files are correctly updated after one iteration

### Step 6: Ralph Loop
- [ ] Implement the loop in `main.py`: read state → run iteration → write state → check completion
- [ ] Implement iteration limiting and completion detection
- [ ] Test multi-iteration flow: question that requires 2-3 rounds of analysis
- [ ] Verify: loop exits on completion or max iterations, workspace files accumulate correctly

### Step 7: Report + Evaluation
- [ ] Wire Report Compiler as post-loop step
- [ ] Wire Evaluator as final step
- [ ] Test end-to-end: question → iterations → report → evaluation
- [ ] Verify: final_report.md and eval_comments.md are produced

### Step 8: Cost Tracking + Logging
- [ ] Implement `utils/cost_tracker.py` — track tokens per agent per iteration
- [ ] Implement `utils/logger.py` — structured logging with timestamps
- [ ] Wire into main.py and all agent calls
- [ ] Verify: run summary shows token usage and cost estimate

---

## Constraints and Guardrails

- **Read-only database access.** The SQL agent must never execute write operations. The `db.py` tool enforces this with query validation.
- **No hallucinated data.** Agents must only reference data that was actually returned by queries. The Evaluator checks for this.
- **Iteration safety.** The Ralph Loop has a hard cap on iterations to prevent runaway token consumption.
- **Workspace isolation.** Each research session gets a clean workspace. File operations are scoped to prevent path traversal.
- **Cost awareness.** All API calls are logged with token counts. The loop runner reports total cost at completion.

---

## Future Enhancements (Out of Scope for v1)

- **Evaluator as gate:** Allow the evaluator to trigger additional research iterations if quality is below threshold
- **Human-in-the-loop:** Add approval checkpoints after the research plan and before report compilation
- **Parallel SQL execution:** Run multiple SQL tasks concurrently within an iteration
- **Persistent session history:** Store completed research sessions for reference
- **Context compaction:** When the Planner processes many tasks across iterations, accumulated findings can grow large. A future improvement would have the Planner summarize prior findings into key takeaways rather than carrying raw query results forward in context, while full raw results persist in findings.md for the Report Compiler.
- **Episodic memory:** After each session, capture learnings (which queries were most useful, which decomposition strategies worked) and feed them back into future planning. This would add a third memory layer: shared_context (semantic) + prompt.md (procedural) + session_history (episodic).
- **Semantic query matching:** Use embeddings to automatically match tasks to predefined SQL queries
- **Visualization:** Generate charts from query results for inclusion in reports
