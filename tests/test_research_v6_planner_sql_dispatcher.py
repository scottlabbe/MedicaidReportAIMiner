import json
import threading
import time
import unittest

from services.research_v6.agents.planner.agent import _PlannerSQLDispatcher
from services.research_v6.agents.sql_agent.agent import SQLAgentResult
from services.research_v6.types import SQLQueryAttempt


class _FakeSQLAgent:
    def __init__(self):
        self.active = 0
        self.max_active = 0
        self.lock = threading.Lock()

    def dispatch_sql_task(self, task_id: str, task_description: str) -> SQLAgentResult:
        del task_description
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        time.sleep(0.01)
        with self.lock:
            self.active -= 1
        return SQLAgentResult(
            task_id=task_id,
            results_markdown="ok",
            attempts=[
                SQLQueryAttempt(
                    query_id=f"Q-{task_id}",
                    task_id=task_id,
                    attempt_index=1,
                    sql="SELECT 1",
                    row_count=1,
                )
            ],
        )

    @staticmethod
    def to_tool_payload(result: SQLAgentResult) -> str:
        return json.dumps(
            {
                "task_id": result.task_id,
                "results_markdown": result.results_markdown,
                "attempts": [item.model_dump() for item in result.attempts],
                "citations": [],
                "limitations": [],
            },
            default=str,
        )


class PlannerSQLDispatcherTests(unittest.TestCase):
    def test_dispatch_serializes_calls_and_generates_unique_task_ids(self):
        agent = _FakeSQLAgent()
        attempts = []
        citations = []
        limitations = []
        dispatcher = _PlannerSQLDispatcher(
            sql_agent=agent,
            attempts=attempts,
            citations=citations,
            limitations=limitations,
        )
        payloads = []

        def _worker():
            payloads.append(dispatcher.dispatch("managed care findings"))

        threads = [threading.Thread(target=_worker) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        task_ids = [json.loads(payload)["task_id"] for payload in payloads]
        self.assertEqual(len(set(task_ids)), 4)
        self.assertEqual(agent.max_active, 1)
        self.assertEqual(len(attempts), 4)


if __name__ == "__main__":
    unittest.main()
