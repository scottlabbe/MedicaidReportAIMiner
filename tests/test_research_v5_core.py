import unittest

from services.research_v4.schema_catalog import SchemaCatalog
from services.research_v4.sql_safety import validate_and_normalize_sql
from services.research_v5.composer import NarrativeComposerV5
from services.research_v5.orchestrator import BudgetTracker, ResearchAgentV5Orchestrator, TaskOutcome
from services.research_v5.types import (
    ClaimAuditItem,
    ClaimSupportItem,
    CitationItem,
    CoverageSnapshot,
    MatchedReportItem,
    QuestionResult,
    ResearchTask,
    ResearchV5Request,
    QuoteItem,
    TaskPlanOutput,
    TaskReflectionOutput,
)


class ResearchV5CoreTests(unittest.TestCase):
    def test_band_thresholds(self):
        orchestrator = ResearchAgentV5Orchestrator()
        self.assertEqual(orchestrator._score_to_band(56), "adequate")
        self.assertEqual(orchestrator._score_to_band(55), "sparse")
        self.assertEqual(orchestrator._score_to_band(21), "sparse")
        self.assertEqual(orchestrator._score_to_band(20), "none")

    def test_sparse_report_stays_observational(self):
        composer = NarrativeComposerV5()
        result = composer.synthesize(
            query="prior authorization denials",
            report_mode="brief",
            report_band="sparse",
            question_results=[
                QuestionResult(
                    question_id="Q1",
                    hypothesis="h",
                    question="q",
                    status="sparse_answered",
                    best_relevance_score=35,
                    observations=["Top match was report 10 with moderate relevance."],
                    matched_reports=[],
                    attempt_ids=["A1"],
                    limitations=[],
                )
            ],
            matched_reports=[],
            citations=[],
            claim_support=[],
            limitations=[],
        )
        self.assertIn("sparse-evidence response", result.public_report_markdown.lower())
        self.assertIn("observations only", result.public_report_markdown.lower())

    def test_public_report_filters_procedural_language(self):
        composer = NarrativeComposerV5()
        result = composer.synthesize(
            query="managed care Medicaid audits",
            report_mode="deep",
            report_band="adequate",
            question_results=[
                QuestionResult(
                    question_id="Q1",
                    hypothesis="h",
                    question="q",
                    status="adequate_answered",
                    best_relevance_score=82,
                    observations=[
                        "Search returned 6 reports.",
                        "Top match for task 'q' is 'Report 10'.",
                        "State auditors identified recurring capitation control failures.",
                    ],
                    matched_reports=[],
                    attempt_ids=["A1"],
                    limitations=[],
                )
            ],
            matched_reports=[],
            citations=[],
            claim_support=[],
            limitations=[],
        )
        lowered = result.public_report_markdown.lower()
        self.assertNotIn("search returned", lowered)
        self.assertNotIn("top match", lowered)
        self.assertIn("capitation control failures", lowered)

    def test_claim_audit_normalizes_unknown_references(self):
        claims, warnings = ResearchAgentV5Orchestrator._validate_claim_audit(  # pylint: disable=protected-access
            claim_audit=[
                ClaimAuditItem(
                    claim_id="CA-1",
                    section_id="S1",
                    claim_text="A grounded claim.",
                    citation_ids=["c1", "missing-citation"],
                    quote_ids=["q1", "missing-quote"],
                    supported=True,
                    support_score=0.95,
                )
            ],
            citations=[
                CitationItem(
                    citation_id="c1",
                    question_id="Q1",
                    report_id=1,
                    report_title="Report 1",
                )
            ],
            quotes=[
                QuoteItem(
                    quote_id="q1",
                    citation_id="c1",
                    question_id="Q1",
                    text="evidence",
                )
            ],
        )
        self.assertEqual(len(claims), 1)
        self.assertEqual(claims[0].citation_ids, ["c1"])
        self.assertEqual(claims[0].quote_ids, ["q1"])
        self.assertTrue(claims[0].supported)
        self.assertTrue(warnings)

    def test_fallback_structured_outputs_are_generated(self):
        orchestrator = ResearchAgentV5Orchestrator()
        outline, sections, claims = orchestrator._build_fallback_structured_outputs(  # pylint: disable=protected-access
            query="topic x",
            report_band="sparse",
            question_results=[
                QuestionResult(
                    question_id="Q1",
                    hypothesis="h",
                    question="What happened?",
                    status="sparse_answered",
                    best_relevance_score=35,
                    observations=["Observation 1"],
                    matched_reports=[],
                    attempt_ids=["A1"],
                    limitations=[],
                )
            ],
            claim_support=[
                ClaimSupportItem(
                    claim_id="claim-Q1-1",
                    question_id="Q1",
                    claim_text="Observation 1",
                    citation_ids=["c1"],
                    quote_ids=[],
                )
            ],
        )
        self.assertTrue(outline)
        self.assertEqual(len(sections), 1)
        self.assertEqual(sections[0].related_question_ids, ["Q1"])
        self.assertEqual(len(claims), 1)
        self.assertTrue(claims[0].supported)

    def test_band_with_grounding_gate(self):
        orchestrator = ResearchAgentV5Orchestrator()
        self.assertEqual(orchestrator._score_to_band_with_grounding(score=90, citation_report_count=0), "none")  # pylint: disable=protected-access
        self.assertEqual(orchestrator._score_to_band_with_grounding(score=56, citation_report_count=1), "sparse")  # pylint: disable=protected-access
        self.assertEqual(orchestrator._score_to_band_with_grounding(score=56, citation_report_count=2), "adequate")  # pylint: disable=protected-access

    def test_extract_report_ids_supports_arrays(self):
        ids = ResearchAgentV5Orchestrator._extract_report_ids(  # pylint: disable=protected-access
            {"top_report_ids": [10, "11", "bad"], "report_id": 9}
        )
        self.assertEqual(ids[:3], [9, 10, 11])

    def test_ready_tasks_respect_dependencies(self):
        orchestrator = ResearchAgentV5Orchestrator()
        root = ResearchTask(
            task_id="T1",
            task_kind="discovery",
            status="completed",
            priority=1,
            question="root question?",
            rationale="root rationale",
            coverage_dimension="source",
        )
        child = ResearchTask(
            task_id="T2",
            depends_on=["T1"],
            task_kind="analysis",
            status="pending",
            priority=2,
            question="child question?",
            rationale="child rationale",
            coverage_dimension="trend",
        )
        tasks = {"T1": root, "T2": child}
        outcomes = {
            "T1": orchestrator._build_skipped_task_outcome(  # pylint: disable=protected-access
                task=root,
                skip_status="skipped_dependency",
                reason="blocked",
            )
        }
        ready = orchestrator._ready_tasks(tasks_by_id=tasks, outcomes_by_task_id=outcomes)  # pylint: disable=protected-access
        self.assertEqual(len(ready), 0)

    def test_ready_tasks_allow_partial_dependency_completion(self):
        orchestrator = ResearchAgentV5Orchestrator()
        metadata = ResearchTask(
            task_id="T2",
            task_kind="extraction",
            status="completed",
            priority=1,
            question="metadata?",
            rationale="metadata",
            coverage_dimension="general",
        )
        trend = ResearchTask(
            task_id="T4",
            task_kind="analysis",
            status="skipped_time",
            priority=2,
            question="trend?",
            rationale="trend",
            coverage_dimension="trend",
        )
        citation = ResearchTask(
            task_id="T6",
            depends_on=["T2", "T4"],
            task_kind="citation",
            status="pending",
            priority=1,
            question="compile citations?",
            rationale="final report",
            coverage_dimension="findings",
        )
        tasks = {"T2": metadata, "T4": trend, "T6": citation}
        outcomes = {
            "T2": TaskOutcome(
                task=metadata,
                question_result=QuestionResult(
                    question_id="T2",
                    hypothesis="h",
                    question="metadata?",
                    status="adequate_answered",
                    best_relevance_score=80,
                    observations=["metadata"],
                    matched_reports=[],
                    attempt_ids=[],
                    limitations=[],
                ),
                attempts=[],
                events=[],
                reflection=TaskReflectionOutput(
                    task_id="T2",
                    answered=True,
                    relevance_score=80,
                    evidence_summary="ok",
                    missing_evidence=[],
                    followup_tasks=[],
                ),
                followups=[],
            ),
            "T4": orchestrator._build_skipped_task_outcome(  # pylint: disable=protected-access
                task=trend,
                skip_status="skipped_time",
                reason="trend failed",
            ),
        }
        ready = orchestrator._ready_tasks(tasks_by_id=tasks, outcomes_by_task_id=outcomes)  # pylint: disable=protected-access
        self.assertEqual([task.task_id for task in ready], ["T6"])

    def test_dependency_skip_requires_all_dependencies_to_fail(self):
        orchestrator = ResearchAgentV5Orchestrator()
        metadata = ResearchTask(
            task_id="T2",
            task_kind="extraction",
            status="completed",
            priority=1,
            question="metadata?",
            rationale="metadata",
            coverage_dimension="general",
        )
        trend = ResearchTask(
            task_id="T4",
            task_kind="analysis",
            status="skipped_time",
            priority=2,
            question="trend?",
            rationale="trend",
            coverage_dimension="trend",
        )
        citation = ResearchTask(
            task_id="T6",
            depends_on=["T2", "T4"],
            task_kind="citation",
            status="pending",
            priority=1,
            question="compile citations?",
            rationale="final report",
            coverage_dimension="findings",
        )
        tasks = {"T2": metadata, "T4": trend, "T6": citation}
        outcomes = {
            "T2": TaskOutcome(
                task=metadata,
                question_result=QuestionResult(
                    question_id="T2",
                    hypothesis="h",
                    question="metadata?",
                    status="adequate_answered",
                    best_relevance_score=80,
                    observations=["metadata"],
                    matched_reports=[],
                    attempt_ids=[],
                    limitations=[],
                ),
                attempts=[],
                events=[],
                reflection=TaskReflectionOutput(
                    task_id="T2",
                    answered=True,
                    relevance_score=80,
                    evidence_summary="ok",
                    missing_evidence=[],
                    followup_tasks=[],
                ),
                followups=[],
            ),
            "T4": orchestrator._build_skipped_task_outcome(  # pylint: disable=protected-access
                task=trend,
                skip_status="skipped_time",
                reason="trend failed",
            ),
        }
        skipped = orchestrator._apply_dependency_skips(  # pylint: disable=protected-access
            tasks_by_id=tasks,
            outcomes_by_task_id=outcomes,
        )
        self.assertEqual(skipped, 0)
        self.assertEqual(citation.status, "pending")

    def test_retry_followups_respect_coverage_shape(self):
        orchestrator = ResearchAgentV5Orchestrator()
        snapshot = CoverageSnapshot(
            trend_coverage=0.0,
            source_coverage=0.0,
            findings_coverage=0.0,
            severity_coverage=0.0,
            financial_coverage=0.0,
            recency_coverage=0.0,
            geography_coverage=0.0,
        )
        self.assertFalse(orchestrator._coverage_sufficient(snapshot))  # pylint: disable=protected-access

    def test_sql_antipattern_blocked_before_execution(self):
        result = validate_and_normalize_sql(
            sql=(
                "SELECT STRING_AGG(DISTINCT f.finding_text, ' || ' ORDER BY f.id) "
                "FROM findings f"
            ),
            catalog=SchemaCatalog(tables={"findings": {"finding_text", "id"}}),
            row_limit_default=100,
            row_limit_hard_max=1000,
        )
        self.assertFalse(result.approved)
        self.assertTrue(any("string_agg" in reason.lower() for reason in result.reasons))

    def test_recoverable_sql_issues_get_extra_retry_budget(self):
        orchestrator = ResearchAgentV5Orchestrator()
        recoverable = orchestrator._shape_error_retry_limit(  # pylint: disable=protected-access
            "operator does not exist: character varying = integer"
        )
        non_recoverable = orchestrator._shape_error_retry_limit(  # pylint: disable=protected-access
            "syntax error at or near FROM"
        )
        self.assertEqual(recoverable, 3)
        self.assertEqual(non_recoverable, 2)

    def test_followup_recovery_tasks_detach_from_failed_parent(self):
        orchestrator = ResearchAgentV5Orchestrator()
        parent = ResearchTask(
            task_id="T2_extract_findings",
            depends_on=["T1_discover_reports"],
            task_kind="extraction",
            status="failed",
            priority=5,
            question="Extract findings",
            rationale="Need findings",
            coverage_dimension="findings",
        )
        followup = ResearchTask(
            task_id="T2_fix_sql_casts",
            task_kind="analysis",
            status="pending",
            priority=5,
            question="Fix the SQL join type mismatch by casting entity_anchors.entity_id to integer.",
            rationale="Repair the failed query.",
            coverage_dimension="findings",
        )
        normalized = orchestrator._normalize_followup_task(  # pylint: disable=protected-access
            parent_task=parent,
            followup=followup,
        )
        self.assertIsNone(normalized.parent_task_id)
        self.assertEqual(normalized.depends_on, ["T1_discover_reports"])

    def test_llm_loop_relevance_score_penalizes_incomplete_coverage(self):
        orchestrator = ResearchAgentV5Orchestrator()
        source_task = ResearchTask(
            task_id="T1",
            task_kind="discovery",
            status="completed",
            priority=1,
            question="discover?",
            rationale="discover",
            coverage_dimension="source",
        )
        findings_task = ResearchTask(
            task_id="T3",
            task_kind="extraction",
            status="completed",
            priority=1,
            question="findings?",
            rationale="findings",
            coverage_dimension="findings",
        )
        citation_task = ResearchTask(
            task_id="T6",
            task_kind="citation",
            status="skipped_time",
            priority=1,
            question="compile?",
            rationale="compile",
            coverage_dimension="findings",
        )
        outcomes = [
            TaskOutcome(
                task=source_task,
                question_result=QuestionResult(
                    question_id="T1",
                    hypothesis="h",
                    question="discover?",
                    status="adequate_answered",
                    best_relevance_score=94.38,
                    observations=["obs"],
                    matched_reports=[],
                    attempt_ids=[],
                    limitations=[],
                ),
                attempts=[],
                events=[],
                reflection=TaskReflectionOutput(
                    task_id="T1",
                    answered=True,
                    relevance_score=94.38,
                    evidence_summary="ok",
                    missing_evidence=[],
                    followup_tasks=[],
                ),
                followups=[],
            ),
            TaskOutcome(
                task=findings_task,
                question_result=QuestionResult(
                    question_id="T3",
                    hypothesis="h",
                    question="findings?",
                    status="adequate_answered",
                    best_relevance_score=85.0,
                    observations=["obs"],
                    matched_reports=[],
                    attempt_ids=[],
                    limitations=[],
                ),
                attempts=[],
                events=[],
                reflection=TaskReflectionOutput(
                    task_id="T3",
                    answered=True,
                    relevance_score=85.0,
                    evidence_summary="ok",
                    missing_evidence=[],
                    followup_tasks=[],
                ),
                followups=[],
            ),
        ]
        score = orchestrator._derive_report_relevance_score(  # pylint: disable=protected-access
            question_results=[outcome.question_result for outcome in outcomes],
            outcomes=outcomes,
            plan_obj=TaskPlanOutput(
                intent="i",
                tasks=[],
                coverage_targets=["trend", "source", "findings", "severity", "financial", "recency", "geography"],
            ),
            all_tasks=[source_task, findings_task, citation_task],
            mode="llm_loop",
        )
        self.assertLess(score, 55)

    def test_finalize_run_downgrades_incomplete_llm_loop_band(self):
        orchestrator = ResearchAgentV5Orchestrator()
        request = ResearchV5Request(
            query="Managed care Medicaid audits between 2022-03-05 and 2026-03-05",
            report_mode="brief",
            include_appendix=False,
        )
        source_task = ResearchTask(
            task_id="T1",
            task_kind="discovery",
            status="completed",
            priority=1,
            question="discover?",
            rationale="discover",
            coverage_dimension="source",
        )
        findings_task = ResearchTask(
            task_id="T3",
            task_kind="extraction",
            status="completed",
            priority=1,
            question="findings?",
            rationale="findings",
            coverage_dimension="findings",
        )
        severity_task = ResearchTask(
            task_id="T102",
            task_kind="analysis",
            status="completed",
            priority=2,
            question="severity?",
            rationale="severity",
            coverage_dimension="severity",
        )
        citation_task = ResearchTask(
            task_id="T6",
            task_kind="citation",
            status="skipped_time",
            priority=1,
            question="compile?",
            rationale="compile",
            coverage_dimension="findings",
        )
        matched_reports = [
            MatchedReportItem(report_id=40, title="Report 40", relevance_score=85.0),
            MatchedReportItem(report_id=118, title="Report 118", relevance_score=94.0),
        ]
        outcomes = []
        for task, score in ((source_task, 94.0), (findings_task, 85.0), (severity_task, 85.0)):
            outcomes.append(
                TaskOutcome(
                    task=task,
                    question_result=QuestionResult(
                        question_id=task.task_id,
                        hypothesis="h",
                        question=task.question,
                        status="adequate_answered",
                        best_relevance_score=score,
                        observations=["Grounded observation"],
                        matched_reports=matched_reports,
                        attempt_ids=[],
                        limitations=[],
                    ),
                    attempts=[],
                    events=[],
                    reflection=TaskReflectionOutput(
                        task_id=task.task_id,
                        answered=True,
                        relevance_score=score,
                        evidence_summary="ok",
                        missing_evidence=[],
                        followup_tasks=[],
                    ),
                    followups=[],
                )
            )
        finalized = orchestrator._finalize_run(  # pylint: disable=protected-access
            request=request,
            correlation_id="test-correlation",
            started=0.0,
            plan_obj=TaskPlanOutput(
                intent="intent",
                tasks=[source_task, findings_task, severity_task, citation_task],
                coverage_targets=["trend", "source", "findings", "severity", "financial", "recency", "geography"],
            ),
            events=[],
            question_results=[outcome.question_result for outcome in outcomes],
            attempts=[],
            outcomes=outcomes,
            budget=BudgetTracker(limit_usd=3.0, spent_estimated_usd=0.1),
            budget_stopped=False,
            budget_stop_reason=None,
            mode="llm_loop",
            iteration_count=1,
            task_count=4,
            ready_task_count_by_iteration=[],
            skipped_dependency_count=0,
            all_tasks=[source_task, findings_task, severity_task, citation_task],
        )
        self.assertEqual(finalized["response"].report_band, "sparse")
        self.assertLess(finalized["response"].report_relevance_score, 55)

    def test_writer_artifacts_sanitize_internal_titles(self):
        orchestrator = ResearchAgentV5Orchestrator()
        outline, sections, _claims = orchestrator._coerce_writer_artifacts(  # pylint: disable=protected-access
            writer_outline=["Run the SQL query to return candidate reports."],
            writer_sections=[
                {
                    "section_id": "S1",
                    "title": "Run the SQL query to return candidate reports.",
                    "summary": "Top match for task 'Q1' is report 10.",
                    "key_points": [],
                    "related_question_ids": ["Q1"],
                    "citation_ids": [],
                    "quote_ids": [],
                    "confidence": 0.8,
                }
            ],
            writer_claim_audit=[],
            question_results=[],
            claim_support=[],
        )
        self.assertEqual(outline, ["Finding 1"])
        self.assertEqual(sections[0].title, "Finding 1")
        self.assertEqual(sections[0].summary, "Evidence summary was limited.")


if __name__ == "__main__":
    unittest.main()
