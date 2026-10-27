import logging
import json
from datetime import datetime
from flask import current_app
from app import db
from models import Report, Finding, Recommendation, Objective, GlossaryTerm, Keyword, AIProcessingLog
from utils.source_identity import assign_entity_source_uids


def check_duplicate_report(file_hash, filename):
    """
    Check if a report with the same file hash or filename already exists.
    
    Args:
        file_hash: SHA-256 hash of the file
        filename: Original filename of the report
        
    Returns:
        tuple: (is_duplicate, existing_report, reason, is_hidden)
    """
    # Check for exact content match (file hash) - including hidden reports
    existing_report = Report.query.filter_by(file_hash=file_hash).first()
    if existing_report:
        return (True, existing_report, "file_hash", existing_report.hidden)

    # Check for filename match (might be different content) - including hidden reports
    existing_report = Report.query.filter_by(
        original_filename=filename).first()
    if existing_report:
        return (True, existing_report, "filename", existing_report.hidden)

    return (False, None, None, False)


def save_report_to_db(report_data, file_metadata, ai_log):
    """
    Save a report and related data to the database in a transaction.
    
    Args:
        report_data: Extracted report data (ReportData object)
        file_metadata: Tuple of (filename, file_size, file_hash)
        ai_log: AI extraction log data (AIExtractionLog object)
        
    Returns:
        Report: The saved Report object
    """
    try:
        # Start a transaction
        filename, file_size, file_hash = file_metadata

        # Create a new Report object
        # Handle both attribute access (Pydantic) and dictionary access patterns
        is_dict = isinstance(report_data, dict)

        report = Report(
            report_title=report_data['report_title']
            if is_dict else report_data.report_title,
            audit_organization=report_data['audit_organization']
            if is_dict else report_data.audit_organization,
            publication_year=report_data['publication_year']
            if is_dict else report_data.publication_year,
            publication_month=report_data['publication_month']
            if is_dict else report_data.publication_month,
            publication_day=report_data['publication_day']
            if is_dict else report_data.publication_day,
            overall_conclusion=report_data['overall_conclusion']
            if is_dict else report_data.overall_conclusion,
            llm_insight=report_data['llm_insight']
            if is_dict else report_data.llm_insight,
            potential_objective_summary=report_data[
                'potential_objective_summary']
            if is_dict else report_data.potential_objective_summary,
            original_report_source_url=report_data['original_report_source_url']
            if is_dict else report_data.original_report_source_url,
            state=report_data['state'] if is_dict else report_data.state,
            audit_scope=report_data['audit_scope']
            if is_dict else report_data.audit_scope,
            original_filename=filename,
            file_hash=file_hash,
            pdf_storage_path="",  # Empty string as we no longer store PDFs
            file_size_bytes=file_size,
            status='published',
            processing_status='extracted')

        # Add the report to the session
        db.session.add(report)
        db.session.flush()  # Flush to get the report ID

        objective_texts = (
            report_data['objectives'] if is_dict else report_data.objectives
        )
        for obj_text, source_uid in zip(
            objective_texts,
            assign_entity_source_uids(report.source_uid, "objective", objective_texts),
        ):
            db.session.add(
                Objective(
                    report_id=report.id,
                    source_uid=source_uid,
                    objective_text=obj_text,
                )
            )

        finding_texts = report_data['findings'] if is_dict else report_data.findings
        for finding_text, source_uid in zip(
            finding_texts,
            assign_entity_source_uids(report.source_uid, "finding", finding_texts),
        ):
            db.session.add(
                Finding(
                    report_id=report.id,
                    source_uid=source_uid,
                    finding_text=finding_text,
                    financial_impact=None,
                )
            )

        recommendation_texts = (
            report_data['recommendations'] if is_dict else report_data.recommendations
        )
        for rec_text, source_uid in zip(
            recommendation_texts,
            assign_entity_source_uids(
                report.source_uid, "recommendation", recommendation_texts
            ),
        ):
            db.session.add(
                Recommendation(
                    report_id=report.id,
                    source_uid=source_uid,
                    recommendation_text=rec_text,
                )
            )

        # Add keywords - with many-to-many relationship
        if is_dict:
            keyword_texts = report_data['extracted_keywords']
        else:
            keyword_texts = report_data.extracted_keywords

        for kw_text in keyword_texts:
            # Check if keyword already exists
            keyword = Keyword.query.filter_by(keyword_text=kw_text).first()
            if not keyword:
                # Create new keyword if it doesn't exist
                keyword = Keyword()
                keyword.keyword_text = kw_text
                db.session.add(keyword)
                db.session.flush()  # Flush to get the keyword ID

            # Add keyword to report's keywords collection
            report.keywords.append(keyword)

        # Add AI processing log
        is_ai_log_dict = isinstance(ai_log, dict)

        ai_processing_log = AIProcessingLog()
        ai_processing_log.report_id = report.id
        ai_processing_log.model_name = ai_log[
            'model_name'] if is_ai_log_dict else ai_log.model_name
        ai_processing_log.input_tokens = ai_log[
            'input_tokens'] if is_ai_log_dict else ai_log.input_tokens
        ai_processing_log.output_tokens = ai_log[
            'output_tokens'] if is_ai_log_dict else ai_log.output_tokens
        ai_processing_log.total_tokens = ai_log[
            'total_tokens'] if is_ai_log_dict else ai_log.total_tokens
        ai_processing_log.input_cost = ai_log[
            'input_cost'] if is_ai_log_dict else ai_log.input_cost
        ai_processing_log.output_cost = ai_log[
            'output_cost'] if is_ai_log_dict else ai_log.output_cost
        ai_processing_log.total_cost = ai_log[
            'total_cost'] if is_ai_log_dict else ai_log.total_cost
        ai_processing_log.processing_time_ms = ai_log[
            'processing_time_ms'] if is_ai_log_dict else ai_log.processing_time_ms
        ai_processing_log.extraction_status = ai_log[
            'extraction_status'] if is_ai_log_dict else ai_log.extraction_status
        ai_processing_log.error_details = ai_log[
            'error_details'] if is_ai_log_dict and 'error_details' in ai_log else (
                ai_log.error_details if not is_ai_log_dict else None)
        db.session.add(ai_processing_log)

        # Commit the transaction
        db.session.commit()

        return report

    except Exception as e:
        # Rollback the transaction in case of error
        db.session.rollback()
        logging.error(f"Error saving report to database: {e}")
        raise ValueError(f"Failed to save report to database: {e}")


def update_report_in_db(report_id, updated_data):
    """
    Update an existing report with edited data.
    
    Args:
        report_id: ID of the report to update
        updated_data: Dictionary containing updated report data
        
    Returns:
        Report: The updated Report object
    """
    # Log the update attempt
    logging.info(f"Starting update of report ID {report_id}")

    try:
        # Validate input data
        if not updated_data:
            raise ValueError("No update data provided")

        # Start explicit transaction
        report = Report.query.get(report_id)
        if not report:
            raise ValueError(f"Report with ID {report_id} not found")

        # Update main report fields.
        # Support both:
        # - nested payload: {"report": {...}}
        # - flat payload from review form: {"report_title": "...", ...}
        editable_report_fields = {
            'report_title',
            'audit_organization',
            'publication_year',
            'publication_month',
            'publication_day',
            'overall_conclusion',
            'llm_insight',
            'potential_objective_summary',
            'original_report_source_url',
            'state',
            'audit_scope',
        }
        report_data = updated_data.get('report', {})
        if not report_data:
            report_data = {
                key: updated_data[key]
                for key in editable_report_fields
                if key in updated_data
            }

        if report_data:
            logging.info(f"Updating {len(report_data)} main report fields")
            for key, value in report_data.items():
                if key in editable_report_fields and hasattr(report, key):
                    setattr(report, key, value)
                    logging.debug(f"Updated field {key}")
                else:
                    logging.warning(f"Ignoring unknown field: {key}")

        # Update objectives (only if actually changed — the edit form always
        # submits every section, and rebuilding rows unnecessarily churns IDs)
        if 'objectives' in updated_data:
            objectives_data = updated_data['objectives']

            objective_texts = [
                item if isinstance(item, str) else item.get('objective_text', '')
                for item in objectives_data
            ]
            objective_texts = [item for item in objective_texts if item and item.strip()]

            existing_objective_texts = [
                o.objective_text
                for o in Objective.query.filter_by(report_id=report_id)
                .order_by(Objective.id).all()
            ]

            if objective_texts == existing_objective_texts:
                logging.debug("Objectives unchanged, leaving existing rows")
            else:
                logging.info(f"Updating {len(objective_texts)} objectives")
                deleted_count = Objective.query.filter_by(
                    report_id=report_id).delete()
                logging.debug(f"Deleted {deleted_count} existing objectives")

                for obj_text, source_uid in zip(
                    objective_texts,
                    assign_entity_source_uids(
                        report.source_uid, "objective", objective_texts
                    ),
                ):
                    db.session.add(
                        Objective(
                            report_id=report_id,
                            source_uid=source_uid,
                            objective_text=obj_text,
                        )
                    )

        # Update findings and recommendations together: recommendations
        # reference findings via related_finding_id (FK without ON DELETE),
        # so recommendations must be deleted before findings. Rebuilding
        # these rows also wipes enrichment data (severity scores, dollar
        # amounts, categories, finding links), so unchanged sections are
        # left untouched.
        finding_rows = None
        if 'findings' in updated_data:
            finding_rows = [
                {
                    "text": item if isinstance(item, str) else item.get('finding_text', ''),
                    "financial_impact": None
                    if isinstance(item, str)
                    else item.get('financial_impact'),
                }
                for item in updated_data['findings']
            ]
            finding_rows = [
                item for item in finding_rows if item["text"] and item["text"].strip()
            ]

        recommendation_texts = None
        if 'recommendations' in updated_data:
            recommendation_texts = [
                item if isinstance(item, str) else item.get('recommendation_text', '')
                for item in updated_data['recommendations']
            ]
            recommendation_texts = [
                item for item in recommendation_texts if item and item.strip()
            ]

        findings_changed = False
        existing_findings = []
        if finding_rows is not None:
            existing_findings = (
                Finding.query.filter_by(report_id=report_id)
                .order_by(Finding.id).all()
            )
            findings_changed = (
                [item["text"] for item in finding_rows]
                != [f.finding_text for f in existing_findings]
            )

        recommendations_changed = False
        if recommendation_texts is not None:
            existing_recommendation_texts = [
                r.recommendation_text
                for r in Recommendation.query.filter_by(report_id=report_id)
                .order_by(Recommendation.id).all()
            ]
            recommendations_changed = (
                recommendation_texts != existing_recommendation_texts
            )

        if recommendations_changed:
            logging.info(f"Updating {len(recommendation_texts)} recommendations")
            deleted_count = Recommendation.query.filter_by(
                report_id=report_id).delete()
            logging.debug(f"Deleted {deleted_count} existing recommendations")
        elif recommendation_texts is not None:
            logging.debug("Recommendations unchanged, leaving existing rows")

        if findings_changed:
            logging.info(f"Updating {len(finding_rows)} findings")

            if not recommendations_changed:
                # Surviving recommendations still point at the old findings;
                # clear the links so the finding delete passes FK checks.
                Recommendation.query.filter_by(report_id=report_id).update(
                    {'related_finding_id': None}
                )

            deleted_count = Finding.query.filter_by(
                report_id=report_id).delete()
            logging.debug(f"Deleted {deleted_count} existing findings")

            finding_source_uids = assign_entity_source_uids(
                report.source_uid,
                "finding",
                [item["text"] for item in finding_rows],
            )
            for item, source_uid in zip(finding_rows, finding_source_uids):
                db.session.add(
                    Finding(
                        report_id=report_id,
                        source_uid=source_uid,
                        finding_text=item["text"],
                        financial_impact=item["financial_impact"],
                    )
                )
        elif finding_rows is not None:
            logging.debug("Finding texts unchanged, leaving existing rows")
            # Still apply financial impact edits in place.
            for existing, item in zip(existing_findings, finding_rows):
                if (
                    item["financial_impact"] is not None
                    and existing.financial_impact != item["financial_impact"]
                ):
                    existing.financial_impact = item["financial_impact"]

        if recommendations_changed:
            for rec_text, source_uid in zip(
                recommendation_texts,
                assign_entity_source_uids(
                    report.source_uid, "recommendation", recommendation_texts
                ),
            ):
                db.session.add(
                    Recommendation(
                        report_id=report_id,
                        source_uid=source_uid,
                        recommendation_text=rec_text,
                    )
                )

        # Update glossary terms (rebuild only when actually changed)
        if 'glossary' in updated_data:
            glossary_rows = []
            seen_acronyms = set()
            for item in updated_data['glossary']:
                if not isinstance(item, dict):
                    continue
                acronym = (item.get('acronym') or '').strip()
                definition = (item.get('definition') or '').strip()
                if not acronym or not definition:
                    continue
                dedupe_key = acronym.upper()
                if dedupe_key in seen_acronyms:
                    continue
                seen_acronyms.add(dedupe_key)
                glossary_rows.append({
                    "acronym": acronym,
                    "definition": definition,
                    "source": item.get('source') or 'manual',
                })

            existing_glossary = (
                GlossaryTerm.query.filter_by(report_id=report_id)
                .order_by(GlossaryTerm.id).all()
            )
            existing_pairs = [(g.acronym, g.definition) for g in existing_glossary]
            new_pairs = [(g["acronym"], g["definition"]) for g in glossary_rows]

            if new_pairs == existing_pairs:
                logging.debug("Glossary unchanged, leaving existing rows")
            else:
                logging.info(f"Updating {len(glossary_rows)} glossary terms")
                GlossaryTerm.query.filter_by(report_id=report_id).delete()
                glossary_source_uids = assign_entity_source_uids(
                    report.source_uid,
                    "glossary_term",
                    [item["acronym"] for item in glossary_rows],
                )
                for item, source_uid in zip(glossary_rows, glossary_source_uids):
                    db.session.add(
                        GlossaryTerm(
                            report_id=report_id,
                            source_uid=source_uid,
                            acronym=item["acronym"],
                            definition=item["definition"],
                            source=item["source"],
                        )
                    )

        # Update keywords - with many-to-many relationship
        keywords_data = None
        if 'keywords' in updated_data:
            keywords_data = updated_data['keywords']
        elif 'extracted_keywords' in updated_data:
            keywords_data = updated_data['extracted_keywords']

        if keywords_data is not None:
            logging.info(f"Updating {len(keywords_data)} keywords")

            # Clear existing keyword associations
            report.keywords = []

            # Add updated keywords
            for kw_text in keywords_data:
                if kw_text and kw_text.strip():  # Skip empty keywords
                    # Check if keyword already exists
                    keyword = Keyword.query.filter_by(
                        keyword_text=kw_text.strip()).first()
                    if not keyword:
                        # Create new keyword if it doesn't exist
                        keyword = Keyword()
                        keyword.keyword_text = kw_text.strip()
                        db.session.add(keyword)
                        db.session.flush()  # Flush to get the keyword ID
                        logging.debug(
                            f"Created new keyword: {kw_text.strip()}")

                    # Add keyword to report's keywords collection
                    report.keywords.append(keyword)

        # Update timestamp
        report.updated_at = datetime.utcnow()

        # Commit the transaction
        db.session.commit()
        logging.info(f"Successfully updated report ID {report_id}")

        return report

    except Exception as e:
        # Rollback the transaction in case of error
        db.session.rollback()

        # Provide detailed error logging
        error_msg = f"Error updating report ID {report_id}: {str(e)}"
        logging.error(error_msg, exc_info=True)

        # Re-raise with user-friendly message
        if "constraint" in str(e).lower():
            raise ValueError(
                "Data validation failed. Please check your input and try again."
            )
        elif "not found" in str(e).lower():
            raise ValueError(f"Report with ID {report_id} was not found.")
        else:
            raise ValueError(f"Unable to save changes: {str(e)}")


def print_report_data(report_id=None, report=None):
    """
    Print the report data in a structured format to the console.
    
    Args:
        report_id: ID of the report to print (optional if report object is provided)
        report: Report object to print (optional if report_id is provided)
        
    Returns:
        None
    """
    try:
        # Get the report if only ID is provided
        if report is None and report_id is not None:
            report = Report.query.get(report_id)

        if report is None:
            logging.error("No report provided for printing")
            return

        # Create a structured representation
        report_dict = {
            "REPORT DETAILS": {
                "ID":
                report.id,
                "Title":
                report.report_title,
                "Audit Organization":
                report.audit_organization,
                "Publication Date":
                f"{report.publication_year}-{report.publication_month:02d}-{report.publication_day or 'N/A'}",
                "State":
                report.state,
                "Audit Scope":
                report.audit_scope,
                "File Details": {
                    "Original Filename": report.original_filename,
                    "File Size": f"{report.file_size_bytes:,} bytes",
                    "File Hash": report.file_hash
                },
                "Overall Conclusion":
                report.overall_conclusion,
                "AI Insight":
                report.llm_insight,
                "Potential Objective Summary":
                report.potential_objective_summary,
                "Original Report URL":
                report.original_report_source_url or "N/A",
                "Status":
                report.status,
                "Processing Status":
                report.processing_status,
                "Created":
                report.created_at.strftime("%Y-%m-%d %H:%M:%S")
                if report.created_at else "N/A",
                "Last Updated":
                report.updated_at.strftime("%Y-%m-%d %H:%M:%S")
                if report.updated_at else "N/A"
            },
            "OBJECTIVES": [],
            "FINDINGS": [],
            "RECOMMENDATIONS": [],
            "KEYWORDS": [],
            "AI PROCESSING LOGS": []
        }

        # Add objectives
        for obj in report.objectives:
            report_dict["OBJECTIVES"].append({
                "ID": obj.id,
                "Text": obj.objective_text
            })

        # Add findings
        for finding in report.findings:
            report_dict["FINDINGS"].append({
                "ID":
                finding.id,
                "Text":
                finding.finding_text,
                "Financial Impact":
                f"${finding.financial_impact:,.2f}"
                if finding.financial_impact else "N/A"
            })

        # Add recommendations
        for rec in report.recommendations:
            report_dict["RECOMMENDATIONS"].append({
                "ID":
                rec.id,
                "Text":
                rec.recommendation_text,
                "Related Finding ID":
                rec.related_finding_id or "N/A"
            })

        # Add keywords
        for kw in report.keywords:
            report_dict["KEYWORDS"].append(kw.keyword_text)

        # Add AI processing logs
        for log in report.ai_logs:
            report_dict["AI PROCESSING LOGS"].append({
                "ID":
                log.id,
                "Model":
                log.model_name,
                "Status":
                log.extraction_status,
                "Tokens":
                f"{log.total_tokens:,} ({log.input_tokens:,} in, {log.output_tokens:,} out)",
                "Cost":
                f"${log.total_cost:.6f}",
                "Processing Time":
                f"{log.processing_time_ms:,} ms",
                "Error":
                log.error_details or "None"
            })

        # Print the structured report
        print("\n" + "=" * 80)
        print(f"REPORT DATA FOR: {report.report_title}")
        print("=" * 80 + "\n")

        # Print the report in a nicely formatted way
        print(json.dumps(report_dict, indent=2))

        print("\n" + "=" * 80)
        print("END OF REPORT DATA")
        print("=" * 80 + "\n")

    except Exception as e:
        logging.error(f"Error printing report data: {e}")
        print(f"Error printing report data: {e}")
