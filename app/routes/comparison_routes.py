"""Comparison routes blueprint for parser and chunking comparisons."""
import io
import json
import logging
import traceback
from flask import Blueprint, render_template, request, redirect, url_for, flash, jsonify, current_app
from werkzeug.utils import secure_filename
from app import db
from models import Report, Chunk
from utils.parser_strategies import ParsingStrategy, get_parser_function
from utils.comparison_storage import ComparisonStorage
from utils.chunking_strategies import ChunkingStrategy, get_chunker_function, calculate_chunk_statistics, count_tokens
from utils.chunking_storage import ChunkingComparisonStorage
from utils.ai_extraction import extract_data_with_openai

comparison_bp = Blueprint('comparison', __name__)

@comparison_bp.route('/compare-upload', methods=['GET'])
def compare_upload():
    """Page for uploading PDFs to compare parsing strategies"""
    parser_choices = ParsingStrategy.choices()
    return render_template('compare_upload.html', parser_choices=parser_choices)
    
@comparison_bp.route('/compare-process', methods=['POST'])
def compare_process():
    """Process uploaded PDF with selected parsers and store results"""
    # Check if files were uploaded
    if 'pdf_file' not in request.files:
        flash('No file selected', 'danger')
        return redirect(url_for('comparison.compare_upload'))
        
    pdf_file = request.files['pdf_file']
    
    # If no file was selected
    if pdf_file.filename == '':
        flash('No file selected', 'danger')
        return redirect(url_for('comparison.compare_upload'))
        
    # Check if the file is a PDF
    if pdf_file.filename and not pdf_file.filename.lower().endswith('.pdf'):
        flash('Only PDF files are allowed', 'danger')
        return redirect(url_for('comparison.compare_upload'))
        
    # Get parser selections
    parser_key_1 = request.form.get('parser_key_1')
    parser_key_2 = request.form.get('parser_key_2')
    
    # Check if parsers are selected
    if not parser_key_1 or not parser_key_2:
        flash('Please select two parsing strategies', 'danger')
        return redirect(url_for('comparison.compare_upload'))
    
    # Check if AI extraction is enabled
    run_ai_extraction = request.form.get('run_ai_extraction') == 'on'
    
    try:
        # Initialize response data
        comparison_data = {
            'filename': secure_filename(pdf_file.filename) if pdf_file.filename else "unknown.pdf",
            'parser_key_1': parser_key_1,
            'parser_key_2': parser_key_2,
            'parser_name_1': ParsingStrategy[parser_key_1].value if parser_key_1 in ParsingStrategy.__members__ else parser_key_1,
            'parser_name_2': ParsingStrategy[parser_key_2].value if parser_key_2 in ParsingStrategy.__members__ else parser_key_2,
            'raw_text_1': None,
            'raw_text_2': None,
            'structured_data_1': None,
            'structured_data_2': None,
            'ai_log_1': None,
            'ai_log_2': None,
            'error_1': None,
            'error_2': None,
            'run_ai_extraction': run_ai_extraction
        }
        
        # Process the file in memory
        pdf_content = pdf_file.read()
        
        # Create BytesIO object for the PDF content
        pdf_io_1 = io.BytesIO(pdf_content)
        pdf_io_2 = io.BytesIO(pdf_content)
        
        # Process with parser 1
        try:
            parser_func_1 = get_parser_function(parser_key_1)
            raw_text_1 = parser_func_1(pdf_io_1)
            comparison_data['raw_text_1'] = raw_text_1
            
            # If AI extraction is enabled, run it
            if run_ai_extraction:
                try:
                    api_key = current_app.config.get('OPENAI_API_KEY')
                    if not api_key:
                        comparison_data['error_1'] = "OpenAI API key not configured"
                    else:
                        report_data_1, ai_log_1 = extract_data_with_openai(raw_text_1, api_key)
                        comparison_data['structured_data_1'] = report_data_1.dict()
                        comparison_data['ai_log_1'] = ai_log_1.dict()
                except Exception as e:
                    logging.error(f"Error in AI extraction for parser 1: {e}")
                    comparison_data['error_1'] = f"AI extraction error: {str(e)}"
        except Exception as e:
            logging.error(f"Error in parser 1 ({parser_key_1}): {e}")
            comparison_data['error_1'] = str(e)
        
        # Process with parser 2
        try:
            parser_func_2 = get_parser_function(parser_key_2)
            raw_text_2 = parser_func_2(pdf_io_2)
            comparison_data['raw_text_2'] = raw_text_2
            
            # If AI extraction is enabled, run it
            if run_ai_extraction:
                try:
                    api_key = current_app.config.get('OPENAI_API_KEY')
                    if not api_key:
                        comparison_data['error_2'] = "OpenAI API key not configured"
                    else:
                        report_data_2, ai_log_2 = extract_data_with_openai(raw_text_2, api_key)
                        comparison_data['structured_data_2'] = report_data_2.dict()
                        comparison_data['ai_log_2'] = ai_log_2.dict()
                except Exception as e:
                    logging.error(f"Error in AI extraction for parser 2: {e}")
                    comparison_data['error_2'] = f"AI extraction error: {str(e)}"
        except Exception as e:
            logging.error(f"Error in parser 2 ({parser_key_2}): {e}")
            comparison_data['error_2'] = str(e)
        
        # Store comparison data
        storage = ComparisonStorage(current_app)
        comparison_id = storage.store_comparison(comparison_data)
        
        # Redirect to comparison review page
        return redirect(url_for('comparison.compare_review', comparison_id=comparison_id))
        
    except Exception as e:
        logging.error(f"Error processing PDF for comparison: {e}")
        logging.error(traceback.format_exc())
        flash(f'Error processing PDF: {str(e)}', 'danger')
        return redirect(url_for('comparison.compare_upload'))
        
@comparison_bp.route('/compare-review/<comparison_id>')
def compare_review(comparison_id):
    """Page for reviewing parser comparison results"""
    # Access stored comparison data
    storage = ComparisonStorage(current_app)
    comparison_data = storage.get_comparison(comparison_id)
    
    if not comparison_data:
        flash('Comparison data not found or expired', 'danger')
        return redirect(url_for('comparison.compare_upload'))
        
    return render_template('compare_review.html', 
                         comparison_id=comparison_id,
                         comparison_data=comparison_data)
                         
@comparison_bp.route('/api/comparison/<comparison_id>')
def get_comparison(comparison_id):
    """API endpoint for fetching comparison data"""
    storage = ComparisonStorage(current_app)
    comparison_data = storage.get_comparison(comparison_id)
    
    if not comparison_data:
        return jsonify({'error': 'Comparison data not found or expired'}), 404
        
    # We need to limit the size of the response
    # Let's create a copy with truncated raw text if it's too large
    response_data = dict(comparison_data)
    MAX_TEXT_LENGTH = 100000  # 100K characters max for JSON response
    
    if response_data.get('raw_text_1') and len(response_data['raw_text_1']) > MAX_TEXT_LENGTH:
        response_data['raw_text_1'] = response_data['raw_text_1'][:MAX_TEXT_LENGTH] + "\n\n[... truncated for display ...]"
    if response_data.get('raw_text_2') and len(response_data['raw_text_2']) > MAX_TEXT_LENGTH:
        response_data['raw_text_2'] = response_data['raw_text_2'][:MAX_TEXT_LENGTH] + "\n\n[... truncated for display ...]"
        
    return jsonify(response_data)
    
@comparison_bp.route('/api/comparison/<comparison_id>/export')
def export_comparison(comparison_id):
    """Export comparison data as JSON file"""
    storage = ComparisonStorage(current_app)
    comparison_data = storage.get_comparison(comparison_id)
    
    if not comparison_data:
        return jsonify({'error': 'Comparison data not found or expired'}), 404
        
    # Create a response with the full comparison data
    response = jsonify(comparison_data)
    filename = f"comparison_{comparison_id}_{comparison_data.get('filename', 'unknown')}.json"
    response.headers['Content-Disposition'] = f'attachment; filename="{filename}"'
    response.headers['Content-Type'] = 'application/json'
    
    return response

@comparison_bp.route('/compare-chunks/<report_id>')
def compare_chunks(report_id):
    """Display chunk comparison for a given report"""
    report = Report.query.get_or_404(report_id)
    
    # Get chunks for the report
    chunks = Chunk.query.filter_by(report_pk=report_id).all()
    
    return render_template('compare_chunks.html',
                         report=report,
                         chunks=chunks)

@comparison_bp.route('/process-chunks', methods=['POST'])
def process_chunks():
    """Process text with different chunking strategies"""
    try:
        data = request.get_json()
        text = data.get('text', '')
        strategy = data.get('strategy', 'recursive')
        
        # Define chunk parameters
        chunk_size = data.get('chunk_size', 1000)
        overlap = data.get('overlap', 100)
        
        # Get the appropriate chunking function
        chunker_func = get_chunker_function(strategy)
        
        # Generate chunks
        chunks = chunker_func(text, chunk_size=chunk_size, overlap=overlap)
        
        # Calculate statistics
        stats = calculate_chunk_statistics(chunks)
        
        # Format response
        response_data = {
            'chunks': chunks,
            'statistics': stats,
            'strategy': strategy,
            'parameters': {
                'chunk_size': chunk_size,
                'overlap': overlap
            }
        }
        
        return jsonify(response_data)
        
    except Exception as e:
        logging.error(f"Error processing chunks: {e}")
        return jsonify({'error': str(e)}), 500

@comparison_bp.route('/chunking-upload')
def chunking_upload():
    """Page for uploading PDFs to compare chunking strategies"""
    strategy_choices = ChunkingStrategy.choices()
    
    # Get existing reports that have been processed
    reports_with_text = Report.query.filter(Report.raw_text != None).all()
    
    return render_template('chunking_upload.html', 
                         strategy_choices=strategy_choices,
                         existing_reports=reports_with_text)

@comparison_bp.route('/chunking-process', methods=['POST'])
def chunking_process():
    """Process uploaded PDF or selected report with different chunking strategies"""
    try:
        # Determine if using existing report or new upload
        use_existing = request.form.get('use_existing_report') == 'true'
        
        if use_existing:
            # Get report ID
            report_id = request.form.get('report_id')
            if not report_id:
                flash('Please select a report', 'danger')
                return redirect(url_for('comparison.chunking_upload'))
                
            # Get report text
            report = Report.query.get_or_404(report_id)
            if not report.raw_text:
                flash('Selected report has no extracted text', 'danger')
                return redirect(url_for('comparison.chunking_upload'))
                
            text_to_chunk = report.raw_text
            filename = report.file_name
            
        else:
            # Handle file upload
            if 'pdf_file' not in request.files:
                flash('No file selected', 'danger')
                return redirect(url_for('comparison.chunking_upload'))
                
            pdf_file = request.files['pdf_file']
            
            if pdf_file.filename == '':
                flash('No file selected', 'danger')
                return redirect(url_for('comparison.chunking_upload'))
                
            # Check if the file is a PDF
            if pdf_file.filename and not pdf_file.filename.lower().endswith('.pdf'):
                flash('Only PDF files are allowed', 'danger')
                return redirect(url_for('comparison.chunking_upload'))
                
            # Extract text from PDF
            from utils.pdf_utils import extract_text_from_pdf_memory
            pdf_io = io.BytesIO(pdf_file.read())
            text_to_chunk = extract_text_from_pdf_memory(pdf_io)
            filename = secure_filename(pdf_file.filename) if pdf_file.filename else "unknown.pdf"
        
        # Get selected strategies
        strategies = []
        for i in range(1, 5):  # Support up to 4 strategies
            strategy_key = request.form.get(f'strategy_{i}')
            if strategy_key:
                strategies.append(strategy_key)
                
        if len(strategies) < 2:
            flash('Please select at least two chunking strategies', 'danger')
            return redirect(url_for('comparison.chunking_upload'))
        
        # Get chunking parameters
        chunk_size = int(request.form.get('chunk_size', 1000))
        overlap = int(request.form.get('overlap', 100))
        
        # Process with each strategy
        comparison_data = {
            'filename': filename,
            'text': text_to_chunk,
            'strategies': {},
            'chunk_size': chunk_size,
            'overlap': overlap
        }
        
        for strategy_key in strategies:
            try:
                # Get chunking function
                chunker_func = get_chunker_function(strategy_key)
                
                # Generate chunks
                chunks = chunker_func(text_to_chunk, chunk_size=chunk_size, overlap=overlap)
                
                # Calculate statistics
                stats = calculate_chunk_statistics(chunks)
                
                # Get strategy display name
                strategy_name = ChunkingStrategy[strategy_key].value if strategy_key in ChunkingStrategy.__members__ else strategy_key
                
                comparison_data['strategies'][strategy_key] = {
                    'name': strategy_name,
                    'chunks': chunks,
                    'statistics': stats
                }
                
            except Exception as e:
                logging.error(f"Error processing strategy {strategy_key}: {e}")
                comparison_data['strategies'][strategy_key] = {
                    'name': strategy_key,
                    'error': str(e)
                }
        
        # Store comparison data
        storage = ChunkingComparisonStorage(current_app)
        comparison_id = storage.store_comparison(comparison_data)
        
        # Redirect to comparison view
        return redirect(url_for('comparison.chunking_view', comparison_id=comparison_id))
        
    except Exception as e:
        logging.error(f"Error processing chunking comparison: {e}")
        logging.error(traceback.format_exc())
        flash(f'Error processing: {str(e)}', 'danger')
        return redirect(url_for('comparison.chunking_upload'))

@comparison_bp.route('/chunking-view/<comparison_id>')
def chunking_view(comparison_id):
    """View chunking comparison results"""
    # Get stored comparison data
    storage = ChunkingComparisonStorage(current_app)
    comparison_data = storage.get_comparison(comparison_id)
    
    if not comparison_data:
        flash('Comparison data not found or expired', 'danger')
        return redirect(url_for('comparison.chunking_upload'))
        
    return render_template('chunking_view.html',
                         comparison_id=comparison_id,
                         comparison_data=comparison_data)

@comparison_bp.route('/api/chunking/<comparison_id>')
def get_chunking_comparison(comparison_id):
    """API endpoint for fetching chunking comparison data"""
    storage = ChunkingComparisonStorage(current_app)
    comparison_data = storage.get_comparison(comparison_id)
    
    if not comparison_data:
        return jsonify({'error': 'Comparison data not found or expired'}), 404
        
    # Create a response with limited text for display
    response_data = dict(comparison_data)
    MAX_TEXT_LENGTH = 50000  # Limit text in API response
    
    if response_data.get('text') and len(response_data['text']) > MAX_TEXT_LENGTH:
        response_data['text'] = response_data['text'][:MAX_TEXT_LENGTH] + "\n\n[... truncated ...]"
    
    return jsonify(response_data)

@comparison_bp.route('/api/chunking/<comparison_id>/export/<strategy_key>')
def export_chunking_strategy(comparison_id, strategy_key):
    """Export chunks for a specific strategy as JSON"""
    storage = ChunkingComparisonStorage(current_app)
    comparison_data = storage.get_comparison(comparison_id)
    
    if not comparison_data:
        return jsonify({'error': 'Comparison data not found or expired'}), 404
        
    if strategy_key not in comparison_data.get('strategies', {}):
        return jsonify({'error': 'Strategy not found in comparison'}), 404
    
    strategy_data = comparison_data['strategies'][strategy_key]
    
    response = jsonify(strategy_data)
    filename = f"chunks_{comparison_id}_{strategy_key}.json"
    response.headers['Content-Disposition'] = f'attachment; filename="{filename}"'
    response.headers['Content-Type'] = 'application/json'
    
    return response