"""Keyword API routes blueprint for keyword and mapping management."""
import logging
from flask import Blueprint, request, jsonify
from app import db
from models import (
    Report, Keyword, KeywordMapping, report_keywords_association
)
from sqlalchemy import func
from utils.report_visibility import active_report_filter

keyword_api_bp = Blueprint('keyword_api', __name__)

@keyword_api_bp.route('/api/popular-keywords')
def api_popular_keywords():
    """API endpoint to get the 25 most popular keywords with report counts"""
    try:
        # Get distinct canonical keywords with their report counts (exclude hidden)
        popular_keywords = db.session.query(
            KeywordMapping.canonical_keyword,
            KeywordMapping.slug,
            func.sum(KeywordMapping.report_count).label('total_reports')
        ).filter(
            KeywordMapping.hidden == False
        ).group_by(
            KeywordMapping.canonical_keyword, 
            KeywordMapping.slug
        ).order_by(
            func.sum(KeywordMapping.report_count).desc()
        ).limit(25).all()
        
        # Convert to JSON format
        keywords_data = []
        for keyword in popular_keywords:
            keywords_data.append({
                'canonical_keyword': keyword.canonical_keyword,
                'slug': keyword.slug,
                'report_count': keyword.total_reports or 0
            })
        
        return jsonify({
            'success': True,
            'popular_keywords': keywords_data,
            'count': len(keywords_data)
        })
        
    except Exception as e:
        logging.error(f"Error fetching popular keywords: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@keyword_api_bp.route('/api/mapping-review/unmatched')
def api_unmatched_keywords():
    """API endpoint to get keywords without mappings (excluding those with hidden mappings)"""
    try:
        # Find keywords that exist in reports but have no mapping (or only hidden mappings)
        unmatched = db.session.query(
            Keyword.keyword_text,
            func.count(Report.id).label('report_count')
        ).join(
            report_keywords_association, Keyword.id == report_keywords_association.c.keyword_id
        ).join(
            Report, report_keywords_association.c.report_id == Report.id
        ).outerjoin(
            KeywordMapping, db.and_(
                func.lower(Keyword.keyword_text) == func.lower(KeywordMapping.variation),
                KeywordMapping.hidden == False
            )
        ).filter(
            active_report_filter(Report),
            KeywordMapping.id.is_(None)
        ).group_by(
            Keyword.keyword_text
        ).order_by(
            func.count(Report.id).desc()
        ).all()
        
        # Convert to JSON format
        unmatched_data = []
        for keyword in unmatched:
            unmatched_data.append({
                'keyword_text': keyword.text,
                'report_count': keyword.report_count
            })
        
        return jsonify({
            'success': True,
            'unmatched_keywords': unmatched_data,
            'count': len(unmatched_data)
        })
        
    except Exception as e:
        logging.error(f"Error fetching unmatched keywords: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@keyword_api_bp.route('/api/mapping-review/mappings')
def api_keyword_mappings():
    """API endpoint to get all keyword mappings with pagination and search"""
    try:
        page = int(request.args.get('page', 1))
        per_page = int(request.args.get('per_page', 50))
        search = request.args.get('search', '').strip()
        include_hidden = request.args.get('include_hidden', 'false').lower() == 'true'
        
        query = KeywordMapping.query
        
        # Filter by hidden status
        if not include_hidden:
            query = query.filter(KeywordMapping.hidden == False)
        
        # Apply search filter if provided
        if search:
            search_filter = f"%{search}%"
            query = query.filter(
                db.or_(
                    KeywordMapping.canonical_keyword.ilike(search_filter),
                    KeywordMapping.variation.ilike(search_filter),
                    KeywordMapping.slug.ilike(search_filter)
                )
            )
        
        # Get paginated results
        mappings = query.order_by(
            KeywordMapping.report_count.desc(),
            KeywordMapping.canonical_keyword
        ).paginate(
            page=page, 
            per_page=per_page,
            error_out=False
        )
        
        # Convert to JSON format
        mappings_data = []
        for mapping in mappings.items:
            mappings_data.append({
                'id': mapping.id,
                'canonical_keyword': mapping.canonical_keyword,
                'slug': mapping.slug,
                'variation': mapping.variation,
                'report_count': mapping.report_count or 0,
                'hidden': mapping.hidden
            })
        
        return jsonify({
            'success': True,
            'mappings': mappings_data,
            'pagination': {
                'page': mappings.page,
                'pages': mappings.pages,
                'per_page': mappings.per_page,
                'total': mappings.total,
                'has_prev': mappings.has_prev,
                'has_next': mappings.has_next
            }
        })
        
    except Exception as e:
        logging.error(f"Error fetching keyword mappings: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@keyword_api_bp.route('/api/mapping-review/mapping', methods=['POST'])
def api_create_mapping():
    """API endpoint to create new keyword mapping"""
    try:
        data = request.get_json()
        
        # Validate required fields
        canonical_keyword = data.get('canonical_keyword', '').strip()
        variation = data.get('variation', '').strip()
        
        if not canonical_keyword or not variation:
            return jsonify({
                'success': False,
                'error': 'canonical_keyword and variation are required'
            }), 400
        
        # Generate slug from canonical keyword if not provided
        slug = data.get('slug', '').strip()
        if not slug:
            slug = canonical_keyword.lower().replace(' ', '-').replace('&', 'and')
            # Remove special characters
            slug = ''.join(c if c.isalnum() or c == '-' else '-' for c in slug)
            # Clean up multiple dashes
            slug = '-'.join(filter(None, slug.split('-')))
        
        # Check if mapping already exists for this variation
        existing = KeywordMapping.query.filter(
            func.lower(KeywordMapping.variation) == func.lower(variation)
        ).first()
        
        if existing:
            return jsonify({
                'success': False,
                'error': f'Mapping already exists for variation: {variation}'
            }), 409
        
        # Create new mapping
        new_mapping = KeywordMapping(
            canonical_keyword=canonical_keyword,
            slug=slug,
            variation=variation,
            report_count=0,
            hidden=False
        )
        
        db.session.add(new_mapping)
        db.session.commit()
        
        return jsonify({
            'success': True,
            'mapping': {
                'id': new_mapping.id,
                'canonical_keyword': new_mapping.canonical_keyword,
                'slug': new_mapping.slug,
                'variation': new_mapping.variation,
                'report_count': new_mapping.report_count,
                'hidden': new_mapping.hidden
            }
        }), 201
        
    except Exception as e:
        db.session.rollback()
        logging.error(f"Error creating keyword mapping: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@keyword_api_bp.route('/api/mapping-review/mapping/<int:mapping_id>', methods=['PUT'])
def api_update_mapping(mapping_id):
    """API endpoint to update existing keyword mapping"""
    try:
        mapping = KeywordMapping.query.get_or_404(mapping_id)
        data = request.get_json()
        
        # Update fields if provided
        if 'canonical_keyword' in data:
            canonical_keyword = data['canonical_keyword'].strip()
            if canonical_keyword:
                mapping.canonical_keyword = canonical_keyword
        
        if 'slug' in data:
            slug = data['slug'].strip()
            if slug:
                mapping.slug = slug
        
        if 'variation' in data:
            variation = data['variation'].strip()
            if variation:
                # Check for duplicate variation
                existing = KeywordMapping.query.filter(
                    func.lower(KeywordMapping.variation) == func.lower(variation),
                    KeywordMapping.id != mapping_id
                ).first()
                
                if existing:
                    return jsonify({
                        'success': False,
                        'error': f'Another mapping already exists for variation: {variation}'
                    }), 409
                
                mapping.variation = variation
        
        if 'hidden' in data:
            mapping.hidden = bool(data['hidden'])
        
        # Save changes
        db.session.commit()
        
        return jsonify({
            'success': True,
            'mapping': {
                'id': mapping.id,
                'canonical_keyword': mapping.canonical_keyword,
                'slug': mapping.slug,
                'variation': mapping.variation,
                'report_count': mapping.report_count,
                'hidden': mapping.hidden
            }
        })
        
    except Exception as e:
        db.session.rollback()
        logging.error(f"Error updating keyword mapping {mapping_id}: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@keyword_api_bp.route('/api/mapping-review/mapping/<int:mapping_id>', methods=['DELETE'])
def api_delete_mapping(mapping_id):
    """API endpoint to delete keyword mapping"""
    try:
        mapping = KeywordMapping.query.get_or_404(mapping_id)
        
        db.session.delete(mapping)
        db.session.commit()
        
        return jsonify({
            'success': True,
            'message': f'Mapping for "{mapping.variation}" deleted successfully'
        })
        
    except Exception as e:
        db.session.rollback()
        logging.error(f"Error deleting keyword mapping {mapping_id}: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@keyword_api_bp.route('/api/mapping-review/mapping/<int:mapping_id>/toggle-visibility', methods=['PUT'])
def api_toggle_mapping_visibility(mapping_id):
    """API endpoint to toggle keyword mapping visibility"""
    try:
        mapping = KeywordMapping.query.get_or_404(mapping_id)
        
        # Toggle hidden status
        mapping.hidden = not mapping.hidden
        db.session.commit()
        
        action = "hidden" if mapping.hidden else "visible"
        
        return jsonify({
            'success': True,
            'message': f'Mapping is now {action}',
            'hidden': mapping.hidden,
            'mapping': {
                'id': mapping.id,
                'canonical_keyword': mapping.canonical_keyword,
                'slug': mapping.slug,
                'variation': mapping.variation,
                'report_count': mapping.report_count,
                'hidden': mapping.hidden
            }
        })
        
    except Exception as e:
        db.session.rollback()
        logging.error(f"Error toggling visibility for mapping {mapping_id}: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@keyword_api_bp.route('/api/mapping-review/refresh-counts', methods=['POST'])
def api_refresh_report_counts():
    """API endpoint to refresh report counts for all keyword mappings"""
    try:
        # Get all mappings
        mappings = KeywordMapping.query.all()
        updated_count = 0
        
        for mapping in mappings:
            # Count reports that have this keyword variation (exclude hidden reports)
            report_count = db.session.query(Report).join(
                report_keywords_association, Report.id == report_keywords_association.c.report_id
            ).join(
                Keyword, report_keywords_association.c.keyword_id == Keyword.id
            ).filter(
                func.lower(Keyword.keyword_text) == func.lower(mapping.variation),
                active_report_filter(Report)
            ).count()
            
            # Update if different
            if mapping.report_count != report_count:
                mapping.report_count = report_count
                updated_count += 1
        
        # Save all changes
        db.session.commit()
        
        return jsonify({
            'success': True,
            'message': f'Updated report counts for {updated_count} mappings',
            'total_mappings': len(mappings),
            'updated_mappings': updated_count
        })
        
    except Exception as e:
        db.session.rollback()
        logging.error(f"Error refreshing report counts: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500
