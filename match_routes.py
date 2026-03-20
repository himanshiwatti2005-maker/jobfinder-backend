import json
from flask import Blueprint, request, jsonify
from flask_jwt_extended import jwt_required, get_jwt_identity
from extensions import db
from models import ResumeUpload, JobUpload, MatchResult
from ml_engine import run_matching

match_bp = Blueprint('match', __name__)


@match_bp.post('/run')
@jwt_required()
def run_match():
    """
    Body: { "resume_dataset_id": 1, "job_dataset_id": 1, "top_k": 5 }
    Runs the full ML pipeline and stores results.
    """
    user_id = int(get_jwt_identity())
    data    = request.get_json()

    resume_id = data.get('resume_dataset_id')
    job_id    = data.get('job_dataset_id')
    top_k     = int(data.get('top_k', 5))

    if not resume_id or not job_id:
        return jsonify({'message': 'resume_dataset_id and job_dataset_id are required'}), 400

    resume_rec = ResumeUpload.query.filter_by(id=resume_id, user_id=user_id).first()
    job_rec    = JobUpload.query.filter_by(id=job_id, user_id=user_id).first()

    if not resume_rec or not job_rec:
        return jsonify({'message': 'Dataset not found or not yours'}), 404

    try:
        output = run_matching(resume_rec.filepath, job_rec.filepath, top_k=top_k)
    except Exception as e:
        return jsonify({'message': f'Matching failed: {str(e)}'}), 500

    # Persist results
    match_record = MatchResult(
        user_id          = user_id,
        resume_upload_id = resume_id,
        job_upload_id    = job_id,
        results_json     = json.dumps(output['results']),
        summary_json     = json.dumps(output['summary']),
        total_matches    = output['summary']['total_matches'],
    )
    db.session.add(match_record)
    db.session.commit()

    return jsonify({
        'match_id': match_record.id,
        'summary':  output['summary'],
        'grouped':  output['grouped'],
        'results':  output['results'],
    }), 200


@match_bp.get('/history')
@jwt_required()
def match_history():
    user_id = int(get_jwt_identity())
    records = MatchResult.query.filter_by(user_id=user_id)\
                               .order_by(MatchResult.created_at.desc()).all()
    return jsonify([r.to_dict() for r in records]), 200


@match_bp.get('/<int:match_id>')
@jwt_required()
def get_match(match_id):
    user_id = int(get_jwt_identity())
    record  = MatchResult.query.filter_by(id=match_id, user_id=user_id).first()
    if not record:
        return jsonify({'message': 'Match result not found'}), 404

    data = record.to_dict()
    data['results'] = json.loads(record.results_json) if record.results_json else []
    return jsonify(data), 200


@match_bp.get('/stats/overview')
@jwt_required()
def stats_overview():
    """Returns stats for the dashboard overview page."""
    user_id = int(get_jwt_identity())
    records = MatchResult.query.filter_by(user_id=user_id).all()

    total_matches = sum(r.total_matches for r in records)
    total_runs    = len(records)

    return jsonify({
        'job_matches':    total_matches,
        'applications':   total_runs,
        'profile_views':  0,
        'response_rate':  0,
    }), 200
