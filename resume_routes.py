import os, json
import pandas as pd
from flask import Blueprint, request, jsonify, current_app
from flask_jwt_extended import jwt_required, get_jwt_identity
from werkzeug.utils import secure_filename
from extensions import db
from models import ResumeUpload, JobUpload

resume_bp = Blueprint('resume', __name__)

ALLOWED = {'csv'}

def allowed(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED


# ── Resume dataset ────────────────────────────────────────────────

@resume_bp.post('/upload')
@jwt_required()
def upload_resume_dataset():
    if 'file' not in request.files:
        return jsonify({'message': 'No file provided'}), 400

    file = request.files['file']
    if not file.filename or not allowed(file.filename):
        return jsonify({'message': 'Only CSV files are allowed'}), 400

    user_id = int(get_jwt_identity())
    filename = secure_filename(file.filename)
    save_dir = os.path.join(current_app.config['UPLOAD_FOLDER'], str(user_id))
    os.makedirs(save_dir, exist_ok=True)
    filepath = os.path.join(save_dir, f'resume_{filename}')
    file.save(filepath)

    # Quick read for metadata
    try:
        df = pd.read_csv(filepath, on_bad_lines='skip')
        row_count = len(df)
        columns   = list(df.columns)
    except Exception as e:
        return jsonify({'message': f'Could not read CSV: {str(e)}'}), 400

    record = ResumeUpload(
        user_id=user_id,
        filename=filename,
        filepath=filepath,
        row_count=row_count,
        columns=json.dumps(columns)
    )
    db.session.add(record)
    db.session.commit()
    return jsonify({'message': 'Resume dataset uploaded', 'dataset': record.to_dict()}), 201


@resume_bp.get('/list')
@jwt_required()
def list_resume_datasets():
    user_id = int(get_jwt_identity())
    records = ResumeUpload.query.filter_by(user_id=user_id).order_by(ResumeUpload.uploaded_at.desc()).all()
    return jsonify([r.to_dict() for r in records]), 200


@resume_bp.get('/preview/<int:dataset_id>')
@jwt_required()
def preview_resume_dataset(dataset_id):
    user_id = int(get_jwt_identity())
    record  = ResumeUpload.query.filter_by(id=dataset_id, user_id=user_id).first()
    if not record:
        return jsonify({'message': 'Dataset not found'}), 404
    df = pd.read_csv(record.filepath, on_bad_lines='skip').head(10)
    return jsonify({'columns': list(df.columns), 'rows': df.fillna('').to_dict(orient='records')}), 200


@resume_bp.delete('/<int:dataset_id>')
@jwt_required()
def delete_resume_dataset(dataset_id):
    user_id = int(get_jwt_identity())
    record  = ResumeUpload.query.filter_by(id=dataset_id, user_id=user_id).first()
    if not record:
        return jsonify({'message': 'Dataset not found'}), 404
    if os.path.exists(record.filepath):
        os.remove(record.filepath)
    db.session.delete(record)
    db.session.commit()
    return jsonify({'message': 'Deleted'}), 200


# ── Job dataset ───────────────────────────────────────────────────

@resume_bp.post('/job/upload')
@jwt_required()
def upload_job_dataset():
    if 'file' not in request.files:
        return jsonify({'message': 'No file provided'}), 400

    file = request.files['file']
    if not file.filename or not allowed(file.filename):
        return jsonify({'message': 'Only CSV files are allowed'}), 400

    user_id = int(get_jwt_identity())
    filename = secure_filename(file.filename)
    save_dir = os.path.join(current_app.config['UPLOAD_FOLDER'], str(user_id))
    os.makedirs(save_dir, exist_ok=True)
    filepath = os.path.join(save_dir, f'job_{filename}')
    file.save(filepath)

    try:
        df = pd.read_csv(filepath, on_bad_lines='skip')
        row_count = len(df)
        columns   = list(df.columns)
    except Exception as e:
        return jsonify({'message': f'Could not read CSV: {str(e)}'}), 400

    record = JobUpload(
        user_id=user_id,
        filename=filename,
        filepath=filepath,
        row_count=row_count,
        columns=json.dumps(columns)
    )
    db.session.add(record)
    db.session.commit()
    return jsonify({'message': 'Job dataset uploaded', 'dataset': record.to_dict()}), 201


@resume_bp.get('/job/list')
@jwt_required()
def list_job_datasets():
    user_id = int(get_jwt_identity())
    records = JobUpload.query.filter_by(user_id=user_id).order_by(JobUpload.uploaded_at.desc()).all()
    return jsonify([r.to_dict() for r in records]), 200


@resume_bp.get('/job/preview/<int:dataset_id>')
@jwt_required()
def preview_job_dataset(dataset_id):
    user_id = int(get_jwt_identity())
    record  = JobUpload.query.filter_by(id=dataset_id, user_id=user_id).first()
    if not record:
        return jsonify({'message': 'Dataset not found'}), 404
    df = pd.read_csv(record.filepath, on_bad_lines='skip').head(10)
    return jsonify({'columns': list(df.columns), 'rows': df.fillna('').to_dict(orient='records')}), 200
