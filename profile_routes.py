import json
from flask import Blueprint, request, jsonify
from flask_jwt_extended import jwt_required, get_jwt_identity
from extensions import db, bcrypt
from models import User

profile_bp = Blueprint('profile', __name__)


@profile_bp.get('/')
@jwt_required()
def get_profile():
    user = User.query.get(int(get_jwt_identity()))
    if not user:
        return jsonify({'message': 'User not found'}), 404
    return jsonify(user.to_dict()), 200


@profile_bp.put('/')
@jwt_required()
def update_profile():
    user = User.query.get(int(get_jwt_identity()))
    if not user:
        return jsonify({'message': 'User not found'}), 404

    data = request.get_json()
    user.name     = data.get('name', user.name)
    user.location = data.get('location', user.location)
    user.phone    = data.get('phone', user.phone)

    if 'skills' in data:
        user.skills = json.dumps(data['skills'])

    if data.get('password'):
        user.password = bcrypt.generate_password_hash(data['password']).decode('utf-8')

    db.session.commit()
    return jsonify(user.to_dict()), 200


@profile_bp.post('/skills')
@jwt_required()
def add_skill():
    user = User.query.get(int(get_jwt_identity()))
    data = request.get_json()
    skill = (data.get('skill') or '').strip()
    if not skill:
        return jsonify({'message': 'Skill is required'}), 400

    skills = json.loads(user.skills) if user.skills else []
    if skill not in skills:
        skills.append(skill)
        user.skills = json.dumps(skills)
        db.session.commit()
    return jsonify({'skills': skills}), 200


@profile_bp.delete('/skills/<string:skill>')
@jwt_required()
def remove_skill(skill):
    user = User.query.get(int(get_jwt_identity()))
    skills = json.loads(user.skills) if user.skills else []
    skills = [s for s in skills if s != skill]
    user.skills = json.dumps(skills)
    db.session.commit()
    return jsonify({'skills': skills}), 200


@profile_bp.get('/completion')
@jwt_required()
def profile_completion():
    user = User.query.get(int(get_jwt_identity()))
    skills = json.loads(user.skills) if user.skills else []

    checks = {
        'personal_info': bool(user.name and user.email and user.location and user.phone),
        'skills':        len(skills) > 0,
        'resume':        len(user.resumes) > 0,
    }
    pct = int(sum(checks.values()) / len(checks) * 100)
    return jsonify({'completion': pct, 'checks': checks}), 200
