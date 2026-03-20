from extensions import db
from datetime import datetime

class User(db.Model):
    __tablename__ = 'users'

    id         = db.Column(db.Integer, primary_key=True)
    name       = db.Column(db.String(120), nullable=False)
    email      = db.Column(db.String(200), unique=True, nullable=False)
    password   = db.Column(db.String(200), nullable=False)
    location   = db.Column(db.String(200))
    phone      = db.Column(db.String(30))
    skills     = db.Column(db.Text, default='[]')    # JSON list stored as string
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    # Relationships
    resumes    = db.relationship('ResumeUpload', backref='user', lazy=True, cascade='all,delete')
    jobs       = db.relationship('JobUpload',    backref='user', lazy=True, cascade='all,delete')
    matches    = db.relationship('MatchResult',  backref='user', lazy=True, cascade='all,delete')

    def to_dict(self):
        import json
        return {
            'id':       self.id,
            'name':     self.name,
            'email':    self.email,
            'location': self.location,
            'phone':    self.phone,
            'skills':   json.loads(self.skills) if self.skills else [],
        }


class ResumeUpload(db.Model):
    __tablename__ = 'resume_uploads'

    id          = db.Column(db.Integer, primary_key=True)
    user_id     = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    filename    = db.Column(db.String(300), nullable=False)
    filepath    = db.Column(db.String(500), nullable=False)
    row_count   = db.Column(db.Integer, default=0)
    columns     = db.Column(db.Text)   # JSON list
    uploaded_at = db.Column(db.DateTime, default=datetime.utcnow)

    def to_dict(self):
        import json
        return {
            'id':          self.id,
            'filename':    self.filename,
            'row_count':   self.row_count,
            'columns':     json.loads(self.columns) if self.columns else [],
            'uploaded_at': self.uploaded_at.isoformat(),
        }


class JobUpload(db.Model):
    __tablename__ = 'job_uploads'

    id          = db.Column(db.Integer, primary_key=True)
    user_id     = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    filename    = db.Column(db.String(300), nullable=False)
    filepath    = db.Column(db.String(500), nullable=False)
    row_count   = db.Column(db.Integer, default=0)
    columns     = db.Column(db.Text)
    uploaded_at = db.Column(db.DateTime, default=datetime.utcnow)

    def to_dict(self):
        import json
        return {
            'id':          self.id,
            'filename':    self.filename,
            'row_count':   self.row_count,
            'columns':     json.loads(self.columns) if self.columns else [],
            'uploaded_at': self.uploaded_at.isoformat(),
        }


class MatchResult(db.Model):
    __tablename__ = 'match_results'

    id              = db.Column(db.Integer, primary_key=True)
    user_id         = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    resume_upload_id= db.Column(db.Integer, db.ForeignKey('resume_uploads.id'))
    job_upload_id   = db.Column(db.Integer, db.ForeignKey('job_uploads.id'))
    results_json    = db.Column(db.Text)     # full ranked results
    summary_json    = db.Column(db.Text)     # stats summary
    total_matches   = db.Column(db.Integer, default=0)
    created_at      = db.Column(db.DateTime, default=datetime.utcnow)

    def to_dict(self):
        import json
        return {
            'id':            self.id,
            'resume_upload_id': self.resume_upload_id,
            'job_upload_id': self.job_upload_id,
            'total_matches': self.total_matches,
            'summary':       json.loads(self.summary_json) if self.summary_json else {},
            'created_at':    self.created_at.isoformat(),
        }
