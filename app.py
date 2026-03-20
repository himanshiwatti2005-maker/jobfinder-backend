from flask import Flask
from flask_cors import CORS
from flask_jwt_extended import JWTManager
from config import Config
from extensions import db, bcrypt
import os

def create_app():
    app = Flask(__name__)
    app.config.from_object(Config)

    # Init extensions
    db.init_app(app)
    bcrypt.init_app(app)
    CORS(app, origins="*", supports_credentials=True)
    JWTManager(app)

    # Register blueprints
    from routes.auth_routes import auth_bp
    from routes.profile_routes import profile_bp
    from routes.resume_routes import resume_bp
    from routes.match_routes import match_bp

    app.register_blueprint(auth_bp,    url_prefix='/api/auth')
    app.register_blueprint(profile_bp, url_prefix='/api/profile')
    app.register_blueprint(resume_bp,  url_prefix='/api/resume')
    app.register_blueprint(match_bp,   url_prefix='/api/match')

    # Create DB tables + upload folder
    with app.app_context():
        db.create_all()
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

    @app.get('/')
    def health():
        return {'status': 'JobFinder AI backend running ✅'}

    return app

if __name__ == '__main__':
    app = create_app()
    app.run(debug=True, port=5000)
