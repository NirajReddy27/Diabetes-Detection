import os
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, g, redirect, render_template, request, session, url_for
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from werkzeug.security import check_password_hash, generate_password_hash

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / 'models' / 'best_diabetes_pipeline.pkl'
DB_PATH = BASE_DIR / 'app.db'

app = Flask(__name__)
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'diabetes-risk-secret-key')
app.config['DATABASE'] = str(DB_PATH)

try:
    model = joblib.load(MODEL_PATH)
except Exception:  # pragma: no cover
    model = None


def get_db():
    if 'db' not in g:
        conn = sqlite3.connect(app.config['DATABASE'])
        conn.row_factory = sqlite3.Row
        conn.execute('PRAGMA foreign_keys = ON')
        g.db = conn
    return g.db


@app.teardown_appcontext
def close_db(exception):
    db = g.pop('db', None)
    if db is not None:
        db.close()


def init_db():
    db = get_db()
    db.execute(
        '''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            gender TEXT,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
        '''
    )
    db.execute(
        '''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            glucose REAL NOT NULL,
            blood_pressure REAL NOT NULL,
            bmi REAL NOT NULL,
            age INTEGER NOT NULL,
            insulin REAL NOT NULL,
            risk_score REAL NOT NULL,
            risk_category TEXT NOT NULL,
            remarks TEXT,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
        '''
    )
    db.execute(
        '''
        CREATE TABLE IF NOT EXISTS reminders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            title TEXT NOT NULL,
            description TEXT,
            date TEXT NOT NULL,
            time TEXT NOT NULL,
            repeat TEXT NOT NULL DEFAULT 'Once',
            category TEXT NOT NULL,
            notification_enabled INTEGER NOT NULL DEFAULT 1,
            status TEXT NOT NULL DEFAULT 'Upcoming',
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
        '''
    )
    db.commit()


with app.app_context():
    init_db()


def login_required(view):
    def wrapped(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('login'))
        return view(*args, **kwargs)

    wrapped.__name__ = view.__name__
    return wrapped


def risk_category_from_score(score):
    if score <= 39:
        return 'LOW RISK'
    if score <= 69:
        return 'MODERATE RISK'
    return 'HIGH RISK'


def category_color(level):
    mapping = {
        'LOW RISK': '#16a34a',
        'MODERATE RISK': '#f59e0b',
        'HIGH RISK': '#dc2626',
    }
    return mapping.get(level, '#7c3aed')


def safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def user_predictions(user_id, limit=None, start_date=None, end_date=None):
    query = 'SELECT * FROM predictions WHERE user_id = ?'
    params = [user_id]
    if start_date:
        query += ' AND created_at >= ?'
        params.append(start_date)
    if end_date:
        query += ' AND created_at <= ?'
        params.append(end_date)
    query += ' ORDER BY created_at DESC'
    if limit:
        query += ' LIMIT ?'
        params.append(limit)
    rows = get_db().execute(query, params).fetchall()
    return [dict(row) for row in rows]


def get_user(user_id):
    row = get_db().execute('SELECT * FROM users WHERE id = ?', (user_id,)).fetchone()
    return dict(row) if row else None


def predict_risk(glucose, blood_pressure, bmi, age, insulin):
    if model is None:
        raise RuntimeError('Model is unavailable.')
    df = pd.DataFrame(
        [[glucose, blood_pressure, bmi, age, insulin]],
        columns=['Glucose', 'BloodPressure', 'BMI', 'Age', 'Insulin'],
    )
    for col in ['Glucose', 'BloodPressure', 'BMI', 'Insulin']:
        if df[col].iloc[0] == 0:
            df.at[0, col] = float('nan')
    probability = float(model.predict_proba(df)[0, 1])
    score = probability * 100
    category = risk_category_from_score(score)
    return {
        'probability': probability,
        'score': score,
        'category': category,
        'category_color': category_color(category),
    }


def generate_risk_trend_svg(predictions):
    if not predictions:
        return ''
    max_value = max(item['risk_score'] for item in predictions) if predictions else 100
    min_value = min(item['risk_score'] for item in predictions) if predictions else 0
    points = []
    width = 420
    height = 140
    for index, item in enumerate(predictions):
        x = 20 + (index * (width - 40)) / max(1, len(predictions) - 1)
        y = height - 20 - ((item['risk_score'] - min_value) / max(1, max_value - min_value + 1)) * (height - 40)
        points.append(f'{x:.1f},{y:.1f}')
    polyline = ' '.join(points)
    return f'''
    <svg viewBox="0 0 {width} {height}" width="100%" height="140" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <linearGradient id="trendFill" x1="0" x2="0" y1="0" y2="1">
          <stop offset="0%" stop-color="#7c3aed" stop-opacity="0.25"/>
          <stop offset="100%" stop-color="#7c3aed" stop-opacity="0.03"/>
        </linearGradient>
      </defs>
      <path d="M 20 {height-20} L {points[0]}" fill="none" stroke="transparent"/>
      <polyline points="{polyline}" fill="none" stroke="#7c3aed" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
      <polygon points="20,{height-20} {polyline} {width-20},{height-20}" fill="url(#trendFill)" opacity="0.8"/>
    </svg>
    '''


def data_line_chart_svg(values, color='#7c3aed', label='Value'):
    if not values:
        return '<div class="empty-inline">No data available</div>'
    width = 420
    height = 160
    max_value = max(values) if values else 100
    min_value = min(values) if values else 0
    span = max(1.0, max_value - min_value)
    points = []
    for idx, value in enumerate(values):
        x = 20 + (idx * (width - 40)) / max(1, len(values) - 1)
        y = height - 24 - ((value - min_value) / span) * (height - 40)
        points.append(f'{x:.1f},{y:.1f}')
    polyline = ' '.join(points)
    return f'''
    <svg viewBox="0 0 {width} {height}" width="100%" height="160" xmlns="http://www.w3.org/2000/svg">
      <polyline points="{polyline}" fill="none" stroke="{color}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
      <circle cx="{points[-1].split(',')[0]}" cy="{points[-1].split(',')[1]}" r="4" fill="{color}"/>
    </svg>
    '''


def date_filter_range(range_name, start_date=None, end_date=None):
    now = datetime.now()
    if range_name == '7':
        start = now - timedelta(days=7)
        end = now
    elif range_name == '30':
        start = now - timedelta(days=30)
        end = now
    elif range_name == '90':
        start = now - timedelta(days=90)
        end = now
    elif range_name == '365':
        start = now - timedelta(days=365)
        end = now
    elif range_name == 'custom' and start_date and end_date:
        start = datetime.fromisoformat(start_date)
        end = datetime.fromisoformat(end_date)
    else:
        start = None
        end = None
    return start, end


def build_analytics_insights(predictions):
    if len(predictions) < 2:
        return ['More assessments are needed to identify a meaningful trend.']
    most_recent = predictions[0]
    previous = predictions[1]
    insights = []
    if most_recent['glucose'] > previous['glucose']:
        insights.append('Your glucose has increased over the selected period.')
    elif most_recent['glucose'] < previous['glucose']:
        insights.append('Your glucose trend has improved compared with the previous assessment.')
    if most_recent['risk_score'] > previous['risk_score']:
        insights.append('Your risk score has increased compared with the previous assessment.')
    elif most_recent['risk_score'] < previous['risk_score']:
        insights.append('Your risk score has decreased compared with the previous assessment.')
    if not insights:
        insights.append('Your recent assessments remain relatively stable across the selected period.')
    return insights


def latest_prediction_for_user(user_id):
    rows = user_predictions(user_id, limit=1)
    return rows[0] if rows else None


def normalize_reminder_status(value):
    if value is None:
        return 'UPCOMING'
    value_str = str(value).strip().upper()
    if value_str in {'UPCOMING', 'COMPLETED', 'OVERDUE'}:
        return value_str
    if value_str == 'PENDING':
        return 'UPCOMING'
    return 'UPCOMING'


def compute_reminder_status(reminder):
    current_status = normalize_reminder_status(reminder.get('status'))
    if current_status == 'COMPLETED':
        return 'COMPLETED'

    try:
        scheduled = datetime.strptime(f"{reminder['date']} {reminder['time']}", '%Y-%m-%d %H:%M')
    except (TypeError, ValueError):
        return current_status or 'UPCOMING'

    if scheduled > datetime.now():
        return 'UPCOMING'
    return 'OVERDUE'


def get_recent_prediction_tips(predictions):
    if not predictions:
        return [
            'Start with a balanced routine: maintain regular meals, hydration, and daily movement.',
            'Use this assessment as a screening check and discuss persistent health concerns with a professional.'
        ]

    latest = predictions[0]
    tips = []

    if latest['glucose'] >= 140:
        tips.append('Your recent glucose readings are elevated. Focus on reducing sugary drinks and refined carbohydrates, and discuss persistent changes with a healthcare professional.')
    elif latest['glucose'] >= 100:
        tips.append('Your recent glucose is moderately elevated. Keep meals balanced and stay consistent with hydration and activity.')
    else:
        tips.append('Your recent glucose is stable. Continue healthy routines and keep monitoring over time.')

    if latest['bmi'] >= 30:
        tips.append('Your recent BMI trend suggests a need for balanced eating and regular physical activity to support long-term wellness.')
    elif latest['bmi'] >= 25:
        tips.append('Your BMI is trending upward. Small, sustainable food and movement changes can help maintain balance.')
    else:
        tips.append('Your BMI is in a healthier range. Maintain routine movement and balanced meals to keep it stable.')

    if latest['risk_score'] >= 70:
        tips.append('Your most recent risk score is high. Focus on consistency in diet, movement, and follow-up with a healthcare professional if needed.')
    elif latest['risk_score'] >= 40:
        tips.append('Your most recent risk score is moderate. Preventive habits and routine check-ins can help improve the trend.')
    else:
        tips.append('Your recent risk score is encouraging. Keep following your healthy routine and continue monitoring progress.')

    if len(predictions) >= 2:
        previous = predictions[1]
        if latest['glucose'] > previous['glucose'] and latest['risk_score'] > previous['risk_score']:
            tips.append('Your recent glucose and risk levels are climbing compared with your previous assessment. Consider a more structured wellness plan and routine follow-up.')
        elif latest['risk_score'] < previous['risk_score']:
            tips.append('Your recent risk trend is improving. Keep the same healthy habits and continue consistent follow-up.')

    deduped = []
    for tip in tips:
        if tip not in deduped:
            deduped.append(tip)
    return deduped[:4]


def build_pdf_report(title, sections):
    pdf_path = BASE_DIR / 'tmp_report.pdf'
    doc = SimpleDocTemplate(str(pdf_path), pagesize=letter)
    styles = getSampleStyleSheet()
    story = [Paragraph(title, styles['Title'])]
    for heading, content in sections:
        story.append(Spacer(1, 0.2 * inch))
        story.append(Paragraph(heading, styles['Heading2']))
        story.append(Paragraph(content, styles['BodyText']))
    doc.build(story)
    return pdf_path


def build_individual_report_pdf(user, prediction):
    """Build a professional individual diabetes risk assessment report."""
    pdf_path = BASE_DIR / 'tmp_individual_report.pdf'
    doc = SimpleDocTemplate(str(pdf_path), pagesize=letter, topMargin=0.5*inch, bottomMargin=0.5*inch)
    styles = getSampleStyleSheet()
    story = []
    
    # Header
    title_style = styles['Title']
    title_style.fontSize = 24
    title_style.textColor = colors.HexColor('#5437c5')
    story.append(Paragraph('Diabetes Report', title_style))
    
    subtitle_style = styles['Heading2']
    subtitle_style.fontSize = 16
    subtitle_style.textColor = colors.HexColor('#667085')
    story.append(Paragraph('Diabetes Risk Assessment', subtitle_style))
    story.append(Spacer(1, 0.3 * inch))
    
    # Patient Details Section
    story.append(Paragraph('PATIENT DETAILS', styles['Heading3']))
    patient_details = [
        ['Patient Name', user.get('full_name', 'N/A')],
        ['Age / Gender', f"{prediction['age']} Years / {user.get('gender', 'N/A')}"],
        ['Email', user.get('email', 'N/A')],
        ['Collection Date', prediction['created_at']],
        ['Report Type', 'Individual Report'],
    ]
    patient_table = Table(patient_details, colWidths=[2.5*inch, 3.5*inch])
    patient_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#f3efff')),
        ('TEXTCOLOR', (0, 0), (-1, -1), colors.HexColor('#1f2a44')),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
        ('TOPPADDING', (0, 0), (-1, -1), 10),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#e5e7eb')),
    ]))
    story.append(patient_table)
    story.append(Spacer(1, 0.3 * inch))
    
    # Health Parameters Section
    story.append(Paragraph('PATIENT HEALTH PARAMETERS', styles['Heading3']))
    
    # Determine risk color
    risk_color = '#16a34a' if prediction['risk_score'] <= 39 else '#f59e0b' if prediction['risk_score'] <= 69 else '#dc2626'
    
    health_data = [
        ['Parameter', 'Value'],
        ['Glucose (mg/dL)', str(prediction['glucose'])],
        ['Blood Pressure (mmHg)', str(prediction['blood_pressure'])],
        ['BMI (kg/m²)', str(prediction['bmi'])],
        ['Age (Years)', str(prediction['age'])],
        ['Insulin (µU/mL)', str(prediction['insulin'])],
        ['Predicted Diabetes Risk', f"{prediction['risk_score']:.1f}%"],
        ['Risk Level', prediction['risk_category']],
    ]
    
    health_table = Table(health_data, colWidths=[3*inch, 3*inch])
    
    # Style for risk rows
    health_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#f3efff')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.HexColor('#1f2a44')),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 10),
        ('TOPPADDING', (0, 0), (-1, -1), 10),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#e5e7eb')),
        ('BACKGROUND', (0, -2), (-1, -1), colors.HexColor(risk_color)),
        ('TEXTCOLOR', (0, -2), (-1, -1), colors.white),
        ('FONTNAME', (0, -2), (-1, -1), 'Helvetica-Bold'),
    ]))
    story.append(health_table)
    story.append(Spacer(1, 0.3 * inch))
    
    # Disclaimer
    story.append(Paragraph('IMPORTANT DISCLAIMER', styles['Heading3']))
    disclaimer_text = (
        'This report is generated by an AI/ML model for educational and risk-screening purposes only. '
        'It does not diagnose diabetes and should not be used as a substitute for professional medical advice, '
        'diagnosis, or treatment. Always consult a qualified healthcare professional for medical concerns.'
    )
    story.append(Paragraph(disclaimer_text, styles['BodyText']))
    story.append(Spacer(1, 0.15 * inch))
    
    # Generated time
    report_generated_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    story.append(Paragraph(f'Report generated on: {report_generated_time}', styles['Normal']))
    
    doc.build(story)
    return pdf_path


def calculate_trend(values):
    """Calculate trend from a list of values."""
    if len(values) < 2:
        return 'Stable / Insufficient data'
    
    recent_half = values[:len(values)//2]
    older_half = values[len(values)//2:]
    
    avg_recent = sum(recent_half) / len(recent_half) if recent_half else 0
    avg_older = sum(older_half) / len(older_half) if older_half else 0
    
    if avg_recent > avg_older * 1.05:
        return 'Increasing'
    elif avg_recent < avg_older * 0.95:
        return 'Decreasing'
    else:
        return 'Stable'


def build_overall_report_pdf(user, predictions):
    """Build a professional overall diabetes risk assessment report."""
    pdf_path = BASE_DIR / 'tmp_overall_report.pdf'
    doc = SimpleDocTemplate(str(pdf_path), pagesize=letter, topMargin=0.5*inch, bottomMargin=0.5*inch)
    styles = getSampleStyleSheet()
    story = []
    
    # Header
    title_style = styles['Title']
    title_style.fontSize = 24
    title_style.textColor = colors.HexColor('#5437c5')
    story.append(Paragraph('Diabetes Report', title_style))
    
    subtitle_style = styles['Heading2']
    subtitle_style.fontSize = 16
    subtitle_style.textColor = colors.HexColor('#667085')
    story.append(Paragraph('Overall Assessment Summary (All Reports)', subtitle_style))
    story.append(Spacer(1, 0.3 * inch))
    
    # Patient Details
    story.append(Paragraph('PATIENT DETAILS', styles['Heading3']))
    
    if predictions:
        from_date = min(p['created_at'] for p in predictions).split()[0]
        to_date = max(p['created_at'] for p in predictions).split()[0]
    else:
        from_date = to_date = 'N/A'
    
    patient_details = [
        ['Patient Name', user.get('full_name', 'N/A')],
        ['Age / Gender', f"{predictions[0]['age'] if predictions else 'N/A'} Years / {user.get('gender', 'N/A')}"],
        ['Email', user.get('email', 'N/A')],
        ['Collection Date (From)', from_date],
        ['Collection Date (To)', to_date],
        ['Report Type', 'Overall Summary Report'],
        ['Total Assessments', str(len(predictions))],
    ]
    
    patient_table = Table(patient_details, colWidths=[2.5*inch, 3.5*inch])
    patient_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#f3efff')),
        ('TEXTCOLOR', (0, 0), (-1, -1), colors.HexColor('#1f2a44')),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 10),
        ('TOPPADDING', (0, 0), (-1, -1), 10),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#e5e7eb')),
    ]))
    story.append(patient_table)
    story.append(Spacer(1, 0.3 * inch))
    
    # Overall Health Summary
    if predictions:
        story.append(Paragraph('OVERALL HEALTH SUMMARY (ALL REPORTS)', styles['Heading3']))
        
        glucose_values = [p['glucose'] for p in predictions]
        bp_values = [p['blood_pressure'] for p in predictions]
        bmi_values = [p['bmi'] for p in predictions]
        age_values = [p['age'] for p in predictions]
        insulin_values = [p['insulin'] for p in predictions]
        
        summary_data = [
            ['Parameter', 'Average Value', 'Minimum Value', 'Maximum Value', 'Latest Value', 'Trend'],
            ['Glucose (mg/dL)', f"{sum(glucose_values)/len(glucose_values):.1f}", f"{min(glucose_values):.1f}", f"{max(glucose_values):.1f}", f"{glucose_values[0]:.1f}", calculate_trend(glucose_values)],
            ['Blood Pressure (mmHg)', f"{sum(bp_values)/len(bp_values):.1f}", f"{min(bp_values):.1f}", f"{max(bp_values):.1f}", f"{bp_values[0]:.1f}", calculate_trend(bp_values)],
            ['BMI (kg/m²)', f"{sum(bmi_values)/len(bmi_values):.1f}", f"{min(bmi_values):.1f}", f"{max(bmi_values):.1f}", f"{bmi_values[0]:.1f}", calculate_trend(bmi_values)],
            ['Age (Years)', f"{sum(age_values)//len(age_values)}", f"{min(age_values)}", f"{max(age_values)}", f"{age_values[0]}", 'N/A'],
            ['Insulin (µU/mL)', f"{sum(insulin_values)/len(insulin_values):.1f}", f"{min(insulin_values):.1f}", f"{max(insulin_values):.1f}", f"{insulin_values[0]:.1f}", calculate_trend(insulin_values)],
        ]
        
        summary_table = Table(summary_data, colWidths=[1.2*inch, 1*inch, 1*inch, 1*inch, 1*inch, 1.3*inch])
        summary_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#f3efff')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.HexColor('#1f2a44')),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 8),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('TOPPADDING', (0, 0), (-1, -1), 8),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#e5e7eb')),
        ]))
        story.append(summary_table)
        story.append(Spacer(1, 0.25 * inch))
        
        # All Assessments Summary
        story.append(Paragraph('ALL ASSESSMENTS SUMMARY', styles['Heading3']))
        
        assess_data = [['#', 'Date & Time', 'Glucose', 'BP', 'BMI', 'Age', 'Insulin', 'Risk %', 'Risk Level']]
        for idx, pred in enumerate(predictions, 1):
            assess_data.append([
                str(idx),
                pred['created_at'],
                f"{pred['glucose']:.1f}",
                f"{pred['blood_pressure']:.1f}",
                f"{pred['bmi']:.1f}",
                str(pred['age']),
                f"{pred['insulin']:.1f}",
                f"{pred['risk_score']:.1f}%",
                pred['risk_category'],
            ])
        
        assess_table = Table(assess_data, colWidths=[0.4*inch, 1.3*inch, 0.7*inch, 0.7*inch, 0.6*inch, 0.5*inch, 0.7*inch, 0.7*inch, 1*inch])
        assess_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#f3efff')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.HexColor('#1f2a44')),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 7),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ('TOPPADDING', (0, 0), (-1, -1), 6),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#e5e7eb')),
        ]))
        story.append(assess_table)
        story.append(Spacer(1, 0.2 * inch))
    
    # Disclaimer
    story.append(Paragraph('IMPORTANT DISCLAIMER', styles['Heading3']))
    disclaimer_text = (
        'This report is generated by an AI/ML model for educational and risk-screening purposes only. '
        'It does not diagnose diabetes and should not be used as a substitute for professional medical advice, '
        'diagnosis, or treatment. Always consult a qualified healthcare professional for medical concerns.'
    )
    story.append(Paragraph(disclaimer_text, styles['BodyText']))
    story.append(Spacer(1, 0.1 * inch))
    
    # Generated time
    report_generated_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    story.append(Paragraph(f'Report generated on: {report_generated_time}', styles['Normal']))
    
    doc.build(story)
    return pdf_path


def get_summary_table_for_user(user_id):
    rows = user_predictions(user_id)
    if not rows:
        return []
    summary = []
    for row in rows:
        summary.append([
            row['created_at'],
            f"{row['risk_score']:.1f}%",
            row['risk_category'],
            f"{row['glucose']}, {row['blood_pressure']}, {row['bmi']}, {row['age']}, {row['insulin']}",
            row['remarks'] or '—',
        ])
    return summary


@app.route('/')
def index():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')
        row = get_db().execute('SELECT * FROM users WHERE email = ?', (email,)).fetchone()
        if row and check_password_hash(row['password_hash'], password):
            session['user_id'] = row['id']
            session['user_name'] = row['full_name']
            return redirect(url_for('dashboard'))
        return render_template('login.html', error='Invalid email or password.')
    return render_template('login.html')


@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        full_name = request.form.get('full_name', '').strip()
        email = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')
        gender = request.form.get('gender', '').strip()

        if not full_name or not email or not password or not gender:
            return render_template('signup.html', error='Please fill in all required fields.')
        if len(password) < 8:
            return render_template('signup.html', error='Password must be at least 8 characters long.')
        if gender not in ('Male', 'Female'):
            return render_template('signup.html', error='Please select a valid gender.')
        if get_db().execute('SELECT id FROM users WHERE email = ?', (email,)).fetchone():
            return render_template('signup.html', error='An account with this email already exists.')

        hashed = generate_password_hash(password)
        cursor = get_db().execute(
            'INSERT INTO users (full_name, email, password_hash, gender) VALUES (?, ?, ?, ?)',
            (full_name, email, hashed, gender),
        )
        get_db().commit()
        session['user_id'] = cursor.lastrowid
        session['user_name'] = full_name
        return redirect(url_for('dashboard'))
    return render_template('signup.html')


@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))


@app.route('/dashboard')
@login_required
def dashboard():
    user_id = session['user_id']
    predictions = user_predictions(user_id, limit=10)
    latest = latest_prediction_for_user(user_id)
    trend_svg = generate_risk_trend_svg(predictions[:8])
    tips = get_recent_prediction_tips(predictions)
    return render_template('dashboard.html', user=get_user(user_id), latest=latest, trend_svg=trend_svg, predictions=predictions, quick_tips=tips)


@app.route('/predict', methods=['GET', 'POST'])
@login_required
def predict():
    user_id = session['user_id']
    if request.method == 'POST':
        try:
            glucose = float(request.form.get('glucose'))
            blood_pressure = float(request.form.get('blood_pressure'))
            bmi = float(request.form.get('bmi'))
            age = int(request.form.get('age'))
            insulin = float(request.form.get('insulin'))
            remarks = request.form.get('remarks', '').strip() or '—'
        except (TypeError, ValueError):
            return render_template('predict.html', user=get_user(user_id), error='Please enter valid numeric values.', form_data=request.form)

        if glucose <= 0 or blood_pressure <= 0 or bmi <= 0 or age <= 0 or insulin <= 0:
            return render_template('predict.html', user=get_user(user_id), error='All numeric inputs must be greater than zero.', form_data=request.form)

        prediction = predict_risk(glucose, blood_pressure, bmi, age, insulin)
        from recommendations import build_recommendations

        rec = build_recommendations(glucose, blood_pressure, bmi, age, insulin, prediction['score'], prediction['category'])
        db = get_db()
        cursor = db.execute(
            '''
            INSERT INTO predictions (user_id, created_at, glucose, blood_pressure, bmi, age, insulin, risk_score, risk_category, remarks)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''',
            (
                user_id,
                datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                glucose,
                blood_pressure,
                bmi,
                age,
                insulin,
                prediction['score'],
                prediction['category'],
                remarks,
            ),
        )
        db.commit()
        prediction['id'] = cursor.lastrowid
        prediction['recommendations'] = rec
        prediction['remarks'] = remarks
        prediction['date_label'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        return render_template('predict.html', user=get_user(user_id), prediction=prediction, show_result=True)

    return render_template('predict.html', user=get_user(user_id), show_result=False)


@app.route('/analytics')
@login_required
def analytics():
    user_id = session['user_id']
    range_name = request.args.get('range', '30')
    start_date = request.args.get('start')
    end_date = request.args.get('end')
    start_dt, end_dt = date_filter_range(range_name, start_date, end_date)
    predictions = user_predictions(user_id, start_date=start_dt.strftime('%Y-%m-%d %H:%M:%S') if start_dt else None, end_date=end_dt.strftime('%Y-%m-%d %H:%M:%S') if end_dt else None)

    if not predictions:
        return render_template('analytics.html', user=get_user(user_id), range_name=range_name, no_data=True, insights=['More assessments are needed to identify a meaningful trend.'])

    avg_glucose = sum(p['glucose'] for p in predictions) / len(predictions)
    avg_bp = sum(p['blood_pressure'] for p in predictions) / len(predictions)
    avg_bmi = sum(p['bmi'] for p in predictions) / len(predictions)
    avg_age = sum(p['age'] for p in predictions) / len(predictions)
    avg_insulin = sum(p['insulin'] for p in predictions) / len(predictions)
    avg_risk = sum(p['risk_score'] for p in predictions) / len(predictions)

    glucose_series = [p['glucose'] for p in predictions]
    bp_series = [p['blood_pressure'] for p in predictions]
    bmi_series = [p['bmi'] for p in predictions]
    age_series = [p['age'] for p in predictions]
    insulin_series = [p['insulin'] for p in predictions]
    risk_series = [p['risk_score'] for p in predictions]

    summary = {'LOW RISK': 0, 'MODERATE RISK': 0, 'HIGH RISK': 0}
    for p in predictions:
        summary[p['risk_category']] = summary.get(p['risk_category'], 0) + 1

    insights = build_analytics_insights(predictions)
    return render_template(
        'analytics.html',
        user=get_user(user_id),
        range_name=range_name,
        predictions=predictions,
        avg_glucose=avg_glucose,
        avg_bp=avg_bp,
        avg_bmi=avg_bmi,
        avg_age=avg_age,
        avg_insulin=avg_insulin,
        avg_risk=avg_risk,
        glucose_chart=data_line_chart_svg(glucose_series, '#4f46e5', 'Glucose'),
        bp_chart=data_line_chart_svg(bp_series, '#2563eb', 'Blood Pressure'),
        bmi_chart=data_line_chart_svg(bmi_series, '#10b981', 'BMI'),
        age_chart=data_line_chart_svg(age_series, '#f59e0b', 'Age'),
        insulin_chart=data_line_chart_svg(insulin_series, '#ec4899', 'Insulin'),
        risk_chart=data_line_chart_svg(risk_series, '#7c3aed', 'Risk Score'),
        summary=summary,
        insights=insights,
    )


@app.route('/reminders')
@login_required
def reminders():
    user_id = session['user_id']
    rows = get_db().execute('SELECT * FROM reminders WHERE user_id = ? ORDER BY date ASC, time ASC', (user_id,)).fetchall()
    reminders_list = []
    for row in rows:
        reminder = dict(row)
        reminder['status'] = compute_reminder_status(reminder)
        reminders_list.append(reminder)

    total = len(reminders_list)
    today = datetime.now().strftime('%Y-%m-%d')
    completed_today = sum(1 for r in reminders_list if r['status'] == 'COMPLETED' and r['date'] == today)
    upcoming_today = sum(1 for r in reminders_list if r['status'] == 'UPCOMING' and r['date'] == today)
    overdue = sum(1 for r in reminders_list if r['status'] == 'OVERDUE')
    return render_template('reminders.html', user=get_user(user_id), reminders=reminders_list, total=total, completed_today=completed_today, upcoming_today=upcoming_today, overdue=overdue)


@app.route('/reminders/add', methods=['GET', 'POST'])
@login_required
def add_reminder():
    user_id = session['user_id']
    preview = None
    if request.method == 'POST':
        title = request.form.get('title', '').strip()
        description = request.form.get('description', '').strip()
        date = request.form.get('date', '')
        time = request.form.get('time', '')
        repeat = request.form.get('repeat', 'Once')
        category = request.form.get('category', 'Lifestyle')
        notification_enabled = 1 if request.form.get('notification_enabled') == 'on' else 0
        status = compute_reminder_status({'date': date, 'time': time, 'status': 'UPCOMING'})

        if not title or not date or not time:
            return render_template('add_reminder.html', user=get_user(user_id), error='Reminder title, date, and time are required.')
        get_db().execute(
            'INSERT INTO reminders (user_id, title, description, date, time, repeat, category, notification_enabled, status) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
            (user_id, title, description or '', date, time, repeat, category, notification_enabled, status),
        )
        get_db().commit()
        return redirect(url_for('reminders'))

    return render_template('add_reminder.html', user=get_user(user_id), preview=preview)


@app.route('/reminders/<int:reminder_id>/complete', methods=['POST'])
@login_required
def complete_reminder(reminder_id):
    user_id = session['user_id']
    get_db().execute('UPDATE reminders SET status = ? WHERE id = ? AND user_id = ?', ('COMPLETED', reminder_id, user_id))
    get_db().commit()
    return redirect(url_for('reminders'))


@app.route('/reminders/<int:reminder_id>/edit', methods=['GET', 'POST'])
@login_required
def edit_reminder(reminder_id):
    user_id = session['user_id']
    row = get_db().execute('SELECT * FROM reminders WHERE id = ? AND user_id = ?', (reminder_id, user_id)).fetchone()
    if row is None:
        return redirect(url_for('reminders'))
    reminder = dict(row)
    if request.method == 'POST':
        title = request.form.get('title', '').strip()
        description = request.form.get('description', '').strip()
        date = request.form.get('date', '')
        time = request.form.get('time', '')
        repeat = request.form.get('repeat', 'Once')
        category = request.form.get('category', 'Lifestyle')
        notification_enabled = 1 if request.form.get('notification_enabled') == 'on' else 0
        status = compute_reminder_status({'date': date, 'time': time, 'status': reminder.get('status', 'UPCOMING')})
        get_db().execute(
            'UPDATE reminders SET title = ?, description = ?, date = ?, time = ?, repeat = ?, category = ?, notification_enabled = ?, status = ? WHERE id = ? AND user_id = ?',
            (title, description, date, time, repeat, category, notification_enabled, status, reminder_id, user_id),
        )
        get_db().commit()
        return redirect(url_for('reminders'))
    return render_template('add_reminder.html', user=get_user(user_id), reminder=reminder, edit_mode=True)


@app.route('/reminders/<int:reminder_id>/delete', methods=['GET', 'POST'])
@login_required
def delete_reminder(reminder_id):
    user_id = session['user_id']
    if request.method == 'POST':
        get_db().execute('DELETE FROM reminders WHERE id = ? AND user_id = ?', (reminder_id, user_id))
        get_db().commit()
        return redirect(url_for('reminders'))
    reminder = get_db().execute('SELECT * FROM reminders WHERE id = ? AND user_id = ?', (reminder_id, user_id)).fetchone()
    if reminder is None:
        return redirect(url_for('reminders'))
    return render_template('delete_reminder.html', user=get_user(user_id), reminder=dict(reminder))


@app.route('/history')
@login_required
def history():
    user_id = session['user_id']
    page = int(request.args.get('page', 1))
    per_page = 8
    rows = user_predictions(user_id)
    start = (page - 1) * per_page
    end = start + per_page
    history_rows = rows[start:end]
    total_pages = max(1, (len(rows) + per_page - 1) // per_page)

    return render_template('history.html', user=get_user(user_id), predictions=history_rows, page=page, total_pages=total_pages, total_assessments=len(rows))


@app.route('/history/<int:prediction_id>/delete', methods=['POST'])
@login_required
def delete_prediction(prediction_id):
    user_id = session['user_id']
    row = get_db().execute('SELECT * FROM predictions WHERE id = ? AND user_id = ?', (prediction_id, user_id)).fetchone()
    if row is None:
        return redirect(url_for('history'))
    get_db().execute('DELETE FROM predictions WHERE id = ? AND user_id = ?', (prediction_id, user_id))
    get_db().commit()
    return redirect(url_for('history'))


@app.route('/history/<int:prediction_id>')
@login_required
def history_detail(prediction_id):
    user_id = session['user_id']
    row = get_db().execute('SELECT * FROM predictions WHERE id = ? AND user_id = ?', (prediction_id, user_id)).fetchone()
    if row is None:
        return redirect(url_for('history'))
    pred = dict(row)
    from recommendations import build_recommendations
    recommendations = build_recommendations(pred['glucose'], pred['blood_pressure'], pred['bmi'], pred['age'], pred['insulin'], pred['risk_score'], pred['risk_category'])
    return render_template('history_detail.html', user=get_user(user_id), prediction=pred, recommendations=recommendations)


@app.route('/history/<int:prediction_id>/analysis')
@login_required
def history_analysis_detail(prediction_id):
    user_id = session['user_id']
    row = get_db().execute('SELECT * FROM predictions WHERE id = ? AND user_id = ?', (prediction_id, user_id)).fetchone()
    if row is None:
        return redirect(url_for('history'))
    pred = dict(row)
    from recommendations import build_recommendations
    recommendation_data = build_recommendations(pred['glucose'], pred['blood_pressure'], pred['bmi'], pred['age'], pred['insulin'], pred['risk_score'], pred['risk_category'])
    risk_status = 'LOW RISK' if pred['risk_score'] <= 39 else 'MODERATE RISK' if pred['risk_score'] <= 69 else 'HIGH RISK'
    if pred['risk_score'] >= 70:
        interpretation = 'This assessment indicates a higher-risk profile, suggesting you should prioritize consistent lifestyle changes and routine medical review.'
    elif pred['risk_score'] >= 40:
        interpretation = 'This assessment indicates a moderate risk level. A balanced routine and regular follow-up can help improve this trend.'
    else:
        interpretation = 'This assessment indicates a lower risk level. Maintain healthy habits and continue monitoring as part of ongoing prevention.'
    return render_template('history_analysis.html', user=get_user(user_id), prediction=pred, recommendations=recommendation_data, interpretation=interpretation, risk_status=risk_status)


@app.route('/about')
@login_required
def about():
    return render_template('about.html', user=get_user(session['user_id']))


@app.route('/report/prediction/<int:prediction_id>/pdf')
@login_required
def prediction_report_pdf(prediction_id):
    user_id = session['user_id']
    row = get_db().execute('SELECT * FROM predictions WHERE id = ? AND user_id = ?', (prediction_id, user_id)).fetchone()
    if row is None:
        return redirect(url_for('history'))
    pred = dict(row)
    user = get_user(user_id)
    pdf_path = build_individual_report_pdf(user, pred)
    return pdf_path.read_bytes(), 200, {'Content-Type': 'application/pdf', 'Content-Disposition': f'attachment; filename=diabetes_report_{prediction_id}.pdf'}


@app.route('/report/overall-pdf')
@login_required
def overall_report_pdf():
    user_id = session['user_id']
    predictions = user_predictions(user_id)
    if not predictions:
        return redirect(url_for('history'))
    user = get_user(user_id)
    pdf_path = build_overall_report_pdf(user, predictions)
    return pdf_path.read_bytes(), 200, {'Content-Type': 'application/pdf', 'Content-Disposition': 'attachment; filename=diabetes_overall_report.pdf'}


@app.route('/report/latest-pdf')
@login_required
def latest_report_pdf():
    user_id = session['user_id']
    latest = latest_prediction_for_user(user_id)
    if latest is None:
        return redirect(url_for('dashboard'))
    return redirect(url_for('prediction_report_pdf', prediction_id=latest['id']))


@app.route('/report/analytics-pdf')
@login_required
def analytics_report_pdf():
    user_id = session['user_id']
    predictions = user_predictions(user_id)
    if not predictions:
        return redirect(url_for('analytics'))
    summary_lines = []
    for item in predictions[:5]:
        summary_lines.append(f"{item['created_at']} | Risk {item['risk_score']:.1f}% | {item['risk_category']} | Glucose {item['glucose']} | BMI {item['bmi']}")
    avg_risk = sum(p['risk_score'] for p in predictions) / len(predictions)
    title = 'Diabetes Risk Analytics Report'
    sections = [
        ('Summary', f"Total assessments: {len(predictions)} | Average risk score: {avg_risk:.2f}%"),
        ('Recent Records', '\n'.join(summary_lines)),
        ('Risk Summary', f"Low Risk: {sum(1 for p in predictions if p['risk_category'] == 'LOW RISK')} | Moderate Risk: {sum(1 for p in predictions if p['risk_category'] == 'MODERATE RISK')} | High Risk: {sum(1 for p in predictions if p['risk_category'] == 'HIGH RISK')}"),
        ('Disclaimer', 'This tool is for educational and risk-screening purposes only. It does not replace professional medical diagnosis, treatment, or advice.'),
    ]
    pdf_path = build_pdf_report(title, sections)
    return pdf_path.read_bytes(), 200, {'Content-Type': 'application/pdf', 'Content-Disposition': 'attachment; filename=analytics_report.pdf'}


@app.route('/report/history-pdf')
@login_required
def history_report_pdf():
    user_id = session['user_id']
    predictions = user_predictions(user_id)
    if not predictions:
        return redirect(url_for('history'))
    title = 'Diabetes Risk History Report'
    sections = [
        ('Past Assessments', '\n'.join(f"{p['created_at']} | {p['risk_score']:.2f}% | {p['risk_category']} | Remarks: {p['remarks'] or '—'}" for p in predictions)),
        ('Disclaimer', 'This tool is for educational and risk-screening purposes only. It does not replace professional medical diagnosis, treatment, or advice.'),
    ]
    pdf_path = build_pdf_report(title, sections)
    return pdf_path.read_bytes(), 200, {'Content-Type': 'application/pdf', 'Content-Disposition': 'attachment; filename=history_report.pdf'}


@app.route('/health')
def health_check():
    return {'status': 'ok'}


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
