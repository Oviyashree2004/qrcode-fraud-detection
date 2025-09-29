import streamlit as st
import sqlite3
import cv2
import numpy as np
from datetime import datetime, timedelta, timezone
from urllib.parse import urlparse, parse_qs, unquote
import requests
import io
import csv
import os
import joblib
import hashlib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import qrcode
from PIL import Image
import time
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
import re
import bcrypt
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pytz 
# Page configuration
st.set_page_config(
    page_title="QR Fraud Detection System",
    page_icon="🔒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Configuration
DB_PATH = "flags.db"
SCAN_HISTORY_FILE = "scan_history.db"
USER_DB_PATH = "users.db"
MODEL_FILE = "ml_qr_model.pkl"
VECTORIZER_FILE = "ml_vectorizer.pkl"

# Streamlit Cloud configuration
ADMIN_PASSWORD_HASH = hashlib.sha256("admin123".encode()).hexdigest()
# Session state keys
if 'admin_logged_in' not in st.session_state:
    st.session_state.admin_logged_in = False
if 'user_logged_in' not in st.session_state:
    st.session_state.user_logged_in = False
if 'username' not in st.session_state:
    st.session_state.username = None
if 'scan_history' not in st.session_state:
    st.session_state.scan_history = []
if 'current_page' not in st.session_state:
    st.session_state.current_page = "Home"

TRUSTED_UPI_DOMAINS = {
    "@oksbi": "State Bank of India",
    "@okaxis": "Axis Bank",
    "@okicici": "ICICI Bank",
    "@okhdfcbank": "HDFC Bank",
    "@ybl": "PhonePe/YBL",
    "@paytm": "Paytm",
}

SUSPICIOUS_KEYWORDS = [
    "verify", "login", "secure", "account", "confirm", "payment", 
    "update", "verification", "authenticate", "authorize"
]

# Custom CSS for better styling
def load_css():
    st.markdown("""
    <style>
    /* Main app styling */
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: 700;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    
    .sub-header {
        font-size: 1.8rem;
        color: #2c3e50;
        margin-bottom: 1.5rem;
        font-weight: 600;
    }
    
    /* Card styling */
    .feature-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 32px rgba(0,0,0,0.1);
        transition: transform 0.3s ease;
    }
    
    .feature-card:hover {
        transform: translateY(-5px);
    }
    
    .info-card {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 12px;
        margin: 1rem 0;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    
    .success-card {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 12px;
        margin: 1rem 0;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    
    .warning-card {
        background: linear-gradient(135deg, #fa709a 0%, #fee140 100%);
        color: #2c3e50;
        padding: 1.5rem;
        border-radius: 12px;
        margin: 1rem 0;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    
    .danger-card {
        background: linear-gradient(135deg, #ff6b6b 0%, #ee5a24 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 12px;
        margin: 1rem 0;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    
    /* Button styling */
    .stButton button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 0.7rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }
    
    .stButton button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(0,0,0,0.3);
    }
    
    /* Navigation buttons */
    .nav-button {
        background: linear-gradient(135deg, #3742fa 0%, #2f3542 100%) !important;
        color: white !important;
        border-radius: 30px !important;
        padding: 12px 24px !important;
        margin: 5px !important;
        font-weight: 600 !important;
        width: 100% !important;
        border: none !important;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2) !important;
        transition: all 0.3s ease !important;
    }
    
    /* Sidebar styling */
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
        color: white;
    }
    
    /* Metrics styling */
    .metric-card {
        background: linear-gradient(135deg, #48cae4 0%, #023047 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        margin: 0.5rem 0;
    }
    
    /* Form styling */
    .stTextInput input, .stTextArea textarea, .stSelectbox select {
        border-radius: 10px;
        border: 2px solid #e9ecef;
        padding: 0.7rem;
        transition: all 0.3s ease;
    }
    
    .stTextInput input:focus, .stTextArea textarea:focus {
        border-color: #667eea;
        box-shadow: 0 0 10px rgba(102, 126, 234, 0.3);
    }
    
    /* Background */
    .stApp {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    
    /* Upload area styling */
    .uploadedFile {
        background: white;
        border-radius: 15px;
        padding: 1rem;
        border: 2px dashed #667eea;
        margin: 1rem 0;
    }
    
    /* Logo styling */
    .logo-container {
        text-align: center;
        padding: 2rem 0;
    }
    
    .logo-text {
        font-size: 4rem;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-weight: 800;
        margin-bottom: 0.5rem;
    }
    
    .logo-subtitle {
        font-size: 1.2rem;
        color: #6c757d;
        font-weight: 500;
    }
    
    /* Animation classes */
    .fade-in {
        animation: fadeIn 1s ease-in;
    }
    
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    /* Dashboard cards */
    .dashboard-card {
        background: white;
        border-radius: 15px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 4px 20px rgba(0,0,0,0.1);
        border-left: 5px solid #667eea;
    }
    
    /* Status indicators */
    .status-safe {
        color: #28a745;
        font-weight: bold;
        font-size: 1.1rem;
    }
    
    .status-danger {
        color: #dc3545;
        font-weight: bold;
        font-size: 1.1rem;
    }
    
    /* Table styling */
    .dataframe {
        border-radius: 10px;
        overflow: hidden;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    
    /* Responsive design */
    @media (max-width: 768px) {
        .main-header {
            font-size: 2rem;
        }
        .logo-text {
            font-size: 2.5rem;
        }
    }
    </style>
    """, unsafe_allow_html=True)
    # Add this right after the imports section, around line 60
import pytz  # Add this to your imports

# Add these functions after line 90 where session_defaults are defined
def get_local_timestamp():
    """Get current timestamp in local timezone"""
    from datetime import datetime
    import pytz
    
    # Use Indian Standard Time
    ist = pytz.timezone('Asia/Kolkata')
    return datetime.now(ist).isoformat()

# Replace the existing safe_datetime_parse function around line 100
def safe_datetime_parse(date_str, errors='coerce', to_local=True):
    """Safely parse datetime strings with various formats and convert to local time"""
    if pd.isna(date_str) or date_str is None:
        return pd.NaT
    
    try:
        # Handle different datetime formats
        if isinstance(date_str, str):
            # Remove timezone info if present for consistent parsing
            if '+' in date_str:
                date_str = date_str.split('+')[0]
            elif 'Z' in date_str:
                date_str = date_str.replace('Z', '')
            
            # Try parsing with different formats
            for fmt in ['%Y-%m-%dT%H:%M:%S.%f', '%Y-%m-%dT%H:%M:%S', '%Y-%m-%d %H:%M:%S']:
                try:
                    dt = pd.to_datetime(date_str, format=fmt)
                    if to_local and dt.tz is None:
                        # Assume UTC and convert to local time
                        dt = dt.tz_localize('UTC').tz_convert('Asia/Kolkata')
                    return dt
                except:
                    continue
        
        # Fallback to pandas default parsing
        dt = pd.to_datetime(date_str, errors=errors)
        if to_local and dt.tz is None:
            dt = dt.tz_localize('UTC').tz_convert('Asia/Kolkata')
        return dt
    except Exception as e:
        if errors == 'coerce':
            return pd.NaT
        else:
            raise e

def init_db():
    # Initialize flags database
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    
    # Check if the flags table exists
    c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='flags'")
    table_exists = c.fetchone()
    
    if table_exists:
        # Check if last_flagged_at column exists
        c.execute("PRAGMA table_info(flags)")
        columns = [column[1] for column in c.fetchall()]
        
        if 'last_flagged_at' not in columns:
            # Add the missing column
            c.execute("ALTER TABLE flags ADD COLUMN last_flagged_at TEXT")
            conn.commit()
    else:
        # Create the table with all columns if it doesn't exist
        c.execute(
            """
            CREATE TABLE flags (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                raw_data TEXT UNIQUE,
                decoded_url TEXT,
                pa TEXT,
                pn TEXT,
                bank_name TEXT,
                flag_count INTEGER DEFAULT 0,
                first_flagged_at TEXT,
                last_flagged_at TEXT
            )
            """
        )
        conn.commit()
    
    conn.close()
    
    # Initialize scan history database
    conn_scan = sqlite3.connect(SCAN_HISTORY_FILE)
    c_scan = conn_scan.cursor()
    
    # Check if scan_history table exists
    c_scan.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='scan_history'")
    table_exists = c_scan.fetchone()
    
    if not table_exists:
        # Create the table if it doesn't exist
        c_scan.execute(
            """
            CREATE TABLE scan_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                username TEXT,
                raw_data TEXT,
                decoded_url TEXT,
                prediction TEXT,
                confidence REAL,
                is_flagged BOOLEAN
            )
            """
        )
        conn_scan.commit()
    
    conn_scan.close()
    
    # Initialize users database
    conn_users = sqlite3.connect(USER_DB_PATH)
    c_users = conn_users.cursor()
    c_users.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE,
            email TEXT UNIQUE,
            password_hash TEXT,
            created_at TEXT,
            last_login TEXT
        )
        """
    )
    conn_users.commit()
    conn_users.close()
    
    # Initialize reports database
    conn_reports = sqlite3.connect(USER_DB_PATH)
    c_reports = conn_reports.cursor()
    
    # Check if reports table exists and has the required columns
    c_reports.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='reports'")
    table_exists = c_reports.fetchone()
    
    if table_exists:
        # Check if reporter_username column exists
        c_reports.execute("PRAGMA table_info(reports)")
        columns = [column[1] for column in c_reports.fetchall()]
        
        if 'reporter_username' not in columns:
            # Add the missing column
            c_reports.execute("ALTER TABLE reports ADD COLUMN reporter_username TEXT")
            conn_reports.commit()
    else:
        # Create the table with all columns if it doesn't exist
        c_reports.execute(
            """
            CREATE TABLE reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                issue_type TEXT,
                description TEXT,
                email TEXT,
                status TEXT DEFAULT 'Open',
                reporter_username TEXT
            )
            """
        )
        conn_reports.commit()
    
    conn_reports.close()
    
    # Initialize notifications table
    conn_notifications = sqlite3.connect(USER_DB_PATH)
    c_notifications = conn_notifications.cursor()
    
    # Check if notifications table exists and has required columns
    c_notifications.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='notifications'")
    table_exists = c_notifications.fetchone()
    
    if table_exists:
        # Check existing columns
        c_notifications.execute("PRAGMA table_info(notifications)")
        columns = [column[1] for column in c_notifications.fetchall()]
        
        # Add missing columns if needed
        required_columns = ['username', 'message', 'timestamp', 'is_read', 'report_id']
        missing_columns = [col for col in required_columns if col not in columns]
        
        for col in missing_columns:
            if col == 'is_read':
                c_notifications.execute(f"ALTER TABLE notifications ADD COLUMN {col} BOOLEAN DEFAULT FALSE")
            elif col == 'report_id':
                c_notifications.execute(f"ALTER TABLE notifications ADD COLUMN {col} INTEGER")
            else:
                c_notifications.execute(f"ALTER TABLE notifications ADD COLUMN {col} TEXT")
        
        if missing_columns:
            conn_notifications.commit()
    else:
        # Create the table if it doesn't exist
        c_notifications.execute(
            """
            CREATE TABLE notifications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT,
                message TEXT,
                timestamp TEXT,
                is_read BOOLEAN DEFAULT FALSE,
                report_id INTEGER
            )
            """
        )
        conn_notifications.commit()
    
    conn_notifications.close()


def get_flag_record(raw_data):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    
    # Check if last_flagged_at column exists
    c.execute("PRAGMA table_info(flags)")
    columns = [column[1] for column in c.fetchall()]
    
    if 'last_flagged_at' in columns:
        c.execute("SELECT id, raw_data, decoded_url, pa, pn, bank_name, flag_count, first_flagged_at, last_flagged_at FROM flags WHERE raw_data = ?", (raw_data,))
    else:
        c.execute("SELECT id, raw_data, decoded_url, pa, pn, bank_name, flag_count, first_flagged_at, NULL as last_flagged_at FROM flags WHERE raw_data = ?", (raw_data,))
        
    row = c.fetchone()
    conn.close()
    return row


def upsert_flag(raw_data, decoded_url, pa, pn, bank_name):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    now = datetime.now(timezone.utc).isoformat()
    
    # Check if last_flagged_at column exists
    c.execute("PRAGMA table_info(flags)")
    columns = [column[1] for column in c.fetchall()]
    
    existing = get_flag_record(raw_data)
    if existing:
        if 'last_flagged_at' in columns:
            c.execute("UPDATE flags SET flag_count = flag_count + 1, last_flagged_at = ? WHERE raw_data = ?", (now, raw_data))
        else:
            c.execute("UPDATE flags SET flag_count = flag_count + 1 WHERE raw_data = ?", (raw_data,))
    else:
        if 'last_flagged_at' in columns:
            c.execute(
                "INSERT INTO flags (raw_data, decoded_url, pa, pn, bank_name, flag_count, first_flagged_at, last_flagged_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (raw_data, decoded_url, pa, pn, bank_name, 1, now, now),
            )
        else:
            c.execute(
                "INSERT INTO flags (raw_data, decoded_url, pa, pn, bank_name, flag_count, first_flagged_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (raw_data, decoded_url, pa, pn, bank_name, 1, now),
            )
    conn.commit()
    conn.close()


def list_all_flags():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    
    # Check if last_flagged_at column exists
    c.execute("PRAGMA table_info(flags)")
    columns = [column[1] for column in c.fetchall()]
    
    if 'last_flagged_at' in columns:
        c.execute("SELECT id, raw_data, decoded_url, pa, pn, bank_name, flag_count, first_flagged_at, last_flagged_at FROM flags ORDER BY flag_count DESC")
    else:
        c.execute("SELECT id, raw_data, decoded_url, pa, pn, bank_name, flag_count, first_flagged_at, NULL as last_flagged_at FROM flags ORDER BY flag_count DESC")
        
    rows = c.fetchall()
    conn.close()
    return rows


def is_duplicate_scan(username, raw_data, timeframe_minutes=5):
    """Check if the same QR was scanned recently to prevent duplicates"""
    conn = sqlite3.connect(SCAN_HISTORY_FILE)
    c = conn.cursor()
    
    # Get current time and calculate cutoff (using minutes instead of seconds)
    current_time = datetime.now(timezone.utc)
    cutoff_time = current_time - timedelta(minutes=timeframe_minutes)
    
    username = username or "anonymous"
    
    # Check for exact same QR scan by same user within timeframe
    c.execute(
        "SELECT COUNT(*) FROM scan_history WHERE username = ? AND raw_data = ? AND timestamp > ?",
        (username, raw_data, cutoff_time.isoformat())
    )
    count = c.fetchone()[0]
    conn.close()
    
    return count > 0

def add_to_scan_history(username, raw_data, decoded_url, prediction, confidence, is_flagged):
    """Add scan to history with improved duplicate prevention"""
    
    # Handle case where username might be None (for anonymous scans)
    if username is None:
        username = "anonymous"
    
    # Check for recent duplicate - prevent same QR scan within 5 minutes
    if is_duplicate_scan(username, raw_data, timeframe_minutes=5):
        # Log that we're skipping duplicate but don't show error to user
        print(f"Skipping duplicate scan for user {username}")
        return  # Skip adding duplicate entry
    
    conn = sqlite3.connect(SCAN_HISTORY_FILE)
    c = conn.cursor()
    timestamp = datetime.now(timezone.utc).isoformat()
    
    try:
        c.execute(
            "INSERT INTO scan_history (timestamp, username, raw_data, decoded_url, prediction, confidence, is_flagged) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (timestamp, username, raw_data, decoded_url, prediction, confidence, bool(is_flagged))
        )
        conn.commit()
        print(f"Successfully added scan to history for user {username}")
    except Exception as e:
        print(f"Error adding scan to history: {e}")
    finally:
        conn.close()

def get_scan_history(limit=100):
    conn = sqlite3.connect(SCAN_HISTORY_FILE)
    c = conn.cursor()
    c.execute("SELECT timestamp, username, raw_data, decoded_url, prediction, confidence, is_flagged FROM scan_history ORDER BY timestamp DESC LIMIT ?", (limit,))
    rows = c.fetchall()
    conn.close()
    return rows

# REMOVE THIS DUPLICATE FUNCTION (around line 496):
def get_user_scans(username, limit=50):
    conn = sqlite3.connect(SCAN_HISTORY_FILE)
    c = conn.cursor()
    c.execute("SELECT timestamp, raw_data, decoded_url, prediction, confidence, is_flagged FROM scan_history WHERE username = ? ORDER BY timestamp DESC LIMIT ?", (username, limit))
    rows = c.fetchall()
    conn.close()
    return rows


def create_user(username, email, password):
    conn = sqlite3.connect(USER_DB_PATH)
    c = conn.cursor()
    
    # Hash the password
    salt = bcrypt.gensalt()
    password_hash = bcrypt.hashpw(password.encode('utf-8'), salt)
    
    created_at = datetime.now(timezone.utc).isoformat()
    
    try:
        c.execute(
            "INSERT INTO users (username, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
            (username, email, password_hash, created_at)
        )
        conn.commit()
        success = True
    except sqlite3.IntegrityError:
        success = False
    finally:
        conn.close()
    
    return success


def verify_user(username, password):
    conn = sqlite3.connect(USER_DB_PATH)
    c = conn.cursor()
    
    c.execute("SELECT password_hash FROM users WHERE username = ?", (username,))
    result = c.fetchone()
    conn.close()
    
    if result:
        stored_hash = result[0]
        if isinstance(stored_hash, str):
            stored_hash = stored_hash.encode('utf-8')
        
        if bcrypt.checkpw(password.encode('utf-8'), stored_hash):
            # Update last login time
            conn = sqlite3.connect(USER_DB_PATH)
            c = conn.cursor()
            c.execute("UPDATE users SET last_login = ? WHERE username = ?", (datetime.now(timezone.utc).isoformat(), username))
            conn.commit()
            conn.close()
            return True
    
    return False


def get_user_email(username):
    conn = sqlite3.connect(USER_DB_PATH)
    c = conn.cursor()
    
    c.execute("SELECT email FROM users WHERE username = ?", (username,))
    result = c.fetchone()
    conn.close()
    
    return result[0] if result else None


def username_exists(username):
    conn = sqlite3.connect(USER_DB_PATH)
    c = conn.cursor()
    
    c.execute("SELECT id FROM users WHERE username = ?", (username,))
    result = c.fetchone()
    conn.close()
    
    return result is not None


def email_exists(email):
    conn = sqlite3.connect(USER_DB_PATH)
    c = conn.cursor()
    
    c.execute("SELECT id FROM users WHERE email = ?", (email,))
    result = c.fetchone()
    conn.close()
    
    return result is not None


def save_report(issue_type, description, email, reporter_username=None):
    try:
        conn = sqlite3.connect(USER_DB_PATH)
        c = conn.cursor()
        timestamp = get_local_timestamp()
        
        # Use the current logged-in user as reporter_username if not provided
        if not reporter_username and st.session_state.get('username'):
            reporter_username = st.session_state.username
        
        c.execute(
            "INSERT INTO reports (timestamp, issue_type, description, email, reporter_username) VALUES (?, ?, ?, ?, ?)",
            (timestamp, issue_type, description, email, reporter_username)
        )
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        st.error(f"Error saving report: {e}")
        return False

# ============= ENHANCED FEATURE EXTRACTION FUNCTIONS =============

def extract_amount(decoded_text):
    """Extract amount from UPI string"""
    try:
        if 'am=' in decoded_text:
            amount_str = decoded_text.split('am=')[1].split('&')[0]
            return float(amount_str)
    except:
        pass
    return 0.0

def check_round_amount(decoded_text):
    """Check if amount is suspiciously round (1000, 5000, etc)"""
    amount = extract_amount(decoded_text)
    if amount > 0:
        return amount % 1000 == 0 or amount % 500 == 0
    return False

def check_url_shortener(url):
    """Detect URL shorteners which are commonly used in phishing"""
    shorteners = ['bit.ly', 'tinyurl.com', 'goo.gl', 't.co', 'ow.ly', 
                  'is.gd', 'buff.ly', 'adf.ly', 'shortened.link']
    return any(shortener in url.lower() for shortener in shorteners)

def calculate_url_entropy(url):
    """Calculate Shannon entropy of URL (randomness measure)"""
    import math
    if not url:
        return 0
    prob = [float(url.count(c)) / len(url) for c in dict.fromkeys(list(url))]
    entropy = -sum([p * math.log(p) / math.log(2.0) for p in prob])
    return entropy

def check_typosquatting(url):
    """Check for common typosquatting of popular domains"""
    legitimate_domains = {
        'google.com': ['gooogle', 'googgle', 'gogle'],
        'facebook.com': ['faceboook', 'facebok', 'facbook'],
        'paytm.com': ['paytmm', 'paytom', 'paytim'],
        'phonepe.com': ['phonepay', 'fonpe', 'phonepe'],
        'amazon.in': ['amazn', 'ammazon', 'amazoon'],
    }
    
    domain = get_domain_of_url(url)
    if not domain:
        return False
        
    for legit, typos in legitimate_domains.items():
        if any(typo in domain for typo in typos):
            return True
    return False

def count_urgency_words(text):
    """Count urgency-creating words in text"""
    urgency_keywords = [
        'urgent', 'immediate', 'now', 'hurry', 'quick', 'fast',
        'limited time', 'expire', 'today only', 'act now', 'don\'t miss'
    ]
    text_lower = text.lower()
    return sum(1 for keyword in urgency_keywords if keyword in text_lower)

def count_threat_words(text):
    """Count threat/fear words in text"""
    threat_keywords = [
        'blocked', 'suspended', 'locked', 'frozen', 'deactivated',
        'unauthorized', 'fraud', 'security alert', 'warning', 'action required'
    ]
    text_lower = text.lower()
    return sum(1 for keyword in threat_keywords if keyword in text_lower)

def check_authority_impersonation(pn, decoded_text):
    """Check if impersonating authority/official entities"""
    if not pn:
        return False
    authority_keywords = [
        'bank', 'rbi', 'government', 'govt', 'official', 'admin',
        'support', 'security', 'helpdesk', 'customer care', 'npci'
    ]
    combined_text = (pn + ' ' + decoded_text).lower()
    return sum(1 for keyword in authority_keywords if keyword in combined_text)

def check_reward_keywords(text):
    """Check for reward/prize scam indicators"""
    reward_keywords = [
        'won', 'prize', 'winner', 'congratulations', 'lottery',
        'jackpot', 'reward', 'gift', 'free', 'cash back', 'bonus'
    ]
    text_lower = text.lower()
    return sum(1 for keyword in reward_keywords if keyword in text_lower)

def get_user_scan_statistics(username):
    """Get user's scanning patterns"""
    scans = get_user_scans(username, 100)
    if not scans:
        return {'total_scans': 0, 'spam_rate': 0, 'avg_confidence': 0}
    
    df = pd.DataFrame(scans, columns=["timestamp", "raw_data", "decoded_url", 
                                      "prediction", "confidence", "is_flagged"])
    
    return {
        'total_scans': len(df),
        'spam_rate': len(df[df['prediction'] == 'SPAM']) / len(df) * 100,
        'avg_confidence': df['confidence'].mean(),
        'flagged_count': df['is_flagged'].sum()
    }

def check_similar_to_flagged(decoded_text):
    """Check if similar to previously flagged QR codes"""
    from difflib import SequenceMatcher
    
    flagged_records = list_all_flags()
    if not flagged_records:
        return 0.0
    
    max_similarity = 0.0
    for record in flagged_records[:50]:  # Check against top 50 flagged
        flagged_data = record[1]  # raw_data column
        similarity = SequenceMatcher(None, decoded_text, flagged_data).ratio()
        max_similarity = max(max_similarity, similarity)
    
    return max_similarity

def extract_comprehensive_features(decoded_text, pa, pn, username=None):
    """
    Extract all security features from QR code for enhanced analysis
    Returns a dictionary of features and a risk score
    """
    features = {
        # Basic info
        'has_pa': bool(pa),
        'has_pn': bool(pn),
        'is_url': decoded_text.startswith('http'),
        
        # Amount analysis
        'amount': extract_amount(decoded_text),
        'is_round_amount': check_round_amount(decoded_text),
        'is_high_amount': extract_amount(decoded_text) > 10000,
        
        # URL analysis
        'uses_shortener': check_url_shortener(decoded_text) if decoded_text.startswith('http') else False,
        'url_entropy': calculate_url_entropy(decoded_text) if decoded_text.startswith('http') else 0,
        'has_typosquatting': check_typosquatting(decoded_text),
        'url_length': len(decoded_text),
        'subdomain_count': decoded_text.count('.'),
        'has_ip_address': bool(re.search(r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}', decoded_text)),
        
        # Social engineering
        'urgency_score': count_urgency_words(decoded_text + (pn or '')),
        'threat_score': count_threat_words(decoded_text + (pn or '')),
        'authority_score': check_authority_impersonation(pn, decoded_text),
        'reward_score': check_reward_keywords(decoded_text + (pn or '')),
        
        # Community/Historical
        'similarity_to_flagged': check_similar_to_flagged(decoded_text),
        'flag_record_exists': bool(get_flag_record(decoded_text)),
    }
    
    # User-specific features (if logged in)
    if username:
        user_stats = get_user_scan_statistics(username)
        features.update({
            'user_total_scans': user_stats['total_scans'],
            'user_spam_rate': user_stats['spam_rate'],
            'user_avg_confidence': user_stats['avg_confidence'],
        })
    
    # Calculate composite risk score (0-100)
    risk_score = calculate_risk_score(features)
    
    return features, risk_score

def calculate_risk_score(features):
    """
    Calculate weighted risk score based on extracted features
    Returns score from 0 (safe) to 100 (very risky)
    """
    score = 0
    
    # Missing critical info (20 points)
    if not features['has_pn']:
        score += 15
    if not features['has_pa']:
        score += 5
    
    # Amount red flags (15 points)
    if features['is_high_amount']:
        score += 10
    if features['is_round_amount']:
        score += 5
    
    # URL red flags (25 points)
    if features['uses_shortener']:
        score += 15
    if features['has_ip_address']:
        score += 10
    if features['url_entropy'] > 4.5:  # High randomness
        score += 10
    if features['has_typosquatting']:
        score += 20
    
    # Social engineering (30 points)
    score += min(features['urgency_score'] * 5, 10)
    score += min(features['threat_score'] * 5, 10)
    score += min(features['authority_score'] * 3, 10)
    score += min(features['reward_score'] * 3, 10)
    
    # Community flags (10 points)
    if features['similarity_to_flagged'] > 0.8:
        score += 10
    if features['flag_record_exists']:
        score += 5
    
    return min(score, 100)  # Cap at 100
# Add this function after the existing UPI parsing functions
def get_bank_name_from_upi(pa):
    """Extract bank name from UPI address"""
    if not pa or "@" not in pa:
        return "Unknown Bank"
    
    domain = pa.split("@", 1)[1].lower()
    
    # Extended bank mapping
    bank_mapping = {
        "oksbi": "State Bank of India",
        "okaxis": "Axis Bank", 
        "okicici": "ICICI Bank",
        "okhdfcbank": "HDFC Bank",
        "okhdfc": "HDFC Bank",
        "ybl": "PhonePe (Yes Bank)",
        "paytm": "Paytm Payments Bank",
        "ibl": "IDBI Bank",
        "cnrb": "Canara Bank",
        "andb": "Andhra Bank",
        "boi": "Bank of India",
        "cbin": "Central Bank of India",
        "corp": "Corporation Bank",
        "cosb": "City Union Bank",
        "dbss": "DBS Bank",
        "federal": "Federal Bank",
        "idfb": "IDFC First Bank",
        "indianbank": "Indian Bank",
        "indianbk": "Indian Overseas Bank",
        "indus": "IndusInd Bank",
        "jkb": "Jammu & Kashmir Bank",
        "karurvysyabank": "Karur Vysya Bank",
        "kbl": "Karnataka Bank",
        "kotak": "Kotak Mahindra Bank",
        "kvb": "Karur Vysya Bank",
        "pnb": "Punjab National Bank",
        "psb": "Punjab & Sind Bank",
        "rbl": "RBL Bank",
        "sib": "South Indian Bank",
        "srcb": "Saraswat Bank",
        "syndicate": "Syndicate Bank",
        "tjsb": "TJSB Sahakari Bank",
        "uco": "UCO Bank",
        "unionbank": "Union Bank of India",
        "united": "United Bank of India",
        "vijb": "Vijaya Bank",
        "yesbankltd": "Yes Bank"
    }
    
    # Check for exact matches first
    for key, bank_name in bank_mapping.items():
        if domain == key or domain.startswith(key):
            return bank_name
    
    # If no match found, try to format the domain nicely
    if domain:
        formatted = domain.replace("ok", "").replace("bank", "").title()
        return f"{formatted} Bank" if formatted else "Unknown Bank"
    
    return "Unknown Bank"


def get_all_reports():
    try:
        conn = sqlite3.connect(USER_DB_PATH)
        c = conn.cursor()
        # Updated to include reporter_username column
        c.execute("SELECT id, timestamp, issue_type, description, email, status, reporter_username FROM reports ORDER BY timestamp DESC")
        rows = c.fetchall()
        conn.close()
        return rows if rows else []
    except Exception as e:
        st.error(f"Error retrieving reports: {e}")
        return []

# ----------------- QR helpers -----------------
def decode_qr_from_bytes(image_bytes):
    file_bytes = np.asarray(bytearray(image_bytes.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if img is None:
        return None
    detector = cv2.QRCodeDetector()
    data, points, _ = detector.detectAndDecode(img)
    return data if data else None


def decode_qr_from_uploadedfile(uploaded_file):
    if not uploaded_file:
        return None
    try:
        uploaded_file.seek(0)
        return decode_qr_from_bytes(uploaded_file)
    except Exception as e:
        st.error(f"Failed to decode image: {e}")
        return None


def generate_qr_code(data, filename="qr_code.png"):
    """Generate a QR code for testing purposes"""
    qr = qrcode.QRCode(
        version=1,
        error_correction=qrcode.constants.ERROR_CORRECT_L,
        box_size=10,
        border=4,
    )
    qr.add_data(data)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white")
    img.save(filename)
    return filename


def try_follow_redirects(url, timeout=6):
    try:
        resp = requests.head(url, allow_redirects=True, timeout=timeout)
        return resp.url
    except Exception:
        try:
            resp = requests.get(url, allow_redirects=True, timeout=timeout)
            return resp.url
        except Exception:
            return url


def parse_upi_payload(s):
    result = {"pa": None, "pn": None, "raw": s}
    try:
        if s.startswith("upi:") or s.startswith("upi://") or s.startswith("upi://pay"):
            if "?" in s:
                qs = s.split("?", 1)[1]
                params = parse_qs(qs)
                pa = params.get("pa", [None])[0]
                pn = params.get("pn", [None])[0]
                if pa:
                    result["pa"] = unquote(pa)
                if pn:
                    result["pn"] = unquote(pn)
        else:
            if "pa=" in s:
                try:
                    qs = s.split("pa=", 1)[1]
                    pa = qs.split("&")[0]
                    result["pa"] = unquote(pa)
                except Exception:
                    pass
            if "pn=" in s and result.get("pn") is None:
                try:
                    qs = s.split("pn=", 1)[1]
                    pn = qs.split("&")[0]
                    result["pn"] = unquote(pn)
                except Exception:
                    pass
    except Exception:
        pass
    return result


def get_domain_of_url(url):
    try:
        parsed = urlparse(url)
        return parsed.netloc.lower()
    except Exception:
        return None

def check_suspicious(pa, decoded_text, final_url):
    """Enhanced suspicious activity detection"""
    flags = []
    
    # Original checks
    if pa:
        pa = pa.strip()
        if "@" in pa:
            domain = pa.split("@", 1)[1]
            matched = False
            for key in TRUSTED_UPI_DOMAINS.keys():
                if domain.startswith(key.replace("@", "")) or ("@" + domain).startswith(key):
                    matched = True
                    break
            if not matched:
                flags.append("UPI domain not in trusted list")
    
    if final_url and final_url != decoded_text:
        flags.append("URL redirects to a different domain")
    
    if decoded_text and any(keyword in decoded_text.lower() for keyword in SUSPICIOUS_KEYWORDS):
        flags.append("Contains suspicious keywords")
    
    if decoded_text and re.search(r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}', decoded_text):
        flags.append("Contains IP address instead of domain name")
    
    if decoded_text and len(decoded_text) > 150:
        flags.append("Unusually long URL")
    
    # NEW ENHANCED CHECKS
    if check_url_shortener(decoded_text):
        flags.append("Uses URL shortener (common in phishing)")
    
    if check_typosquatting(decoded_text):
        flags.append("Possible typosquatting of legitimate domain")
    
    if count_urgency_words(decoded_text) >= 2:
        flags.append("Contains urgency-inducing language")
    
    if count_threat_words(decoded_text) >= 2:
        flags.append("Contains threatening/fear-inducing language")
    
    if check_reward_keywords(decoded_text) >= 2:
        flags.append("Contains reward/prize language (common in scams)")
    
    amount = extract_amount(decoded_text)
    if amount > 0:
        if amount > 10000:
            flags.append(f"High transaction amount (₹{amount:.2f})")
        if check_round_amount(decoded_text):
            flags.append("Suspiciously round amount (common in scams)")
    
    similarity = check_similar_to_flagged(decoded_text)
    if similarity > 0.8:
        flags.append(f"Very similar to previously flagged QR ({similarity*100:.0f}% match)")
    
    return flags

# ----------------- ML helpers -----------------
def load_or_train_model():
    # Check if model files exist and are not empty/corrupted
    model_exists = os.path.exists(MODEL_FILE) and os.path.getsize(MODEL_FILE) > 0
    vectorizer_exists = os.path.exists(VECTORIZER_FILE) and os.path.getsize(VECTORIZER_FILE) > 0
    
    # Expanded training dataset
    sample_data = [
        ("https://www.google.com", 0),
        ("https://secure.paypal.com", 0),
        ("http://login-update.com/paytm", 1),
        ("http://upi-id-confirm-payment.ru", 1),
        ("https://yourbank.secure-account-verification.net", 1),
        ("https://www.amazon.in", 0),
        ("http://fakeupi-verification.com", 1),
        ("https://phonepe.com", 0),
        ("https://netbanking.hdfcbank.com", 0),
        ("http://secure-update-account.xyz", 1),
        ("https://www.icicibank.com", 0),
        ("http://verify-your-upi.xyz", 1),
        ("https://paytm.com", 0),
        ("http://immediate-payment-verification.com", 1),
        ("https://www.sbi.co.in", 0),
        ("http://account-confirmation-required.com", 1),
        ("https://www.axisbank.com", 0),
        ("http://urgent-security-update.com", 1),
        ("https://www.wikipedia.org", 0),
        ("http://payment-failure-retry.com", 1),
    ]
    texts, labels = zip(*sample_data)

    # If files don't exist or are corrupted, train new model
    if not model_exists or not vectorizer_exists:
        print("🔄 Training new ML model...")
        vectorizer = CountVectorizer(ngram_range=(1, 2), max_features=1000)
        X = vectorizer.fit_transform(texts)
        
        # Split data for evaluation
        X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2, random_state=42)
        
        model = LogisticRegression()
        model.fit(X_train, y_train)
        
        # Evaluate model
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        # Save model and vectorizer
        try:
            joblib.dump(model, MODEL_FILE)
            joblib.dump(vectorizer, VECTORIZER_FILE)
            print(f"✅ Model trained successfully! Accuracy: {accuracy:.2%}")
        except Exception as e:
            print(f"❌ Error saving model: {e}")
        
        return model, vectorizer
    else:
        # Try to load existing model files
        try:
            model = joblib.load(MODEL_FILE)
            vectorizer = joblib.load(VECTORIZER_FILE)
            print("✅ Model loaded successfully from cache")
            return model, vectorizer
        except (EOFError, Exception) as e:
            print(f"⚠️ Model files corrupted. Retraining... Error: {e}")
            
            # Remove corrupted files
            if os.path.exists(MODEL_FILE):
                os.remove(MODEL_FILE)
            if os.path.exists(VECTORIZER_FILE):
                os.remove(VECTORIZER_FILE)
            
            # Recursively call to train new model
            return load_or_train_model()

# Initialize model in session state
if 'model_initialized' not in st.session_state:
    # Clean up any corrupted files first
    if os.path.exists(MODEL_FILE) and os.path.getsize(MODEL_FILE) == 0:
        os.remove(MODEL_FILE)
    if os.path.exists(VECTORIZER_FILE) and os.path.getsize(VECTORIZER_FILE) == 0:
        os.remove(VECTORIZER_FILE)
    
    # Load model
    try:
        model, vectorizer = load_or_train_model()
        st.session_state.model_initialized = True
        st.session_state.ml_model = model
        st.session_state.ml_vectorizer = vectorizer
    except Exception as e:
        st.error(f"❌ Failed to initialize ML model: {e}")
        # Fallback: create simple model
        from sklearn.feature_extraction.text import CountVectorizer
        from sklearn.linear_model import LogisticRegression
        sample_data = [("test", 0)]
        vectorizer = CountVectorizer()
        X = vectorizer.fit_transform([text for text, _ in sample_data])
        model = LogisticRegression()
        model.fit(X, [label for _, label in sample_data])
        st.session_state.model_initialized = True
        st.session_state.ml_model = model
        st.session_state.ml_vectorizer = vectorizer

# Update ml_predict function to use session state
def ml_predict(decoded_text):
    if not decoded_text.startswith("http"):
        return None, 0  # only classify URLs
    
    model = st.session_state.ml_model
    vectorizer = st.session_state.ml_vectorizer
    
    X = vectorizer.transform([decoded_text])
    pred = model.predict(X)[0]
    proba = model.predict_proba(X)[0]
    confidence = max(proba)
    return "SPAM" if pred == 1 else "SAFE", confidence

def predict_spam(suspicious_reasons, flag_count, decoded_text, pn=None, username=None):
    """
    Enhanced spam prediction with comprehensive feature analysis
    """
    # Extract comprehensive features
    features, risk_score = extract_comprehensive_features(decoded_text, None, pn, username)
    
    # Critical failures - immediate SPAM classification
    if flag_count and flag_count >= 3:
        return "SPAM", f"Flagged {flag_count} times by community (Risk: {risk_score}/100)", 0.95
    
    if not pn or pn.strip() == "":
        return "SPAM", f"Missing payee name - strong fraud indicator (Risk: {risk_score}/100)", 0.90
    
    if suspicious_reasons:
        confidence = min(0.75 + (len(suspicious_reasons) * 0.05), 0.95)
        return "SPAM", f"Multiple red flags detected (Risk: {risk_score}/100): " + ", ".join(suspicious_reasons[:3]), confidence
    
    # Risk score-based classification
    if risk_score >= 70:
        return "SPAM", f"High risk score: {risk_score}/100. Multiple fraud indicators detected.", 0.85
    elif risk_score >= 50:
        return "SPAM", f"Moderate-high risk: {risk_score}/100. Proceed with extreme caution.", 0.75
    elif risk_score >= 30:
        return "SAFE", f"Low-moderate risk: {risk_score}/100. Some minor concerns detected.", 0.65
    
    # ML model prediction
    ml_result, ml_confidence = ml_predict(decoded_text)
    if ml_result == "SPAM":
        return "SPAM", f"ML model detected fraud (Risk: {risk_score}/100)", ml_confidence
    
    # All checks passed
    confidence = max(0.80, 1.0 - (risk_score / 100))
    return "SAFE", f"Low risk: {risk_score}/100. No major concerns detected.", confidence
# ----------------- Visualization helpers -----------------
def plot_scan_history():
    history = get_scan_history(100)
    if not history:
        return None
        
    df = pd.DataFrame(history, columns=["timestamp", "username", "raw_data", "decoded_url", "prediction", "confidence", "is_flagged"])
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['date'] = df['timestamp'].dt.date
    
    # Create summary statistics
    daily_scans = df.groupby('date').size()
    daily_spam = df[df['prediction'] == 'SPAM'].groupby('date').size()
    
    # Create subplots with Plotly
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Daily Scan Activity', 'Prediction Distribution'),
        specs=[[{"type": "scatter"}, {"type": "pie"}]]
    )
    
    # Add line chart for daily scans
    fig.add_trace(
        go.Scatter(x=daily_scans.index, y=daily_scans.values, mode='lines+markers', name='Total Scans'),
        row=1, col=1
    )
    
    # Add line chart for daily spam
    fig.add_trace(
        go.Scatter(x=daily_spam.index, y=daily_spam.values, mode='lines+markers', name='Spam Detected'),
        row=1, col=1
    )
    
    # Add pie chart for prediction distribution
    pred_counts = df['prediction'].value_counts()
    fig.add_trace(
        go.Pie(labels=pred_counts.index, values=pred_counts.values, hole=0.3),
        row=1, col=2
    )
    
    # Update layout
    fig.update_layout(height=400, showlegend=True, title_text="Scan Analytics")
    fig.update_xaxes(title_text="Date", row=1, col=1)
    fig.update_yaxes(title_text="Number of Scans", row=1, col=1)
    
    return fig


def plot_user_scan_history(username):
    scans = get_user_scans(username, 100)
    if not scans:
        return None
        
    df = pd.DataFrame(scans, columns=["timestamp", "raw_data", "decoded_url", "prediction", "confidence", "is_flagged"])
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['date'] = df['timestamp'].dt.date
    
    # Create summary statistics
    daily_scans = df.groupby('date').size()
    daily_spam = df[df['prediction'] == 'SPAM'].groupby('date').size()
    
    # Create subplots with Plotly
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Your Daily Scan Activity', 'Your Prediction Distribution'),
        specs=[[{"type": "scatter"}, {"type": "pie"}]]
    )
    
    # Add line chart for daily scans
    fig.add_trace(
        go.Scatter(x=daily_scans.index, y=daily_scans.values, mode='lines+markers', name='Your Scans'),
        row=1, col=1
    )
    
    # Add line chart for daily spam
    fig.add_trace(
        go.Scatter(x=daily_spam.index, y=daily_spam.values, mode='lines+markers', name='Your Spam Detections'),
        row=1, col=1
    )
    
    # Add pie chart for prediction distribution
    pred_counts = df['prediction'].value_counts()
    fig.add_trace(
        go.Pie(labels=pred_counts.index, values=pred_counts.values, hole=0.3),
        row=1, col=2
    )
    
    # Update layout
    fig.update_layout(height=400, showlegend=True, title_text="Your Scan Analytics")
    fig.update_xaxes(title_text="Date", row=1, col=1)
    fig.update_yaxes(title_text="Number of Scans", row=1, col=1)
    
    return fig


def plot_flagged_records():
    rows = list_all_flags()
    if not rows:
        return None
        
    df = pd.DataFrame(rows, columns=["id", "raw_data", "decoded_url", "pa", "pn", "bank_name", "flag_count", "first_flagged_at", "last_flagged_at"])
    df['first_flagged_at'] = pd.to_datetime(df['first_flagged_at'])
    df['date'] = df['first_flagged_at'].dt.date
    
    # Group by date and count flags
    daily_flags = df.groupby('date').size()
    
    # Create bar chart for daily flags
    fig = px.bar(x=daily_flags.index, y=daily_flags.values, 
                 title="Daily Flagged QR Codes",
                 labels={'x': 'Date', 'y': 'Number of Flags'})
    
    return fig

# ----------------- UI Components -----------------
def show_login_form():
    st.markdown('<div class="fade-in">', unsafe_allow_html=True)
    
    # Create centered container
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.markdown("""
        <div class="dashboard-card">
            <h2 style="text-align: center; color: #667eea; margin-bottom: 2rem;">🔑 Login to Your Account</h2>
        </div>
        """, unsafe_allow_html=True)
        
        with st.form("login_form", clear_on_submit=False):
            username = st.text_input("👤 Username", placeholder="Enter your username")
            password = st.text_input("🔒 Password", type="password", placeholder="Enter your password")
            
            col_a, col_b, col_c = st.columns([1, 2, 1])
            with col_b:
                submit = st.form_submit_button("🚀 Login", use_container_width=True)
            
            if submit:
                if not username or not password:
                    st.error("⚠️ Please fill in all fields")
                elif verify_user(username, password):
                    st.session_state.user_logged_in = True
                    st.session_state.username = username
                    st.success("✅ Login successful!")
                    time.sleep(1)
                    st.rerun()
                else:
                    st.error("❌ Invalid username or password")
        
        st.markdown("---")
        st.markdown("<p style='text-align: center;'>Don't have an account?</p>", unsafe_allow_html=True)
        
        col_x, col_y, col_z = st.columns([1, 2, 1])
        with col_y:
            if st.button("📝 Create New Account", use_container_width=True):
                st.session_state.current_page = "Sign Up"
                st.rerun()
    
    st.markdown('</div>', unsafe_allow_html=True)


def show_signup_form():
    st.markdown('<div class="fade-in">', unsafe_allow_html=True)
    
    # Create centered container
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.markdown("""
        <div class="dashboard-card">
            <h2 style="text-align: center; color: #667eea; margin-bottom: 2rem;">📝 Create a New Account</h2>
        </div>
        """, unsafe_allow_html=True)
        
        with st.form("signup_form", clear_on_submit=False):
            username = st.text_input("👤 Username", placeholder="Choose a unique username")
            email = st.text_input("📧 Email", placeholder="Enter your email address")
            password = st.text_input("🔒 Password", type="password", placeholder="Create a strong password")
            confirm_password = st.text_input("🔒 Confirm Password", type="password", placeholder="Re-enter your password")
            
            col_a, col_b, col_c = st.columns([1, 2, 1])
            with col_b:
                submit = st.form_submit_button("🎉 Create Account", use_container_width=True)
            
            if submit:
                if not username or not email or not password:
                    st.error("⚠️ Please fill in all fields")
                elif password != confirm_password:
                    st.error("❌ Passwords do not match")
                elif len(password) < 6:
                    st.error("❌ Password must be at least 6 characters long")
                elif username_exists(username):
                    st.error("❌ Username already exists")
                elif email_exists(email):
                    st.error("❌ Email already registered")
                else:
                    if create_user(username, email, password):
                        st.success("🎉 Account created successfully! Please login.")
                        st.session_state.current_page = "Login"
                        time.sleep(2)
                        st.rerun()
                    else:
                        st.error("❌ Failed to create account. Please try again.")
        
        st.markdown("---")
        st.markdown("<p style='text-align: center;'>Already have an account?</p>", unsafe_allow_html=True)
        
        col_x, col_y, col_z = st.columns([1, 2, 1])
        with col_y:
            if st.button("🔑 Back to Login", use_container_width=True):
                st.session_state.current_page = "Login"
                st.rerun()
    
    st.markdown('</div>', unsafe_allow_html=True)


def show_user_dashboard():
    st.markdown(f"""
    <div class="dashboard-card">
        <h3>👋 Welcome, {st.session_state.username}!</h3>
        <p><strong>Email:</strong> {get_user_email(st.session_state.username)}</p>
    </div>
    """, unsafe_allow_html=True)
    
    if st.sidebar.button("🚪 Logout", use_container_width=True):
        st.session_state.user_logged_in = False
        st.session_state.username = None
        st.session_state.current_page = "Home"
        st.rerun()
    
    # User navigation
    st.sidebar.markdown("### 🧭 Navigation")
    user_nav = st.sidebar.radio("", ["🔍 Scan QR Code", "📊 My Scan History", "🧪 Generate Test QR", "📝 Report Issue"], label_visibility="collapsed")
    
    if user_nav == "🔍 Scan QR Code":
        show_qr_scanner()
    elif user_nav == "📊 My Scan History":
        show_user_history()
    elif user_nav == "🧪 Generate Test QR":
        show_qr_generator()
    elif user_nav == "📝 Report Issue":
        show_report_issue()

# Enhanced function to extract comprehensive UPI and banking information
def extract_comprehensive_info(decoded_text, pa=None, pn=None):
    """Extract comprehensive information from QR code including banking details"""
    info = {
        'pa': pa,
        'pn': pn,
        'bank_name': None,
        'bank_code': None,
        'account_type': None,
        'amount': None,
        'transaction_ref': None,
        'merchant_code': None,
        'final_bank_destination': None,
        'risk_indicators': []
    }
    
    # Extract UPI parameters if it's a UPI string
    if 'upi:' in decoded_text.lower() or 'upi://' in decoded_text.lower():
        try:
            from urllib.parse import urlparse, parse_qs, unquote
            
            if '?' in decoded_text:
                qs = decoded_text.split('?', 1)[1]
                params = parse_qs(qs)
                
                # Extract additional UPI parameters
                info['amount'] = params.get('am', [None])[0]
                info['transaction_ref'] = params.get('tr', [None])[0]
                info['merchant_code'] = params.get('mc', [None])[0]
                
                # Extract currency
                info['currency'] = params.get('cu', ['INR'])[0]
                
                # Extract transaction note
                info['transaction_note'] = params.get('tn', [None])[0]
                
        except Exception as e:
            info['risk_indicators'].append(f"Failed to parse UPI parameters: {str(e)}")
    
    # Enhanced bank information extraction
    if pa and '@' in pa:
        domain = pa.split('@')[1].lower()
        info['bank_code'] = domain
        
        # Enhanced bank mapping with more details
        enhanced_bank_mapping = {
            'oksbi': {
                'name': 'State Bank of India',
                'code': 'SBIN',
                'type': 'Public Sector Bank',
                'headquarters': 'Mumbai, Maharashtra'
            },
            'okaxis': {
                'name': 'Axis Bank',
                'code': 'UTIB',
                'type': 'Private Sector Bank',
                'headquarters': 'Mumbai, Maharashtra'
            },
            'okicici': {
                'name': 'ICICI Bank',
                'code': 'ICIC',
                'type': 'Private Sector Bank',
                'headquarters': 'Mumbai, Maharashtra'
            },
            'okhdfcbank': {
                'name': 'HDFC Bank',
                'code': 'HDFC',
                'type': 'Private Sector Bank',
                'headquarters': 'Mumbai, Maharashtra'
            },
            'ybl': {
                'name': 'PhonePe (Yes Bank Limited)',
                'code': 'YESB',
                'type': 'Private Sector Bank',
                'headquarters': 'Mumbai, Maharashtra'
            },
            'paytm': {
                'name': 'Paytm Payments Bank',
                'code': 'PYTM',
                'type': 'Payments Bank',
                'headquarters': 'Noida, Uttar Pradesh'
            },
            'ibl': {
                'name': 'IDBI Bank',
                'code': 'IBKL',
                'type': 'Public Sector Bank',
                'headquarters': 'Mumbai, Maharashtra'
            },
            'cnrb': {
                'name': 'Canara Bank',
                'code': 'CNRB',
                'type': 'Public Sector Bank',
                'headquarters': 'Bangalore, Karnataka'
            },
            'federal': {
                'name': 'Federal Bank',
                'code': 'FDRL',
                'type': 'Private Sector Bank',
                'headquarters': 'Kochi, Kerala'
            },
            'kotak': {
                'name': 'Kotak Mahindra Bank',
                'code': 'KKBK',
                'type': 'Private Sector Bank',
                'headquarters': 'Mumbai, Maharashtra'
            }
        }
        
        # Find matching bank
        bank_info = None
        for key, bank_data in enhanced_bank_mapping.items():
            if domain.startswith(key) or domain == key:
                bank_info = bank_data
                break
        
        if bank_info:
            info['bank_name'] = bank_info['name']
            info['bank_swift_code'] = bank_info['code']
            info['bank_type'] = bank_info['type']
            info['bank_headquarters'] = bank_info['headquarters']
            info['final_bank_destination'] = f"{bank_info['name']} ({bank_info['headquarters']})"
        else:
            info['bank_name'] = f"Unknown Bank ({domain})"
            info['final_bank_destination'] = f"Unknown Bank with domain: {domain}"
            info['risk_indicators'].append("Unknown or unverified bank domain")
    
    # Risk assessment based on extracted information
    if not info['pn'] or not info['pn'].strip():
        info['risk_indicators'].append("Missing payee name - high fraud risk")
    
    if info['amount'] and float(info['amount']) > 50000:
        info['risk_indicators'].append("High amount transaction - verify recipient")
    
    if not info['bank_name'] or 'Unknown' in info['bank_name']:
        info['risk_indicators'].append("Unrecognized bank domain")
    
    return info


# Enhanced display function for QR scanner
def display_enhanced_qr_info(decoded, pa, pn, final_url, is_url):
    """Display comprehensive QR code information with banking details"""
    
    # Get comprehensive information
    comprehensive_info = extract_comprehensive_info(decoded, pa, pn)
    
    st.markdown("### 📋 Comprehensive QR Information")
    
    # Basic Information
    with st.expander("📱 Basic QR Information", expanded=True):
        col1, col2 = st.columns(2)
        
        with col1:
            if comprehensive_info['pa']:
                st.info(f"**💳 Payment Address:** {comprehensive_info['pa']}")
            if comprehensive_info['pn']:
                st.success(f"**👤 Payee Name:** {comprehensive_info['pn']}")
            else:
                st.warning("**⚠️ Payee Name:** Not provided (Risk Factor)")
                
        with col2:
            if comprehensive_info['amount']:
                st.info(f"**💰 Amount:** ₹{comprehensive_info['amount']}")
            if comprehensive_info['transaction_ref']:
                st.info(f"**🔗 Transaction Ref:** {comprehensive_info['transaction_ref']}")
    
    # Banking Information
    if comprehensive_info['bank_name']:
        with st.expander("🏦 Banking Information", expanded=True):
            col1, col2 = st.columns(2)
            
            with col1:
                st.success(f"**🏦 Bank Name:** {comprehensive_info['bank_name']}")
                if comprehensive_info.get('bank_type'):
                    st.info(f"**🏷️ Bank Type:** {comprehensive_info['bank_type']}")
                if comprehensive_info.get('bank_swift_code'):
                    st.info(f"**🔢 Bank Code:** {comprehensive_info['bank_swift_code']}")
                    
            with col2:
                if comprehensive_info.get('final_bank_destination'):
                    st.success(f"**🎯 Final Destination:** {comprehensive_info['final_bank_destination']}")
                if comprehensive_info.get('bank_headquarters'):
                    st.info(f"**📍 Bank HQ:** {comprehensive_info['bank_headquarters']}")
    
    # URL Information (if applicable)
    if is_url:
        with st.expander("🌐 URL Information"):
            st.info(f"**🔗 Original URL:** {decoded}")
            st.info(f"**➡️ Final URL:** {final_url}")
            st.info(f"**🌍 Domain:** {get_domain_of_url(final_url)}")
    
    # Risk Assessment
    if comprehensive_info['risk_indicators']:
        with st.expander("⚠️ Risk Assessment", expanded=True):
            st.error("**🚨 Risk Indicators Detected:**")
            for risk in comprehensive_info['risk_indicators']:
                st.write(f"• {risk}")
    else:
        st.success("✅ **No immediate risk indicators detected**")
    
    return comprehensive_info

def cleanup_old_scan_duplicates():
    """Remove potential duplicate scan entries from database"""
    try:
        conn = sqlite3.connect(SCAN_HISTORY_FILE)
        c = conn.cursor()
        
        # Remove duplicates keeping only the latest entry for each user+raw_data combination within 5 minutes
        c.execute("""
            DELETE FROM scan_history 
            WHERE id NOT IN (
                SELECT MAX(id)
                FROM scan_history s1
                WHERE NOT EXISTS (
                    SELECT 1 FROM scan_history s2 
                    WHERE s2.username = s1.username 
                    AND s2.raw_data = s1.raw_data 
                    AND s2.timestamp > s1.timestamp 
                    AND datetime(s2.timestamp) <= datetime(s1.timestamp, '+5 minutes')
                )
                GROUP BY username, raw_data, date(timestamp)
            )
        """)
        
        deleted_count = c.rowcount
        conn.commit()
        conn.close()
        
        if deleted_count > 0:
            print(f"Cleaned up {deleted_count} duplicate scan entries")
            
        return deleted_count
    except Exception as e:
        print(f"Error cleaning up scan history: {e}")
        return 0
    
def show_qr_scanner():
    st.markdown("""
    <div class="logo-container">
        <h1 class="main-header">🔍 QR Code Scanner</h1>
        <p class="logo-subtitle">Upload or capture a QR code to analyze its safety</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 1], gap="large")
    
    with col1:
        st.markdown("""
        <div class="dashboard-card">
            <h3 style="color: #667eea;">📤 Input Method</h3>
        </div>
        """, unsafe_allow_html=True)
        
        input_mode = st.radio("Select input method:", ["📁 Upload Image", "📸 Use Camera"], label_visibility="collapsed")
        
        uploaded = None
        if input_mode == "📁 Upload Image":
            uploaded = st.file_uploader("Upload QR image (PNG/JPG)", type=["png", "jpg", "jpeg"])
            st.info("💡 Tip: Make sure the QR code is clear and well-lit for best results")
        else:
            cam = st.camera_input("Take a picture of the QR code")
            uploaded = cam

    if uploaded is not None:
        with st.spinner("🔄 Decoding QR code..."):
            decoded = decode_qr_from_uploadedfile(uploaded)
            
        if not decoded:
            st.markdown("""
            <div class="danger-card">
                <h4>❌ No QR Code Detected</h4>
                <p>No QR code detected or QR not readable. Try a clearer photo or upload a different image.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="success-card">
                <h4>✅ QR Code Decoded Successfully!</h4>
            </div>
            """, unsafe_allow_html=True)
            
            with col2:
                st.markdown("""
                <div class="dashboard-card">
                    <h3 style="color: #667eea;">🔍 Analysis Results</h3>
                </div>
                """, unsafe_allow_html=True)
                
                # Display decoded content
                st.code(decoded, language="text")
                
                # Parse UPI payload if available
                parsed = parse_upi_payload(decoded)
                pa = parsed.get("pa")
                pn = parsed.get("pn")
                
                # Check for URL redirects
                final_url = None
                is_url = decoded.startswith("http://") or decoded.startswith("https://")
                if is_url:
                    with st.spinner("🌐 Checking URL redirects..."):
                        final_url = try_follow_redirects(decoded)
                else:
                    final_url = decoded
                
                # Check for existing flags BEFORE other analysis
                rec = get_flag_record(decoded)
                flag_count = rec[6] if rec else 0
                
                # Run security checks
                suspicious_reasons = check_suspicious(pa, decoded, final_url)
                
                # Make prediction with enhanced features
                status, reason, confidence = predict_spam(
                    suspicious_reasons, 
                    flag_count, 
                    decoded, 
                    pn, 
                    st.session_state.username
                )
                
                # Record scan in history
                add_to_scan_history(
                    st.session_state.username, 
                    decoded, 
                    final_url, 
                    status, 
                    confidence, 
                    flag_count > 0
                )
                
                # Display comprehensive information
                comprehensive_info = display_enhanced_qr_info(decoded, pa, pn, final_url, is_url)
                
                # ========== ADD ADVANCED FEATURE ANALYSIS SECTION ==========
                st.markdown("---")
                st.markdown("### 🔬 Advanced Security Analysis")
                
                # Extract comprehensive features
                features, risk_score = extract_comprehensive_features(
                    decoded, pa, pn, st.session_state.username
                )
                
                # Risk score gauge with color coding
                col_risk1, col_risk2, col_risk3 = st.columns([1, 2, 1])
                with col_risk2:
                    # Determine risk level and color
                    if risk_score < 30:
                        risk_level = "Low Risk"
                        gradient = "linear-gradient(135deg, #28a745 0%, #20c997 100%)"
                    elif risk_score < 60:
                        risk_level = "Moderate Risk"
                        gradient = "linear-gradient(135deg, #ffc107 0%, #fd7e14 100%)"
                    else:
                        risk_level = "High Risk"
                        gradient = "linear-gradient(135deg, #dc3545 0%, #fd7e14 100%)"
                    
                    st.markdown(f"""
                    <div style="text-align: center; padding: 1.5rem; background: {gradient}; border-radius: 15px; color: white; box-shadow: 0 4px 15px rgba(0,0,0,0.2);">
                        <h2 style="margin: 0; font-size: 3rem; font-weight: bold;">{risk_score}/100</h2>
                        <p style="margin: 0.5rem 0 0 0; font-size: 1.2rem; font-weight: 600;">{risk_level}</p>
                        <p style="margin: 0.3rem 0 0 0; font-size: 0.9rem; opacity: 0.9;">Composite Risk Score</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Feature breakdown in expandable section
                with st.expander("📊 Detailed Feature Analysis", expanded=False):
                    col_feat1, col_feat2 = st.columns(2)
                    
                    with col_feat1:
                        st.markdown("**🔍 Basic Checks:**")
                        st.write(f"• Payee Name: {'✅ Present' if features['has_pn'] else '❌ Missing (High Risk)'}")
                        st.write(f"• UPI Address: {'✅ Present' if features['has_pa'] else '❌ Missing'}")
                        st.write(f"• Type: {'🌐 URL' if features['is_url'] else '💳 UPI Payment'}")
                        
                        st.markdown("")
                        st.markdown("**💰 Amount Analysis:**")
                        if features['amount'] > 0:
                            st.write(f"• Amount: ₹{features['amount']:.2f}")
                            st.write(f"• Round Amount: {'⚠️ Yes (Suspicious)' if features['is_round_amount'] else '✅ No'}")
                            st.write(f"• High Amount: {'⚠️ Yes (>₹10,000)' if features['is_high_amount'] else '✅ No'}")
                        else:
                            st.write("• No amount specified in QR")
                        
                        st.markdown("")
                        st.markdown("**👥 Community Data:**")
                        if features['flag_record_exists']:
                            st.write(f"• Previously Flagged: ⚠️ Yes")
                        else:
                            st.write(f"• Previously Flagged: ✅ No")
                        
                        if features['similarity_to_flagged'] > 0.3:
                            st.write(f"• Similarity to Flagged: ⚠️ {features['similarity_to_flagged']*100:.0f}%")
                        else:
                            st.write(f"• Similarity to Flagged: ✅ Low ({features['similarity_to_flagged']*100:.0f}%)")
                    
                    with col_feat2:
                        st.markdown("**🌐 URL Security:**")
                        if features['is_url']:
                            st.write(f"• URL Shortener: {'⚠️ Detected (High Risk)' if features['uses_shortener'] else '✅ Not detected'}")
                            st.write(f"• Typosquatting: {'⚠️ Detected (Phishing)' if features['has_typosquatting'] else '✅ Not detected'}")
                            st.write(f"• IP Address: {'⚠️ Contains IP' if features['has_ip_address'] else '✅ Domain name'}")
                            st.write(f"• URL Length: {features['url_length']} chars {'⚠️ (Too long)' if features['url_length'] > 150 else ''}")
                            st.write(f"• Entropy Score: {features['url_entropy']:.2f} {'⚠️ (High randomness)' if features['url_entropy'] > 4.5 else ''}")
                        else:
                            st.write("• Not a URL-based QR code")
                        
                        st.markdown("")
                        st.markdown("**🎭 Social Engineering Detection:**")
                        urgency_emoji = "⚠️" if features['urgency_score'] >= 2 else "✅"
                        threat_emoji = "⚠️" if features['threat_score'] >= 2 else "✅"
                        authority_emoji = "⚠️" if features['authority_score'] >= 2 else "✅"
                        reward_emoji = "⚠️" if features['reward_score'] >= 2 else "✅"
                        
                        st.write(f"• Urgency Words: {urgency_emoji} {features['urgency_score']} detected")
                        st.write(f"• Threat Words: {threat_emoji} {features['threat_score']} detected")
                        st.write(f"• Authority Claims: {authority_emoji} {features['authority_score']} detected")
                        st.write(f"• Reward Words: {reward_emoji} {features['reward_score']} detected")
                        
                        # Calculate social engineering risk
                        social_eng_score = (features['urgency_score'] + features['threat_score'] + 
                                          features['authority_score'] + features['reward_score'])
                        if social_eng_score >= 5:
                            st.error("⚠️ **High social engineering risk detected!**")
                        elif social_eng_score >= 3:
                            st.warning("⚠️ **Moderate social engineering indicators**")
                    
                    # High similarity warning
                    if features['similarity_to_flagged'] > 0.7:
                        st.error(f"🚨 **WARNING:** This QR is {features['similarity_to_flagged']*100:.0f}% similar to previously flagged malicious QR codes!")
                
                # Risk interpretation guide
                with st.expander("ℹ️ How to Interpret Risk Scores", expanded=False):
                    st.markdown("""
                    **Risk Score Ranges:**
                    - **0-29 (Low Risk):** ✅ QR appears safe with no major concerns
                    - **30-59 (Moderate Risk):** ⚠️ Some suspicious indicators present, proceed with caution
                    - **60-100 (High Risk):** 🚨 Multiple fraud indicators detected, DO NOT PROCEED
                    
                    **What Increases Risk Score:**
                    - Missing payee information (+15 points)
                    - High or round payment amounts (+15 points)
                    - URL shorteners or IP addresses (+25 points)
                    - Social engineering language (+30 points)
                    - Similarity to flagged QRs (+10 points)
                    """)
                
                # ========== END ADVANCED FEATURE ANALYSIS ==========
                
                # Display flag status
                st.markdown("---")
                if rec:
                    st.markdown(f"""
                    <div class="warning-card">
                        <h4>⚠️ Previously Flagged by Community</h4>
                        <p>This QR code has been flagged <strong>{rec[6]} time(s)</strong> by other users.</p>
                        <p><small>First flagged: {rec[7]}</small></p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown("""
                    <div class="info-card">
                        <h4>ℹ️ First Time Scan</h4>
                        <p>This QR code has not been flagged by the community yet.</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Display prediction result
                st.markdown("### 🎯 Final Security Verdict")
                if status == "SPAM":
                    st.markdown(f"""
                    <div class="danger-card">
                        <h4>🚨 DANGER: MALICIOUS QR CODE DETECTED</h4>
                        <p><strong>Confidence:</strong> {confidence:.2%}</p>
                        <p><strong>Analysis:</strong> {reason}</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Show detailed warnings for SPAM
                    with st.expander("🔍 Why This QR is Dangerous", expanded=True):
                        if suspicious_reasons:
                            st.error("**⚠️ Detected Threats:**")
                            for idx, indicator in enumerate(suspicious_reasons, 1):
                                st.write(f"{idx}. {indicator}")
                        
                        if flag_count > 0:
                            st.write(f"\n**📊 Community Reports:** {flag_count} users have flagged this QR")
                            
                        st.error("\n**🛡️ SECURITY RECOMMENDATION:**")
                        st.markdown("""
                        - ❌ **DO NOT** scan or pay through this QR code
                        - 🚫 **DO NOT** click any links from this QR
                        - 📞 If from someone you know, contact them directly to verify
                        - 🚩 Consider reporting this to authorities if it's a phishing attempt
                        - 🔒 Never share personal/financial information through suspicious QRs
                        """)
                else:
                    st.markdown(f"""
                    <div class="success-card">
                        <h4>✅ SAFE: No Major Threats Detected</h4>
                        <p><strong>Confidence:</strong> {confidence:.2%}</p>
                        <p><strong>Analysis:</strong> {reason}</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Still show precautions even for safe QRs
                    if risk_score > 20:
                        with st.expander("⚠️ Safety Precautions", expanded=False):
                            st.info("""
                            **Even though this QR appears safe, always:**
                            - ✓ Verify the recipient before making payments
                            - ✓ Double-check the amount before confirming
                            - ✓ Ensure you trust the source of this QR code
                            - ✓ Report if you notice anything suspicious later
                            """)
                
                # Flagging option
                st.markdown("---")
                st.markdown("### 🚩 Help Protect the Community")
                st.write("If you believe this QR code is fraudulent, flag it to warn other users:")
                
                col_flag1, col_flag2, col_flag3 = st.columns([1, 2, 1])
                with col_flag2:
                    if st.button("🚩 Flag as Suspicious", use_container_width=True, type="secondary"):
                        upsert_flag(decoded, final_url, pa, pn, comprehensive_info.get('bank_name', ''))
                        st.success("✅ Thank you! Your flag has been recorded and will help protect others.")
                        st.balloons()
                        time.sleep(2)
                        st.rerun()
    else:
        st.markdown("""
        <div class="info-card">
            <h4>📋 How to Use QR Scanner</h4>
            <p><strong>Step 1:</strong> Choose your input method (upload or camera)</p>
            <p><strong>Step 2:</strong> Provide the QR code image</p>
            <p><strong>Step 3:</strong> Wait for comprehensive analysis</p>
            <p><strong>Step 4:</strong> Review security assessment and risk score</p>
            <p><strong>Step 5:</strong> Make an informed decision based on the results</p>
        </div>
        """, unsafe_allow_html=True)
def show_user_history():
    st.markdown("""
    <div class="logo-container">
        <h1 class="main-header">📊 Your Scan History</h1>
        <p class="logo-subtitle">View your QR code scanning activity and patterns</p>
    </div>
    """, unsafe_allow_html=True)
    
    scans = get_user_scans(st.session_state.username, 50)
    if scans:
        df = pd.DataFrame(scans, columns=["timestamp", "raw_data", "decoded_url", "prediction", "confidence", "is_flagged"])
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # Display statistics
        col1, col2, col3, col4 = st.columns(4)
        total_scans = len(df)
        spam_count = len(df[df['prediction'] == 'SPAM'])
        safe_count = total_scans - spam_count
        avg_confidence = df['confidence'].mean()
        
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <h3>{total_scans}</h3>
                <p>Total Scans</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="metric-card" style="background: linear-gradient(135deg, #28a745 0%, #20c997 100%);">
                <h3>{safe_count}</h3>
                <p>Safe QR Codes</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
            <div class="metric-card" style="background: linear-gradient(135deg, #dc3545 0%, #fd7e14 100%);">
                <h3>{spam_count}</h3>
                <p>Suspicious QRs</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown(f"""
            <div class="metric-card" style="background: linear-gradient(135deg, #6f42c1 0%, #e83e8c 100%);">
                <h3>{avg_confidence:.1%}</h3>
                <p>Avg Confidence</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Show visualization
        user_fig = plot_user_scan_history(st.session_state.username)
        if user_fig:
            st.plotly_chart(user_fig, use_container_width=True)
        
        # Display history table
        st.markdown("### 📋 Recent Scans")
        display_df = df[['timestamp', 'prediction', 'confidence', 'is_flagged']].copy()
        display_df['timestamp'] = display_df['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S')
        display_df['confidence'] = display_df['confidence'].apply(lambda x: f"{x:.1%}")
        
        st.dataframe(
            display_df.sort_values('timestamp', ascending=False),
            use_container_width=True,
            hide_index=True
        )
        
        # Export option
        csv_buffer = io.StringIO()
        df.to_csv(csv_buffer, index=False)
        csv_data = csv_buffer.getvalue().encode("utf-8")
        
        col_export1, col_export2, col_export3 = st.columns([1, 2, 1])
        with col_export2:
            st.download_button(
                label="📥 Download Scan History",
                data=csv_data,
                file_name="my_scan_history.csv",
                mime="text/csv",
                use_container_width=True
            )
    else:
        st.markdown("""
        <div class="info-card">
            <h4>📊 No Scan History Yet</h4>
            <p>You haven't scanned any QR codes yet. Start by using the QR Scanner to build your history!</p>
        </div>
        """, unsafe_allow_html=True)


def show_qr_generator():
    st.markdown("""
    <div class="logo-container">
        <h1 class="main-header">🧪 Generate Test QR Codes</h1>
        <p class="logo-subtitle">Create QR codes for testing the detection system</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 1], gap="large")
    
    with col1:
        st.markdown("""
        <div class="dashboard-card">
            <h3 style="color: #667eea;">⚙️ QR Code Configuration</h3>
        </div>
        """, unsafe_allow_html=True)
        
        qr_type = st.selectbox("🏷️ QR Code Type", 
                              ["🌐 URL", "💳 UPI Payment", "📝 Text"])
        
        if qr_type == "🌐 URL":
            url = st.text_input("🔗 Enter URL", "https://example.com", placeholder="https://example.com")
            qr_data = url
            st.info("💡 Try suspicious URLs to test the detection system")
        elif qr_type == "💳 UPI Payment":
            upi_id = st.text_input("💳 UPI ID", "username@ybl", placeholder="user@bank")
            recipient_name = st.text_input("👤 Recipient Name", "John Doe", placeholder="Recipient Name")
            amount = st.text_input("💰 Amount (optional)", "", placeholder="100.00")
            
            qr_data = f"upi://pay?pa={upi_id}&pn={recipient_name}"
            if amount:
                qr_data += f"&am={amount}"
            st.info("💡 Test with trusted and untrusted UPI domains")
        else:
            text = st.text_input("📝 Enter Text", "Sample QR Code Text", placeholder="Your text here")
            qr_data = text
            st.info("💡 Any text can be encoded in a QR code")
            
        col_gen1, col_gen2 = st.columns([1, 1])
        with col_gen1:
            if st.button("🎯 Generate QR Code", use_container_width=True):
                with st.spinner("🔄 Generating QR code..."):
                    filename = generate_qr_code(qr_data)
                    img = Image.open(filename)
                    st.session_state.generated_qr = img
                    st.session_state.qr_filename = filename
        
        with col_gen2:
            if hasattr(st.session_state, 'generated_qr') and st.session_state.generated_qr:
                with open(st.session_state.qr_filename, "rb") as file:
                    st.download_button(
                        label="📥 Download QR",
                        data=file.read(),
                        file_name="generated_qr.png",
                        mime="image/png",
                        use_container_width=True
                    )

    with col2:
        if hasattr(st.session_state, 'generated_qr') and st.session_state.generated_qr:
            st.markdown("""
            <div class="dashboard-card">
                <h3 style="color: #667eea;">📱 Generated QR Code</h3>
            </div>
            """, unsafe_allow_html=True)
            
            st.image(st.session_state.generated_qr, caption="Generated QR Code", use_column_width=True)
            
            # Show what data is encoded
            st.markdown("**🔍 Encoded Data:**")
            st.code(qr_data, language="text")
            
            # Quick test option
            if st.button("🧪 Test This QR Code", use_container_width=True):
                # Simulate scanning the generated QR
                parsed = parse_upi_payload(qr_data)
                pa = parsed.get("pa")
                pn = parsed.get("pn")
                
                # Check for existing flags
                rec = get_flag_record(qr_data)
                flag_count = rec[6] if rec else 0
                
                # Run security checks
                suspicious_reasons = check_suspicious(pa, qr_data, qr_data)
                
                # Make prediction
                status, reason, confidence = predict_spam(suspicious_reasons, flag_count, qr_data, pn)
                
                # Display results
                if status == "SPAM":
                    st.markdown(f"""
                    <div class="danger-card">
                        <h4>🚨 Test Result: {status}</h4>
                        <p><strong>Confidence:</strong> {confidence:.2%}</p>
                        <p><strong>Reason:</strong> {reason}</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="success-card">
                        <h4>✅ Test Result: {status}</h4>
                        <p><strong>Confidence:</strong> {confidence:.2%}</p>
                        <p><strong>Reason:</strong> {reason}</p>
                    </div>
                    """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="info-card">
                <h4>👈 Generate a QR Code</h4>
                <p>Configure your QR code settings on the left and click "Generate QR Code" to create it.</p>
            </div>
            """, unsafe_allow_html=True)
def show_report_issue():
    st.markdown("""
    <div class="logo-container">
        <h1 class="main-header">📝 Report an Issue</h1>
        <p class="logo-subtitle">Help us improve by reporting bugs or suggesting features</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.markdown("""
        <div class="dashboard-card">
            <h3 style="color: #667eea;">📋 Issue Details</h3>
        </div>
        """, unsafe_allow_html=True)
        
        with st.form("issue_form", clear_on_submit=True):
            issue_type = st.selectbox("🏷️ Issue Type", 
                                    ["🐛 Bug Report", "✨ Feature Request", "🔒 Security Concern", "❓ Other"])
            description = st.text_area("📝 Description", 
                                     height=150, 
                                     placeholder="Please provide detailed information about the issue...")
            email = st.text_input("📧 Contact Email (optional)", 
                                placeholder="your.email@example.com")
            
            col_submit1, col_submit2, col_submit3 = st.columns([1, 2, 1])
            with col_submit2:
                submit = st.form_submit_button("📤 Submit Report", use_container_width=True)
            
            if submit:
                if not description.strip():
                    st.error("⚠️ Please provide a description of the issue")
                else:
                    if save_report(issue_type, description, email):
                        st.success("✅ Thank you for your feedback! We'll review your report soon.")
                        st.balloons()
                    else:
                        st.error("❌ Failed to submit report. Please try again.")


def show_user_reports():
    st.markdown("""
    <div class="logo-container">
        <h1 class="main-header">📝 User Reports</h1>
        <p class="logo-subtitle">Review and manage user feedback and reports</p>
    </div>
    """, unsafe_allow_html=True)
    
    try:
        reports = get_all_reports()
        if not reports:
            st.markdown("""
            <div class="info-card">
                <h4>📝 No User Reports</h4>
                <p>No user reports have been submitted yet.</p>
            </div>
            """, unsafe_allow_html=True)
            return
            
        # Display reports statistics - Updated to handle 7 columns
        df = pd.DataFrame(reports, columns=["id", "timestamp", "issue_type", "description", "email", "status", "reporter_username"])
        
        col1, col2, col3, col4 = st.columns(4)
        total_reports = len(df)
        open_reports = len(df[df['status'] == 'Open'])
        resolved_reports = len(df[df['status'] == 'Resolved'])
        in_progress = len(df[df['status'] == 'In Progress'])
        
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <h3>{total_reports}</h3>
                <p>Total Reports</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="metric-card" style="background: linear-gradient(135deg, #dc3545 0%, #fd7e14 100%);">
                <h3>{open_reports}</h3>
                <p>Open Reports</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
            <div class="metric-card" style="background: linear-gradient(135deg, #ffc107 0%, #fd7e14 100%);">
                <h3>{in_progress}</h3>
                <p>In Progress</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown(f"""
            <div class="metric-card" style="background: linear-gradient(135deg, #28a745 0%, #20c997 100%);">
                <h3>{resolved_reports}</h3>
                <p>Resolved</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Display reports in a table
        st.markdown("### 📋 All Reports")
        display_df = df.copy()
        
        # Handle datetime and text formatting
        try:
            display_df['timestamp'] = safe_datetime_parse(display_df['timestamp']).dt.strftime('%Y-%m-%d %H:%M')
        except:
            pass
            
        try:
            display_df['description'] = display_df['description'].apply(lambda x: str(x)[:100] + "..." if len(str(x)) > 100 else str(x))
        except:
            pass
        
        # Display relevant columns
        display_columns = ["id", "timestamp", "issue_type", "description", "status", "reporter_username"]
        st.dataframe(display_df[display_columns], use_container_width=True, hide_index=True)
        
        # Report status management
        st.markdown("### 🔧 Update Report Status")
        col_update1, col_update2, col_update3 = st.columns([1, 1, 1])
        
        with col_update1:
            report_ids = df["id"].tolist()
            if report_ids:
                report_id = st.selectbox("📋 Select Report ID", report_ids)
            else:
                st.info("No reports to update")
                return
        
        with col_update2:
            new_status = st.selectbox("🏷️ New Status", ["Open", "In Progress", "Resolved", "Closed"])
        
        with col_update3:
            admin_comment = st.text_area("Admin Comment (Optional)", 
                                        placeholder="Add a note for the user...",
                                        height=60)
        
        col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
        with col_btn2:
            # Create a unique key for this button to avoid conflicts
            button_key = f"update_status_btn_{report_id}"
            
            if st.button("✅ Update Status", use_container_width=True, key=button_key):
                # Prevent double-clicking by using session state
                update_flag = f"updating_report_{report_id}"
                
                if update_flag not in st.session_state:
                    st.session_state[update_flag] = True
                    
                    try:
                        if update_report_status(report_id, new_status, admin_comment):
                            st.success(f"✅ Report #{report_id} status updated to {new_status}")
                            st.info("📧 User has been notified of the status change")
                            
                            # Clear the session state flag
                            if update_flag in st.session_state:
                                del st.session_state[update_flag]
                            
                            # Small delay before rerun to show success message
                            time.sleep(1)
                            st.rerun()
                        else:
                            st.error("Failed to update report status")
                            # Clear the flag on failure too
                            if update_flag in st.session_state:
                                del st.session_state[update_flag]
                    except Exception as e:
                        st.error(f"Error updating report: {str(e)}")
                        # Clear the flag on exception
                        if update_flag in st.session_state:
                            del st.session_state[update_flag]
                else:
                    st.warning("Update in progress, please wait...")
                    
    except Exception as e:
        st.error(f"Error loading user reports: {e}")
def show_admin_dashboard():
    st.markdown("""
    <div class="dashboard-card">
        <h2>👨‍💼 Admin Dashboard</h2>
        <p>Manage the QR Fraud Detection System</p>
    </div>
    """, unsafe_allow_html=True)
    
    if st.sidebar.button("🚪 Admin Logout", use_container_width=True):
        st.session_state.admin_logged_in = False
        st.session_state.current_page = "Home"
        st.rerun()
    
    st.sidebar.markdown("### 🛠️ Admin Navigation")
    admin_nav = st.sidebar.radio("", [
        "🚩 Flagged Records", 
        "📊 System Analytics", 
        "👥 User Management", 
        "🤖 Model Performance", 
        "📝 User Reports"
    ], label_visibility="collapsed")
    
    if admin_nav == "🚩 Flagged Records":
        show_flagged_records()
    elif admin_nav == "📊 System Analytics":
        show_system_analytics()
    elif admin_nav == "👥 User Management":
        show_user_management()
    elif admin_nav == "🤖 Model Performance":
        show_model_performance()
    elif admin_nav == "📝 User Reports":
        show_user_reports()


def show_flagged_records():
    st.markdown("""
    <div class="logo-container">
        <h1 class="main-header">🚩 Flagged QR Records</h1>
        <p class="logo-subtitle">Monitor community-reported suspicious QR codes</p>
    </div>
    """, unsafe_allow_html=True)
    
    try:
        rows = list_all_flags()
        if not rows:
            st.markdown("""
            <div class="info-card">
                <h4>📊 No Flagged Records</h4>
                <p>No QR codes have been flagged yet by the community.</p>
            </div>
            """, unsafe_allow_html=True)
            return
        
        # Show visualization
        try:
            flag_fig = plot_flagged_records()
            if flag_fig:
                st.plotly_chart(flag_fig, use_container_width=True)
        except Exception as e:
            st.warning(f"Could not generate visualization: {str(e)}")
        
        # Display statistics
        df = pd.DataFrame(rows, columns=["id", "raw_data", "decoded_url", "pa", "pn", "bank_name", "flag_count", "first_flagged_at", "last_flagged_at"])
        
        col1, col2, col3, col4 = st.columns(4)
        total_flags = len(df)
        total_flag_count = df['flag_count'].sum()
        avg_flags_per_qr = df['flag_count'].mean()
        most_flagged = df['flag_count'].max()
        
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <h3>{total_flags}</h3>
                <p>Unique QRs Flagged</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="metric-card" style="background: linear-gradient(135deg, #dc3545 0%, #fd7e14 100%);">
                <h3>{total_flag_count}</h3>
                <p>Total Flags</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
            <div class="metric-card" style="background: linear-gradient(135deg, #6f42c1 0%, #e83e8c 100%);">
                <h3>{avg_flags_per_qr:.1f}</h3>
                <p>Avg Flags per QR</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown(f"""
            <div class="metric-card" style="background: linear-gradient(135deg, #fd7e14 0%, #fa709a 100%);">
                <h3>{most_flagged}</h3>
                <p>Most Flagged</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Display table
        st.markdown("### 📋 Flagged Records")
        display_df = df.copy()
        
        # Handle datetime conversion safely
        try:
            display_df['first_flagged_at'] = pd.to_datetime(display_df['first_flagged_at'], errors='coerce')
            display_df['first_flagged_at'] = display_df['first_flagged_at'].dt.strftime('%Y-%m-%d %H:%M')
        except:
            pass
            
        try:
            if 'last_flagged_at' in display_df.columns and display_df['last_flagged_at'].notna().any():
                display_df['last_flagged_at'] = pd.to_datetime(display_df['last_flagged_at'], errors='coerce')
                display_df['last_flagged_at'] = display_df['last_flagged_at'].dt.strftime('%Y-%m-%d %H:%M')
        except:
            pass
        
        # Truncate long URLs for display
        if 'decoded_url' in display_df.columns:
            display_df['decoded_url'] = display_df['decoded_url'].apply(lambda x: str(x)[:50] + "..." if len(str(x)) > 50 else str(x))
        
        st.dataframe(display_df, use_container_width=True, hide_index=True)
        
        # Export options
        try:
            csv_buffer = io.StringIO()
            df.to_csv(csv_buffer, index=False)
            csv_data = csv_buffer.getvalue().encode("utf-8")
            
            col_export1, col_export2, col_export3 = st.columns([1, 2, 1])
            with col_export2:
                st.download_button(
                    label="📥 Download Flagged Records",
                    data=csv_data,
                    file_name="flagged_qr_records.csv",
                    mime="text/csv",
                    use_container_width=True
                )
        except Exception as e:
            st.warning(f"Export functionality unavailable: {str(e)}")
            
    except Exception as e:
        st.error(f"Error loading flagged records: {str(e)}")


def show_system_analytics():
    st.markdown("""
    <div class="logo-container">
        <h1 class="main-header">📊 System Analytics</h1>
        <p class="logo-subtitle">Monitor overall system performance and usage</p>
    </div>
    """, unsafe_allow_html=True)
    
    try:
        # Get analytics data
        scan_history = get_scan_history(1000)
        
        if not scan_history:
            st.markdown("""
            <div class="info-card">
                <h4>📊 No Data Available</h4>
                <p>No scan history data available yet. Analytics will appear once users start scanning QR codes.</p>
            </div>
            """, unsafe_allow_html=True)
            return
        
        df = pd.DataFrame(scan_history, columns=["timestamp", "username", "raw_data", "decoded_url", "prediction", "confidence", "is_flagged"])
        
        # Handle datetime conversion safely
        try:
            df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        except:
            st.warning("Could not parse timestamp data")
            return
        
        # Display key metrics
        col1, col2, col3, col4 = st.columns(4)
        
        total_scans = len(df)
        unique_users = df['username'].nunique()
        spam_count = len(df[df['prediction'] == 'SPAM'])
        spam_rate = spam_count / total_scans * 100 if total_scans > 0 else 0
        avg_confidence = df['confidence'].mean() if 'confidence' in df.columns else 0
        
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <h3>{total_scans}</h3>
                <p>Total Scans</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="metric-card" style="background: linear-gradient(135deg, #28a745 0%, #20c997 100%);">
                <h3>{unique_users}</h3>
                <p>Active Users</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
            <div class="metric-card" style="background: linear-gradient(135deg, #dc3545 0%, #fd7e14 100%);">
                <h3>{spam_rate:.1f}%</h3>
                <p>Spam Detection Rate</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown(f"""
            <div class="metric-card" style="background: linear-gradient(135deg, #6f42c1 0%, #e83e8c 100%);">
                <h3>{avg_confidence:.1%}</h3>
                <p>Avg Confidence</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Show visualization
        try:
            scan_fig = plot_scan_history()
            if scan_fig:
                st.plotly_chart(scan_fig, use_container_width=True)
        except Exception as e:
            st.warning(f"Could not generate visualization: {str(e)}")
        
        # Recent activity
        st.markdown("### 🕒 Recent Activity")
        recent_scans = df.head(10).copy()
        
        try:
            recent_scans['timestamp'] = recent_scans['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S')
        except:
            pass
            
        try:
            if 'confidence' in recent_scans.columns:
                recent_scans['confidence'] = recent_scans['confidence'].apply(lambda x: f"{x:.1%}" if pd.notna(x) else "N/A")
        except:
            pass
        
        # Truncate long data for display
        display_cols = ['timestamp', 'username', 'prediction']
        if 'confidence' in recent_scans.columns:
            display_cols.append('confidence')
        if 'is_flagged' in recent_scans.columns:
            display_cols.append('is_flagged')
            
        st.dataframe(
            recent_scans[display_cols],
            use_container_width=True,
            hide_index=True
        )
        
        # Export options
        try:
            csv_buffer = io.StringIO()
            df.to_csv(csv_buffer, index=False)
            csv_data = csv_buffer.getvalue().encode("utf-8")
            
            col_export1, col_export2, col_export3 = st.columns([1, 2, 1])
            with col_export2:
                st.download_button(
                    label="📥 Download System Analytics",
                    data=csv_data,
                    file_name="system_analytics.csv",
                    mime="text/csv",
                    use_container_width=True
                )
        except Exception as e:
            st.warning(f"Export functionality unavailable: {str(e)}")
        
        # Manual cleanup option for admins
        st.markdown("### 🧹 Database Maintenance")
        col_cleanup1, col_cleanup2, col_cleanup3 = st.columns([1, 2, 1])
        with col_cleanup2:
            if st.button("🧹 Clean Duplicate Scan Entries", use_container_width=True):
                with st.spinner("Cleaning up duplicate entries..."):
                    deleted_count = cleanup_old_scan_duplicates()
                if deleted_count > 0:
                    st.success(f"✅ Cleaned up {deleted_count} duplicate entries")
                else:
                    st.info("✅ No duplicate entries found")
                time.sleep(1)
                st.rerun()
                
    except Exception as e:
        st.error(f"Error loading system analytics: {str(e)}")

def show_user_management():
    st.markdown("""
    <div class="logo-container">
        <h1 class="main-header">👥 User Management</h1>
        <p class="logo-subtitle">Monitor and manage registered users</p>
    </div>
    """, unsafe_allow_html=True)
    
    try:
        # Display user statistics
        conn = sqlite3.connect(USER_DB_PATH)
        c = conn.cursor()
        
        c.execute("SELECT COUNT(*) FROM users")
        user_count_result = c.fetchone()
        user_count = user_count_result[0] if user_count_result else 0
        
        c.execute("SELECT COUNT(*) FROM users WHERE last_login IS NOT NULL")
        active_users_result = c.fetchone()
        active_users = active_users_result[0] if active_users_result else 0
        
        c.execute("SELECT username, email, created_at, last_login FROM users ORDER BY created_at DESC")
        users = c.fetchall()
        conn.close()
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <h3>{user_count}</h3>
                <p>Total Users</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="metric-card" style="background: linear-gradient(135deg, #28a745 0%, #20c997 100%);">
                <h3>{active_users}</h3>
                <p>Active Users</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            new_users_rate = (user_count - active_users) / user_count * 100 if user_count > 0 else 0
            st.markdown(f"""
            <div class="metric-card" style="background: linear-gradient(135deg, #6f42c1 0%, #e83e8c 100%);">
                <h3>{new_users_rate:.1f}%</h3>
                <p>New Users Rate</p>
            </div>
            """, unsafe_allow_html=True)
        
        if users:
            st.markdown("### 📋 User List")
            user_df = pd.DataFrame(users, columns=["username", "email", "created_at", "last_login"])
            
            # Handle datetime conversion safely
            try:
                user_df['created_at'] = pd.to_datetime(user_df['created_at'], errors='coerce').dt.strftime('%Y-%m-%d %H:%M')
            except:
                pass
                
            try:
                user_df['last_login'] = pd.to_datetime(user_df['last_login'], errors='coerce').dt.strftime('%Y-%m-%d %H:%M')
                user_df['last_login'] = user_df['last_login'].fillna('Never')
            except:
                user_df['last_login'] = user_df['last_login'].fillna('Never')
            
            st.dataframe(user_df, use_container_width=True, hide_index=True)
        else:
            st.markdown("""
            <div class="info-card">
                <h4>👥 No Users Registered</h4>
                <p>No users have registered yet.</p>
            </div>
            """, unsafe_allow_html=True)
            
    except Exception as e:
        st.error(f"Error loading user management data: {str(e)}")
def update_report_status(report_id, new_status, admin_comment=""):
    try:
        conn = sqlite3.connect(USER_DB_PATH)
        c = conn.cursor()
        
        # Get the report details first
        c.execute("SELECT reporter_username, issue_type, status FROM reports WHERE id = ?", (report_id,))
        result = c.fetchone()
        
        if not result:
            return False
        
        reporter_username, issue_type, current_status = result
        
        # Don't create notification if status hasn't changed
        if current_status == new_status:
            conn.close()
            return True
        
        # Update the report status
        c.execute("UPDATE reports SET status = ? WHERE id = ?", (new_status, report_id))
        
        # Create notification for the user who submitted the report
        if reporter_username and reporter_username != "anonymous":
            # Check if similar notification already exists
            message_prefix = f"Your {issue_type} report #{report_id} status updated to: {new_status}"
            
            if not notification_exists(reporter_username, report_id, f"Your {issue_type} report #{report_id} status updated to: {new_status}"):
                notification_message = message_prefix
                if admin_comment:
                    notification_message += f"\nAdmin Note: {admin_comment}"
                    
                timestamp = get_local_timestamp()
                c.execute(
                    "INSERT INTO notifications (username, message, timestamp, report_id) VALUES (?, ?, ?, ?)",
                    (reporter_username, notification_message, timestamp, report_id)
                )
        
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        st.error(f"Error updating report status: {e}")
        return False
def cleanup_duplicate_notifications():
    """Remove duplicate notifications for the same report"""
    try:
        conn = sqlite3.connect(USER_DB_PATH)
        c = conn.cursor()
        
        # Find and remove duplicates, keeping only the latest one
        c.execute("""
            DELETE FROM notifications 
            WHERE id NOT IN (
                SELECT MAX(id) 
                FROM notifications 
                GROUP BY username, report_id, substr(message, 1, 50)
                HAVING report_id IS NOT NULL
            ) AND report_id IS NOT NULL
        """)
        
        deleted_count = c.rowcount
        conn.commit()
        conn.close()
        
        return deleted_count
    except Exception as e:
        return 0

def get_user_notifications(username, mark_as_read=False):
    try:
        conn = sqlite3.connect(USER_DB_PATH)
        c = conn.cursor()
        c.execute("""
            SELECT id, message, timestamp, is_read, report_id 
            FROM notifications 
            WHERE username = ? 
            ORDER BY timestamp DESC LIMIT 10
        """, (username,))
        notifications = c.fetchall()
        
        if mark_as_read:
            c.execute("UPDATE notifications SET is_read = TRUE WHERE username = ?", (username,))
            conn.commit()
            
        conn.close()
        return notifications
    except Exception as e:
        st.error(f"Error getting notifications: {e}")

def get_unread_notification_count(username):
    """Get count of unread notifications for a user"""
    try:
        conn = sqlite3.connect(USER_DB_PATH)
        c = conn.cursor()
        c.execute("SELECT COUNT(*) FROM notifications WHERE username = ? AND is_read = FALSE", (username,))
        count = c.fetchone()[0]
        conn.close()
        return count
    except Exception as e:
        return 0
def notification_exists(username, report_id, message_prefix):
    """Check if a similar notification already exists for this report"""
    try:
        conn = sqlite3.connect(USER_DB_PATH)
        c = conn.cursor()
        c.execute("""
            SELECT COUNT(*) FROM notifications 
            WHERE username = ? AND report_id = ? AND message LIKE ?
        """, (username, report_id, f"{message_prefix}%"))
        count = c.fetchone()[0]
        conn.close()
        return count > 0
    except Exception as e:
        return False
def show_user_notifications():
    st.markdown("""
    <div class="logo-container">
        <h1 class="main-header">🔔 Your Notifications</h1>
        <p class="logo-subtitle">Stay updated on your report status changes</p>
    </div>
    """, unsafe_allow_html=True)
    
    try:
        notifications = get_user_notifications(st.session_state.username)
        
        if not notifications:
            st.markdown("""
            <div class="info-card">
                <h4>🔔 No Notifications</h4>
                <p>You don't have any notifications yet. When admins update your reports, you'll see them here!</p>
            </div>
            """, unsafe_allow_html=True)
            return
        
        st.markdown("### 📋 Recent Notifications")
        
        for notification in notifications:
            notification_id, message, timestamp, is_read, report_id = notification
            
            # Parse timestamp
            try:
                parsed_time = safe_datetime_parse(timestamp)
                time_str = parsed_time.strftime('%Y-%m-%d %H:%M:%S') if parsed_time else timestamp
            except:
                time_str = str(timestamp)
            
            # Create notification card
            read_status = "✅ Read" if is_read else "🔴 Unread"
            card_style = "info-card" if is_read else "warning-card"
            
            st.markdown(f"""
            <div class="{card_style}">
                <h4>🔔 Notification #{notification_id} - {read_status}</h4>
                <p><strong>Time:</strong> {time_str}</p>
                <p><strong>Message:</strong> {message}</p>
                {f'<p><strong>Related Report ID:</strong> #{report_id}</p>' if report_id else ''}
            </div>
            """, unsafe_allow_html=True)
        
        # Mark as read button
        st.markdown("---")
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            if st.button("✅ Mark All as Read", use_container_width=True):
                get_user_notifications(st.session_state.username, mark_as_read=True)
                st.success("All notifications marked as read!")
                time.sleep(1)
                st.rerun()
                
    except Exception as e:
        st.error(f"Error loading notifications: {e}")
        return []
def show_user_dashboard():
    st.markdown(f"""
    <div class="dashboard-card">
        <h3>👋 Welcome, {st.session_state.username}!</h3>
        <p><strong>Email:</strong> {get_user_email(st.session_state.username)}</p>
    </div>
    """, unsafe_allow_html=True)
    
    if st.sidebar.button("🚪 Logout", use_container_width=True):
        st.session_state.user_logged_in = False
        st.session_state.username = None
        st.session_state.current_page = "Home"
        st.rerun()
    
    # User navigation - ADD NOTIFICATIONS HERE
    st.sidebar.markdown("### 🧭 Navigation")
    user_nav = st.sidebar.radio("", [
        "🔍 Scan QR Code", 
        "📊 My Scan History", 
        "🧪 Generate Test QR", 
        "📝 Report Issue",
        "🔔 Notifications"  # ADD THIS LINE
    ], label_visibility="collapsed")
    
    if user_nav == "🔍 Scan QR Code":
        show_qr_scanner()
    elif user_nav == "📊 My Scan History":
        show_user_history()
    elif user_nav == "🧪 Generate Test QR":
        show_qr_generator()
    elif user_nav == "📝 Report Issue":
        show_report_issue()
    elif user_nav == "🔔 Notifications":  # ADD THIS
        show_user_notifications()
# Updated plot functions with better error handling
def plot_flagged_records():
    try:
        rows = list_all_flags()
        if not rows:
            return None
            
        df = pd.DataFrame(rows, columns=["id", "raw_data", "decoded_url", "pa", "pn", "bank_name", "flag_count", "first_flagged_at", "last_flagged_at"])
        df['first_flagged_at'] = pd.to_datetime(df['first_flagged_at'], errors='coerce')
        
        # Filter out invalid dates
        df = df.dropna(subset=['first_flagged_at'])
        
        if len(df) == 0:
            return None
            
        df['date'] = df['first_flagged_at'].dt.date
        
        # Group by date and count flags
        daily_flags = df.groupby('date').size()
        
        # Create bar chart for daily flags
        fig = px.bar(x=daily_flags.index, y=daily_flags.values, 
                     title="Daily Flagged QR Codes",
                     labels={'x': 'Date', 'y': 'Number of Flags'})
        
        return fig
    except Exception as e:
        st.error(f"Error creating flagged records chart: {str(e)}")
        return None


def plot_scan_history():
    try:
        history = get_scan_history(100)
        if not history:
            return None
            
        df = pd.DataFrame(history, columns=["timestamp", "username", "raw_data", "decoded_url", "prediction", "confidence", "is_flagged"])
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        
        # Filter out invalid dates
        df = df.dropna(subset=['timestamp'])
        
        if len(df) == 0:
            return None
            
        df['date'] = df['timestamp'].dt.date
        
        # Create summary statistics
        daily_scans = df.groupby('date').size()
        daily_spam = df[df['prediction'] == 'SPAM'].groupby('date').size()
        
        # Create subplots with Plotly
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('Daily Scan Activity', 'Prediction Distribution'),
            specs=[[{"type": "scatter"}, {"type": "pie"}]]
        )
        
        # Add line chart for daily scans
        fig.add_trace(
            go.Scatter(x=daily_scans.index, y=daily_scans.values, mode='lines+markers', name='Total Scans'),
            row=1, col=1
        )
        
        # Add line chart for daily spam
        if len(daily_spam) > 0:
            fig.add_trace(
                go.Scatter(x=daily_spam.index, y=daily_spam.values, mode='lines+markers', name='Spam Detected'),
                row=1, col=1
            )
        
        # Add pie chart for prediction distribution
        pred_counts = df['prediction'].value_counts()
        fig.add_trace(
            go.Pie(labels=pred_counts.index, values=pred_counts.values, hole=0.3),
            row=1, col=2
        )
        
        # Update layout
        fig.update_layout(height=400, showlegend=True, title_text="Scan Analytics")
        fig.update_xaxes(title_text="Date", row=1, col=1)
        fig.update_yaxes(title_text="Number of Scans", row=1, col=1)
        
        return fig
    except Exception as e:
        st.error(f"Error creating scan history chart: {str(e)}")
        return None


def show_model_performance():
    st.markdown("""
    <div class="logo-container">
        <h1 class="main-header">🤖 Model Performance</h1>
        <p class="logo-subtitle">Monitor ML model accuracy and metrics</p>
    </div>
    """, unsafe_allow_html=True)
    
    if hasattr(st.session_state, 'model_accuracy'):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <h3>{st.session_state.model_accuracy:.2%}</h3>
                <p>Model Accuracy</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            # Calculate prediction distribution
            recent_scans = get_scan_history(100)
            if recent_scans:
                df = pd.DataFrame(recent_scans, columns=["timestamp", "username", "raw_data", "decoded_url", "prediction", "confidence", "is_flagged"])
                spam_predictions = len(df[df['prediction'] == 'SPAM'])
                total_predictions = len(df)
                spam_rate = spam_predictions / total_predictions * 100 if total_predictions > 0 else 0
                
                st.markdown(f"""
                <div class="metric-card" style="background: linear-gradient(135deg, #dc3545 0%, #fd7e14 100%);">
                    <h3>{spam_rate:.1f}%</h3>
                    <p>Spam Detection Rate</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="metric-card" style="background: linear-gradient(135deg, #dc3545 0%, #fd7e14 100%);">
                    <h3>N/A</h3>
                    <p>No Data</p>
                </div>
                """, unsafe_allow_html=True)
        
        with col3:
            st.markdown("""
            <div class="metric-card" style="background: linear-gradient(135deg, #28a745 0%, #20c997 100%);">
                <h3>Active</h3>
                <p>Model Status</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Classification report visualization
        st.markdown("### 📊 Model Performance Details")
        
        if hasattr(st.session_state, 'classification_report'):
            report_text = st.session_state.classification_report
            
            # Parse and display classification report
            lines = report_text.split('\n')
            data = []
            for line in lines[2:-3]:
                if line.strip():
                    row_data = line.split()
                    if len(row_data) >= 5:
                        data.append({
                            'Class': row_data[0],
                            'Precision': float(row_data[1]),
                            'Recall': float(row_data[2]),
                            'F1-Score': float(row_data[3]),
                            'Support': int(row_data[4])
                        })
            
            if data:
                report_df = pd.DataFrame(data)
                fig = px.bar(report_df, x='Class', y=['Precision', 'Recall', 'F1-Score'], 
                             barmode='group', title='Model Performance Metrics by Class')
                st.plotly_chart(fig, use_container_width=True)
                
                # Display raw classification report
                with st.expander("📋 Detailed Classification Report"):
                    st.code(report_text, language="text")
    else:
        st.markdown("""
        <div class="warning-card">
            <h4>⚠️ Model Performance Data Not Available</h4>
            <p>Model performance data is not available. Train the model first to see metrics.</p>
        </div>
        """, unsafe_allow_html=True)
        
    # Model retraining option
    st.markdown("### 🔄 Model Management")
    
    col_retrain1, col_retrain2, col_retrain3 = st.columns([1, 2, 1])
    with col_retrain2:
        if st.button("🔄 Retrain Model with Latest Data", use_container_width=True):
            with st.spinner("🤖 Retraining model..."):
                # Remove existing model files to force retraining
                if os.path.exists(MODEL_FILE):
                    os.remove(MODEL_FILE)
                if os.path.exists(VECTORIZER_FILE):
                    os.remove(VECTORIZER_FILE)
                
                # Retrain model
                global model, vectorizer
                model, vectorizer = load_or_train_model()
                
            st.success("✅ Model retrained successfully!")
            time.sleep(1)
            st.rerun()



def show_home_page():
    load_css()
    
    st.markdown('<div class="fade-in">', unsafe_allow_html=True)
    
    # Logo and main header
    st.markdown("""
    <div class="logo-container">
        <div class="logo-text">🔒 QR Guard</div>
        <div class="logo-subtitle">Advanced QR Code Fraud Detection System</div>
    </div>
    """, unsafe_allow_html=True)
    
    # Feature cards
    col1, col2, col3 = st.columns(3, gap="large")
    
    with col1:
        st.markdown("""
        <div class="feature-card">
            <h3>🔍 Smart Detection</h3>
            <p>Advanced ML algorithms analyze QR codes for phishing attempts, malicious URLs, and fraudulent UPI payments.</p>
            <ul>
                <li>Real-time URL analysis</li>
                <li>UPI domain verification</li>
                <li>Community flagging system</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="feature-card">
            <h3>👥 Community Protection</h3>
            <p>Join thousands of users protecting each other from QR code scams through collaborative security.</p>
            <ul>
                <li>User reporting system</li>
                <li>Shared threat database</li>
                <li>Real-time alerts</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="feature-card">
            <h3>📊 Analytics Dashboard</h3>
            <p>Track your scanning history and stay informed about the latest security threats.</p>
            <ul>
                <li>Personal scan history</li>
                <li>Threat statistics</li>
                <li>Safety recommendations</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    # Call-to-action buttons
    if not st.session_state.user_logged_in and not st.session_state.admin_logged_in:
        st.markdown("<br><br>", unsafe_allow_html=True)
        
        col1, col2, col3, col4, col5 = st.columns([1, 1, 1, 1, 1])
        
        with col2:
            if st.button("🔑 Login", use_container_width=True, type="primary"):
                st.session_state.current_page = "Login"
                st.rerun()
        
        with col3:
            if st.button("📝 Create Account", use_container_width=True, type="secondary"):
                st.session_state.current_page = "Sign Up"
                st.rerun()
        
        with col4:
            if st.button("👨‍💼 Admin", use_container_width=True, type="secondary"):
                st.session_state.current_page = "Admin Login"
                st.rerun()
    
    # Security tips
    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown("""
    <div class="dashboard-card">
        <h3>🛡️ Security Tips</h3>
        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 2rem; margin-top: 1rem;">
            <div>
                <h4>✅ Safe Practices</h4>
                <ul>
                    <li>Always scan QR codes before proceeding</li>
                    <li>Verify the sender's identity</li>
                    <li>Check URLs before clicking</li>
                    <li>Use trusted payment apps</li>
                </ul>
            </div>
            <div>
                <h4>❌ Red Flags</h4>
                <ul>
                    <li>Urgent payment requests</li>
                    <li>Unknown domains</li>
                    <li>Suspicious redirects</li>
                    <li>Missing merchant details</li>
                </ul>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)


def show_admin_login():
    load_css()
    
    st.markdown('<div class="fade-in">', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.markdown("""
        <div class="dashboard-card">
            <h2 style="text-align: center; color: #667eea; margin-bottom: 2rem;">👨‍💼 Admin Login</h2>
        </div>
        """, unsafe_allow_html=True)
        
        pwd = st.text_input("🔒 Admin Password", type="password", placeholder="Enter admin password")
        
        col_login1, col_login2, col_login3 = st.columns([1, 2, 1])
        with col_login2:
            if st.button("🚀 Login", use_container_width=True):
                if hashlib.sha256(pwd.encode()).hexdigest() == ADMIN_PASSWORD_HASH:
                    st.session_state.admin_logged_in = True
                    st.success("✅ Admin access granted")
                    time.sleep(1)
                    st.rerun()
                else:
                    st.error("❌ Incorrect password")
        
        st.markdown("---")
        
        col_back1, col_back2, col_back3 = st.columns([1, 2, 1])
        with col_back2:
            if st.button("🏠 Back to Home", use_container_width=True):
                st.session_state.current_page = "Home"
                st.rerun()
    
    st.markdown('</div>', unsafe_allow_html=True)

# Add this near the top of main() function after init_db()
def init_session_state():
    """Initialize all required session state variables"""
    defaults = {
        'admin_logged_in': False,
        'user_logged_in': False,
        'username': None,
        'scan_history': [],
        'current_page': "Home",
        'model_initialized': False
    }
    
    for key, default_value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = default_value

def initialize_app():
    """Initialize application for Streamlit Cloud"""
    try:
        init_db()
        
        # Initialize model
        if 'ml_model' not in st.session_state:
            model, vectorizer = load_or_train_model()
            st.session_state.ml_model = model
            st.session_state.ml_vectorizer = vectorizer
            
        # Clean up duplicates on startup
        if 'cleanup_done' not in st.session_state:
            cleanup_old_scan_duplicates()
            st.session_state.cleanup_done = True
            
    except Exception as e:
        st.error(f"Initialization error: {e}")

# Call this in main() function:
def main():
    init_db()
    initialize_app()
    init_session_state()
    
    # Clean up any duplicate scan entries on startup (do this once per session)
    if 'cleanup_done' not in st.session_state:
        cleanup_old_scan_duplicates()
        st.session_state.cleanup_done = True
    
    load_css()
    
    # Initialize model if not already done
    if 'ml_model' not in st.session_state:
        # Clean up any corrupted files
        if os.path.exists(MODEL_FILE) and os.path.getsize(MODEL_FILE) == 0:
            os.remove(MODEL_FILE)
        if os.path.exists(VECTORIZER_FILE) and os.path.getsize(VECTORIZER_FILE) == 0:
            os.remove(VECTORIZER_FILE)
        
        try:
            model, vectorizer = load_or_train_model()
            st.session_state.ml_model = model
            st.session_state.ml_vectorizer = vectorizer
        except Exception as e:
            st.error(f"Model initialization failed: {e}")
    
    # Sidebar header
    st.sidebar.markdown("""
    <div style="text-align: center; padding: 1rem 0;">
        <h2 style="color: #667eea;">🔒 QR Guard</h2>
        <p style="color: #6c757d; font-size: 0.9rem;">Fraud Detection System</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.sidebar.markdown("---")
    
    # Remove debug info for production
    # st.sidebar.write("Debug Info:")
    # st.sidebar.write(f"Page: {st.session_state.current_page}")
    # st.sidebar.write(f"User: {st.session_state.user_logged_in}")
    # st.sidebar.write(f"Admin: {st.session_state.admin_logged_in}")
    
    # Main navigation logic
    if st.session_state.admin_logged_in:
        show_admin_dashboard()
    elif st.session_state.user_logged_in:
        show_user_dashboard()
    else:
        if st.session_state.current_page == "Login":
            show_login_form()
        elif st.session_state.current_page == "Sign Up":
            show_signup_form()
        elif st.session_state.current_page == "Admin Login":
            show_admin_login()
        else:
            show_home_page()
    
    # Footer
    st.sidebar.markdown("---")
    st.sidebar.markdown("""
    <div style="padding: 1rem; background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%); border-radius: 10px; margin-top: 1rem;">
        <h4 style="color: #495057; margin-bottom: 0.5rem;">🛡️ About QR Guard</h4>
        <p style="font-size: 0.85rem; color: #6c757d; line-height: 1.4;">
            Advanced QR fraud detection using machine learning and community reporting to protect users from malicious QR codes.
        </p>
    </div>
    """, unsafe_allow_html=True)
if __name__ == "__main__":
    main()