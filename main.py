from flask import Flask, render_template, request, jsonify, Response, redirect, url_for, session
import cv2
import mediapipe as mp
import numpy as np
import joblib
import time
from collections import deque, Counter
import threading
import queue
from gtts import gTTS
import pygame
import tempfile
import os
from flask_babel import Babel, gettext as _
import pymysql
from pydub import AudioSegment
import json
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user

app = Flask(__name__)

app.config['BABEL_DEFAULT_LOCALE'] = 'en'  # default language
app.config['BABEL_TRANSLATION_DIRECTORIES'] = 'translations'
babel = Babel(app)
app.secret_key = 'your_secret_key'

@babel.localeselector
def get_locale():
    if 'language_preference' in session:
        return session['language_preference']
    if current_user.is_authenticated:
        return getattr(current_user, 'language_preference', 'en')
    return 'en'

# ---------------- Database Connection ----------------
def get_db_connection():
    return pymysql.connect(
        host='localhost',
        user='root',
        password='root',
        db='translator_db',
        charset='utf8',
        cursorclass=pymysql.cursors.DictCursor,
        autocommit=True
    )

# ---------------- Flask-Login Setup ----------------
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'signin'
login_manager.session_protection = "strong"  # Strict session handling

class User(UserMixin):
    def __init__(self, id, email, language_preference='en', full_name=None, avatar=None):
        self.id = id
        self.email = email
        self.language_preference = language_preference
        self.full_name = full_name
        self.avatar = avatar

    def get_id(self):
        return str(self.id)


@login_manager.user_loader
def load_user(user_id):
    with get_db_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                "SELECT id, email, language_preference, name, avatar FROM info WHERE id=%s",*
                (user_id,)
            )
            user_data = cursor.fetchone()
            if user_data:
                return User(
                    id=user_data['id'],
                    email=user_data['email'],
                    language_preference=user_data.get('language_preference', 'en'),
                    full_name=user_data.get('name'),
                    avatar=user_data.get('avatar')
                )
    return None


# ---------------- Voice Setup (gTTS + pygame) ----------------
speech_queue = queue.Queue()


def generate_and_play_tts(text, boost_db=15):
    """
    Generate TTS, normalize volume, boost it, and play via pygame.
    boost_db: additional dB to increase loudness (10–20 recommended)
    """
    try:
        # 1️⃣ Generate TTS MP3
        tts = gTTS(text=text, lang='en', slow=False, tld='com')
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as fp:
            temp_path = fp.name
            tts.save(temp_path)

        # 2️⃣ Normalize and boost audio
        sound = AudioSegment.from_file(temp_path, format="mp3")
        change_in_dBFS = -sound.max_dBFS  # normalize to max amplitude
        normalized_sound = sound.apply_gain(change_in_dBFS + boost_db)  # apply extra boost

        normalized_path = temp_path.replace(".mp3", "_boost.mp3")
        normalized_sound.export(normalized_path, format="mp3")

        # 3️⃣ Play using pygame
        pygame.mixer.init()
        pygame.mixer.music.load(normalized_path)
        pygame.mixer.music.set_volume(1.0)  # ensure max volume
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            pygame.time.Clock().tick(10)
        pygame.mixer.quit()

        # 4️⃣ Cleanup temp files
        os.remove(temp_path)
        os.remove(normalized_path)

    except Exception as e:
        print("[ERROR] TTS failed:", e)

def speech_worker():
    while True:
        word = speech_queue.get()
        if word:
            generate_and_play_tts(word)  # Use the new normalized TTS function
        speech_queue.task_done()

speech_thread = threading.Thread(target=speech_worker, daemon=True)
speech_thread.start()

voice_enabled = True
camera_enabled = False  # Start camera disabled

def speak(word):
    if voice_enabled:
        speech_queue.put(word)


# ---------------- Load ASL Model ----------------
model = joblib.load('models/asl_model.pkl')

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_drawing = mp.solutions.drawing_utils

prediction_buffer = deque(maxlen=10)
PREDICTION_THRESHOLD = 3
LETTER_COOLDOWN = 0.3

last_letter = ""
last_prediction_time = 0
current_word = ""
sentence = ""
hand_absent_start_time = None

# ---------------- Helper: User Progress ----------------
def get_user_progress(user_id):
    with get_db_connection() as conn:
        with conn.cursor(pymysql.cursors.DictCursor) as cursor:
            cursor.execute("SELECT category, lesson_name, progress FROM user_progress WHERE user_id=%s", (user_id,))
            rows = cursor.fetchall()
    progress_dict = {}
    for row in rows:
        category = row['category']
        lesson_name = row['lesson_name']
        progress = row['progress']
        progress_dict[(category, lesson_name)] = progress
    return progress_dict

def add_user_attempt(user_id, category, lesson_name):
    """Insert new attempt into user_attempts table"""
    with get_db_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute("""
                INSERT INTO user_attempts (user_id, category, lesson_name)
                VALUES (%s, %s, %s)
            """, (user_id, category, lesson_name))


# ---------------- Toggle Endpoints ----------------
@app.route('/toggle_camera', methods=["POST"])
@login_required
def toggle_camera():
    global camera_enabled
    camera_enabled = not camera_enabled
    return jsonify({'camera_enabled': camera_enabled})

@app.route('/toggle_voice', methods=["POST"])
@login_required
def toggle_voice():
    global voice_enabled
    voice_enabled = not voice_enabled
    return jsonify({'voice_enabled': voice_enabled})

def generate():
    global last_letter, last_prediction_time, current_word, sentence
    global hand_absent_start_time, prediction_buffer

    cap = cv2.VideoCapture(0)
    letter_repeat_cooldown = 1.0
    last_letter_time = 0

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        frame_height, frame_width, _ = frame.shape

        if not camera_enabled:
            blank_frame = 255 * np.ones((frame_height, frame_width, 3), dtype=np.uint8)
            ret, buffer = cv2.imencode('.jpg', blank_frame)
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            time.sleep(0.1)
            continue

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        current_time = time.time()
        hand_detected = results.multi_hand_landmarks is not None

        # ✅ No hand → finalize current word & speak whole word once
        if not hand_detected:
            if hand_absent_start_time is None:
                hand_absent_start_time = current_time
            elif (current_time - hand_absent_start_time) > 0.7:
                if current_word:
                    finalized = current_word.strip()
                    if finalized:
                        sentence = (sentence + finalized + " ").strip() + " "
                        speak(finalized)  # 🔊 speak the full word automatically
                    current_word = ""
                    last_letter = ""
                    prediction_buffer.clear()
                else:
                    if not sentence.endswith(" "):
                        sentence += " "

        else:
            hand_absent_start_time = None

            # ✅ find nearest hand first
            nearest_hand = None
            nearest_z = float("inf")
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    avg_z = np.mean([lm.z for lm in hand_landmarks.landmark])
                    if avg_z < nearest_z:  # smaller z = closer
                        nearest_z = avg_z
                        nearest_hand = hand_landmarks

            if nearest_hand:
                mp_drawing.draw_landmarks(frame, nearest_hand, mp_hands.HAND_CONNECTIONS)
                landmarks = [val for lm in nearest_hand.landmark for val in (lm.x, lm.y, lm.z)]
                row_np = np.array(landmarks).reshape(1, -1)

                if (current_time - last_prediction_time) > LETTER_COOLDOWN:
                    prediction = model.predict(row_np)[0]
                    prediction_buffer.append(prediction)
                    last_prediction_time = current_time

                    most_common = Counter(prediction_buffer).most_common(1)[0]
                    if most_common[1] >= PREDICTION_THRESHOLD:
                        if most_common[0] != last_letter or (current_time - last_letter_time) > letter_repeat_cooldown:
                            current_word += most_common[0]
                            last_letter = most_common[0]
                            last_letter_time = current_time
                            prediction_buffer.clear()
                            # ❌ no letter speaking here anymore

        # ✅ draw current word on screen
        if current_word:
            font = cv2.FONT_HERSHEY_SIMPLEX
            scale = 1.0
            color = (255, 255, 255)
            thickness = 2
            (text_width, text_height), _ = cv2.getTextSize(current_word, font, scale, thickness)
            x = int((frame_width - text_width) / 2)
            y = frame_height - 30
            cv2.putText(frame, current_word, (x, y), font, scale, color, thickness, cv2.LINE_AA)

        ret, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

    cap.release()

@app.route('/video_feed')
@login_required
def video_feed():
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route("/accessibility")
@login_required  # optional if you want only logged-in users
def accessibility():
    return render_template("accessibility.html", current_user=current_user)
# ---------------- Current Translation Polling ----------------
@app.route('/get_word')
@login_required
def get_word():
    global current_word, sentence
    return jsonify({
        'last_word': current_word,
        'sentence': sentence.strip()
    })

# ---------------- Clear Translation ----------------
@app.route('/clear_translation', methods=['POST'])
@login_required
def clear_translation():
    global current_word, sentence
    current_word = ""
    sentence = ""
    return jsonify({'status':'cleared'})

# ---------------- Learn Progress Update ----------------
@app.route('/update_progress', methods=['POST'])
@login_required
def update_progress():
    data = request.get_json()
    category = data.get('lesson_type')  # frontend still sends 'lesson_type'
    lesson_name = data.get('lesson_name')
    progress = data.get('progress', 0)

    with get_db_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute("""
                INSERT INTO user_progress (user_id, category, lesson_name, progress)
                VALUES (%s, %s, %s, %s)
                ON DUPLICATE KEY UPDATE progress=%s
            """, (current_user.id, category, lesson_name, progress, progress))

    # also track attempt
    add_user_attempt(current_user.id, category, lesson_name)

    # Save current language preference in session
    session['language_preference'] = getattr(current_user, 'language_preference', 'en')

    return jsonify({'status':'success'})


# ---------------- Show Recent Attempts ----------------
@app.route('/recent_attempts')
@login_required
def recent_attempts():
    with get_db_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute("""
                SELECT category, lesson_name, attempted_at 
                FROM user_attempts 
                WHERE user_id=%s ORDER BY attempted_at DESC LIMIT 20
            """, (current_user.id,))
            attempts = cursor.fetchall()
    return render_template('recent_attempts.html', attempts=attempts)

# ---------------- Page Routes ----------------
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/translate')
@login_required
def translate_page():
    return render_template('translate.html')

@app.route('/learn')
@login_required
def learn():
    progress_dict = get_user_progress(current_user.id)
    return render_template('learn.html', progress_dict=progress_dict)

@app.route('/practice')
@login_required
def practice():
    # just render template, JS handles question generation
    return render_template('practice.html')







from datetime import datetime, timedelta

@app.route('/dashboard')
@login_required
def dashboard():
    user_id = current_user.id

    def ensure_datetime(rows, field='attempted_at'):
        for row in rows:
            if isinstance(row.get(field), str):
                try:
                    row[field] = datetime.strptime(row[field][:19], '%Y-%m-%d %H:%M:%S')
                except:
                    row[field] = None
        return rows

    # --- Stats Overview ---
    with get_db_connection() as conn:
        with conn.cursor(pymysql.cursors.DictCursor) as cursor:
            # Lessons completed (100% progress)
            cursor.execute(
                "SELECT COUNT(*) AS lessons_completed FROM user_progress WHERE user_id=%s AND progress=100",
                (user_id,)
            )
            lessons_completed = cursor.fetchone().get('lessons_completed', 0) or 0

            # Total points
            cursor.execute("SELECT COUNT(*)*50 AS total_points FROM user_attempts WHERE user_id=%s", (user_id,))
            total_points = cursor.fetchone().get('total_points', 0) or 0

            # Practice accuracy (from practice_sessions)
            cursor.execute("""
                           SELECT *
                           FROM practice_sessions
                           WHERE user_id = %s
                           ORDER BY last_updated DESC
                           """, (current_user.id,))
            acc_row = cursor.fetchone()
            accuracy_rate = acc_row['accuracy'] if acc_row else 0

    # --- Weekly Progress Chart (last 7 & 30 days) ---
    with get_db_connection() as conn:
        with conn.cursor(pymysql.cursors.DictCursor) as cursor:
            cursor.execute("""
                SELECT DATE(attempted_at) AS attempt_date, COUNT(*) AS cnt
                FROM user_attempts
                WHERE user_id=%s AND attempted_at >= DATE_SUB(CURDATE(), INTERVAL 30 DAY)
                GROUP BY DATE(attempted_at)
                ORDER BY DATE(attempted_at)
            """, (user_id,))
            weekly_data = cursor.fetchall()

    # --- Inspiration Card ---
    inspiration_file = os.path.join(app.root_path, 'static', 'inspiration.json')
    with open(inspiration_file, 'r', encoding='utf-8') as f:
        inspiration_data = json.load(f)

    inspiration_type = random.choice(['story', 'fact', 'quote'])
    if inspiration_type == 'story':
        inspiration_item = random.choice(inspiration_data['stories'])
    elif inspiration_type == 'fact':
        inspiration_item = random.choice(inspiration_data['facts'])
    else:
        inspiration_item = random.choice(inspiration_data['quotes'])

    start_date_30 = datetime.today() - timedelta(days=29)
    date_counts_30 = {row['attempt_date'].strftime('%Y-%m-%d'): row['cnt'] for row in weekly_data if row['attempt_date']}
    chart_dates_30 = []
    chart_counts_30 = []
    for i in range(30):
        d = start_date_30 + timedelta(days=i)
        key = d.strftime('%Y-%m-%d')
        chart_dates_30.append(d.strftime('%b %d'))
        chart_counts_30.append(date_counts_30.get(key, 0))

    chart_dates_7 = chart_dates_30[-7:]
    chart_counts_7 = chart_counts_30[-7:]

    # Recent Achievements
    with get_db_connection() as conn:
        with conn.cursor(pymysql.cursors.DictCursor) as cursor:
            cursor.execute("""
                SELECT category, lesson_name, attempted_at
                FROM user_attempts
                WHERE user_id=%s
                ORDER BY attempted_at DESC
                LIMIT 5
            """, (user_id,))
            recent_achievements = cursor.fetchall()
    recent_achievements = ensure_datetime(recent_achievements)

    return render_template('dashboard.html',
                           lessons_completed=lessons_completed,
                           total_points=total_points,
                           accuracy_rate=accuracy_rate,
                           recent_achievements=recent_achievements,
                           chart_dates_7=chart_dates_7,
                           chart_counts_7=chart_counts_7,
                           chart_dates_30=chart_dates_30,
                           chart_counts_30=chart_counts_30,
                           inspiration_type=inspiration_type,
                           inspiration_item=inspiration_item
                           )



def get_completed_lessons(user_id):
    with get_db_connection() as conn:
        with conn.cursor(pymysql.cursors.DictCursor) as cursor:
            cursor.execute(
                "SELECT COUNT(*) AS completed FROM user_progress WHERE user_id=%s AND progress=100",
                (user_id,)
            )
            result = cursor.fetchone()
    return result['completed'] if result else 0


@app.route('/profile')
@login_required
def profile():
    avatar_url = url_for('static', filename='avatars/default.png')  # default avatar
    with get_db_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute("SELECT avatar, name, email FROM info WHERE id=%s", (current_user.id,))
            user_data = cursor.fetchone()
            if user_data:
                if user_data.get('avatar'):
                    avatar_url = url_for('static', filename='avatars/' + user_data['avatar'])
                name = user_data.get('name', '')
                email = user_data.get('email', '')
            else:
                name = ''
                email = ''

    # **Get completed lessons and total points**
    lessons_completed = get_completed_lessons(current_user.id)

    return render_template('profile.html',
                           avatar_url=avatar_url,
                           name=name,
                           email=email,
                           lessons_completed=lessons_completed)



# ---------------- Signin / Signup / Logout ----------------
@app.route('/signin', methods=['GET', 'POST'])
def signin():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')

        with get_db_connection() as conn:
            with conn.cursor() as cursor:
                cursor.execute("SELECT id, email, password FROM info WHERE email=%s", (email,))
                result = cursor.fetchone()

                if not result:
                    # Email does not exist
                    return render_template('signin.html', error='No account found. Please sign up.')

                if password != result['password']:
                    # Email exists but password is wrong
                    return render_template('signin.html', error='Incorrect password.')

                # Successful login
                cursor.execute("SELECT language_preference FROM info WHERE id=%s", (result['id'],))
                lang_row = cursor.fetchone()
                lang_pref = lang_row['language_preference'] if lang_row and lang_row['language_preference'] else 'en'

                user = User(result['id'], result['email'], lang_pref)
                login_user(user, remember=True)
                session['language_preference'] = lang_pref
                return redirect(url_for('home'))

    return render_template('signin.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        name = request.form.get('name')
        email = request.form.get('email')
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')

        if password != confirm_password:
            return render_template('signup.html', error="Passwords do not match")

        with get_db_connection() as conn:
            with conn.cursor() as cursor:
                # Check if email already exists
                cursor.execute("SELECT id FROM info WHERE email=%s", (email,))
                existing_user = cursor.fetchone()
                if existing_user:
                    return render_template('signup.html', error="Email already registered. Please login.")

                # Insert new user
                cursor.execute(
                    "INSERT INTO info (name, email, password) VALUES (%s, %s, %s)",
                    (name, email, password)
                )
        return redirect(url_for('signin'))

    return render_template('signup.html')


@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('signin'))

# ---------------- Debug Route (Optional) ----------------
@app.route('/check_login')
def check_login():
    return "Logged in" if current_user.is_authenticated else "Not logged in"

import random

# ---------------- Practice Mode Setup ----------------
PRACTICE_LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
PRACTICE_NUMBERS = list("0123456789")

# Store per-user practice practice_session in memory
user_practice_sessions = {}

def get_random_letter(mode):
    if mode == 'alphabet':
        letters = PRACTICE_LETTERS
    else:
        letters = PRACTICE_NUMBERS
    return random.choice(letters)


def init_practice(user_id, mode='alphabet'):
    """Initialize a new practice session for a user."""
    with get_db_connection() as conn:
        with conn.cursor(pymysql.cursors.DictCursor) as cursor:
            cursor.execute("""
                SELECT lesson_name FROM user_progress
                WHERE user_id=%s AND progress=100
            """, (user_id,))
            completed_rows = cursor.fetchall()

    completed_lessons = {row['lesson_name'].upper() for row in completed_rows}
    unlocked_letters = completed_lessons if completed_lessons else {"A"}

    if mode == 'numbers':
        unlocked_letters = set(PRACTICE_NUMBERS)

    current_letter = random.choice(list(unlocked_letters))

    practice_session = {
        'mode': mode,
        'score': 0,
        'streak': 0,
        'questions_left': 10,
        'current_letter': current_letter,
        'accuracy': 0,
        'recent_attempts': [],
        'unlocked_letters': unlocked_letters
    }
    user_practice_sessions[user_id] = practice_session
    return practice_session

@app.route('/start_practice', methods=['POST'])
@login_required
def start_practice():
    user_id = current_user.id
    data = request.get_json(force=True)
    mode = data.get('mode', 'alphabet')

    # Fetch unlocked letters
    if mode == 'alphabet':
        with get_db_connection() as conn:
            with conn.cursor(pymysql.cursors.DictCursor) as cursor:
                cursor.execute("""
                    SELECT lesson_name FROM user_progress
                    WHERE user_id=%s AND progress=100
                """, (user_id,))
                completed_rows = cursor.fetchall()
        unlocked_letters = {row['lesson_name'].upper() for row in completed_rows} or {"A"}
    else:
        unlocked_letters = set(PRACTICE_NUMBERS)

    current_letter = random.choice(list(unlocked_letters))

    # Ensure DB row exists and fetch streak/accuracy
    with get_db_connection() as conn:
        with conn.cursor(pymysql.cursors.DictCursor) as cursor:
            cursor.execute("""
                SELECT streak, accuracy FROM practice_sessions WHERE user_id=%s AND mode=%s
            """, (user_id, mode))
            session_row = cursor.fetchone()

            if not session_row:
                cursor.execute("""
                    INSERT INTO practice_sessions (user_id, mode, total_attempts, correct_attempts, streak, accuracy)
                    VALUES (%s, %s, 0, 0, 0, 0)
                """, (user_id, mode))
                streak, accuracy = 0, 0
            else:
                streak, accuracy = session_row['streak'], session_row['accuracy']

    # Save in-memory session (with correct values)
    user_practice_sessions[user_id] = {
        'mode': mode,
        'current_letter': current_letter,
        'unlocked_letters': unlocked_letters,
        'accuracy': accuracy,
        'streak': streak
    }

    return jsonify({
        'target_letter': current_letter,
        'accuracy': accuracy,
        'streak': streak
    })

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/privacy')
def privacy():
    return render_template('privacyPolicy.html')

# @app.route('/api/privacy')
# def privacy_api():
#     return jsonify({
#         "policy": [
#             {
#                 "section": "Data Collection",
#                 "description": "We do not store any video, audio, or subtitle data from your ASL sessions."
#             },
#             {
#                 "section": "Use of Information",
#                 "description": "The system uses your webcam input solely to detect and translate ASL signs during the session."
#             },
#             {
#                 "section": "Third-Party Services",
#                 "description": "We do not integrate third-party analytics, ad trackers, or data-sharing APIs."
#             },
#             {
#                 "section": "User Accounts",
#                 "description": "User login data is encrypted and securely stored. We do not sell or share user data."
#             },
#             {
#                 "section": "Changes to Policy",
#                 "description": "This Privacy Policy may be updated and users will be notified of significant changes."
#             }
#         ]
#     })

@app.route('/terms')
def terms_of_service():
    return render_template('tos.html')


@app.route('/contact')
def contact():
    return render_template('contact.html')


@app.route('/contact', methods=['POST'])
def submit_contact():
    name = request.form.get('name')
    email = request.form.get('email')
    message = request.form.get('message')

    # Here you can store data in a database or send an email
    print(f"Contact form submitted: {name}, {email}, {message}")

    #flash('Your message has been sent successfully!', 'success')
    return redirect(url_for('contact'))


@app.route('/submit_answer', methods=['POST'])
@login_required
def submit_answer():
    user_id = current_user.id
    practice_session = user_practice_sessions.get(user_id)
    if not practice_session:
        practice_session = init_practice(user_id, mode='alphabet')

    data = request.get_json(force=True)
    detected_letter = data.get('detected_letter', '').upper()
    target_letter = data.get('target_letter', '').upper()
    mode = data.get('mode', practice_session.get('mode', 'alphabet'))

    correct = detected_letter == target_letter

    with get_db_connection() as conn:
        with conn.cursor() as cursor:
            # Insert attempt
            cursor.execute("""
                INSERT INTO practice_attempts (user_id, letter, correct)
                VALUES (%s, %s, %s)
            """, (user_id, target_letter, int(correct)))

            # Ensure session exists
            cursor.execute("""
                SELECT total_attempts, correct_attempts, streak FROM practice_sessions
                WHERE user_id=%s AND mode=%s
            """, (user_id, mode))
            session_row = cursor.fetchone()
            if not session_row:
                cursor.execute("""
                    INSERT INTO practice_sessions (user_id, mode, total_attempts, correct_attempts, streak, accuracy)
                    VALUES (%s,%s,0,0,0,0)
                """, (user_id, mode))
                session_row = {'total_attempts':0, 'correct_attempts':0, 'streak':0}

            # Update stats
            total_attempts = session_row['total_attempts'] + 1
            correct_attempts = session_row['correct_attempts'] + (1 if correct else 0)
            streak = session_row['streak'] + 1 if correct else 0
            accuracy = int((correct_attempts / total_attempts) * 100) if total_attempts > 0 else 0

            cursor.execute("""
                UPDATE practice_sessions
                SET total_attempts=%s, correct_attempts=%s, streak=%s, accuracy=%s
                WHERE user_id=%s AND mode=%s
            """, (total_attempts, correct_attempts, streak, accuracy, user_id, mode))

    # Update in-memory session
    practice_session['current_letter'] = random.choice(list(practice_session['unlocked_letters']))
    practice_session['accuracy'] = accuracy
    practice_session['streak'] = streak
    practice_session['mode'] = mode
    user_practice_sessions[user_id] = practice_session

    return jsonify({
        'target_letter': practice_session['current_letter'],
        'accuracy': accuracy,
        'streak': streak
    })

@app.route('/get_user_stats')
@login_required
def get_user_stats():
    user_id = current_user.id
    conn = get_db_connection()
    cursor = conn.cursor()

    # COMBINED stats across all modes
    cursor.execute("""
        SELECT 
            SUM(total_attempts) as total_attempts,
            SUM(correct_attempts) as correct_attempts,
            MAX(streak) as streak
        FROM practice_sessions
        WHERE user_id=%s
    """, (user_id,))
    row = cursor.fetchone()
    conn.close()

    total_attempts = row['total_attempts'] or 0
    correct_attempts = row['correct_attempts'] or 0
    streak = row['streak'] or 0

    accuracy = int((correct_attempts/total_attempts)*100) if total_attempts>0 else 0

    return jsonify({
        'totalAttempts': total_attempts,
        'correctAnswers': correct_attempts,
        'streak': streak,
        'accuracy': accuracy
    })


@app.route('/switch_practice_mode')
@login_required
def switch_practice_mode():
    mode = request.args.get('mode', 'alphabet')
    user_id = current_user.id
    session_data = user_practice_sessions.get(user_id, {})

    session_data['mode'] = mode

    if mode == 'alphabet':
        with get_db_connection() as conn:
            with conn.cursor(pymysql.cursors.DictCursor) as cursor:
                cursor.execute("""
                    SELECT lesson_name FROM user_progress
                    WHERE user_id=%s AND progress=100
                """, (user_id,))
                completed_rows = cursor.fetchall()
        unlocked_letters = {row['lesson_name'].upper() for row in completed_rows} or {"A"}
    else:
        unlocked_letters = set(PRACTICE_NUMBERS)

    session_data['unlocked_letters'] = unlocked_letters
    session_data['current_letter'] = random.choice(list(unlocked_letters))
    user_practice_sessions[user_id] = session_data

    return jsonify({'new_letter': session_data['current_letter']})



# ---------------- Profile Update ----------------
@app.route('/update_profile', methods=['POST'])
@login_required
def update_profile():
    full_name = request.form.get('full_name')
    email = request.form.get('email')
    password = request.form.get('password')
    language = request.form.get('language')

    # Basic validation
    if not full_name or not email:
        return "Full name and email are required", 400

    # Check if email is already used by another user
    with get_db_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute("SELECT id FROM info WHERE email=%s AND id!=%s", (email, current_user.id))
            if cursor.fetchone():
                return "Email already in use", 400

    # Update fields in DB
    if password:
        with get_db_connection() as conn:
            with conn.cursor() as cursor:
                cursor.execute("""
                    UPDATE info SET name=%s, email=%s, password=%s, language_preference=%s WHERE id=%s
                """, (full_name, email, password, language, current_user.id))
    else:
        with get_db_connection() as conn:
            with conn.cursor() as cursor:
                cursor.execute("""
                    UPDATE info SET name=%s, email=%s, language_preference=%s WHERE id=%s
                """, (full_name, email, language, current_user.id))



    # Update current_user object
    current_user.email = email
    if hasattr(current_user, 'full_name'):
        current_user.full_name = full_name
    else:
        current_user.full_name = full_name
    if hasattr(current_user, 'language_preference'):
        current_user.language_preference = language
    else:
        current_user.language_preference = language
    session['language_preference'] = language
    current_user.language_preference = language

    return redirect(url_for('profile'))


# ---------------- Delete Account ----------------
@app.route('/delete_account', methods=['POST'])
@login_required
def delete_account():
    user_id = current_user.id

    # Delete user attempts, progress, etc.
    with get_db_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute("DELETE FROM user_attempts WHERE user_id=%s", (user_id,))
            cursor.execute("DELETE FROM user_progress WHERE user_id=%s", (user_id,))
            cursor.execute("DELETE FROM info WHERE id=%s", (user_id,))

    logout_user()
    return redirect(url_for('signup'))

from werkzeug.utils import secure_filename

UPLOAD_FOLDER = os.path.join('static', 'avatars')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/upload_avatar', methods=['POST'])
@login_required
def upload_avatar():
    if 'avatar' not in request.files:
        return jsonify({'success': False, 'error': 'No file uploaded'})

    file = request.files['avatar']
    if file.filename == '':
        return jsonify({'success': False, 'error': 'No selected file'})

    if file and allowed_file(file.filename):
        filename = secure_filename(f"user_{current_user.id}_{file.filename}")
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        file.save(filepath)

        # Update DB
        with get_db_connection() as conn:
            with conn.cursor() as cursor:
                cursor.execute("UPDATE info SET avatar=%s WHERE id=%s", (filename, current_user.id))

        return jsonify({'success': True, 'url': url_for('static', filename='avatars/' + filename)})

    return jsonify({'success': False, 'error': 'Invalid file type'})

@app.route('/replay_voice', methods=['POST'])
@login_required
def replay_voice():
    data = request.get_json(force=True)
    text = data.get('text', '').strip()
    if text:
        speak(text)  # Reuse your existing speech function
    return jsonify({'status': 'ok'})


# ---------------- Run App ----------------
if __name__ == '__main__':
    app.run(debug=True)
