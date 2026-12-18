


from flask import Flask, render_template, request, redirect
import pandas as pd
import joblib
import sqlite3
import os
import math
import csv
import io

app = Flask(__name__)

# Get the project directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load trained machine learning model
model = joblib.load(
    os.path.join(BASE_DIR, "model", "crowd_model.pkl")
)

# Load training columns
model_columns = joblib.load(
    os.path.join(BASE_DIR, "model", "model_columns.pkl")
)
# Get bus stop names from the trained model columns
bus_stops = sorted([
    column.replace("stop_name_", "", 1)
    for column in model_columns
    if column.startswith("stop_name_")
])


# Database connection

def get_db_connection():
    db_path = os.path.join(BASE_DIR, "crowd_history.db")

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    return conn



# Initialize database

def init_db():
    conn = get_db_connection()

    # Existing prediction history table
    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            stop_name TEXT,
            day TEXT,
            time INTEGER,
            passengers INTEGER,
            crowd_level TEXT
        )
    """)

    # New passenger feedback table
    conn.execute("""
        CREATE TABLE IF NOT EXISTS crowd_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            stop_name TEXT NOT NULL,
            day TEXT NOT NULL,
            time INTEGER NOT NULL,
            passengers INTEGER NOT NULL,
            crowd_level TEXT NOT NULL,
            reported_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()
    conn.close()


# Initialize database when application starts
init_db()



# Retrieve prediction history

def get_history():

    conn = get_db_connection()

    total = conn.execute(
        "SELECT COUNT(*) FROM predictions"
    ).fetchone()[0]

    history = conn.execute("""
        SELECT * FROM predictions
        ORDER BY id DESC
        LIMIT 20
    """).fetchall()

    print("DEBUG - Total database predictions:", total)
    print("DEBUG - History records fetched:", len(history))

    conn.close()

    return history
# Get dashboard summary statistics

def get_dashboard_stats():

    conn = get_db_connection()

    total_predictions = conn.execute("""
        SELECT COUNT(*) FROM predictions
    """).fetchone()[0]

    total_feedback = conn.execute("""
        SELECT COUNT(*) FROM crowd_feedback
    """).fetchone()[0]

    latest = conn.execute("""
        SELECT passengers, crowd_level
        FROM predictions
        ORDER BY id DESC
        LIMIT 1
    """).fetchone()

    total_stops = len(bus_stops)

    conn.close()

    return {
        "total_predictions": total_predictions,
        "total_feedback": total_feedback,
        "latest_passengers": latest["passengers"] if latest else 0,
        "latest_crowd": latest["crowd_level"] if latest else "No data",
        "total_stops": total_stops
    }


# Prepare graph data

def get_chart_data(history):

    passenger_totals = {}
    prediction_counts = {}

    for item in history:
        stop = item['stop_name']
        passengers = item['passengers']

        passenger_totals[stop] = (
            passenger_totals.get(stop, 0) + passengers
        )

        prediction_counts[stop] = (
            prediction_counts.get(stop, 0) + 1
        )

    chart_labels = []
    chart_values = []

    for stop in bus_stops:
        if stop in passenger_totals:
            average = (
                passenger_totals[stop] / prediction_counts[stop]
            )

            chart_labels.append(stop)
            chart_values.append(round(average, 2))

    return chart_labels, chart_values



# Determine crowd level
def get_crowd_level(prediction):

    if prediction < 50:
        return "Low"

    elif prediction < 90:
        return "Moderate"

    elif prediction < 120:
        return "High"

    else:
        return "Very High"


# Common page renderer

def render_dashboard(
    prediction=None,
    crowd_level=None,
    recommendation=None,
    error=None,
    selected_stop=""
):

    history = get_history()
    stats = get_dashboard_stats()

    chart_labels, chart_values = get_chart_data(history)

    # Fetch passenger feedback records
    conn = get_db_connection()

    feedback_history = conn.execute("""
        SELECT * FROM crowd_feedback
        ORDER BY id DESC
        LIMIT 20
    """).fetchall()

    conn.close()

    return render_template(
        "index.html",
        prediction=prediction,
        crowd_level=crowd_level,
        recommendation=recommendation,
        error=error,
        history=history,
        chart_labels=chart_labels,
        chart_values=chart_values,
        bus_stops=bus_stops,
        selected_stop=selected_stop,
        stats=stats,
        feedback_history=feedback_history
    )


# Home page
@app.route("/")
def home():

    return render_dashboard()


# Predict crowd
@app.route("/predict", methods=["POST"])
def predict():

    stop_name = request.form.get(
        "stop_name", ""
    ).strip()

    day = request.form.get(
        "day", ""
    ).strip()

    # Validate input
    try:

        time = int(request.form.get("time", ""))

        if not stop_name or not day:
            raise ValueError("Please enter all required details.")

        if day not in [
            "Monday", "Tuesday", "Wednesday",
            "Thursday", "Friday", "Saturday", "Sunday"
        ]:
            raise ValueError("Please select a valid day.")

        if time < 0 or time > 23:
            raise ValueError("Time must be between 0 and 23.")

        # Check whether stop exists in training columns
        stop_column = "stop_name_" + stop_name

        if stop_column not in model_columns:
            raise ValueError(
                "Bus stop not found in the trained dataset. "
                "Please enter a valid bus stop name."
            )

    except ValueError as error:

      return render_dashboard(
        error=str(error),
        selected_stop=stop_name
    )

    # Create input dataframe
    input_data = pd.DataFrame(
        0,
        index=[0],
        columns=model_columns
    )

    # Set time
    if "time" in input_data.columns:
        input_data["time"] = time

    # Set bus stop
    input_data[stop_column] = 1

    # Set day
    day_column = "day_" + day

    if day_column in input_data.columns:
        input_data[day_column] = 1

    # Predict passenger count
    prediction = model.predict(input_data)[0]

    prediction = max(0, round(prediction))

    # Determine crowd level
    crowd_level = get_crowd_level(prediction)
        # Generate travel recommendation
    if crowd_level == "Low":
        recommendation = "Less crowded. Comfortable travel expected."

    elif crowd_level == "Moderate":
        recommendation = "Average crowd. Plan your journey accordingly."

    elif crowd_level == "High":
        recommendation = "Heavy crowd. Expect possible waiting."

    else:
        recommendation = "Extremely crowded. Consider travelling at another time."

    # Save prediction in database
    conn = get_db_connection()

    conn.execute("""
        INSERT INTO predictions
        (stop_name, day, time, passengers, crowd_level)
        VALUES (?, ?, ?, ?, ?)
    """, (
        stop_name,
        day,
        time,
        prediction,
        crowd_level
    ))

    conn.commit()
    conn.close()

    # Display prediction and updated history
    return render_dashboard(
        prediction=prediction,
        crowd_level=crowd_level,
        recommendation=recommendation,
        selected_stop=stop_name
    )
# Download Prediction History
@app.route("/download")
def download_history():

    conn = get_db_connection()

    records = conn.execute("""
        SELECT id, stop_name, day, time, passengers, crowd_level
        FROM predictions
        ORDER BY id DESC
    """).fetchall()

    conn.close()

    output = io.StringIO()

    writer = csv.writer(output)

    # CSV column headings
    writer.writerow([
        "ID",
        "Bus Stop",
        "Day",
        "Time",
        "Passengers",
        "Crowd Level"
    ])

    # Add prediction records
    for record in records:
        writer.writerow([
            record["id"],
            record["stop_name"],
            record["day"],
            record["time"],
            record["passengers"],
            record["crowd_level"]
        ])

    from flask import Response

    return Response(
        "\ufeff" + output.getvalue(),
        mimetype="text/csv",
        headers={
            "Content-Disposition":
            "attachment; filename=CrowdSense_History.csv"
        }
    )

@app.route("/submit_feedback", methods=["POST"])
def submit_feedback():

    stop_name = request.form.get("stop_name")
    day = request.form.get("day")
    time = request.form.get("time")
    passengers = request.form.get("passengers")

    # Validate the submitted information
    valid_days = [
        "Monday", "Tuesday", "Wednesday",
        "Thursday", "Friday", "Saturday", "Sunday"
    ]

    if stop_name not in bus_stops or day not in valid_days:
        return "Invalid bus stop or day.", 400

    try:
        time = int(time)
        passengers = int(passengers)

        if not 0 <= time <= 23 or passengers < 0:
            return "Invalid time or passenger count.", 400

    except (ValueError, TypeError):
        return "Please enter valid numbers.", 400

    crowd_level = get_crowd_level(passengers)

    conn = get_db_connection()

    conn.execute("""
        INSERT INTO crowd_feedback
        (stop_name, day, time, passengers, crowd_level)
        VALUES (?, ?, ?, ?, ?)
    """, (stop_name, day, time, passengers, crowd_level))

    conn.commit()
    conn.close()

    return redirect("/")
# Run application
if __name__ == "__main__":
    app.run(debug=True)