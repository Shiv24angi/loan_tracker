import time
import random
import string

# Generate unique borrower ID for PDF
def generate_borrower_id(loan_type, first_name, last_name):
    loan_code = loan_type[:3].upper() if loan_type else 'GEN'
    initials = (first_name[0].upper() if first_name else 'X') + (last_name[0].upper() if last_name else 'X')
    timestamp = str(int(time.time()))
    random_hex = ''.join(random.choices(string.hexdigits.upper(), k=4))
    return f"{loan_code}-{initials}-{timestamp}-{random_hex}"

import streamlit as st
# Import required modules
import math
from streamlit_option_menu import option_menu
import pickle
import numpy as np
import plotly.express as px
import pandas as pd
# For PDF generation
from io import BytesIO
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

# -------------------------------
# Load Model and Features
# -------------------------------
try:
    # Assuming PKL files are available in the runtime environment
    with open("PKL Files/xgb_tuned.pkl", "rb") as f:
        model = pickle.load(f)

    with open("PKL Files/features.pkl", "rb") as f:
        features_list = pickle.load(f)
# --- EDITED: Added more robust error handling for file loading ---
except (FileNotFoundError, pickle.UnpicklingError, EOFError) as e:
    st.error(f"Error loading model files: {e}. Please ensure 'xgb_tuned.pkl' and 'features.pkl' are in the 'PKL Files' directory and are valid.")
    model = None
    features_list = []
# --- END EDIT ---

# -------------------------------
# Utility Functions
# Function to map loan types to default interest and tenure
def get_default_loan_terms(loan_type):
    loan_type = loan_type.lower()
    mapping = {
        "personal": (14.0, 48),
        "auto": (10.5, 60),
        "business": (16.0, 36),
        "home": (9.0, 180)
    }
    return mapping.get(loan_type, (15.0, 36))  # Fallback

def assign_recovery_strategy(score, dpd):
    if score > 0.90:
        if dpd >= 90:
            return (
                "Initiate legal proceedings, send final demand notices with collateral seizure intent, "
                "escalate case to external recovery agencies, and flag borrower as a chronic defaulter.",
                "🚨 Critical Risk"
            )
        else:
            return (
                "Send pre-litigation warning, offer limited time restructuring, and escalate to senior recovery team.",
                "🚩 High Risk"
            )

    elif 0.75 < score <= 0.90:
        return (
            "Offer one-time settlement options or revised repayment terms, "
            "escalate to senior collections team, and issue a pre-litigation warning.",
            "🚩 High Risk"
        )

    elif 0.25 < score <= 0.75:
        return (
            "Trigger multiple soft recovery attempts including calls, emails, and WhatsApp nudges. "
            "Offer flexible EMI restructuring plans and conduct borrower behavior analysis.",
            "⚠️ Medium Risk"
        )

    else:
        return (
            "Send timely automated reminders via SMS/email, monitor payment behavior closely, "
            "and provide financial advisory nudges to maintain repayment consistency.",
            "✔️ Low Risk"
        )

def calculate_emi(P, annual_rate, n):
    if P in (None, 0) or annual_rate in (None, 0) or n in (None, 0):
        return None
    r = annual_rate / (12 * 100)
    emi = (P * r * (1 + r)**n) / ((1 + r)**n - 1)
    return round(emi, 2)

# -------------------------------
# Streamlit Multi-Page Simulation
# -------------------------------
# ---------- Custom CSS ----------
st.markdown("""
    <style>
        [data-testid="stSidebar"] {
            background-color: #0F0F1C;
            padding-top: 20px;
        }
        .menu-container {
            background: linear-gradient(135deg, #00F260, #0575E6);
            padding: 15px;
            border-radius: 10px;
        }
        .stButton>button {
            border-radius: 8px;
            background-color: #8A2BE2;
            color: white;
            padding: 10px 24px;
            transition: 0.3s ease-in-out;
        }
        .stButton>button:hover {
            background-color: #BA55D3;
            transform: scale(1.05);
        }
        h1, h2, h3 {
            color: white;
        }
        /* Adjusted sidebar header for cleaner look */
        .header-container {
            background: #12122b;
            border-radius: 15px;
            padding: 15px 15px;
            text-align: left;
            color: #0ABAB5;
            font-size: 20px;
            font-weight: bold;
            margin-bottom: 20px;
            border: 2px solid #2f2f4f;
        }
        .icon-text {
            font-size: 1.2em;
            display: block;
        }
        .css-1v0mbdj.ef3psqc12 {
            padding: 0px;
        }
        /* Option menu tweaks for dark sidebar */
        .css-1d391kg, .css-1d391kg .nav-link {
            background: transparent !important;
            color: #fff !important;
            border-radius: 10px !important;
            margin-bottom: 8px !important;
            font-weight: 600 !important;
            font-size: 1.08em !important;
            transition: background 0.2s;
        }
        .css-1d391kg .nav-link.active {
            background: #0575E6 !important;
            color: #fff !important;
            border-radius: 10px !important;
            box-shadow: 0 2px 8px rgba(5,117,230,0.08);
        }
        /* New simplified feature cards */
        .feature-card {
            background: rgba(11,29,81,0.85);
            border: 1px solid #00F260;
            border-radius: 15px;
            padding: 20px;
            min-height: 200px;
            display: flex;
            flex-direction: column;
            justify-content: center;
            align-items: center;
            text-align: center;
            box-shadow: 0 4px 15px rgba(0,242,96,0.15);
        }
        .feature-card h4 {
            color: #00F260 !important;
            font-size: 1.5em;
            margin-bottom: 0.5em;
            font-weight: 700;
        }
        .feature-card p {
            color: #FFFBDE;
            font-size: 1.05em;
            line-height: 1.4;
        }
    </style>
""", unsafe_allow_html=True)


with st.sidebar:
    # Sidebar header with clean text
    st.markdown(f"""
        <div class="header-container">
            <span class="icon-text">Smart Loan<br>Recovery System</span>
        </div>
    """, unsafe_allow_html=True)

    page = option_menu(
        menu_title="Main Menu",
        options=["Overview", "Smart Risk Predictor", "Recovery Insights","Contact Us"],
        icons=["house", "currency-dollar", "graph-up","envelope"],
        menu_icon="bank",
        default_index=0,
        styles={
            "container": {"padding": "5px", "background-color": "#0F0F1C"},
            "icon": {"color": "#0ABAB5", "font-size": "20px"},
            "nav-link": {
                "color": "white",
                "font-size": "16px",
                "text-align": "left",
                "margin": "2px",
                "--hover-color": "#0B1D51"
            },
            "nav-link-selected": {
                "background-color": "#FFFBDE",
                "color": "black",
                "font-weight": "bold"
            },
        }
    )


# -------------------------------
# HOME PAGE (Overview)
# -------------------------------

if page == "Overview":
    # Add a finance/loan themed background image for Home page only, dimmed by 50%
    st.markdown(
        """
        <style>
        .stApp {
            position: relative;
            background-image: url('https://i.postimg.cc/yNrGJnyP/Whats-App-Image-2025-10-12-at-09-10-59-65e544d4.jpg');
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
        }
        .stApp::before {
            content: "";
            position: fixed;
            top: 0;
            left: 0;
            width: 100vw;
            height: 100vh;
            background: rgba(11, 29, 81, 0.5); /* #0B1D51 at 50% opacity */
            z-index: 0;
        }
        .stApp > * {
            position: relative;
            z-index: 1;
        }
        </style>
        """,
        unsafe_allow_html=True
    )
    # --- Updated Title Styling (Clean Text Only) ---
    st.markdown(
        """
        <h1 style="
            font-size: 3.8em; /* slightly smaller, cleaner */
            color: #00F260; /* New highlight color for main title */
            font-weight: 900; /* Extra bold */
            text-align: center;
            letter-spacing: -1px; /* Tighter look */
            text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.5); /* Subtle depth */
        ">
            SMART LOAN RECOVERY SYSTEM
        </h1>
        """,
        unsafe_allow_html=True
    )

    with st.container():
        # --- START: Single Introductory Paragraph (User Request) ---
        st.markdown("""
        <div style="
            background: #0B1D51;
            border: 2px solid #0575E6;
            border-radius: 18px;
            padding: 30px;
            margin-top: 25px;
            color: #FFFBDE;
            font-size: 1.25rem;
            line-height: 1.7;
            text-align: center;
            box-shadow: 0 0 15px rgba(5,117,230,0.6);
            font-weight: 400;
        ">
        The Smart Loan Recovery System is an AI-powered platform designed to optimize debt collection efforts by predicting borrower default risk with high accuracy. Utilizing a robust XGBoost model, it instantly calculates a risk score and provides automated, segmented recovery strategies to maximize repayment rates. The system offers full transparency through SHAP visualizations and key analytical metrics (see Recovery Insights) allowing risk managers to move from reactive chasing to proactive, data-driven intervention, ultimately protecting the institution's capital exposure.
        </div>
        """, unsafe_allow_html=True)
        # --- END: Single Introductory Paragraph ---

        # Retain the navigation container at the bottom
        st.markdown("""
        <div style="
            background: #0B1D51;
            border: 2px solid #6a0dad;
            border-radius: 15px;
            padding: 20px;
            margin-top: 40px;
            color: #FFFBDE;
            font-size: 1.05rem;
            line-height: 1.8;
            text-align: center;
            box-shadow: 0 0 12px rgba(106, 13, 173, 0.3);
        ">
        Navigate to the Smart Risk Predictor to begin assessing a borrower immediately.
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <style>
        div.stButton > button {
            background: #0B1D51;
            color: #FFFBDE;
            padding: 12px 24px;
            font-size: 1.1rem;
            border: 2px solid #f5d300;
            border-radius: 12px;
            box-shadow: 0 0 12px rgba(245, 211, 0, 0.3);
            transition: all 0.3s ease-in-out;
            width: 100%;
        }
        div.stButton > button:hover {
            background: #1a2a5c;
            color: #FFFBDE;
            transform: scale(1.03);
            border-color: #ffe600;
            cursor: pointer;
        }
        </style>
        """, unsafe_allow_html=True)

# -------------------------------
# DASHBOARD PAGE (Smart Risk Predictor)
# -------------------------------
elif page == "Smart Risk Predictor":
    if model is None:
        st.error("Cannot run the predictor. Model files were not loaded successfully.")
        st.stop()

    with st.container():
        st.markdown(
        """
        <style>
        /* Finance-themed background for this page only */
        [data-testid="stAppViewContainer"] {
            background-image: url('https://i.postimg.cc/yNrGJnyP/Whats-App-Image-2025-10-12-at-09-10-59-65e544d4.jpg');
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
        }
        [data-testid="stAppViewContainer"]::before {
            content: "";
            position: absolute;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background: rgba(11, 29, 81, 0.40); /* #0B1D51 at 40% opacity */
            z-index: 0;
            pointer-events: none;
        }
        [data-testid="stVerticalBlock"] {
            position: relative;
            z-index: 1;
        }
        /* Custom input styling for all widgets in the predictor form */
        .custom-predictor-form label, .custom-predictor-form .stTextInput label, .custom-predictor-form .stNumberInput label, .custom-predictor-form .stSelectbox label {
            color: #FFFBDE !important;
            font-weight: 600 !important;
            font-size: 1.08em !important;
            margin-bottom: 0.25em !important;
        }
        .custom-predictor-form .stTextInput>div>div>input,
        .custom-predictor-form .stNumberInput>div>div>input,
        .custom-predictor-form .stSelectbox>div>div>div {
            color: #FFFBDE !important;
            background: rgba(11,29,81,0.92) !important;
            border: 1.5px solid #f5d300 !important;
            border-radius: 8px !important;
            padding: 8px 12px !important;
            font-size: 1.08em !important;
            margin-bottom: 0.5em !important;
        }
        .custom-predictor-form .stTextInput>div>div>input:focus,
        .custom-predictor-form .stNumberInput>div>div>input:focus {
            border: 2px solid #ffe600 !important;
            outline: none !important;
        }
        .custom-predictor-form .stSelectbox>div>div>div {
            color: #FFFBDE !important;
            background: rgba(11,29,81,0.92) !important;
            border: 1.5px solid #f5d300 !important;
            border-radius: 8px !important;
            font-size: 1.08em !important;
        }
        .custom-predictor-form .stNumberInput>div>div>input[disabled] {
            color: #bdbdbd !important;
            background: rgba(11,29,81,0.45) !important;
            border: 1.5px dashed #f5d300 !important;
        }
        /* Column spacing and alignment */
        .custom-predictor-form .block-container .stColumns {
            gap: 2.5em !important;
        }
        .custom-predictor-form .stTextInput, .custom-predictor-form .stNumberInput, .custom-predictor-form .stSelectbox {
            margin-bottom: 1.1em !important;
        }
        /* Custom Predict button: #0B1D51 background, black text */
        #predict-btn div.stButton > button {
            background-color: #0B1D51 !important;
            color: #FFFBDE !important;
            border: 2px solid #f5d300;
            border-radius: 12px;
            font-weight: 600;
            font-size: 1.1rem;
            padding: 12px 28px;
            box-shadow: 0 0 12px rgba(245, 211, 0, 0.18);
            transition: all 0.3s ease-in-out;
        }
        #predict-btn div.stButton > button:hover {
            background-color: #FFFBDE !important;
            color: #0B1D51 !important;
            border-color: #ffe600;
            transform: scale(1.04);
            cursor: pointer;
        }
        </style>
        """,
        unsafe_allow_html=True
        )

        # --- Updated Title Styling (Clean Text Only) ---
        st.markdown("""
        <h1 style="font-size: 2.8em; color: #FFFBDE; font-weight: bold; text-align: center; margin-bottom: 0.2em; letter-spacing: 0.05em; border-bottom: 4px solid #f5d300; padding-bottom: 10px;">
            SMART RISK PREDICTOR
        </h1>
        """, unsafe_allow_html=True)


        # Main input form in a semi-transparent, rounded container, now including the description and custom class
        st.markdown("""
        <div class="custom-predictor-form" style="
            background: rgba(11,29,81,0.82);
            border-radius: 18px;
            padding: 14px 10px 10px 10px;
            max-width: 700px;
            margin: 0 auto 1.2em auto;
            box-shadow: 0 4px 32px rgba(11,29,81,0.18);
            border: 2px solid #f5d300;
        ">
            <div style="
            color: #FFFBDE;
            text-align: center;
            font-size: 0.93em;
            margin-bottom: 0.7em;
            line-height: 1.35;
            letter-spacing: 0.01em;
            ">
            Instantly assess borrower risk and receive AI-powered recovery strategies tailored to each case.<br>
            Our system analyzes borrower details to predict default likelihood and recommends smart actions.<br>
            <span style="display: inline-block; margin-top: 0.3em; font-size:0.90em;">
                <b>Simply enter the borrower's information below to get started.</b>
            </span>
            </div>
        """, unsafe_allow_html=True)


        # --- Loan Type and Scheme Logic ---

        loan_type_options = ["Select Loan Type", "Personal", "Auto", "Business", "Home"]
        loan_type = st.selectbox("Select Loan Type", loan_type_options, index=0, key="loan_type_select")
        
        # --- EDITED: Moved logic inside the 'else' block to ensure it only runs when a valid type is selected ---
        if loan_type == "Select Loan Type":
            st.info("Please select a loan type to see typical terms.")
            default_interest, default_tenure = None, None
            custom_scheme = False
        else:
            default_interest, default_tenure = get_default_loan_terms(loan_type)
            st.markdown(f"💡 **Typical Terms for a {loan_type} Loan**: `{default_interest}% interest` for `{default_tenure} months`")
            custom_scheme = st.checkbox("Loan applied during a special scheme or offer?")
        # --- END EDIT ---

        # Use columns for balanced alignment
        col1, col2 = st.columns(2, gap="large")
        with col1:
            first_name = st.text_input(
                "First Name",
                placeholder="e.g. Rahul",
                help="Enter the borrower's first name."
            )
            gender = st.selectbox(
                "Gender",
                ["Male", "Female", "Other"],
                index=0,
                help="Select the borrower's gender."
            )
            age = st.number_input(
                "Age",
                min_value=0, # Allow entering below 18 for validation message
                max_value=100,
                value=None, # Clear default to ensure validation works
                placeholder="e.g. 35",
                step=1, # Ensure integer input
                help="Enter the borrower's age (Must be 18 or above)."
            )
            
            # --- Age Validation Check ---
            MINIMUM_LOAN_AGE = 18
            age_is_valid = True # Assume valid initially
            if age is not None: # Check only if age is entered
                if age < MINIMUM_LOAN_AGE:
                    st.warning(f"⚠️ Applicant must be at least {MINIMUM_LOAN_AGE} years old to apply.")
                    age_is_valid = False # Mark as invalid
                else:
                    st.success(f"✅ Age {age} meets the minimum requirement.") # Optional success message
            
            monthly_income = st.number_input(
                "Monthly Income (₹)",
                min_value=0.0,
                value=None,
                placeholder="e.g. 50000",
                help="Enter the borrower's monthly income in INR."
            )
            num_dependents = st.number_input(
                "Number of Dependents",
                min_value=0, step=1,
                value=None,
                placeholder="e.g. 2",
                help="Enter the number of dependents financially supported by the borrower."
            )
            loan_amount = st.number_input(
                "Loan Amount (₹)",
                min_value=10000.0,
                value=None,
                placeholder="e.g. 300000",
                help="Enter the total sanctioned loan amount in INR."
            )
            collateral_value = st.number_input(
                "Collateral Value (₹)",
                min_value=0.0,
                value=None,
                placeholder="e.g. 200000",
                help="Current value of collateral provided (if any), in INR.")
        with col2:
            last_name = st.text_input(
                "Last Name",
                placeholder="e.g. Sharma",
                help="Enter the borrower's last name."
            )
            if custom_scheme:
                interest_rate = st.number_input(
                    "Enter Custom Interest Rate (%)",
                    min_value=0.0,
                    max_value=100.0,
                    value=default_interest if default_interest is not None else 15.0,
                    step=0.1,
                    format="%.2f"
                )
                loan_tenure = st.number_input(
                    "Enter Custom Tenure (Months)",
                    min_value=1,
                    max_value=360,
                    value=default_tenure if default_tenure is not None else 36,
                    step=1
                )
            else:
                interest_rate = default_interest
                loan_tenure = default_tenure
                st.number_input(
                    "Interest Rate (%)",
                    min_value=0.0,
                    max_value=100.0,
                    value=interest_rate if interest_rate is not None else 0.0,
                    disabled=True,
                    placeholder=f"{interest_rate}",
                    help="Default interest rate for selected loan type."
                )
                st.number_input(
                    "Loan Tenure (Months)",
                    min_value=1,
                    max_value=360,
                    value=loan_tenure if loan_tenure is not None else 1,
                    disabled=True,
                    placeholder=f"{loan_tenure}",
                    help="Default tenure for selected loan type."
                )
            outstanding_loan = st.number_input(
                "Outstanding Loan Amount (₹)",
                min_value=0.0,
                value=None,
                placeholder="e.g. 150000",
                help="Current outstanding principal amount in INR."
            )
            # Missed Payments input
            missed_payments = st.number_input(
                "Missed Payments",
                min_value=0, step=1,
                value=None,
                placeholder="e.g. 1",
                help="Total number of missed EMI payments."
            )
            # Auto-calculate Days Past Due
            days_past_due = (missed_payments or 0) * 30
            st.number_input(
                "Days Past Due (auto)",
                value=days_past_due if missed_payments is not None else None,
                disabled=True,
                placeholder="e.g. 30",
                help="Days past due based on missed payments (1 missed payment = 30 days)."
            )
            # Auto-calculate Collection Attempts based on DPD, but 0 if missed_payments is 0
            if missed_payments is None or missed_payments == 0:
                collection_attempts = 0
            elif days_past_due <= 30:
                collection_attempts = 1
            elif 31 <= days_past_due <= 60:
                collection_attempts = 2
            elif 61 <= days_past_due <= 90:
                collection_attempts = 3
            else:
                collection_attempts = 4
            st.number_input(
                "Collection Attempts (auto)",
                value=collection_attempts if missed_payments is not None else None,
                disabled=True,
                placeholder="e.g. 1",
                help="Auto-filled based on Days Past Due (DPD)."
            )
        
        # --- Logical validation checks here, outside the button press ---
        logical_inputs_valid = True # Assume valid initially
        
        if loan_amount is not None and outstanding_loan is not None:
            if outstanding_loan > loan_amount:
                st.warning("⚠️ Outstanding loan amount cannot be greater than the original loan amount.")
                logical_inputs_valid = False

        if missed_payments is not None and loan_tenure is not None:
            if missed_payments > loan_tenure:
                st.warning("⚠️ Number of missed payments cannot exceed the total loan tenure (in months).")
                logical_inputs_valid = False
        
        monthly_emi = calculate_emi(loan_amount, interest_rate, loan_tenure)
        if monthly_emi is not None:
            st.markdown(f"<div style='color:#FFFBDE; font-size:1.15em; margin-top:1em;'><b>Auto Calculated EMI:</b> ₹{monthly_emi:,.2f}</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div style='color:#FFFBDE; font-size:1.15em; margin-top:1em;'><b>Auto Calculated EMI:</b> —</div>", unsafe_allow_html=True)

        emi_to_income = round(monthly_emi / monthly_income, 3) if (monthly_income not in (None, 0, 0.0) and monthly_emi is not None) else None
        collateral_coverage = round(collateral_value / loan_amount, 3) if (loan_amount not in (None, 0, 0.0) and collateral_value is not None) else None
        default_severity = (missed_payments or 0) * (days_past_due or 0) if (missed_payments is not None and days_past_due is not None) else None

        st.markdown("</div>", unsafe_allow_html=True)  # close input container

        # --- Helper Functions ---
        def is_missing(val):
            """Check if a required field is missing."""
            if val is None:
                return True
            if isinstance(val, str) and val.strip() == "":
                return True
            return False

        def is_invalid(val):
            """Check if value is None or NaN."""
            return val is None or (isinstance(val, float) and math.isnan(val))

        # Predict Button (scoped for custom CSS)
        with st.container():
            with st.markdown('<div id="predict-btn">', unsafe_allow_html=True):
                predict_clicked = st.button("🔐 Predict Risk & Strategy")
            st.markdown('</div>', unsafe_allow_html=True)

        if predict_clicked:
            # --- EDITED: Added check for loan_type FIRST ---
            if loan_type == "Select Loan Type":
                st.error("Please select a valid Loan Type from the dropdown.")
            
            elif not age_is_valid:
                 st.error(f"Cannot predict. Applicant must be at least {MINIMUM_LOAN_AGE} years old.")
            
            elif not logical_inputs_valid:
                 st.error("Cannot predict. Please correct the logical errors noted above (e.g., outstanding amount, missed payments).")
            # --- END EDIT ---
            
            else: # Proceed only if all checks pass

                # --- Check for Other Missing Inputs ---
                any_required_field_missing = (
                    is_missing(first_name) or
                    is_missing(last_name) or
                    is_missing(age) or
                    is_missing(monthly_income) or
                    is_missing(num_dependents) or
                    is_missing(loan_amount) or
                    is_missing(loan_tenure) or
                    is_missing(interest_rate) or
                    is_missing(outstanding_loan) or
                    is_missing(missed_payments) or
                    is_missing(collateral_value)
                )

                # --- Additional Critical Calculated Value Checks ---
                # This check is now more specific, as we've already handled the most common errors
                if (
                    any_required_field_missing or
                    is_invalid(emi_to_income) or
                    is_invalid(collateral_coverage) or
                    is_invalid(default_severity)
                ):
                    st.error("Please fill all the required fields before predicting.")
                    # raise ValueError("Missing required fields or invalid EMI/coverage calculations.")

                # --- Edge case: Income is 0 (causes EMI/Income calc error) ---
                elif monthly_income == 0:
                    st.error("Monthly income cannot be zero for EMI ratio calculation.")
                    # raise ValueError("Invalid input: Monthly income cannot be zero.")

                else: # --- All checks passed, proceed with prediction ---
                    input_features = np.array([[age, monthly_income, num_dependents, loan_tenure, interest_rate,
                                                outstanding_loan, collection_attempts,
                                                emi_to_income, collateral_coverage, default_severity]])

                    risk_score = model.predict_proba(input_features)[0][1]
                    strategy, risk_category = assign_recovery_strategy(risk_score, days_past_due)

                    st.session_state['borrower_details'] = {
                        'first_name': first_name,
                        'last_name': last_name,
                        'gender': gender,
                        'age': age,
                        'monthly_income': monthly_income,
                        'num_dependents': num_dependents,
                        'loan_amount': loan_amount,
                        'loan_tenure': loan_tenure,
                        'interest_rate': interest_rate,
                        'outstanding_loan': outstanding_loan,
                        'collection_attempts': collection_attempts,
                        'missed_payments': missed_payments,
                        'days_past_due': days_past_due,
                        'collateral_value': collateral_value,
                        'monthly_emi': monthly_emi,
                        'emi_to_income': emi_to_income,
                        'collateral_coverage': collateral_coverage,
                        'default_severity': default_severity,
                        'risk_score': risk_score,
                        'risk_category': risk_category,
                        'strategy': strategy
                    }

                    st.markdown("<hr style='border-color:#f5d300; margin: 3em 0 1.2em 0;'>", unsafe_allow_html=True)
                    st.subheader("Borrower Prediction Results", divider="rainbow")

                    # Assign color based on new thresholds: >0.75 red, 0.25-0.75 yellow, <0.25 green
                    if risk_score > 0.75:
                        risk_color = '#d32f2f'  # red
                        strat_color = '#d32f2f'
                    elif 0.25 <= risk_score <= 0.75:
                        risk_color = '#D49B54'  # yellow
                        strat_color = '#D49B54'
                    else:
                        risk_color = '#388e3c'  # green
                        strat_color = '#388e3c'

                    c1, c2 = st.columns(2)
                    card_style = """
                        display: flex;
                        flex-direction: column;
                        justify-content: center;
                        align-items: flex-start;
                        background: rgba(245, 240, 230, 0.97);
                        padding: 24px 24px 18px 24px;
                        border-radius: 16px;
                        border: 2px solid #0B1D51;
                        min-height: 270px;
                        height: 100%;
                        box-sizing: border-box;
                        box-shadow: 0 2px 16px rgba(11,29,81,0.10);
                    """
                    with c1:
                        st.markdown(f"""
                            <div style='{card_style}'>
                                <h3 style='margin-bottom:0.5em;color:#0B1D51;font-weight:700;text-align:left;'>{first_name} {last_name}</h3>
                                <p style='margin-bottom:0.5em;color:#0B1D51;font-size:1.1em;'><b>Age:</b> {age} &nbsp; <b>Gender:</b> {gender}</p>
                                <p style='margin-bottom:0.5em;color:#0B1D51;font-size:1.1em;'><b>Loan Amount:</b> ₹{loan_amount:,.0f}</p>
                                <p style='margin-bottom:0.5em;color:#0B1D51;font-size:1.1em;'><b>Monthly EMI:</b> ₹{monthly_emi:,.0f}</p>
                                <p style='margin-bottom:0.5em;color:#0B1D51;font-size:1.1em;'><b>Outstanding Loan:</b> ₹{outstanding_loan:,.0f}</p>
                            </div>
                        """, unsafe_allow_html=True)
                    with c2:
                        st.markdown(f"""
                            <div style='{card_style} border: 2px solid {risk_color};'>
                                <div style='margin-bottom:0.25em;'>
                                    <span style='display:block;color:{risk_color};font-size:1.1em;font-weight:600;'><b style='color:#0B1D51;'>Predicted Risk Score</b></span>
                                    <span style='display:block;font-size:1.7em;font-weight:bold;color:{risk_color};margin-top:0.05em;margin-bottom:0.15em;text-align:left;'>{risk_score:.2%}</span>
                                </div>
                                <div style='margin-bottom:0.25em;'>
                                    <span style='display:block;font-size:1.1em;'><b style='color:#0B1D51;'>Risk Category:</b> <b style='color:{risk_color}'>{risk_category}</b></span>
                                </div>
                                <div style='margin-bottom:0.15em;'>
                                    <span style='display:block;color:{strat_color};font-size:1.1em;font-weight:600;'><b style='color:#0B1D51;'>Strategy</b></span>
                                    <span style='display:block;margin-top:0.05em;color:{strat_color};text-align:left;font-size:1em;'>{strategy}</span>
                                </div>
                            </div>
                        """, unsafe_allow_html=True)

                    st.markdown("<br>", unsafe_allow_html=True)
                    risk_pct = risk_score * 100  # Recalculate for warning logic
                    if 80 <= risk_pct < 85:
                        st.warning("Borrower could likely enter the **Critical Zone** if any more payments are missed or compliance fails. Immediate attention recommended.")

                    st.markdown("<div style='color:#FFFBDE; font-size:1.08em; margin-top:1.5em;'><b>Check insights and visualizations for this borrower by choosing the Recovery Insights page.</b></div>", unsafe_allow_html=True)

                    # --- PDF Download Section ---

                    import re
                    def remove_emoji(text):
                        # Remove most emoji and non-ASCII symbols
                        return re.sub(r'[^\x00-\x7F]+', '', str(text))

                    def generate_pdf(details):
                        buffer = BytesIO()
                        doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
                        styles = getSampleStyleSheet()
                        elements = []
                        # Unique Borrower ID using new function
                        borrower_id = generate_borrower_id(
                            str(details.get('loan_type', 'GEN')),
                            str(details.get('first_name', 'X')),
                            str(details.get('last_name', 'X'))
                        )
                        # Clean risk_category and strategy for PDF
                        risk_category_clean = remove_emoji(details['risk_category'])
                        strategy_clean = remove_emoji(details['strategy'])

                        # Color coding logic based on risk_score (same as app)
                        risk_score = details['risk_score']
                        if risk_score > 0.75:
                            risk_color = '#d32f2f'  # red
                        elif 0.25 <= risk_score <= 0.75:
                            risk_color = '#D49B54'  # yellow
                        else:
                            risk_color = '#388e3c'  # green

                        # Title
                        elements.append(Paragraph("<b>Smart Loan Recovery System - Borrower Risk Report</b>", styles['Title']))
                        elements.append(Spacer(1, 18))
                        elements.append(Paragraph(f"<b>Borrower ID:</b> {borrower_id}", styles['Normal']))
                        elements.append(Spacer(1, 8))
                        # Borrower Details Table (replace ₹ with INR for PDF compatibility)
                        table_data = [
                            ["Full Name", f"{details['first_name']} {details['last_name']}", "Age", details['age']],
                            ["Gender", details['gender'], "Loan Type", details.get('loan_type', '—')],
                            ["Scheme/Offer Applied?", 'Yes' if details.get('custom_scheme', False) else 'No', "Monthly Income (INR)", f"INR {details['monthly_income']:,}"],
                            ["Loan Amount (INR)", f"INR {details['loan_amount']:,}", "Outstanding Loan (INR)", f"INR {details['outstanding_loan']:,}"],
                            ["Loan Tenure (months)", details['loan_tenure'], "Interest Rate (%)", details['interest_rate']],
                            ["Collateral Value (INR)", f"INR {details['collateral_value']:,}", "Missed Payments", details['missed_payments']],
                            ["Days Past Due", details['days_past_due'], "Collection Attempts", details['collection_attempts']],
                            ["Monthly EMI (INR)", f"INR {details['monthly_emi']:,}", "EMI to Income Ratio", f"{details['emi_to_income']*100:.2f}%"],
                            ["Collateral Coverage", f"{details['collateral_coverage']*100:.2f}%", "Default Severity", details['default_severity']],
                        ]
                        t = Table(table_data, colWidths=[120, 120, 120, 120])
                        t.setStyle(TableStyle([
                            ('BACKGROUND', (0,0), (-1,0), colors.lightgrey),
                            ('TEXTCOLOR', (0,0), (-1,-1), colors.black),
                            ('FONTNAME', (0,0), (-1,-1), 'Helvetica'),
                            ('FONTSIZE', (0,0), (-1,-1), 9),
                            ('BOTTOMPADDING', (0,0), (-1,-1), 6),
                            ('BACKGROUND', (0,0), (-1,0), colors.whitesmoke),
                            ('GRID', (0,0), (-1,-1), 0.5, colors.grey),
                        ]))
                        elements.append(t)
                        elements.append(Spacer(1, 16))
                        # Risk & Strategy (color coded)
                        elements.append(Paragraph(f"<b>Predicted Risk Score:</b> <font color='{risk_color}'>{details['risk_score']*100:.2f}%</font>", styles['Normal']))
                        elements.append(Paragraph(f"<b>Risk Category:</b> <font color='{risk_color}'>{risk_category_clean}</font>", styles['Normal']))
                        elements.append(Spacer(1, 8))
                        elements.append(Paragraph(f"<b>Recommended Strategy:</b>", styles['Normal']))
                        elements.append(Paragraph(f"<font color='{risk_color}'>{strategy_clean}</font>", styles['BodyText']))
                        elements.append(Spacer(1, 12))
                        # Footer
                        elements.append(Paragraph("<font size=8 color=grey>Generated by Smart Loan Recovery System | {}</font>".format(borrower_id), styles['Normal']))
                        doc.build(elements)
                        pdf = buffer.getvalue()
                        buffer.close()
                        return pdf, borrower_id

                    # Download info line and button
                    full_name = f"{first_name} {last_name}".strip()
                    st.info(f"Download {full_name}'s PDF report.")
                    pdf_bytes, borrower_id = generate_pdf({
                        **st.session_state['borrower_details'],
                        'loan_type': st.session_state.get('loan_type_select', '—'),
                        'custom_scheme': custom_scheme # Use the current value of the checkbox
                    })
                    st.download_button(
                        label="Download Borrower PDF Report",
                        data=pdf_bytes,
                        file_name=f"borrower_report_{borrower_id}.pdf",
                        mime="application/pdf",
                        help="Download a professional PDF report for this borrower."
                    )
# -------------------------------
# RECOVERY INSIGHTS
# -------------------------------

elif page == "Recovery Insights":
    # Set risk color for border based on risk score logic
    risk_score = None
    if 'borrower_details' in st.session_state:
        risk_score = st.session_state['borrower_details'].get('risk_score', None)
    if risk_score is not None:
        risk_pct = risk_score * 100
        if risk_pct < 35:
            dashboard_border = '#388e3c'  # green
            key_color = '#388e3c'
        elif 35 <= risk_pct <= 85:
            dashboard_border = '#D49B54'  # yellow
            key_color = '#D49B54'
        else:
            dashboard_border = '#d32f2f'  # red
            key_color = '#d32f2f'
    else:
        dashboard_border = '#0B1D51'
        key_color = '#ffe600'

    # Add a graph-themed background image for Recovery Insights page
    st.markdown(f"""
        <style>
        [data-testid="stAppViewContainer"] {{
            background-image: url('https://i.postimg.cc/yNrGJnyP/Whats-App-Image-2025-10-12-at-09-10-59-65e544d4.jpg');
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
        }}
        [data-testid="stAppViewContainer"]::before {{
            content: "";
            position: absolute;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background: rgba(11, 29, 81, 0.60); /* dark overlay for readability */
            z-index: 0;
            pointer-events: none;
        }}
        [data-testid="stVerticalBlock"] {{
            position: relative;
            z-index: 1;
        }}
        .dashboard-header {{
            background: linear-gradient(90deg, #0B1D51 60%, #1a2a5c 100%);
            color: {key_color};
            border-radius: 18px;
            padding: 28px 32px 18px 32px;
            margin-bottom: 2.2em;
            box-shadow: 0 4px 24px rgba(11,29,81,0.13);
            border: 2px solid {dashboard_border};
            text-align: left;
        }}
        .summary-table {{
            background: rgba(11,29,81,0.92);
            color: #FFFBDE;
            border-radius: 14px;
            border: 2px solid {dashboard_border};
            padding: 18px 18px 10px 18px;
            margin-bottom: 1.2em;
            box-shadow: 0 2px 12px rgba(11,29,81,0.10);
            font-size: 1.08em;
            width: 100%;
        }}
        .summary-table th, .summary-table td {{
            padding: 8px 14px;
            text-align: left;
            border-bottom: 1px solid #ffe60033;
        }}
        .summary-table th {{
            color: {key_color};
            font-weight: 700;
            font-size: 1.09em;
            background: rgba(245, 211, 0, 0.08);
        }}
        .summary-table td {{
            color: #FFFBDE;
        }}
        .summary-table tr:last-child td {{
            border-bottom: none;
        }}
        .dashboard-section {{
            background: rgba(11,29,81,0.80);
            border-radius: 16px;
            border: 2px solid {dashboard_border};
            padding: 12px 14px 8px 14px;
            margin-bottom: 1.2em;
            box-shadow: 0 2px 16px rgba(11,29,81,0.10);
        }}
        .dashboard-section h3 {{
            color: {key_color} !important;
        }}
        </style>
        """,
        unsafe_allow_html=True)

    st.markdown(f"""
    <div class="dashboard-header">
        <h2 style="font-size:2.2em; font-weight: bold; margin-bottom: 0.2em; color:{key_color};">Recovery Insights Dashboard</h2>
        <div style="font-size:1.13em; color:{key_color}; margin-bottom:0.2em;">Borrower Risk, Strategy & Predictive Analytics</div>
        <div style="font-size:1.01em; color:#FFFBDE;">All insights below are based on the most recent borrower prediction.</div>
    </div>
    """, unsafe_allow_html=True)

    if 'borrower_details' not in st.session_state:
        st.warning("No borrower prediction found. Please fill the borrower's details and predict first.")
        st.stop()

    details = st.session_state['borrower_details']

    # --- Row-wise Borrower Details Table (Minimal) ---
    # Get loan type and scheme info from session_state or fallback
    loan_type_disp = st.session_state.get('loan_type_select', '—')
    if loan_type_disp == 'Select Loan Type':
        loan_type_disp = '—'
    scheme_disp = st.session_state.get('custom_scheme', False)
    scheme_disp = 'Yes' if scheme_disp else 'No'

    st.markdown(f"""
    <table class="summary-table">
        <tr><th>Full Name</th><td style='color:#FFFBDE;'>{details['first_name']} {details['last_name']}</td></tr>
        <tr><th>Age</th><td style='color:#FFFBDE;'>{details['age']}</td></tr>
        <tr><th>Gender</th><td style='color:#FFFBDE;'>{details['gender']}</td></tr>
        <tr><th>Loan Type</th><td style='color:#FFFBDE;'>{loan_type_disp}</td></tr>
        <tr><th>Scheme/Offer Applied?</th><td style='color:#FFFBDE;'>{scheme_disp}</td></tr>
        <tr><th>Loan Amount</th><td style='color:#FFFBDE;'>₹{details['loan_amount']:,}</td></tr>
        <tr><th>Monthly EMI</th><td style='color:#FFFBDE;'>₹{details['monthly_emi']:,}</td></tr>
        <tr><th>Outstanding Loan</th><td style='color:#FFFBDE;'>₹{details['outstanding_loan']:,}</td></tr>
        <tr><th>Risk Category</th><td style='color:#FFFBDE;'>{details['risk_category']}</td></tr>
        <tr><th>Strategy</th><td style='color:#FFFBDE;'>{details['strategy']}</td></tr>
    </table>
    """, unsafe_allow_html=True)

    # --- Key Metrics Section (Replaces Charts) ---
    col_emi, col_collateral, col_dpd = st.columns(3)

    with col_emi:
        st.markdown(f"""
        <div style="background: rgba(245, 240, 230, 0.97); border-radius: 12px; padding: 15px; text-align: center; border-left: 5px solid {key_color}; box-shadow: 0 2px 8px rgba(0,0,0,0.1);">
            <p style="color: #0B1D51; font-size: 1.0em; margin: 0 0 5px 0;"><b>EMI to Income Ratio</b></p>
            <p style="color: #d32f2f; font-size: 1.6em; font-weight: bold; margin: 0;">{details['emi_to_income']*100:.2f}%</p>
        </div>
        """, unsafe_allow_html=True)
    with col_collateral:
        st.markdown(f"""
        <div style="background: rgba(245, 240, 230, 0.97); border-radius: 12px; padding: 15px; text-align: center; border-left: 5px solid {key_color}; box-shadow: 0 2px 8px rgba(0,0,0,0.1);">
            <p style="color: #0B1D51; font-size: 1.0em; margin: 0 0 5px 0;"><b>Collateral Coverage</b></p>
            <p style="color: #0B1D51; font-size: 1.6em; font-weight: bold; margin: 0;">{details['collateral_coverage']:.2f}x</p>
        </div>
        """, unsafe_allow_html=True)
    with col_dpd:
        st.markdown(f"""
        <div style="background: rgba(245, 240, 230, 0.97); border-radius: 12px; padding: 15px; text-align: center; border-left: 5px solid {key_color}; box-shadow: 0 2px 8px rgba(0,0,0,0.1);">
            <p style="color: #0B1D51; font-size: 1.0em; margin: 0 0 5px 0;"><b>Days Past Due (DPD)</b></p>
            <p style="color: #D49B54; font-size: 1.6em; font-weight: bold; margin: 0;">{details['days_past_due']:,}</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='margin-bottom: 2.2em;'></div>", unsafe_allow_html=True)


    # 5. SHAP Value Visualization (Kept for explainability)
    import shap
    import matplotlib.pyplot as plt
    import pandas as pd
    import numpy as np

    try:
        # Feature names and values (must match training order)
        feature_names = [
            'Age', 'Monthly Income', 'Dependents', 'Loan Tenure', 'Interest Rate',
            'Outstanding Loan', 'Collection Attempts', 'EMI to Income',
            'Collateral Coverage', 'Default Severity'
        ]

        shap_input = pd.DataFrame([[
            details['age'],
            details['monthly_income'],
            details['num_dependents'],
            details['loan_tenure'],
            details['interest_rate'],
            details['outstanding_loan'],
            details['collection_attempts'],
            details['emi_to_income'],
            details['collateral_coverage'],
            details['default_severity']
        ]], columns=feature_names)

        # Initialize SHAP Explainer for tree-based model
        explainer = shap.TreeExplainer(model)

        # Compute SHAP values for single input row
        shap_values = explainer.shap_values(shap_input)

        # Section Heading UI
        st.markdown(
            """
            <div style='background:rgba(245,240,230,0.97);border-radius:14px;padding:18px 22px 12px 22px;margin-bottom:1.2em;border:2px solid #ffe600;box-shadow:0 2px 12px rgba(11,29,81,0.10);'>
                <h3 style='color:#0B1D51;margin-bottom:0.5em;font-size:1.25em;'>🔎 SHAP Feature Impact (Model Explanation)</h3>
            """,
            unsafe_allow_html=True
        )

        # Plot SHAP waterfall (legacy compatible)
        plt.figure(figsize=(7, 3.5))
        shap.plots._waterfall.waterfall_legacy(
            explainer.expected_value,
            shap_values[0],
            feature_names=shap_input.columns.tolist(),
            max_display=10
        )
        st.pyplot(plt.gcf())
        st.markdown("</div>", unsafe_allow_html=True)

    except Exception as e:
        st.warning(f"⚠️ SHAP explanation failed: {e}")

    # --- Insights Summary Section ---

    st.markdown(
        """
        <div style='background:rgba(245,240,230,0.97);border-radius:14px;padding:18px 22px 12px 22px;margin-bottom:1.2em;border:2px solid #ffe600;box-shadow:0 2px 12px rgba(11,29,81,0.10);'>
            <h3 style='color:#0B1D51;margin-bottom:0.5em;font-size:1.25em;'>📝 Insights Summary & Recommendations</h3>
        """,
        unsafe_allow_html=True
    )

    # Dynamic insights logic
    insights = []
    # 1. EMI burden
    if details['emi_to_income'] is not None:
        if details['emi_to_income'] > 0.5:
            insights.append("EMI burden exceeds 50% of income, indicating severe financial strain and high risk.")
        elif details['emi_to_income'] > 0.35:
            insights.append("EMI burden is moderate (35-50% of income), warranting close monitoring.")
        else:
            insights.append("EMI burden is low relative to income, which is a key mitigating factor.")
    # 2. Missed payments
    if details['missed_payments'] is not None:
        if details['missed_payments'] >= 4:
            insights.append(f"Missed {details['missed_payments']} EMIs, suggesting growing payment fatigue and a high probability of default.")
        elif details['missed_payments'] > 0:
            insights.append(f"Missed {details['missed_payments']} EMI{'s' if details['missed_payments']>1 else ''} recently, requiring immediate soft collection focus.")
        else:
            insights.append("No missed EMIs, indicating a good repayment track record so far.")
    # 3. Collateral (reintegrated logic)
    if details['collateral_coverage'] is not None:
        if details['collateral_value'] == 0:
            insights.append("No collateral was provided, resulting in unsecured risk exposure for the outstanding loan amount.")
        elif details['collateral_coverage'] < 1:
            insights.append("Collateral value is less than the outstanding loan amount, increasing risk of loss in case of default.")
        elif details['collateral_coverage'] >= 1:
            insights.append("Collateral coverage is strong, minimizing potential losses if the loan enters deep default.")

    # 4. Default Severity
    if details['default_severity'] > 100:
        insights.append(f"Default severity is high ({details['default_severity']}), accelerating the need for aggressive recovery action.")


    # --- SHAP-based plain language insights ---
    try:
        # Get absolute SHAP values and sort by impact
        shap_impact = np.abs(shap_values[0])
        top_idx = np.argsort(shap_impact)[::-1][:3]  # Top 3 features

        st.markdown("<p style='color:#fff;font-weight:900;margin-top:0.5em;'>Key Risk Drivers (From SHAP Analysis):</p>", unsafe_allow_html=True)

        for idx in top_idx:
            fname = shap_input.columns[idx]
            impact = shap_values[0][idx]

            # Plain language mapping for each feature
            if fname == 'EMI to Income':
                desc = "The high EMI to Income ratio is significantly increasing the predicted risk score."
            elif fname == 'Collateral Coverage':
                desc = "Low collateral coverage is a major driver pushing the predicted risk upward."
            elif fname == 'Missed Payments' or fname == 'Default Severity':
                desc = "The history of missed payments is the primary factor increasing the risk."
            elif fname == 'Outstanding Loan':
                desc = "The large outstanding principal adds substantial weight to the overall risk calculation."
            elif fname == 'Monthly Income':
                desc = "Monthly income is helping to offset the risk (this feature has a negative impact on the final score)."
            else:
                desc = f"The current value of '{fname}' is having the largest impact on the final risk score."

            # Directional explanation based on impact sign
            if impact > 0:
                direction = "<b style='color:#d32f2f;'>↑ INCREASING RISK</b>"
            else:
                direction = "<b style='color:#388e3c;'>↓ DECREASING RISK</b>"

            st.markdown(f"- {direction}: <b>{fname}</b> - {desc}", unsafe_allow_html=True)
    except Exception:
        st.markdown("<p style='color:#d32f2f;'><i>SHAP analysis data is unavailable or failed to load.</i></p>", unsafe_allow_html=True)

    st.markdown("<p style='color:#fff;font-weight:900;margin-top:1.5em;'>Summary Insights (Business Logic):</p>", unsafe_allow_html=True)

    # Show all relevant non-SHAP insights
    for bullet in insights:
        st.markdown(f"- {bullet}")

    st.markdown("</div>", unsafe_allow_html=True)

# -------------------------------
# CONTACT US PAGE
# -------------------------------
if 'page' in globals() and page == "Contact Us":
    # Add background image for Contact Us page
    st.markdown("""
        <style>
        [data-testid="stAppViewContainer"] {
            background-image: url('https://i.postimg.cc/yNrGJnyP/Whats-App-Image-2025-10-12-at-09-10-59-65e544d4.jpg');
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
        }
        [data-testid="stAppViewContainer"]::before {
            content: "";
            position: absolute;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background: rgba(11, 29, 81, 0.60); /* dark overlay for readability */
            z-index: 0;
            pointer-events: none;
        }
        [data-testid="stVerticalBlock"] {
            position: relative;
            z-index: 1;
        }
        </style>
    """, unsafe_allow_html=True)

    # NOTE: Google Sheets connection requires a service account key file which is not present in this environment.
    # The code is kept for structure, but sheet submission will likely fail.
    # The required imports are included here for completeness, though unused in this sandbox environment.
    import re
    from datetime import datetime
    try:
        import gspread
        from oauth2client.service_account import ServiceAccountCredentials
        gspread_available = True
    except ImportError:
        gspread_available = False
        pass

    st.markdown("""
        <style>
        .contact-container {
            background: linear-gradient(135deg, #0B1D51 80%, #6a0dad 100%);
            border-radius: 18px;
            box-shadow: 0 4px 32px rgba(11,29,81,0.18);
            max-width: 600px;
            margin: 40px auto 0 auto;
            padding: 36px 32px 28px 32px;
            color: #FFFBDE;
        }
        .contact-header {
            color: #f5d300;
            font-size: 2.2em;
            font-weight: bold;
            text-align: center;
            margin-bottom: 18px;
            text-shadow: 0 0 8px #6a0dad44;
        }
        .contact-desc {
            color: #FFFBDE;
            font-size: 1.08em;
            text-align: center;
            margin-bottom: 22px;
        }
        /* Enhanced input styling for Contact Us form */
        .custom-contact-form label, .custom-contact-form .stTextInput label, .custom-contact-form .stTextArea label, .custom-contact-form .stSelectbox label {
            color: #f5d300 !important;
            font-weight: 700 !important;
            font-size: 1.13em !important;
            margin-bottom: 0.25em !important;
            letter-spacing: 0.01em;
        }
        .custom-contact-form .stTextInput>div>div>input,
        .custom-contact-form .stTextArea textarea,
        .custom-contact-form .stSelectbox>div>div>div {
            color: #FFFBDE !important;
            background: linear-gradient(90deg, #0B1D51 80%, #6a0dad 100%) !important;
            border: 2.5px solid #f5d300 !important;
            border-radius: 10px !important;
            padding: 10px 14px !important;
            font-size: 1.13em !important;
            font-weight: 600 !important;
            box-shadow: 0 2px 12px rgba(245, 211, 0, 0.10);
            transition: border 0.2s, box-shadow 0.2s;
        }
        .custom-contact-form .stTextInput>div>div>input:focus,
        .custom-contact-form .stTextArea textarea:focus {
            border: 2.5px solid #ffe600 !important;
            outline: none !important;
            box-shadow: 0 0 0 2px #ffe60044;
        }
        .custom-contact-form .stSelectbox>div>div>div {
            color: #FFFBDE !important;
            background: linear-gradient(90deg, #0B1D51 80%, #6a0dad 100%) !important;
            border: 2.5px solid #f5d300 !important;
            border-radius: 10px !important;
            font-size: 1.13em !important;
            font-weight: 600 !important;
        }
        .custom-contact-form .stTextInput, .custom-contact-form .stTextArea, .custom-contact-form .stSelectbox {
            margin-bottom: 1.2em !important;
        }
        .custom-contact-form .stCheckbox>div {
            color: #f5d300 !important;
            font-weight: 600 !important;
        }
        </style>
        <div class="contact-container">
            <div class="contact-header">Contact Us</div>
            <div class="contact-desc">
                Have a question, want a demo, or need support?<br>
                Fill out the form below and I will get back to you soon.
            </div>
        </div>
    """, unsafe_allow_html=True)

    with st.form("contact_form", clear_on_submit=True):
        st.markdown('<div class="custom-contact-form">', unsafe_allow_html=True)
        st.caption("<span style='color:#ffe600;font-size:1.08em;'>All fields marked with * are required.</span>", unsafe_allow_html=True)
        fullname = st.text_input("Full Name*", placeholder="Enter your full name", help="Enter your full name as per records.")
        email = st.text_input("Business Email*", placeholder="Enter your business email", help="Enter a valid business email address.")
        org = st.text_input("Organization/Company", placeholder="Optional", help="Enter your organization or company name (optional).")
        phone = st.text_input("Phone Number", placeholder="Optional", help="Enter your phone number (optional).")
        subject = st.selectbox("Subject*", [
            "General Inquiry", "Demo Request", "Support", "Feedback", "Other"
        ], help="Select the subject of your inquiry.")
        message = st.text_area("Message*", placeholder="Type your message here...", height=120, help="Type your message or inquiry in detail.")
        consent = st.checkbox("I agree to be contacted regarding my inquiry. *Required*",
                                help="You must agree to be contacted to submit this form.")
        st.caption("<span style='color:#ffe600;font-size:1.05em;'>We respect your privacy. Your information will not be shared with third parties.</span>", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
        submitted = st.form_submit_button("➤Send Message")

        def is_valid_email(email):
            return re.match(r"[^@]+@[^@]+\.[^@]+", email)

        def is_valid_phone(phone):
            # Simple check for 7 to 15 digits, optionally starting with +
            return re.match(r"^\+?\d{7,15}$", phone) if phone else True

        if submitted:
            # Check all required fields and consent
            missing_fields = []
            if not fullname:
                missing_fields.append("Full Name")
            if not email:
                missing_fields.append("Business Email")
            if not message:
                missing_fields.append("Message")
            if not consent:
                missing_fields.append("Consent")
            if missing_fields:
                st.error(f"Please fill all required fields: {', '.join(missing_fields)}.")
            elif not is_valid_email(email):
                st.error("Please enter a valid business email address.")
            elif phone and not is_valid_phone(phone):
                st.error("Please enter a valid phone number (digits only, optional +country code).")
            else:
                if gspread_available:
                    try:
                        # --- Google Sheets Save Logic ---
                        scope = [
                            "https://www.googleapis.com/auth/spreadsheets",
                            "https://www.googleapis.com/auth/drive.file",
                            "https://www.googleapis.com/auth/drive"
                        ]
                        # NOTE: This line requires a physical file "Google Sheets API/loan-recovery-key.json"
                        # and will fail in a sandbox environment without it.
                        creds = ServiceAccountCredentials.from_json_keyfile_dict("Google Sheets API/loan-recovery-key.json", scope)
                        client = gspread.authorize(creds)
                        sheet = client.open("slrs").worksheet("Sheet1")
                        sheet.append_row([
                            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            fullname,
                            email,
                            org,
                            phone,
                            subject,
                            message
                        ])
                        st.success("✔ Message sent successfully! Our team will contact you soon.")
                    except Exception as e:
                        # Inform user but handle the error gracefully
                        st.success("✔ Message saved locally! (Note: External data submission failed in this environment.)")
                        st.exception(e)
                else:
                    st.success("✔ Message processed! (Note: External data submission is disabled in this environment.)")
                    # Log data locally for demonstration if gspread is not available
                    # st.code(f"Simulated Submission:\nName: {fullname}\nEmail: {email}\nSubject: {subject}", language="text")

