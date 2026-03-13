"""
Insurance Fraud Detection - Web Application
Run: python app.py
Then open: http://localhost:5000
"""

from flask import Flask, request, jsonify, render_template_string
import joblib
import pandas as pd
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
from preprocess import preprocess

app = Flask(__name__)

# Load model artifacts
model    = joblib.load("models/best_model.pkl")
encoders = joblib.load("models/encoders.pkl")
scaler   = joblib.load("models/scaler.pkl")

HTML = '''
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>FraudShield — Insurance Fraud Detector</title>
<link href="https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@300;400;500&display=swap" rel="stylesheet">
<style>
  :root {
    --bg: #0a0a0f;
    --surface: #12121a;
    --surface2: #1a1a26;
    --border: #2a2a3d;
    --accent: #ff3c5f;
    --accent2: #00e5ff;
    --safe: #00e676;
    --warn: #ff9100;
    --text: #e8e8f0;
    --muted: #6b6b8a;
    --font: 'Syne', sans-serif;
    --mono: 'DM Mono', monospace;
  }

  * { margin: 0; padding: 0; box-sizing: border-box; }

  body {
    background: var(--bg);
    color: var(--text);
    font-family: var(--font);
    min-height: 100vh;
    overflow-x: hidden;
  }

  /* Animated background */
  body::before {
    content: '';
    position: fixed;
    top: -50%;
    left: -50%;
    width: 200%;
    height: 200%;
    background:
      radial-gradient(ellipse at 20% 20%, rgba(255,60,95,0.07) 0%, transparent 50%),
      radial-gradient(ellipse at 80% 80%, rgba(0,229,255,0.05) 0%, transparent 50%);
    animation: bgPulse 8s ease-in-out infinite alternate;
    pointer-events: none;
    z-index: 0;
  }

  @keyframes bgPulse {
    0% { transform: scale(1) rotate(0deg); }
    100% { transform: scale(1.1) rotate(3deg); }
  }

  .container { max-width: 1100px; margin: 0 auto; padding: 0 24px; position: relative; z-index: 1; }

  /* Header */
  header {
    padding: 32px 0 24px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 40px;
  }

  .header-inner { display: flex; align-items: center; gap: 16px; }

  .logo-icon {
    width: 48px; height: 48px;
    background: linear-gradient(135deg, var(--accent), #ff6b35);
    border-radius: 12px;
    display: flex; align-items: center; justify-content: center;
    font-size: 22px;
    box-shadow: 0 0 24px rgba(255,60,95,0.4);
  }

  .logo-text { font-size: 26px; font-weight: 800; letter-spacing: -0.5px; }
  .logo-text span { color: var(--accent); }

  .badge {
    margin-left: auto;
    background: rgba(0,229,255,0.1);
    border: 1px solid rgba(0,229,255,0.3);
    color: var(--accent2);
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 12px;
    font-family: var(--mono);
    letter-spacing: 1px;
  }

  /* Page title */
  .page-title {
    margin-bottom: 32px;
    animation: fadeUp 0.6s ease both;
  }

  .page-title h1 {
    font-size: clamp(28px, 4vw, 42px);
    font-weight: 800;
    line-height: 1.1;
    margin-bottom: 8px;
  }

  .page-title h1 em {
    font-style: normal;
    color: var(--accent);
  }

  .page-title p {
    color: var(--muted);
    font-size: 15px;
    font-family: var(--mono);
  }

  @keyframes fadeUp {
    from { opacity: 0; transform: translateY(20px); }
    to   { opacity: 1; transform: translateY(0); }
  }

  /* Form grid */
  .form-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 40px;
    margin-bottom: 32px;
  }

  @media (max-width: 700px) { .form-grid { grid-template-columns: 1fr; } }

  .form-section {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 28px;
    animation: fadeUp 0.6s ease both;
  }

  .form-section:nth-child(2) { animation-delay: 0.1s; }

  .section-label {
    font-size: 11px;
    font-family: var(--mono);
    letter-spacing: 2px;
    color: var(--accent2);
    text-transform: uppercase;
    margin-bottom: 20px;
    padding-bottom: 12px;
    border-bottom: 1px solid var(--border);
  }

  .field { margin-bottom: 18px; }
  .field:last-child { margin-bottom: 0; }

  .field label {
    display: block;
    font-size: 12px;
    font-family: var(--mono);
    color: var(--muted);
    margin-bottom: 7px;
    letter-spacing: 0.5px;
  }

  .field input, .field select {
    width: 100%;
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 14px;
    color: var(--text);
    font-family: var(--mono);
    font-size: 14px;
    transition: border-color 0.2s, box-shadow 0.2s;
    appearance: none;
  }

  .field input:focus, .field select:focus {
    outline: none;
    border-color: var(--accent2);
    box-shadow: 0 0 0 3px rgba(0,229,255,0.1);
  }

  .field select option { background: var(--surface2); }

  /* Toggle fields */
  .toggle-group { display: flex; gap: 8px; }

  .toggle-btn {
    flex: 1;
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px;
    color: var(--muted);
    font-family: var(--mono);
    font-size: 13px;
    cursor: pointer;
    transition: all 0.2s;
    text-align: center;
  }

  .toggle-btn.active {
    background: rgba(0,229,255,0.12);
    border-color: var(--accent2);
    color: var(--accent2);
  }

  /* Submit button */
  .submit-wrap {
    text-align: center;
    animation: fadeUp 0.6s 0.3s ease both;
  }

  .submit-btn {
    background: linear-gradient(135deg, var(--accent), #ff6b35);
    border: none;
    border-radius: 12px;
    padding: 16px 56px;
    color: white;
    font-family: var(--font);
    font-size: 16px;
    font-weight: 700;
    letter-spacing: 0.5px;
    cursor: pointer;
    transition: transform 0.2s, box-shadow 0.2s, opacity 0.2s;
    box-shadow: 0 4px 24px rgba(255,60,95,0.35);
    position: relative;
    overflow: hidden;
  }

  .submit-btn:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 32px rgba(255,60,95,0.5);
  }

  .submit-btn:active { transform: scale(0.97); }
  .submit-btn:disabled { opacity: 0.5; cursor: not-allowed; transform: none; }

  .submit-btn .spinner {
    display: none;
    width: 18px; height: 18px;
    border: 2px solid rgba(255,255,255,0.3);
    border-top-color: white;
    border-radius: 50%;
    animation: spin 0.7s linear infinite;
    margin: 0 auto;
  }

  @keyframes spin { to { transform: rotate(360deg); } }

  /* Result panel */
  #result {
    display: none;
    margin-top: 32px;
    animation: resultReveal 0.5s cubic-bezier(0.34, 1.56, 0.64, 1) both;
  }

  @keyframes resultReveal {
    from { opacity: 0; transform: scale(0.92) translateY(20px); }
    to   { opacity: 1; transform: scale(1) translateY(0); }
  }

  .result-card {
    background: var(--surface);
    border-radius: 20px;
    padding: 36px;
    border: 2px solid var(--border);
    position: relative;
    overflow: hidden;
  }

  .result-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
  }

  .result-card.fraud::before  { background: linear-gradient(90deg, var(--accent), #ff6b35); }
  .result-card.legit::before  { background: linear-gradient(90deg, var(--safe), #00b0ff); }
  .result-card.medium::before { background: linear-gradient(90deg, var(--warn), #ffea00); }

  .result-top {
    display: flex;
    align-items: center;
    gap: 20px;
    margin-bottom: 28px;
  }

  .verdict-icon {
    width: 72px; height: 72px;
    border-radius: 20px;
    display: flex; align-items: center; justify-content: center;
    font-size: 32px;
    flex-shrink: 0;
  }

  .verdict-icon.fraud  { background: rgba(255,60,95,0.15);  box-shadow: 0 0 32px rgba(255,60,95,0.2); }
  .verdict-icon.legit  { background: rgba(0,230,118,0.15);  box-shadow: 0 0 32px rgba(0,230,118,0.2); }
  .verdict-icon.medium { background: rgba(255,145,0,0.15);  box-shadow: 0 0 32px rgba(255,145,0,0.2); }

  .verdict-text .label {
    font-size: 13px;
    font-family: var(--mono);
    color: var(--muted);
    letter-spacing: 1px;
    text-transform: uppercase;
    margin-bottom: 4px;
  }

  .verdict-text .verdict {
    font-size: 32px;
    font-weight: 800;
    line-height: 1;
  }

  .verdict-text .verdict.fraud  { color: var(--accent); }
  .verdict-text .verdict.legit  { color: var(--safe); }
  .verdict-text .verdict.medium { color: var(--warn); }

  /* Probability bar */
  .prob-section { margin-bottom: 24px; }

  .prob-header {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 8px;
  }

  .prob-header span:first-child {
    font-size: 12px;
    font-family: var(--mono);
    color: var(--muted);
    letter-spacing: 1px;
    text-transform: uppercase;
  }

  .prob-value {
    font-size: 28px;
    font-weight: 800;
    font-family: var(--mono);
  }

  .prob-bar-bg {
    height: 10px;
    background: var(--surface2);
    border-radius: 99px;
    overflow: hidden;
  }

  .prob-bar-fill {
    height: 100%;
    border-radius: 99px;
    transition: width 1s cubic-bezier(0.34, 1.56, 0.64, 1);
    width: 0%;
  }

  .prob-bar-fill.fraud  { background: linear-gradient(90deg, var(--accent), #ff6b35); }
  .prob-bar-fill.legit  { background: linear-gradient(90deg, var(--safe), #00b0ff); }
  .prob-bar-fill.medium { background: linear-gradient(90deg, var(--warn), #ffea00); }

  /* Stats row */
  .stats-row {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
  }

  .stat-box {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px;
    text-align: center;
  }

  .stat-box .stat-label {
    font-size: 11px;
    font-family: var(--mono);
    color: var(--muted);
    letter-spacing: 1px;
    text-transform: uppercase;
    margin-bottom: 6px;
  }

  .stat-box .stat-val {
    font-size: 20px;
    font-weight: 700;
    font-family: var(--mono);
  }

  /* Risk chips */
  .risk-chip {
    display: inline-block;
    padding: 4px 14px;
    border-radius: 20px;
    font-size: 13px;
    font-family: var(--mono);
    font-weight: 500;
    letter-spacing: 0.5px;
  }

  .risk-chip.Low      { background: rgba(0,230,118,0.15); color: var(--safe); border: 1px solid rgba(0,230,118,0.3); }
  .risk-chip.Medium   { background: rgba(255,145,0,0.15);  color: var(--warn); border: 1px solid rgba(255,145,0,0.3); }
  .risk-chip.High     { background: rgba(255,60,95,0.12);  color: #ff8a65;     border: 1px solid rgba(255,100,60,0.3); }
  .risk-chip.Critical { background: rgba(255,60,95,0.2);   color: var(--accent); border: 1px solid rgba(255,60,95,0.4); }

  /* Error */
  .error-msg {
    background: rgba(255,60,95,0.1);
    border: 1px solid rgba(255,60,95,0.3);
    border-radius: 10px;
    padding: 14px 18px;
    color: var(--accent);
    font-family: var(--mono);
    font-size: 13px;
    margin-top: 16px;
    display: none;
  }

  /* Footer */
  footer {
    margin-top: 60px;
    padding: 24px 0;
    border-top: 1px solid var(--border);
    text-align: center;
    color: var(--muted);
    font-size: 13px;
    font-family: var(--mono);
  }
</style>
</head>
<body>
<div class="container">
  <header>
    <div class="header-inner">
      <div class="logo-icon">🛡️</div>
      <div class="logo-text">Fraud<span>Shield</span></div>
      <div class="badge">ML v1.0</div>
    </div>
  </header>

  <div class="page-title">
    <h1>Insurance Claim<br><em>Fraud Detector</em></h1>
    <p>// enter claim details below → get instant AI-powered fraud analysis</p>
  </div>

  <div class="form-grid">
    <!-- Left column -->
    <div class="form-section">
      <div class="section-label">// Policyholder Info</div>

      <div class="field">
        <label>AGE</label>
        <input type="number" id="age" value="35" min="18" max="85">
      </div>
      <div class="field">
        <label>POLICY YEARS</label>
        <input type="number" id="policy_years" value="3.0" step="0.1" min="0.1">
      </div>
      <div class="field">
        <label>ANNUAL INCOME ($)</label>
        <input type="number" id="insured_income" value="55000" min="10000">
      </div>
      <div class="field">
        <label>PREVIOUS CLAIMS COUNT</label>
        <input type="number" id="num_claims_history" value="1" min="0" max="10">
      </div>
      <div class="field">
        <label>PREVIOUS FRAUD FLAG</label>
        <div class="toggle-group">
          <button class="toggle-btn active" onclick="setToggle('previous_fraud_flag', 0, this)">No</button>
          <button class="toggle-btn" onclick="setToggle('previous_fraud_flag', 1, this)">Yes</button>
        </div>
        <input type="hidden" id="previous_fraud_flag" value="0">
      </div>
      <div class="field">
        <label>POLICY CHANGES</label>
        <input type="number" id="num_policy_changes" value="0" min="0" max="10">
      </div>

      <div class="section-label" style="margin-top:24px;">// Vehicle Info</div>
      <div class="field">
        <label>VEHICLE TYPE</label>
        <select id="vehicle_type">
          <option>Sedan</option>
          <option>SUV</option>
          <option>Truck</option>
          <option>Sports</option>
          <option>Van</option>
        </select>
      </div>
      <div class="field">
        <label>VEHICLE AGE (YEARS)</label>
        <input type="number" id="vehicle_age" value="5" min="0" max="30">
      </div>
    </div>

    <!-- Right column -->
    <div class="form-section">
      <div class="section-label">// Claim Details</div>

      <div class="field">
        <label>CLAIM AMOUNT ($)</label>
        <input type="number" id="claim_amount" value="8000" min="100">
      </div>
      <div class="field">
        <label>PREMIUM AMOUNT ($/yr)</label>
        <input type="number" id="premium_amount" value="1200" min="100">
      </div>
      <div class="field">
        <label>DEDUCTIBLE ($)</label>
        <select id="deductible">
          <option>500</option>
          <option selected>1000</option>
          <option>1500</option>
          <option>2000</option>
          <option>2500</option>
        </select>
      </div>
      <div class="field">
        <label>INJURY SEVERITY (1–5)</label>
        <input type="number" id="injury_severity" value="2" min="1" max="5">
      </div>
      <div class="field">
        <label>DAYS TO REPORT CLAIM</label>
        <input type="number" id="days_to_report" value="2" min="0" max="60">
      </div>
      <div class="field">
        <label>NUMBER OF WITNESSES</label>
        <input type="number" id="num_witnesses" value="2" min="0" max="10">
      </div>
      <div class="field">
        <label>ACCIDENT HOUR (0–23)</label>
        <input type="number" id="accident_hour" value="14" min="0" max="23">
      </div>

      <div class="section-label" style="margin-top:24px;">// Red Flags</div>

      <div class="field">
        <label>POLICE REPORT FILED?</label>
        <div class="toggle-group">
          <button class="toggle-btn" onclick="setToggle('police_report_filed', 0, this)">No</button>
          <button class="toggle-btn active" onclick="setToggle('police_report_filed', 1, this)">Yes</button>
        </div>
        <input type="hidden" id="police_report_filed" value="1">
      </div>
      <div class="field">
        <label>WEEKEND ACCIDENT?</label>
        <div class="toggle-group">
          <button class="toggle-btn active" onclick="setToggle('weekend_accident', 0, this)">No</button>
          <button class="toggle-btn" onclick="setToggle('weekend_accident', 1, this)">Yes</button>
        </div>
        <input type="hidden" id="weekend_accident" value="0">
      </div>
      <div class="field">
        <label>MULTIPLE CLAIMANTS?</label>
        <div class="toggle-group">
          <button class="toggle-btn active" onclick="setToggle('multiple_claimants', 0, this)">No</button>
          <button class="toggle-btn" onclick="setToggle('multiple_claimants', 1, this)">Yes</button>
        </div>
        <input type="hidden" id="multiple_claimants" value="0">
      </div>
      <div class="field">
        <label>ATTORNEY INVOLVED?</label>
        <div class="toggle-group">
          <button class="toggle-btn active" onclick="setToggle('attorney_involved', 0, this)">No</button>
          <button class="toggle-btn" onclick="setToggle('attorney_involved', 1, this)">Yes</button>
        </div>
        <input type="hidden" id="attorney_involved" value="0">
      </div>
    </div>
  </div>

  <div class="submit-wrap">
    <button class="submit-btn" id="submitBtn" onclick="analyze()">
      <span id="btnText">⚡ Analyze Claim</span>
      <div class="spinner" id="spinner"></div>
    </button>
  </div>

  <div class="error-msg" id="errorMsg"></div>

  <div id="result">
    <div class="result-card" id="resultCard">
      <div class="result-top">
        <div class="verdict-icon" id="verdictIcon"></div>
        <div class="verdict-text">
          <div class="label">FRAUD ANALYSIS VERDICT</div>
          <div class="verdict" id="verdictText"></div>
          <div style="margin-top:6px;">
            Risk Level: <span class="risk-chip" id="riskChip"></span>
          </div>
        </div>
      </div>

      <div class="prob-section">
        <div class="prob-header">
          <span>Fraud Probability</span>
          <span class="prob-value" id="probValue"></span>
        </div>
        <div class="prob-bar-bg">
          <div class="prob-bar-fill" id="probBar"></div>
        </div>
      </div>

      <div class="stats-row">
        <div class="stat-box">
          <div class="stat-label">Claim Amount</div>
          <div class="stat-val" id="statClaim">—</div>
        </div>
        <div class="stat-box">
          <div class="stat-label">Claim/Premium</div>
          <div class="stat-val" id="statRatio">—</div>
        </div>
        <div class="stat-box">
          <div class="stat-label">Suspicion Score</div>
          <div class="stat-val" id="statSuspicion">—</div>
        </div>
      </div>
    </div>
  </div>

  <footer>FraudShield © 2026 — Powered by Machine Learning</footer>
</div>

<script>
  const toggleValues = {};

  function setToggle(field, value, btn) {
    const group = btn.closest('.toggle-group');
    group.querySelectorAll('.toggle-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById(field).value = value;
  }

  function val(id) { return document.getElementById(id).value; }

  async function analyze() {
    const btn = document.getElementById('submitBtn');
    const spinner = document.getElementById('spinner');
    const btnText = document.getElementById('btnText');
    const errorDiv = document.getElementById('errorMsg');

    btn.disabled = true;
    btnText.style.display = 'none';
    spinner.style.display = 'block';
    errorDiv.style.display = 'none';
    document.getElementById('result').style.display = 'none';

    const claim_amount = parseFloat(val('claim_amount'));
    const premium_amount = parseFloat(val('premium_amount'));

    const payload = {
      claim_id: 'WEB_' + Date.now(),
      age: parseInt(val('age')),
      policy_years: parseFloat(val('policy_years')),
      num_claims_history: parseInt(val('num_claims_history')),
      claim_amount: claim_amount,
      injury_severity: parseInt(val('injury_severity')),
      num_witnesses: parseInt(val('num_witnesses')),
      police_report_filed: parseInt(val('police_report_filed')),
      days_to_report: parseInt(val('days_to_report')),
      vehicle_age: parseInt(val('vehicle_age')),
      num_policy_changes: parseInt(val('num_policy_changes')),
      premium_amount: premium_amount,
      deductible: parseInt(val('deductible')),
      insured_income: parseInt(val('insured_income')),
      claim_to_premium_ratio: parseFloat((claim_amount / premium_amount).toFixed(3)),
      accident_hour: parseInt(val('accident_hour')),
      weekend_accident: parseInt(val('weekend_accident')),
      multiple_claimants: parseInt(val('multiple_claimants')),
      attorney_involved: parseInt(val('attorney_involved')),
      previous_fraud_flag: parseInt(val('previous_fraud_flag')),
      vehicle_type: val('vehicle_type'),
    };

    try {
      const resp = await fetch('/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      const data = await resp.json();
      if (data.error) throw new Error(data.error);
      showResult(data, payload);
    } catch (err) {
      errorDiv.textContent = '⚠ Error: ' + err.message;
      errorDiv.style.display = 'block';
    } finally {
      btn.disabled = false;
      btnText.style.display = 'block';
      spinner.style.display = 'none';
    }
  }

  function showResult(data, payload) {
    const isFraud = data.fraud_prediction === 1;
    const prob = data.fraud_probability;
    const risk = data.risk_level;

    const cls = isFraud ? (prob > 0.7 ? 'fraud' : 'medium') : 'legit';

    const card = document.getElementById('resultCard');
    card.className = 'result-card ' + cls;

    document.getElementById('verdictIcon').className = 'verdict-icon ' + cls;
    document.getElementById('verdictIcon').textContent = isFraud ? '🚨' : '✅';

    document.getElementById('verdictText').className = 'verdict ' + cls;
    document.getElementById('verdictText').textContent = isFraud ? 'FRAUDULENT CLAIM' : 'LEGITIMATE CLAIM';

    const chip = document.getElementById('riskChip');
    chip.className = 'risk-chip ' + risk;
    chip.textContent = risk;

    const pct = (prob * 100).toFixed(1) + '%';
    document.getElementById('probValue').textContent = pct;
    document.getElementById('probValue').style.color = isFraud ? 'var(--accent)' : 'var(--safe)';

    const bar = document.getElementById('probBar');
    bar.className = 'prob-bar-fill ' + cls;
    setTimeout(() => { bar.style.width = (prob * 100) + '%'; }, 100);

    document.getElementById('statClaim').textContent = '$' + parseInt(payload.claim_amount).toLocaleString();
    document.getElementById('statRatio').textContent = payload.claim_to_premium_ratio.toFixed(1) + 'x';

    // Compute suspicion score
    const s = (payload.days_to_report > 7 ? 1 : 0)
            + (payload.claim_to_premium_ratio > 10 ? 1 : 0)
            + (payload.attorney_involved ? 1 : 0)
            + (payload.multiple_claimants ? 1 : 0)
            + (!payload.police_report_filed ? 1 : 0)
            + (!payload.num_witnesses ? 1 : 0)
            + payload.previous_fraud_flag * 3;
    document.getElementById('statSuspicion').textContent = s + '/8';
    document.getElementById('statSuspicion').style.color = s >= 5 ? 'var(--accent)' : s >= 3 ? 'var(--warn)' : 'var(--safe)';

    document.getElementById('result').style.display = 'block';
    document.getElementById('result').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }
</script>
</body>
</html>
'''

@app.route('/')
def index():
    return render_template_string(HTML)


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        df = pd.DataFrame([data])
        X, _, _, _ = preprocess(df, fit_encoders=False, encoders=encoders, scaler=scaler)
        prob = float(model.predict_proba(X)[0][1])
        pred = int(prob >= 0.5)

        if prob < 0.3:
            risk = "Low"
        elif prob < 0.6:
            risk = "Medium"
        elif prob < 0.8:
            risk = "High"
        else:
            risk = "Critical"

        return jsonify({
            'fraud_prediction': pred,
            'fraud_probability': round(prob, 4),
            'risk_level': risk
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print("\n🛡️  FraudShield is running!")
    print("👉  Open your browser at: http://localhost:5000\n")
    app.run(debug=True, port=5000)
