/**
 * main.js – Smart Lender Frontend Logic
 *
 * Features:
 *  - Real-time form validation (all required fields)
 *  - EMI Calculator (live update)
 *  - Loading animation on form submit
 *  - Credit history dynamic hint
 *  - Smooth field focus effects
 */

"use strict";

/* ── EMI Calculator ──────────────────────────────────────────────────────── */

/**
 * Calculate monthly EMI using standard formula:
 *   EMI = P × r × (1 + r)^n / ((1 + r)^n - 1)
 * @param {number} principal  - Loan amount in INR (thousands → actual)
 * @param {number} months     - Loan term in months
 * @param {number} annualRate - Annual interest rate (default 8.5%)
 * @returns {number} Monthly EMI in INR
 */
function calcEMI(principal, months, annualRate = 8.5) {
  const r = annualRate / 12 / 100;
  if (r === 0) return principal / months;
  return (principal * r * Math.pow(1 + r, months)) / (Math.pow(1 + r, months) - 1);
}

/**
 * Format a number as Indian currency string.
 * @param {number} num
 * @returns {string}
 */
function formatINR(num) {
  return "₹" + Math.round(num).toLocaleString("en-IN");
}

/**
 * Update the EMI widget display based on current input values.
 */
function updateEMI() {
  const loanAmountInput = document.getElementById("LoanAmount");
  const loanTermSelect  = document.getElementById("Loan_Amount_Term");
  const emiValueEl      = document.getElementById("emiValue");
  const totalValueEl    = document.getElementById("totalValue");

  if (!loanAmountInput || !loanTermSelect || !emiValueEl || !totalValueEl) return;

  const loanAmt = parseFloat(loanAmountInput.value);
  const months  = parseInt(loanTermSelect.value, 10);

  if (!loanAmt || loanAmt <= 0 || !months || months <= 0) {
    emiValueEl.textContent   = "—";
    totalValueEl.textContent = "—";
    return;
  }

  const principalINR = loanAmt * 1000;
  const emi          = calcEMI(principalINR, months);
  const total        = emi * months;

  emiValueEl.textContent   = formatINR(emi) + " / mo";
  totalValueEl.textContent = formatINR(total);
}


/* ── Form Validation ─────────────────────────────────────────────────────── */

const VALIDATION_RULES = {
  "Gender"           : { required: true, type: "select" },
  "Married"          : { required: true, type: "select" },
  "Dependents"       : { required: true, type: "select" },
  "Education"        : { required: true, type: "select" },
  "Self_Employed"    : { required: true, type: "select" },
  "ApplicantIncome"  : { required: true, type: "number", min: 1, max: 100000 },
  "CoapplicantIncome": { required: false, type: "number", min: 0, max: 50000 },
  "Credit_History"   : { required: true, type: "select" },
  "LoanAmount"       : { required: true, type: "number", min: 1, max: 700 },
  "Loan_Amount_Term" : { required: true, type: "select" },
  "Property_Area"    : { required: true, type: "select" },
};

/**
 * Validate a single field by its name.
 * @param {string} fieldName
 * @returns {boolean} true if valid
 */
function validateField(fieldName) {
  const rule    = VALIDATION_RULES[fieldName];
  if (!rule) return true;

  const el      = document.getElementById(fieldName);
  const errEl   = document.getElementById("err-" + fieldName);
  if (!el) return true;

  let valid   = true;
  let message = "";

  const val = el.value.trim();

  if (rule.required && val === "") {
    valid   = false;
    message = "This field is required.";
  } else if (rule.type === "number" && val !== "") {
    const num = parseFloat(val);
    if (isNaN(num)) {
      valid = false; message = "Please enter a valid number.";
    } else if (rule.min !== undefined && num < rule.min) {
      valid = false; message = `Minimum value is ${rule.min}.`;
    } else if (rule.max !== undefined && num > rule.max) {
      valid = false; message = `Maximum value is ${rule.max}.`;
    }
  }

  el.classList.toggle("input-error", !valid);
  el.classList.toggle("input-valid", valid && val !== "");

  if (errEl) {
    errEl.textContent = valid ? "" : message;
    errEl.style.display = valid ? "none" : "block";
  }

  return valid;
}

/**
 * Validate all form fields.
 * @returns {boolean} true if the entire form is valid
 */
function validateForm() {
  let allValid = true;
  for (const fieldName of Object.keys(VALIDATION_RULES)) {
    if (!validateField(fieldName)) allValid = false;
  }
  return allValid;
}


/* ── Attach Real-time Listeners ──────────────────────────────────────────── */

function attachListeners() {
  // Real-time validation on change/input
  Object.keys(VALIDATION_RULES).forEach((fieldName) => {
    const el = document.getElementById(fieldName);
    if (!el) return;
    const eventType = el.tagName === "SELECT" ? "change" : "input";
    el.addEventListener(eventType, () => validateField(fieldName));
  });

  // EMI live update
  const loanEl = document.getElementById("LoanAmount");
  const termEl = document.getElementById("Loan_Amount_Term");
  if (loanEl) loanEl.addEventListener("input",  updateEMI);
  if (termEl) termEl.addEventListener("change", updateEMI);

  // Credit history dynamic hint
  const creditSel = document.getElementById("Credit_History");
  if (creditSel) {
    creditSel.addEventListener("change", function () {
      const card = document.getElementById("creditInfoCard");
      if (!card) return;
      if (this.value === "0") {
        card.style.borderColor = "rgba(231, 76, 60, 0.4)";
        card.style.background  = "rgba(231, 76, 60, 0.07)";
        card.querySelector(".credit-icon").style.color = "#e74c3c";
      } else if (this.value === "1") {
        card.style.borderColor = "rgba(46, 204, 113, 0.4)";
        card.style.background  = "rgba(46, 204, 113, 0.07)";
        card.querySelector(".credit-icon").style.color = "#2ecc71";
      }
    });
  }
}


/* ── Form Submit Handler ─────────────────────────────────────────────────── */

function attachSubmitHandler() {
  const form      = document.getElementById("loanForm");
  const submitBtn = document.getElementById("submitBtn");
  if (!form || !submitBtn) return;

  const btnText   = submitBtn.querySelector(".btn-text");
  const btnLoader = submitBtn.querySelector(".btn-loader");

  form.addEventListener("submit", function (e) {
    // Validate all fields
    if (!validateForm()) {
      e.preventDefault();
      // Scroll to first error
      const firstError = document.querySelector(".input-error");
      if (firstError) {
        firstError.scrollIntoView({ behavior: "smooth", block: "center" });
        firstError.focus();
      }
      return;
    }

    // Show loading state
    submitBtn.disabled     = true;
    if (btnText)   btnText.classList.add("hidden");
    if (btnLoader) btnLoader.classList.remove("hidden");
  });

  // Reset button
  const resetBtn = document.getElementById("resetBtn");
  if (resetBtn) {
    resetBtn.addEventListener("click", function () {
      setTimeout(() => {
        // Clear validation styles
        document.querySelectorAll(".input-error, .input-valid").forEach((el) => {
          el.classList.remove("input-error", "input-valid");
        });
        document.querySelectorAll(".error-msg").forEach((el) => {
          el.textContent = "";
        });
        // Reset EMI
        const emiEl   = document.getElementById("emiValue");
        const totalEl = document.getElementById("totalValue");
        if (emiEl)   emiEl.textContent   = "—";
        if (totalEl) totalEl.textContent = "—";
      }, 50);
    });
  }
}


/* ── Result Page – Animate Bars ──────────────────────────────────────────── */

function animateResultBars() {
  // Bars are CSS animated; trigger via IntersectionObserver for polish
  const bars = document.querySelectorAll(".prob-bar");
  if (!bars.length) return;

  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.style.animationPlayState = "running";
        }
      });
    },
    { threshold: 0.3 }
  );
  bars.forEach((bar) => {
    bar.style.animationPlayState = "paused";
    observer.observe(bar);
  });
}


/* ── Init ────────────────────────────────────────────────────────────────── */

document.addEventListener("DOMContentLoaded", function () {
  attachListeners();
  attachSubmitHandler();
  animateResultBars();

  // Run initial EMI calculation if values are pre-filled
  updateEMI();
});
