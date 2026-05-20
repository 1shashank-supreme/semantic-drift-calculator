# IS-698 Team-9 Semantic Drift Auditor

This is our project which analyzes semantic drift in software requirements during iterative refinement using an LLM and semantic similarity scoring.

## Prerequisites

Before running the project, install and create the following:

- Python 3.9 or above
- Groq API key
- Internet connection

## Required Python Libraries

Install all required libraries using:

```bash
pip install groq sentence-transformers pandas matplotlib scikit-learn streamlit numpy
```

## Project Files

Make sure you have the following files:

- `RequirementProject.py`
- `app.py`

- **RequirementProject.py** contains the requirement refinement and semantic similarity logic.
- **app.py** contains the Streamlit web application.

---

## Step-by-Step Execution Process

### Step 1: Install Python

Download and install Python 3.9 or above.

Check the installed version:

```bash
python --version
```

---

### Step 2: Install Required Libraries

Run this command in the terminal:

```bash
pip install groq sentence-transformers pandas matplotlib scikit-learn streamlit numpy
```

Or install them individually:

```bash
pip install streamlit
pip install groq
pip install sentence-transformers
pip install scikit-learn
pip install pandas
pip install matplotlib
pip install numpy
```

---

### Step 3: Get Groq API Key

Copy the Groq API key from the Groq platform.

The API key is required because the project uses the Groq LLM to refine software requirements.

---

### Step 4: Open the Project Folder

Navigate to the folder where the project files are saved:

```bash
cd path/to/your/project/folder
```

---

### Step 5: Run the Streamlit Application

Execute the following command:

```bash
streamlit run app.py
```

> **Note:** In case Streamlit is not installed properly or does not run the application, try running it using Python itself:
> ```bash
> python -m streamlit run app.py
> ```

> **Note:** In case the application does not open in the browser, copy the links from the terminal and paste them in the browser. For example:
> ```
> Local URL:   http://localhost:8501
> Network URL: http://10.0.0.83:8501
> ```

---

### Step 6: Enter the API Key

After the application opens in the browser:

- Go to the **sidebar**
- Enter your **Groq API key**
- Groq API key - REDACTED_GROQ_API_KEY (Note:- Make sure to sign in and create a new API key, as this will have token limit)
- Adjust drift thresholds if needed
- Select the number of refinement iterations

---

### Step 7: Enter Requirements

Enter one software requirement per line in the input box.

**Example:**

```
As a User, I want the system to require a 12-character password with at least one special character, so that my account is protected.
```

---

### Step 8: Run Semantic Drift Analysis

Click:

```
Run Semantic Drift Analysis
```

The system will:

- Refine each requirement using the Groq LLM
- Generate semantic embeddings using SBERT
- Compare original and refined requirements
- Calculate cosine similarity scores
- Classify each requirement as **No Drift**, **Minor Drift**, or **Major Drift**

---

### Step 9: Review Results

After execution, the dashboard displays:

- Total requirements analyzed
- No Drift count
- Minor Drift count
- Major Drift count
- Average similarity score
- Average decay rate
- Refined requirement versions
- Semantic stability graphs
- Flagged requirements for review

---

### Step 10: Export Report

Go to the **Export** section and download the audit report as a CSV file.

---

## Output

The project generates:

- Refined requirement statements
- Similarity scores
- Drift categories
- Risk levels
- Graphical trend analysis
- Exportable CSV report

---

## Notes

- A valid Groq API key is required.
- The system needs internet access to call the Groq API.
- The first run may take longer because the SBERT model is loaded.
- Each requirement should be written on a separate line.
